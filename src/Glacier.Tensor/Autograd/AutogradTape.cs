using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

namespace Glacier.Tensor.Autograd;

/// <summary>
/// Zero-allocation reverse-mode automatic differentiation tape.
/// Records operations on the forward pass and executes reverse-mode gradient propagation.
/// </summary>
public sealed class AutogradTape : IDisposable
{
    [ThreadStatic]
    private static Stack<AutogradTape>? t_tapeStack;

    [ThreadStatic]
    private static int t_suppressDepth;

    public static AutogradTape? Current => t_suppressDepth > 0
        ? null
        : (t_tapeStack is { Count: > 0 } stack ? stack.Peek() : null);

    internal static SuppressionScope SuppressRecordingScope() => new();

    internal readonly struct SuppressionScope : IDisposable
    {
        public SuppressionScope()
        {
            t_suppressDepth++;
        }

        public void Dispose()
        {
            if (t_suppressDepth > 0)
            {
                t_suppressDepth--;
            }
        }
    }

    internal bool IsExecutingBackward { get; private set; }

    private readonly List<TapeEntry> _entries = new(256);
    private readonly List<Tensor<float>> _ownedIntermediates = new(32);
    private readonly List<IDisposable> _ownedDisposables = new(16);
    private readonly AutogradScratchArena _scratchArena = new();
    private readonly HashSet<Tensor<float>> _intermediateOutputs = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<Tensor<float>, Tensor<float>> _passGrads = new(ReferenceEqualityComparer.Instance);
    private bool _disposed;

    public AutogradTape()
    {
        (t_tapeStack ??= new Stack<AutogradTape>(4)).Push(this);
    }

    internal void TrackOwned(Tensor<float> tensor)
    {
        if (!_disposed)
        {
            _ownedIntermediates.Add(tensor);
        }
    }

    internal void TrackOwned(IDisposable resource)
    {
        if (!_disposed)
        {
            _ownedDisposables.Add(resource);
        }
    }

    private void ReleaseOwnedIntermediates()
    {
        for (int i = 0; i < _ownedIntermediates.Count; i++)
        {
            _ownedIntermediates[i].Dispose();
        }
        _ownedIntermediates.Clear();

        for (int i = 0; i < _ownedDisposables.Count; i++)
        {
            _ownedDisposables[i].Dispose();
        }
        _ownedDisposables.Clear();
    }

    public void Watch(Tensor<float> tensor)
    {
        tensor.RequiresGrad = true;
        if (tensor.Grad == null)
        {
            tensor.Grad = new Tensor<float>(tensor.Shape);
        }
    }

    public void Record(TapeEntry entry)
    {
        if (!IsExecutingBackward)
        {
            _entries.Add(entry);
        }
    }

    public void Backward(Tensor<float> output, bool retainGraph = false)
    {
        ArgumentNullException.ThrowIfNull(output);

        // Support legacy callers passing loss inputs (`tape.Backward(predictions)`) by seeding
        // the downstream unseeded loss tensor on the tape instead of writing eager gradients on forward.
        Tensor<float> seedTarget = output;
        for (int idx = _entries.Count - 1; idx >= 0; idx--)
        {
            var e = _entries[idx];
            if (IsLossOp(e.Op) && ReferenceEquals(e.Input0, output) && e.Output.Grad == null)
            {
                seedTarget = e.Output;
                break;
            }
        }

        // Seed output gradient with 1.0f if not already seeded
        bool seededDefault = false;
        if (seedTarget.Grad == null)
        {
            seedTarget.Grad = new Tensor<float>(seedTarget.Shape);
            seedTarget.Grad.Fill(1.0f);
            seededDefault = true;
        }

        bool prevBackward = IsExecutingBackward;
        IsExecutingBackward = true;
        if (!prevBackward)
        {
            _scratchArena.BeginPass();
        }

        HashSet<Tensor<float>> intermediateOutputs = !prevBackward
            ? _intermediateOutputs
            : new HashSet<Tensor<float>>(ReferenceEqualityComparer.Instance);
        Dictionary<Tensor<float>, Tensor<float>> passGrads = !prevBackward
            ? _passGrads
            : new Dictionary<Tensor<float>, Tensor<float>>(ReferenceEqualityComparer.Instance);

        intermediateOutputs.Clear();
        passGrads.Clear();

        try
        {
            for (int i = 0; i < _entries.Count; i++)
            {
                intermediateOutputs.Add(_entries[i].Output);
            }

            var seedPassGrad = RentTemp(prevBackward, _scratchArena, seedTarget.Shape);
            if (seededDefault)
            {
                seedPassGrad.Fill(1.0f);
            }
            else if (seedTarget.ElementCount > 0)
            {
                Tensor<float>.CopyElements(seedTarget.Grad, seedPassGrad);
            }
            passGrads[seedTarget] = seedPassGrad;

            // Reverse topological traversal over tape entries
            for (int i = _entries.Count - 1; i >= 0; i--)
            {
                var entry = _entries[i];
                if (!passGrads.TryGetValue(entry.Output, out var dY)) continue;

                switch (entry.Op)
                {
                    case AutogradOp.Add:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                            AccumulateTarget(entry.Input0, dY, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        if (entry.Input1?.RequiresGrad == true)
                            AccumulateTarget(entry.Input1, dY, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        break;
                    }

                    case AutogradOp.Subtract:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                            AccumulateTarget(entry.Input0, dY, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        if (entry.Input1?.RequiresGrad == true)
                        {
                            using var negDy = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Scale(dY, -1.0f, negDy);
                            AccumulateTarget(entry.Input1, negDy, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Multiply:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Input1 != null)
                        {
                            using var da = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Multiply(dY, entry.Input1, da);
                            AccumulateTarget(entry.Input0, da, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        if (entry.Input1?.RequiresGrad == true && entry.Input0 != null)
                        {
                            using var db = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Multiply(dY, entry.Input0, db);
                            AccumulateTarget(entry.Input1, db, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Divide:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Input1 != null)
                        {
                            using var da = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Divide(dY, entry.Input1, da);
                            AccumulateTarget(entry.Input0, da, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        if (entry.Input1?.RequiresGrad == true && entry.Input0 != null && entry.Input1 != null)
                        {
                            using var bSq = RentTemp(prevBackward, _scratchArena, entry.Input1.Shape);
                            ElementwiseKernels.Multiply(entry.Input1, entry.Input1, bSq);
                            using var num = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Multiply(dY, entry.Input0, num);
                            using var negNum = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Scale(num, -1.0f, negNum);
                            using var db = RentTemp(prevBackward, _scratchArena, dY.Shape);
                            ElementwiseKernels.Divide(negNum, bSq, db);
                            AccumulateTarget(entry.Input1, db, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Scale:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var da = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            ElementwiseKernels.Scale(dY, entry.Scalar, da);
                            AccumulateTarget(entry.Input0, da, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.MatMul:
                    {
                        var a = entry.Input0!;
                        var b = entry.Input1!;
                        int k = a.Shape[a.Rank - 1];
                        int n = b.Shape[1];
                        int mFlat = k > 0 ? checked((int)(a.ElementCount / k)) : 0;

                        if (mFlat > 0 && k > 0 && n > 0)
                        {
                            using var dYContig = (dY.Rank > 2 && !dY.IsContiguous) ? dY.Contiguous() : null;
                            var dYSrc = dYContig ?? dY;
                            using var dY2d = dY.Rank == 2
                                ? null
                                : new Tensor<float>(dYSrc.MemoryBlock, new Shape8([mFlat, n]), Strides8.ComputeContiguous(new Shape8([mFlat, n])), dYSrc.ElementOffset, addRef: true);
                            var dYMat = dY2d ?? dY;

                            // dA = dY * B^T  ([M, N] * [N, K] -> [M, K])
                            if (a.RequiresGrad)
                            {
                                using var da = RentTemp(prevBackward, _scratchArena, a.Shape);
                                using var da2d = a.Rank == 2
                                    ? null
                                    : new Tensor<float>(da.MemoryBlock, new Shape8([mFlat, k]), Strides8.ComputeContiguous(new Shape8([mFlat, k])), da.ElementOffset, addRef: true);
                                GpuAccelerator.AcceleratedMatMul(dYMat, b, da2d ?? da, transposeA: false, transposeB: true, GpuTarget.Auto);
                                AccumulateTarget(a, da, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }

                            // dB = A^T * dY  ([K, M] * [M, N] -> [K, N])
                            if (b.RequiresGrad)
                            {
                                using var aContig = (a.Rank > 2 && !a.IsContiguous) ? a.Contiguous() : null;
                                var aSrc = aContig ?? a;
                                using var a2d = a.Rank == 2
                                    ? null
                                    : new Tensor<float>(aSrc.MemoryBlock, new Shape8([mFlat, k]), Strides8.ComputeContiguous(new Shape8([mFlat, k])), aSrc.ElementOffset, addRef: true);
                                using var db = RentTemp(prevBackward, _scratchArena, b.Shape);
                                GpuAccelerator.AcceleratedMatMul(a2d ?? a, dYMat, db, transposeA: true, transposeB: false, GpuTarget.Auto);
                                AccumulateTarget(b, db, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.ReLU:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            ElementwiseKernels.ReLUBackward(dY, entry.Input0, dx);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Sigmoid:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            // dx = dy * y * (1 - y)
                            var y = entry.Output;
                            using var oneMinusY = RentTemp(prevBackward, _scratchArena, y.Shape);
                            oneMinusY.Fill(1.0f);
                            ElementwiseKernels.Subtract(oneMinusY, y, oneMinusY);

                            using var dyTimesY = RentTemp(prevBackward, _scratchArena, y.Shape);
                            ElementwiseKernels.Multiply(dY, y, dyTimesY);

                            using var dx = RentTemp(prevBackward, _scratchArena, y.Shape);
                            ElementwiseKernels.Multiply(dyTimesY, oneMinusY, dx);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.GELU:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            ElementwiseKernels.GELUBackward(dY, entry.Input0, dx);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.SiLU:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            ElementwiseKernels.SiLUBackward(dY, entry.Input0, dx);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Dropout:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Input1 != null)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            ElementwiseKernels.Multiply(dY, entry.Input1, dx);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Softmax:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            ElementwiseKernels.SoftmaxBackward(dY, entry.Output, dx, entry.IntParam0);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.RMSNorm:
                    {
                        var a = entry.Input0;
                        var w = entry.Input1;
                        float eps = entry.Scalar > 0 ? entry.Scalar : 1e-5f;

                        Tensor<float>? da = a?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, a.Shape) : null;
                        Tensor<float>? dw = w?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, w.Shape) : null;

                        if (da != null || dw != null)
                        {
                            using var scopedDa = da;
                            using var scopedDw = dw;
                            using var dummyDa = da == null ? RentTemp(prevBackward, _scratchArena, a!.Shape) : null;

                            ElementwiseKernels.RMSNormBackward(dY, a!, w, da ?? dummyDa!, dw, eps);

                            if (da != null)
                            {
                                AccumulateTarget(a!, da, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                            if (dw != null)
                            {
                                AccumulateTarget(w!, dw, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.LayerNorm:
                    {
                        var a = entry.Input0;
                        var gamma = entry.Input1;
                        var beta = entry.Input2;
                        float eps = entry.Scalar > 0 ? entry.Scalar : 1e-5f;

                        Tensor<float>? da = a?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, a.Shape) : null;
                        Tensor<float>? dGamma = gamma?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, gamma.Shape) : null;
                        Tensor<float>? dBeta = beta?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, beta.Shape) : null;

                        if (da != null || dGamma != null || dBeta != null)
                        {
                            using var scopedDa = da;
                            using var scopedDGamma = dGamma;
                            using var scopedDBeta = dBeta;
                            using var dummyDa = da == null ? RentTemp(prevBackward, _scratchArena, a!.Shape) : null;

                            ElementwiseKernels.LayerNormBackward(dY, a!, gamma, da ?? dummyDa!, dGamma, dBeta, eps);

                            if (da != null) AccumulateTarget(a!, da, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            if (dGamma != null) AccumulateTarget(gamma!, dGamma, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            if (dBeta != null) AccumulateTarget(beta!, dBeta, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Transpose:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var dx = dY.Transpose(entry.IntParam0, entry.IntParam1);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Reshape:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            using var dx = dY.Reshape(entry.Input0.Shape.AsSpan());
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Slice:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            var src = entry.Input0;
                            if (intermediateOutputs.Contains(src))
                            {
                                if (!passGrads.TryGetValue(src, out var passGrad))
                                {
                                    passGrad = RentTemp(prevBackward, _scratchArena, src.Shape);
                                    passGrads[src] = passGrad;
                                }
                                using (var passSlice = passGrad.Slice(entry.IntParam0, entry.IntParam1, entry.IntParam2))
                                {
                                    AccumulateIntoTensor(passSlice, dY);
                                }
                                if (!ReferenceEquals(src, seedTarget) && src.Grad != null)
                                {
                                    using var gradSlice = src.Grad.Slice(entry.IntParam0, entry.IntParam1, entry.IntParam2);
                                    AccumulateIntoTensor(gradSlice, dY);
                                }
                            }
                            else
                            {
                                src.Grad ??= new Tensor<float>(src.Shape);
                                using var gradSlice = src.Grad.Slice(entry.IntParam0, entry.IntParam1, entry.IntParam2);
                                AccumulateIntoTensor(gradSlice, dY);
                            }
                        }
                        break;
                    }

                    case AutogradOp.Contiguous:
                    {
                        if (entry.Input0?.RequiresGrad == true)
                        {
                            AccumulateTarget(entry.Input0, dY, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.MSELoss:
                    {
                        var pred = entry.Input0;
                        var targets = entry.Input1;
                        if (pred?.RequiresGrad == true && targets != null)
                        {
                            float dLoss = GetScalar(dY);
                            using var dPred = RentTemp(prevBackward, _scratchArena, pred.Shape);
                            Losses.LossFunctions.ComputeMSEGradient(pred, targets, dPred, dLoss);
                            AccumulateTarget(pred, dPred, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.BinaryCrossEntropyLoss:
                    {
                        var pred = entry.Input0;
                        var targets = entry.Input1;
                        if (pred?.RequiresGrad == true && targets != null)
                        {
                            float dLoss = GetScalar(dY);
                            using var dPred = RentTemp(prevBackward, _scratchArena, pred.Shape);
                            Losses.LossFunctions.ComputeBinaryCrossEntropyGradient(pred, targets, dPred, dLoss);
                            AccumulateTarget(pred, dPred, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.CrossEntropyLoss:
                    {
                        var logits = entry.Input0;
                        var targets = entry.Input1;
                        if (logits?.RequiresGrad == true && targets != null)
                        {
                            float dLoss = GetScalar(dY);
                            using var dLogits = RentTemp(prevBackward, _scratchArena, logits.Shape);
                            Losses.LossFunctions.ComputeCrossEntropyGradient(logits, targets, dLogits, dLoss);
                            AccumulateTarget(logits, dLogits, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.CategoricalCrossEntropyLoss:
                    {
                        var logits = entry.Input0;
                        var targets = entry.Input1;
                        if (logits?.RequiresGrad == true && targets != null)
                        {
                            float dLoss = GetScalar(dY);
                            using var dLogits = RentTemp(prevBackward, _scratchArena, logits.Shape);
                            Losses.LossFunctions.ComputeCategoricalCrossEntropyGradient(logits, targets, dLogits, entry.Scalar, dLoss);
                            AccumulateTarget(logits, dLogits, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.BrierScoreLoss:
                    {
                        var logits = entry.Input0;
                        var targets = entry.Input1;
                        if (logits?.RequiresGrad == true && targets != null)
                        {
                            float dLoss = GetScalar(dY);
                            using var dLogits = RentTemp(prevBackward, _scratchArena, logits.Shape);
                            Losses.LossFunctions.ComputeBrierScoreGradient(logits, targets, dLogits, dLoss);
                            AccumulateTarget(logits, dLogits, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.BinaryCrossEntropyWithLogitsLoss:
                    {
                        var logits = entry.Input0;
                        var targets = entry.Input1;
                        if (logits?.RequiresGrad == true && targets != null)
                        {
                            float dLoss = GetScalar(dY);
                            using var dLogits = RentTemp(prevBackward, _scratchArena, logits.Shape);
                            Losses.LossFunctions.ComputeBinaryCrossEntropyWithLogitsGradient(logits, targets, dLogits, dLoss);
                            AccumulateTarget(logits, dLogits, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Sum:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is ReductionTapeContext ctx)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            TensorOps.ComputeSumBackward(dY, dx, ctx.Axis);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Mean:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is ReductionTapeContext ctx)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            TensorOps.ComputeMeanBackward(dY, dx, ctx.Axis);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Max:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is ReductionTapeContext ctx)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            TensorOps.ComputeMaxBackward(dY, entry.Input0, entry.Output, dx, ctx.Axis);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Var:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is ReductionTapeContext ctx)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            TensorOps.ComputeVarBackward(dY, entry.Input0, dx, ctx.Axis, ctx.Unbiased);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Concat:
                    {
                        if (entry.Context is ConcatTapeContext ctx)
                        {
                            int offset = 0;
                            for (int idx = 0; idx < ctx.Inputs.Length; idx++)
                            {
                                var inp = ctx.Inputs[idx];
                                int len = inp.Shape[ctx.Axis];
                                if (inp.RequiresGrad && len > 0)
                                {
                                    using var slice = dY.Slice(ctx.Axis, offset, len);
                                    using var contig = slice.Contiguous();
                                    AccumulateTarget(inp, contig, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                }
                                offset += len;
                            }
                        }
                        break;
                    }

                    case AutogradOp.Stack:
                    {
                        if (entry.Context is StackTapeContext ctx)
                        {
                            for (int idx = 0; idx < ctx.Inputs.Length; idx++)
                            {
                                var inp = ctx.Inputs[idx];
                                if (inp.RequiresGrad)
                                {
                                    using var slice = dY.Slice(ctx.Axis, idx, 1);
                                    using var reshaped = slice.Reshape(inp.Shape.AsSpan());
                                    AccumulateTarget(inp, reshaped, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                }
                            }
                        }
                        break;
                    }

                    case AutogradOp.Gather:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is GatherTapeContext ctx)
                        {
                            using var dx = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            TensorOps.ComputeGatherBackward(dY, ctx.Indices, ctx.Axis, dx);
                            AccumulateTarget(entry.Input0, dx, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.Scatter:
                    {
                        if (entry.Context is ScatterTapeContext ctx)
                        {
                            Tensor<float>? dIn = entry.Input0?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, entry.Input0.Shape) : null;
                            Tensor<float>? dSrc = entry.Input1?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, entry.Input1.Shape) : null;
                            if (dIn != null || dSrc != null)
                            {
                                using var scopeIn = dIn;
                                using var scopeSrc = dSrc;
                                TensorOps.ComputeScatterBackward(dY, ctx.Indices, ctx.Axis, ctx.ReduceAdd, dIn, dSrc);
                                if (dIn != null) AccumulateTarget(entry.Input0!, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dSrc != null) AccumulateTarget(entry.Input1!, dSrc, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.Einsum:
                    {
                        if (entry.Context is EinsumTapeContext ctx)
                        {
                            TensorOps.ComputeEinsumBackward(ctx.Equation, ctx.Operands, dY,
                                (target, delta) => AccumulateTarget(target, delta, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget));
                        }
                        break;
                    }

                    case AutogradOp.Conv1D:
                    {
                        if (entry.Context is Conv2DTapeContext ctx && entry.Input0 != null && entry.Input1 != null)
                        {
                            var inp = entry.Input0;
                            var w = entry.Input1;
                            var b = entry.Input2;
                            Tensor<float>? dIn = inp.RequiresGrad ? RentTemp(prevBackward, _scratchArena, inp.Shape) : null;
                            Tensor<float>? dW = w.RequiresGrad ? RentTemp(prevBackward, _scratchArena, w.Shape) : null;
                            Tensor<float>? dB = b?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, b.Shape) : null;
                            if (dIn != null || dW != null || dB != null)
                            {
                                using var sIn = dIn; using var sW = dW; using var sB = dB;
                                Conv1D.Backward(dY, inp, w, b, ctx, dIn, dW, dB);
                                if (dIn != null) AccumulateTarget(inp, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dW != null) AccumulateTarget(w, dW, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dB != null) AccumulateTarget(b!, dB, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.Conv2D:
                    case AutogradOp.DepthwiseConv2D:
                    {
                        if (entry.Context is Conv2DTapeContext ctx && entry.Input0 != null && entry.Input1 != null)
                        {
                            var inp = entry.Input0;
                            var w = entry.Input1;
                            var b = entry.Input2;
                            Tensor<float>? dIn = inp.RequiresGrad ? RentTemp(prevBackward, _scratchArena, inp.Shape) : null;
                            Tensor<float>? dW = w.RequiresGrad ? RentTemp(prevBackward, _scratchArena, w.Shape) : null;
                            Tensor<float>? dB = b?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, b.Shape) : null;
                            if (dIn != null || dW != null || dB != null)
                            {
                                using var sIn = dIn; using var sW = dW; using var sB = dB;
                                ConvKernels.Conv2DBackward(dY, inp, w, dIn, dW, dB,
                                    ctx.StrideH, ctx.StrideW, ctx.PadH, ctx.PadW, ctx.DilationH, ctx.DilationW, ctx.Groups);
                                if (dIn != null) AccumulateTarget(inp, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dW != null) AccumulateTarget(w, dW, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dB != null) AccumulateTarget(b!, dB, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.ConvTranspose2D:
                    {
                        if (entry.Context is Conv2DTapeContext ctx && entry.Input0 != null && entry.Input1 != null)
                        {
                            var inp = entry.Input0;
                            var w = entry.Input1;
                            var b = entry.Input2;
                            Tensor<float>? dIn = inp.RequiresGrad ? RentTemp(prevBackward, _scratchArena, inp.Shape) : null;
                            Tensor<float>? dW = w.RequiresGrad ? RentTemp(prevBackward, _scratchArena, w.Shape) : null;
                            Tensor<float>? dB = b?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, b.Shape) : null;
                            if (dIn != null || dW != null || dB != null)
                            {
                                using var sIn = dIn; using var sW = dW; using var sB = dB;
                                ConvKernels.ConvTranspose2DBackward(dY, inp, w, dIn, dW, dB,
                                    ctx.StrideH, ctx.StrideW, ctx.PadH, ctx.PadW, ctx.DilationH, ctx.DilationW, ctx.Groups);
                                if (dIn != null) AccumulateTarget(inp, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dW != null) AccumulateTarget(w, dW, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dB != null) AccumulateTarget(b!, dB, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.MaxPool2D:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is MaxPool2DTapeContext ctx)
                        {
                            using var dIn = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            MaxPool2D.Backward(dY, ctx.MaxIndices, dIn);
                            AccumulateTarget(entry.Input0, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.AvgPool2D:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is AvgPool2DTapeContext ctx)
                        {
                            using var dIn = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            AvgPool2D.Backward(dY, ctx, dIn);
                            AccumulateTarget(entry.Input0, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.BatchNorm1D:
                    case AutogradOp.BatchNorm2D:
                    {
                        if (entry.Context is BatchNormTapeContext ctx && entry.Input0 != null)
                        {
                            var inp = entry.Input0;
                            var w = entry.Input1;
                            var b = entry.Input2;
                            Tensor<float>? dIn = inp.RequiresGrad ? RentTemp(prevBackward, _scratchArena, inp.Shape) : null;
                            Tensor<float>? dW = w?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, w.Shape) : null;
                            Tensor<float>? dB = b?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, b.Shape) : null;
                            if (dIn != null || dW != null || dB != null)
                            {
                                using var sIn = dIn; using var sW = dW; using var sB = dB;
                                BatchNormCore.Backward(dY, inp, w, ctx, dIn, dW, dB);
                                if (dIn != null) AccumulateTarget(inp, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dW != null) AccumulateTarget(w!, dW, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dB != null) AccumulateTarget(b!, dB, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.GroupNorm:
                    {
                        if (entry.Context is GroupNormTapeContext ctx && entry.Input0 != null)
                        {
                            var inp = entry.Input0;
                            var w = entry.Input1;
                            var b = entry.Input2;
                            Tensor<float>? dIn = inp.RequiresGrad ? RentTemp(prevBackward, _scratchArena, inp.Shape) : null;
                            Tensor<float>? dW = w?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, w.Shape) : null;
                            Tensor<float>? dB = b?.RequiresGrad == true ? RentTemp(prevBackward, _scratchArena, b.Shape) : null;
                            if (dIn != null || dW != null || dB != null)
                            {
                                using var sIn = dIn; using var sW = dW; using var sB = dB;
                                GroupNorm.Backward(dY, inp, w, ctx, dIn, dW, dB);
                                if (dIn != null) AccumulateTarget(inp, dIn, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dW != null) AccumulateTarget(w!, dW, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dB != null) AccumulateTarget(b!, dB, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.Embedding:
                    {
                        if (entry.Input0?.RequiresGrad == true && entry.Context is EmbeddingTapeContext ctx)
                        {
                            using var dW = RentTemp(prevBackward, _scratchArena, entry.Input0.Shape);
                            Embedding.Backward(dY, ctx.Indices, ctx.PaddingIdx, dW);
                            AccumulateTarget(entry.Input0, dW, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        break;
                    }

                    case AutogradOp.ScaledDotProductAttention:
                    {
                        if (entry.Context is AttentionTapeContext ctx)
                        {
                            Tensor<float>? dQ = ctx.Query.RequiresGrad ? RentTemp(prevBackward, _scratchArena, ctx.Query.Shape) : null;
                            Tensor<float>? dK = ctx.Key.RequiresGrad ? RentTemp(prevBackward, _scratchArena, ctx.Key.Shape) : null;
                            Tensor<float>? dV = ctx.Value.RequiresGrad ? RentTemp(prevBackward, _scratchArena, ctx.Value.Shape) : null;
                            if (dQ != null || dK != null || dV != null)
                            {
                                using var sQ = dQ; using var sK = dK; using var sV = dV;
                                TensorOps.ComputeScaledDotProductAttentionBackward(dY, ctx, dQ, dK, dV);
                                if (dQ != null) AccumulateTarget(ctx.Query, dQ, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dK != null) AccumulateTarget(ctx.Key, dK, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                                if (dV != null) AccumulateTarget(ctx.Value, dV, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget);
                            }
                        }
                        break;
                    }

                    case AutogradOp.LSTM:
                    {
                        if (entry.Context is LstmTapeContext ctx)
                        {
                            var role = (RecurrentTapeRole)entry.IntParam0;
                            if (role == RecurrentTapeRole.FinalCell)
                            {
                                ctx.PendingDCn?.Dispose();
                                ctx.PendingDCn = dY.Contiguous();
                                if (!passGrads.ContainsKey(ctx.PrimaryOutput))
                                {
                                    passGrads[ctx.PrimaryOutput] = RentTemp(prevBackward, _scratchArena, ctx.PrimaryOutput.Shape);
                                }
                            }
                            else if (role == RecurrentTapeRole.FinalHidden)
                            {
                                ctx.PendingDHn?.Dispose();
                                ctx.PendingDHn = dY.Contiguous();
                                if (!passGrads.ContainsKey(ctx.PrimaryOutput))
                                {
                                    passGrads[ctx.PrimaryOutput] = RentTemp(prevBackward, _scratchArena, ctx.PrimaryOutput.Shape);
                                }
                            }
                            else
                            {
                                LSTM.Backward(dY, ctx,
                                    (target, delta) => AccumulateTarget(target, delta, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget));
                                ctx.PendingDHn?.Dispose();
                                ctx.PendingDCn?.Dispose();
                                ctx.PendingDHn = null;
                                ctx.PendingDCn = null;
                            }
                        }
                        break;
                    }

                    case AutogradOp.GRU:
                    {
                        if (entry.Context is GruTapeContext ctx)
                        {
                            var role = (RecurrentTapeRole)entry.IntParam0;
                            if (role == RecurrentTapeRole.FinalHidden)
                            {
                                ctx.PendingDHn?.Dispose();
                                ctx.PendingDHn = dY.Contiguous();
                                if (!passGrads.ContainsKey(ctx.PrimaryOutput))
                                {
                                    passGrads[ctx.PrimaryOutput] = RentTemp(prevBackward, _scratchArena, ctx.PrimaryOutput.Shape);
                                }
                            }
                            else
                            {
                                GRU.Backward(dY, ctx,
                                    (target, delta) => AccumulateTarget(target, delta, prevBackward, _scratchArena, intermediateOutputs, passGrads, seedTarget));
                                ctx.PendingDHn?.Dispose();
                                ctx.PendingDHn = null;
                            }
                        }
                        break;
                    }
                    case AutogradOp.Checkpoint:
                    {
                        if (entry.Context is CheckpointTapeContext ckpt)
                        {
                            ExecuteCheckpointBackward(
                                ckpt,
                                dY,
                                prevBackward,
                                _scratchArena,
                                intermediateOutputs,
                                passGrads,
                                seedTarget);
                        }
                        break;
                    }
                }
            }
        }
        finally
        {
            foreach (var pg in passGrads.Values)
            {
                pg.Dispose();
            }
            passGrads.Clear();
            intermediateOutputs.Clear();
            IsExecutingBackward = prevBackward;
        }

        if (!retainGraph)
        {
            _entries.Clear();
            ReleaseOwnedIntermediates();
        }
    }

    private static void ExecuteCheckpointBackward(
        CheckpointTapeContext ckpt,
        Tensor<float> dY,
        bool prevBackward,
        AutogradScratchArena scratchArena,
        HashSet<Tensor<float>> intermediateOutputs,
        Dictionary<Tensor<float>, Tensor<float>> passGrads,
        Tensor<float> seedTarget)
    {
        int inputCount = ckpt.Inputs.Length;
        var uniqueIntermediates = new List<(Tensor<float> Tensor, Tensor<float>? SavedGrad, bool SavedReqGrad, Tensor<float> TempGrad)>(inputCount);
        var seen = new HashSet<Tensor<float>>(ReferenceEqualityComparer.Instance);

        Tensor<float>? recomputedOut = null;
        Tensor<float>? seedGrad = null;
        bool disposeRecomputed = false;

        try
        {
            for (int idx = 0; idx < inputCount; idx++)
            {
                var inp = ckpt.Inputs[idx];
                if (!seen.Add(inp)) continue;

                if (intermediateOutputs.Contains(inp))
                {
                    var tempGrad = new Tensor<float>(inp.Shape);
                    uniqueIntermediates.Add((inp, inp.Grad, inp.RequiresGrad, tempGrad));
                    inp.Grad = tempGrad;
                    inp.RequiresGrad = true;
                }
            }

            using (new CheckpointScope(ckpt.Seed, isRecompute: true))
            using (var localTape = new AutogradTape())
            {
                recomputedOut = ckpt.RecomputeFn(ckpt.Inputs);

                bool isIdentity = false;
                for (int idx = 0; idx < inputCount; idx++)
                {
                    if (ReferenceEquals(recomputedOut, ckpt.Inputs[idx]))
                    {
                        isIdentity = true;
                        break;
                    }
                }

                if (isIdentity)
                {
                    disposeRecomputed = false;
                    // Identity: restore grads first, then route dY directly to outer tape
                    for (int i = 0; i < uniqueIntermediates.Count; i++)
                    {
                        var item = uniqueIntermediates[i];
                        item.Tensor.Grad = item.SavedGrad;
                        item.Tensor.RequiresGrad = item.SavedReqGrad;
                        if (ReferenceEquals(recomputedOut, item.Tensor))
                        {
                            AccumulateTarget(item.Tensor, dY, prevBackward, scratchArena, intermediateOutputs, passGrads, seedTarget);
                        }
                        item.TempGrad.Dispose();
                    }
                    uniqueIntermediates.Clear();
                    return;
                }

                disposeRecomputed = true;
                seedGrad = new Tensor<float>(dY.Shape);
                Tensor<float>.CopyElements(dY, seedGrad);
                recomputedOut.Grad = seedGrad;
                localTape.Backward(recomputedOut, retainGraph: false);
            }

            for (int i = 0; i < uniqueIntermediates.Count; i++)
            {
                var item = uniqueIntermediates[i];
                item.Tensor.Grad = item.SavedGrad;
                item.Tensor.RequiresGrad = item.SavedReqGrad;
                AccumulateTarget(item.Tensor, item.TempGrad, prevBackward, scratchArena, intermediateOutputs, passGrads, seedTarget);
                item.TempGrad.Dispose();
            }
            uniqueIntermediates.Clear();
        }
        finally
        {
            for (int i = 0; i < uniqueIntermediates.Count; i++)
            {
                var item = uniqueIntermediates[i];
                item.Tensor.Grad = item.SavedGrad;
                item.Tensor.RequiresGrad = item.SavedReqGrad;
                item.TempGrad.Dispose();
            }
            if (recomputedOut != null)
            {
                recomputedOut.Grad = null;
                if (disposeRecomputed)
                {
                    recomputedOut.Dispose();
                }
            }
            seedGrad?.Dispose();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Tensor<float> RentTemp(bool prevBackward, AutogradScratchArena scratchArena, in Shape8 shape) =>
        !prevBackward ? scratchArena.RentZeroed(shape) : new Tensor<float>(shape);

    private static void AccumulateTarget(
        Tensor<float> target,
        Tensor<float> gradDelta,
        bool prevBackward,
        AutogradScratchArena scratchArena,
        HashSet<Tensor<float>> intermediateOutputs,
        Dictionary<Tensor<float>, Tensor<float>> passGrads,
        Tensor<float> seedTarget)
    {
        if (intermediateOutputs.Contains(target))
        {
            if (target.ElementCount == 0 || gradDelta.ElementCount == 0)
            {
                return;
            }

            if (!passGrads.TryGetValue(target, out var passGrad))
            {
                passGrad = RentTemp(prevBackward, scratchArena, target.Shape);
                passGrads[target] = passGrad;
            }

            AccumulateIntoExistingGrad(target.Shape, passGrad, gradDelta);

            if (!ReferenceEquals(target, seedTarget) && target.Grad != null)
            {
                AccumulateIntoExistingGrad(target.Shape, target.Grad, gradDelta);
            }
        }
        else
        {
            AccumulateGradient(target, gradDelta);
        }
    }

    private static bool IsLossOp(AutogradOp op) =>
        op is AutogradOp.MSELoss
            or AutogradOp.BinaryCrossEntropyLoss
            or AutogradOp.CrossEntropyLoss
            or AutogradOp.CategoricalCrossEntropyLoss
            or AutogradOp.BrierScoreLoss
            or AutogradOp.BinaryCrossEntropyWithLogitsLoss;

    private static float GetScalar(Tensor<float> scalarTensor)
    {
        if (scalarTensor.IsContiguous)
        {
            return scalarTensor.AsSpan()[0];
        }
        Span<int> zeros = stackalloc int[scalarTensor.Rank];
        return scalarTensor[zeros];
    }

    private static unsafe void AccumulateGradient(Tensor<float> target, Tensor<float> gradDelta)
    {
        if (target.Grad == null)
        {
            target.Grad = new Tensor<float>(target.Shape);
        }

        if (target.ElementCount == 0 || gradDelta.ElementCount == 0)
        {
            return;
        }

        AccumulateIntoExistingGrad(target.Shape, target.Grad, gradDelta);
    }

    private static unsafe void AccumulateIntoExistingGrad(in Shape8 targetShape, Tensor<float> targetGrad, Tensor<float> gradDelta)
    {
        if (targetShape.ElementCount == 0 || gradDelta.ElementCount == 0)
        {
            return;
        }

        if (targetShape.Equals(gradDelta.Shape))
        {
            if (!targetGrad.IsContiguous)
            {
                AccumulateIntoTensor(targetGrad, gradDelta);
                return;
            }

            using var deltaContig = gradDelta.IsContiguous ? null : gradDelta.Contiguous();
            AddInPlaceVectorized(targetGrad.AsSpan(), (deltaContig ?? gradDelta).AsSpan());
            return;
        }

        // Right-aligned NumPy/PyTorch broadcast reduction
        using var gradDeltaContig = gradDelta.IsContiguous ? null : gradDelta.Contiguous();
        var deltaSrc = gradDeltaContig ?? gradDelta;
        var spanDelta = deltaSrc.AsSpan();

        int deltaRank = gradDelta.Rank;
        int targetRank = targetShape.Rank;
        if (targetRank > deltaRank)
        {
            throw new InvalidOperationException($"Cannot broadcast-reduce gradient from {gradDelta.Shape} to higher-rank shape {targetShape}.");
        }

        int offsetRank = deltaRank - targetRank;
        for (int k = 0; k < deltaRank; k++)
        {
            int tIdx = k - offsetRank;
            int tDim = tIdx >= 0 ? targetShape[tIdx] : 1;
            int dDim = gradDelta.Shape[k];
            if (tDim != dDim && tDim != 1)
            {
                throw new InvalidOperationException($"Incompatible broadcast shapes in gradient accumulation: {gradDelta.Shape} -> {targetShape}.");
            }
        }

        // Fast path: leading-only reduction (all target dims >= 1 trailing match delta trailing dims, only leading dims are 1)
        bool leadingOnly = true;
        bool seenNonOne = false;
        for (int k = 0; k < targetRank; k++)
        {
            int tDim = targetShape[k];
            int dDim = gradDelta.Shape[offsetRank + k];
            if (seenNonOne && tDim != dDim)
            {
                leadingOnly = false;
                break;
            }
            if (tDim > 1)
            {
                seenNonOne = true;
            }
        }

        if (targetGrad.IsContiguous && leadingOnly)
        {
            var spanTarget = targetGrad.AsSpan();
            int d = spanTarget.Length;
            int batch = spanDelta.Length / d;
            for (int b = 0; b < batch; b++)
            {
                AddInPlaceVectorized(spanTarget, spanDelta.Slice(b * d, d));
            }
            return;
        }

        // General right-aligned stride-0 reduction (e.g. [M, 1] <- [M, N], [B, 1, D] <- [B, S, D], [1] <- [...])
        using var targetContig = targetGrad.IsContiguous ? null : targetGrad.Contiguous();
        var targetDst = targetContig ?? targetGrad;
        var dstSpan = targetDst.AsSpan();

        Span<long> tStrides = stackalloc long[deltaRank];
        for (int k = 0; k < deltaRank; k++)
        {
            int tIdx = k - offsetRank;
            if (tIdx < 0 || targetShape[tIdx] == 1)
            {
                tStrides[k] = 0;
            }
            else
            {
                tStrides[k] = targetDst.LongStrides[tIdx];
            }
        }

        Span<int> coords = stackalloc int[deltaRank];
        long dstOffset = 0;
        for (int i = 0; i < spanDelta.Length; i++)
        {
            dstSpan[(int)dstOffset] += spanDelta[i];

            for (int d = deltaRank - 1; d >= 0; d--)
            {
                coords[d]++;
                if (coords[d] < gradDelta.Shape[d])
                {
                    dstOffset += tStrides[d];
                    break;
                }

                dstOffset -= (long)(coords[d] - 1) * tStrides[d];
                coords[d] = 0;
            }
        }

        if (targetContig != null)
        {
            Tensor<float>.CopyElements(targetContig, targetGrad);
        }
    }

    private static void AccumulateIntoTensor(Tensor<float> dst, Tensor<float> delta)
    {
        if (dst.IsContiguous && delta.IsContiguous && dst.ElementCount == delta.ElementCount)
        {
            AddInPlaceVectorized(dst.AsSpan(), delta.AsSpan());
            return;
        }

        using var deltaContig = delta.IsContiguous ? null : delta.Contiguous();
        var srcSpan = (deltaContig ?? delta).AsSpan();

        int rank = dst.Rank;
        if (rank == 1)
        {
            int n = dst.Shape[0];
            for (int i = 0; i < n; i++) dst[i] += srcSpan[i];
        }
        else if (rank == 2)
        {
            int rows = dst.Shape[0];
            int cols = dst.Shape[1];
            int idx = 0;
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    dst[r, c] += srcSpan[idx++];
                }
            }
        }
        else
        {
            Span<int> indices = stackalloc int[rank];
            int count = (int)dst.ElementCount;
            for (int i = 0; i < count; i++)
            {
                dst[indices] += srcSpan[i];
                for (int d = rank - 1; d >= 0; d--)
                {
                    indices[d]++;
                    if (indices[d] < dst.Shape[d]) break;
                    indices[d] = 0;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlaceVectorized(Span<float> target, ReadOnlySpan<float> delta)
    {
        int n = target.Length;
        int i = 0;

        ref float rTarget = ref MemoryMarshal.GetReference(target);
        ref float rDelta = ref MemoryMarshal.GetReference(delta);

        // Stage 1: AVX-512 (16 floats per iteration)
        if (Vector512.IsHardwareAccelerated)
        {
            int step512 = Vector512<float>.Count;
            int limit512 = n - step512;
            for (; i <= limit512; i += step512)
            {
                var vTarget = Vector512.LoadUnsafe(ref rTarget, (nuint)i);
                var vDelta = Vector512.LoadUnsafe(ref rDelta, (nuint)i);
                (vTarget + vDelta).StoreUnsafe(ref rTarget, (nuint)i);
            }
        }

        // Stage 2: AVX2 (8 floats per iteration)
        if (Vector256.IsHardwareAccelerated)
        {
            int step256 = Vector256<float>.Count;
            int limit256 = n - step256;
            for (; i <= limit256; i += step256)
            {
                var vTarget = Vector256.LoadUnsafe(ref rTarget, (nuint)i);
                var vDelta = Vector256.LoadUnsafe(ref rDelta, (nuint)i);
                (vTarget + vDelta).StoreUnsafe(ref rTarget, (nuint)i);
            }
        }

        // Stage 3: ARM Neon / SSE2 (4 floats per iteration)
        if (Vector128.IsHardwareAccelerated)
        {
            int step128 = Vector128<float>.Count;
            int limit128 = n - step128;
            for (; i <= limit128; i += step128)
            {
                var vTarget = Vector128.LoadUnsafe(ref rTarget, (nuint)i);
                var vDelta = Vector128.LoadUnsafe(ref rDelta, (nuint)i);
                (vTarget + vDelta).StoreUnsafe(ref rTarget, (nuint)i);
            }
        }

        // Stage 4: Scalar tail cleanup (0 to 3 floats)
        for (; i < n; i++)
        {
            target[i] += delta[i];
        }
    }

    public void Reset()
    {
        _entries.Clear();
        ReleaseOwnedIntermediates();
        _scratchArena.BeginPass();
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _entries.Clear();
            ReleaseOwnedIntermediates();
            _scratchArena.Dispose();
            if (t_tapeStack is { Count: > 0 } stack)
            {
                if (ReferenceEquals(stack.Peek(), this))
                {
                    stack.Pop();
                }
                else if (stack.Contains(this))
                {
                    var remaining = ArrayPool<AutogradTape>.Shared.Rent(stack.Count);
                    int count = 0;
                    try
                    {
                        while (stack.Count > 0)
                        {
                            var item = stack.Pop();
                            if (!ReferenceEquals(item, this))
                            {
                                remaining[count++] = item;
                            }
                        }
                        for (int i = count - 1; i >= 0; i--)
                        {
                            stack.Push(remaining[i]);
                        }
                    }
                    finally
                    {
                        ArrayPool<AutogradTape>.Shared.Return(remaining, clearArray: true);
                    }
                }
            }
        }
    }
}
