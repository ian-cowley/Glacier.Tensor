using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers;

internal enum RecurrentTapeRole
{
    PrimaryOutput = 0,
    FinalHidden = 1,
    FinalCell = 2
}

internal sealed class LstmTapeContext : IDisposable
{
    public readonly LSTM Layer;
    public readonly Tensor<float> Input;
    public readonly Tensor<float>? H0;
    public readonly Tensor<float>? C0;
    public readonly Tensor<float> PrimaryOutput;
    public readonly int Batch;
    public readonly int SeqLen;
    public readonly bool BatchFirst;

    // Saved per layer:
    // LayerInputs[l]: [S, B, inDim_l]
    // Gates[l]: [S, B, 4*H] storing (i, f, g, o) post-activations
    // CStates[l]: [S + 1, B, H] storing c_0..c_S
    // HStates[l]: [S + 1, B, H] storing h_0..h_S
    public readonly Tensor<float>[] LayerInputs;
    public readonly Tensor<float>[] Gates;
    public readonly Tensor<float>[] CStates;
    public readonly Tensor<float>[] HStates;

    public Tensor<float>? PendingDHn;
    public Tensor<float>? PendingDCn;

    public LstmTapeContext(
        LSTM layer,
        Tensor<float> input,
        Tensor<float>? h0,
        Tensor<float>? c0,
        Tensor<float> primaryOutput,
        int batch,
        int seqLen,
        bool batchFirst,
        Tensor<float>[] layerInputs,
        Tensor<float>[] gates,
        Tensor<float>[] cStates,
        Tensor<float>[] hStates)
    {
        Layer = layer;
        Input = input;
        H0 = h0;
        C0 = c0;
        PrimaryOutput = primaryOutput;
        Batch = batch;
        SeqLen = seqLen;
        BatchFirst = batchFirst;
        LayerInputs = layerInputs;
        Gates = gates;
        CStates = cStates;
        HStates = hStates;
    }

    public void Dispose()
    {
        foreach (var t in LayerInputs) t.Dispose();
        foreach (var t in Gates) t.Dispose();
        foreach (var t in CStates) t.Dispose();
        foreach (var t in HStates) t.Dispose();
        PendingDHn?.Dispose();
        PendingDCn?.Dispose();
        PendingDHn = null;
        PendingDCn = null;
    }
}

internal sealed class GruTapeContext : IDisposable
{
    public readonly GRU Layer;
    public readonly Tensor<float> Input;
    public readonly Tensor<float>? H0;
    public readonly Tensor<float> PrimaryOutput;
    public readonly int Batch;
    public readonly int SeqLen;
    public readonly bool BatchFirst;

    // LayerInputs[l]: [S, B, inDim_l]
    // RZN[l]: [S, B, 3*H] storing (r_t, z_t, n_t)
    // GhN[l]: [S, B, H] storing (h_{t-1} @ W_hh + b_hh)_n needed for dr_t
    // HStates[l]: [S + 1, B, H] storing h_0..h_S
    public readonly Tensor<float>[] LayerInputs;
    public readonly Tensor<float>[] RznStates;
    public readonly Tensor<float>[] GhNStates;
    public readonly Tensor<float>[] HStates;

    public Tensor<float>? PendingDHn;

    public GruTapeContext(
        GRU layer,
        Tensor<float> input,
        Tensor<float>? h0,
        Tensor<float> primaryOutput,
        int batch,
        int seqLen,
        bool batchFirst,
        Tensor<float>[] layerInputs,
        Tensor<float>[] rznStates,
        Tensor<float>[] ghNStates,
        Tensor<float>[] hStates)
    {
        Layer = layer;
        Input = input;
        H0 = h0;
        PrimaryOutput = primaryOutput;
        Batch = batch;
        SeqLen = seqLen;
        BatchFirst = batchFirst;
        LayerInputs = layerInputs;
        RznStates = rznStates;
        GhNStates = ghNStates;
        HStates = hStates;
    }

    public void Dispose()
    {
        foreach (var t in LayerInputs) t.Dispose();
        foreach (var t in RznStates) t.Dispose();
        foreach (var t in GhNStates) t.Dispose();
        foreach (var t in HStates) t.Dispose();
        PendingDHn?.Dispose();
        PendingDHn = null;
    }
}

/// <summary>
/// Multi-layer Long Short-Term Memory (LSTM) recurrent neural network with full BPTT on <see cref="AutogradTape"/>.
/// Gate ordering per layer is [i, f, g, o] matching PyTorch conventions.
/// </summary>
public sealed unsafe class LSTM : ILayer
{
    private readonly Tensor<float>[] _weightIh;
    private readonly Tensor<float>[] _weightHh;
    private readonly Tensor<float>?[] _biasIh;
    private readonly Tensor<float>?[] _biasHh;
    private readonly List<Tensor<float>> _parameters = new();
    private readonly List<Tensor<float>> _gradients = new();
    private bool _disposed;

    public int InputSize { get; }
    public int HiddenSize { get; }
    public int NumLayers { get; }
    public bool HasBias { get; }
    public bool BatchFirst { get; }

    public IReadOnlyList<Tensor<float>> WeightIh => _weightIh;
    public IReadOnlyList<Tensor<float>> WeightHh => _weightHh;
    public IReadOnlyList<Tensor<float>?> BiasIh => _biasIh;
    public IReadOnlyList<Tensor<float>?> BiasHh => _biasHh;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public LSTM(
        int inputSize,
        int hiddenSize,
        int numLayers = 1,
        bool bias = true,
        bool batchFirst = true,
        int? seed = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);

        InputSize = inputSize;
        HiddenSize = hiddenSize;
        NumLayers = numLayers;
        HasBias = bias;
        BatchFirst = batchFirst;

        _weightIh = new Tensor<float>[numLayers];
        _weightHh = new Tensor<float>[numLayers];
        _biasIh = new Tensor<float>?[numLayers];
        _biasHh = new Tensor<float>?[numLayers];

        float bound = 1.0f / MathF.Sqrt(hiddenSize);
        for (int l = 0; l < numLayers; l++)
        {
            int inDim = l == 0 ? inputSize : hiddenSize;
            int? layerSeed = seed.HasValue ? seed.Value + l * 4 : null;

            var wIh = TensorFloatExtensions.RandomUniform([inDim, 4 * hiddenSize], -bound, bound, layerSeed);
            var wHh = TensorFloatExtensions.RandomUniform([hiddenSize, 4 * hiddenSize], -bound, bound, layerSeed.HasValue ? layerSeed.Value + 1 : null);
            wIh.RequiresGrad = true;
            wHh.RequiresGrad = true;
            wIh.Grad = Tensor<float>.Zeros(wIh.Shape);
            wHh.Grad = Tensor<float>.Zeros(wHh.Shape);

            _weightIh[l] = wIh;
            _weightHh[l] = wHh;
            _parameters.Add(wIh);
            _parameters.Add(wHh);
            _gradients.Add(wIh.Grad);
            _gradients.Add(wHh.Grad);

            if (bias)
            {
                var bIh = Tensor<float>.Zeros(4 * hiddenSize);
                var bHh = Tensor<float>.Zeros(4 * hiddenSize);
                bIh.RequiresGrad = true;
                bHh.RequiresGrad = true;
                bIh.Grad = Tensor<float>.Zeros(4 * hiddenSize);
                bHh.Grad = Tensor<float>.Zeros(4 * hiddenSize);

                _biasIh[l] = bIh;
                _biasHh[l] = bHh;
                _parameters.Add(bIh);
                _parameters.Add(bHh);
                _gradients.Add(bIh.Grad);
                _gradients.Add(bHh.Grad);
            }
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        var (output, hn, cn) = ForwardCore(input, null, returnFinalStates: false);
        hn?.Dispose();
        cn?.Dispose();
        return output;
    }

    public (Tensor<float> Output, Tensor<float> Hn, Tensor<float> Cn) Forward(
        Tensor<float> input,
        (Tensor<float> H0, Tensor<float> C0)? initialState)
    {
        var (output, hn, cn) = ForwardCore(input, initialState, returnFinalStates: true);
        return (output, hn!, cn!);
    }

    private (Tensor<float> Output, Tensor<float>? Hn, Tensor<float>? Cn) ForwardCore(
        Tensor<float> input,
        (Tensor<float> H0, Tensor<float> C0)? initialState,
        bool returnFinalStates)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 3)
            throw new ArgumentException($"LSTM expects 3D input, got rank {input.Rank}.");

        int batch = BatchFirst ? input.Shape[0] : input.Shape[1];
        int seqLen = BatchFirst ? input.Shape[1] : input.Shape[0];
        int inDim0 = input.Shape[2];
        if (inDim0 != InputSize)
            throw new ArgumentException($"LSTM expected input size {InputSize}, got {inDim0}.");

        Tensor<float>? h0 = initialState?.H0;
        Tensor<float>? c0 = initialState?.C0;
        if (h0 != null && (h0.Rank != 3 || h0.Shape[0] != NumLayers || h0.Shape[1] != batch || h0.Shape[2] != HiddenSize))
            throw new ArgumentException($"Expected h0 shape [{NumLayers}, {batch}, {HiddenSize}], got {h0.Shape}.");
        if (c0 != null && (c0.Rank != 3 || c0.Shape[0] != NumLayers || c0.Shape[1] != batch || c0.Shape[2] != HiddenSize))
            throw new ArgumentException($"Expected c0 shape [{NumLayers}, {batch}, {HiddenSize}], got {c0.Shape}.");

        bool needsGrad = input.RequiresGrad || (h0?.RequiresGrad == true) || (c0?.RequiresGrad == true) || AnyParamRequiresGrad();
        bool recordTape = needsGrad && AutogradTape.Current is { IsExecutingBackward: false };

        var layerInputs = new Tensor<float>[NumLayers];
        var gatesArr = new Tensor<float>[NumLayers];
        var cStatesArr = new Tensor<float>[NumLayers];
        var hStatesArr = new Tensor<float>[NumLayers];

        // Convert input to [S, B, InputSize] contiguous
        Tensor<float> currentInput;
        if (BatchFirst)
        {
            using var transposed = input.Transpose(0, 1);
            currentInput = transposed.Contiguous();
        }
        else
        {
            currentInput = input.Contiguous();
        }

        using var h0Contig = h0 == null ? null : ((h0.IsContiguous && h0.ElementOffset == 0) ? null : h0.Contiguous());
        using var c0Contig = c0 == null ? null : ((c0.IsContiguous && c0.ElementOffset == 0) ? null : c0.Contiguous());
        var h0Src = h0Contig ?? h0;
        var c0Src = c0Contig ?? c0;

        int hDim = HiddenSize;
        int gateStride = 4 * hDim;

        for (int l = 0; l < NumLayers; l++)
        {
            int inDim = l == 0 ? InputSize : hDim;
            layerInputs[l] = currentInput;

            var gates = new Tensor<float>(seqLen, batch, gateStride);
            var cStates = new Tensor<float>(seqLen + 1, batch, hDim);
            var hStates = new Tensor<float>(seqLen + 1, batch, hDim);
            gatesArr[l] = gates;
            cStatesArr[l] = cStates;
            hStatesArr[l] = hStates;

            // Initialize t=0 states
            if (h0Src != null)
            {
                h0Src.AsSpan().Slice(l * batch * hDim, batch * hDim).CopyTo(hStates.AsSpan().Slice(0, batch * hDim));
            }
            if (c0Src != null)
            {
                c0Src.AsSpan().Slice(l * batch * hDim, batch * hDim).CopyTo(cStates.AsSpan().Slice(0, batch * hDim));
            }

            if (seqLen > 0 && batch > 0)
            {
                // Precompute X * W_ih for all S*B rows at once
                using var xProj = new Tensor<float>(seqLen * batch, gateStride);
                using var xFlat = Wrap2D(currentInput.DataPointer, seqLen * batch, inDim);
                GpuAccelerator.AcceleratedMatMul(xFlat, _weightIh[l], xProj, GpuTarget.Auto);

                using var hProj = new Tensor<float>(batch, gateStride);
                float* pXProj = xProj.DataPointer;
                float* pHProj = hProj.DataPointer;
                float* pGates = gates.DataPointer;
                float* pC = cStates.DataPointer;
                float* pH = hStates.DataPointer;
                float* pBih = _biasIh[l] != null ? _biasIh[l]!.DataPointer : null;
                float* pBhh = _biasHh[l] != null ? _biasHh[l]!.DataPointer : null;

                for (int t = 0; t < seqLen; t++)
                {
                    float* hPrevPtr = pH + (long)t * batch * hDim;
                    float* cPrevPtr = pC + (long)t * batch * hDim;
                    float* hCurPtr = pH + (long)(t + 1) * batch * hDim;
                    float* cCurPtr = pC + (long)(t + 1) * batch * hDim;
                    float* gPtr = pGates + (long)t * batch * gateStride;
                    float* xRowPtr = pXProj + (long)t * batch * gateStride;

                    using var hPrevMat = Wrap2D(hPrevPtr, batch, hDim);
                    GpuAccelerator.AcceleratedMatMul(hPrevMat, _weightHh[l], hProj, GpuTarget.Auto);

                    for (int b = 0; b < batch; b++)
                    {
                        float* gx = xRowPtr + (long)b * gateStride;
                        float* gh = pHProj + (long)b * gateStride;
                        float* gOut = gPtr + (long)b * gateStride;
                        float* cp = cPrevPtr + (long)b * hDim;
                        float* cc = cCurPtr + (long)b * hDim;
                        float* hc = hCurPtr + (long)b * hDim;

                        for (int j = 0; j < hDim; j++)
                        {
                            float bi0 = pBih != null ? pBih[j] + pBhh![j] : 0f;
                            float bi1 = pBih != null ? pBih[hDim + j] + pBhh![hDim + j] : 0f;
                            float bi2 = pBih != null ? pBih[2 * hDim + j] + pBhh![2 * hDim + j] : 0f;
                            float bi3 = pBih != null ? pBih[3 * hDim + j] + pBhh![3 * hDim + j] : 0f;

                            float iGate = SigmoidScalar(gx[j] + gh[j] + bi0);
                            float fGate = SigmoidScalar(gx[hDim + j] + gh[hDim + j] + bi1);
                            float gGate = MathF.Tanh(gx[2 * hDim + j] + gh[2 * hDim + j] + bi2);
                            float oGate = SigmoidScalar(gx[3 * hDim + j] + gh[3 * hDim + j] + bi3);

                            gOut[j] = iGate;
                            gOut[hDim + j] = fGate;
                            gOut[2 * hDim + j] = gGate;
                            gOut[3 * hDim + j] = oGate;

                            float cNew = fGate * cp[j] + iGate * gGate;
                            cc[j] = cNew;
                            hc[j] = oGate * MathF.Tanh(cNew);
                        }
                    }
                }
            }

            // Prepare input for next layer: hStates[1..S] of shape [S, B, H]
            var nextLayerIn = new Tensor<float>(seqLen, batch, hDim);
            if (seqLen > 0 && batch > 0)
            {
                hStates.AsSpan().Slice(batch * hDim, seqLen * batch * hDim).CopyTo(nextLayerIn.AsSpan());
            }
            currentInput = nextLayerIn;
        }

        // currentInput holds last layer output [S, B, H]
        Tensor<float> output;
        if (BatchFirst)
        {
            output = new Tensor<float>(batch, seqLen, hDim);
            var srcSpan = currentInput.AsSpan();
            var dstSpan = output.AsSpan();
            for (int t = 0; t < seqLen; t++)
            {
                for (int b = 0; b < batch; b++)
                {
                    srcSpan.Slice((t * batch + b) * hDim, hDim)
                           .CopyTo(dstSpan.Slice((b * seqLen + t) * hDim, hDim));
                }
            }
            currentInput.Dispose();
        }
        else
        {
            output = currentInput;
        }

        Tensor<float>? hn = null;
        Tensor<float>? cn = null;
        if (returnFinalStates)
        {
            hn = new Tensor<float>(NumLayers, batch, hDim);
            cn = new Tensor<float>(NumLayers, batch, hDim);
            for (int l = 0; l < NumLayers; l++)
            {
                hStatesArr[l].AsSpan().Slice(seqLen * batch * hDim, batch * hDim)
                    .CopyTo(hn.AsSpan().Slice(l * batch * hDim, batch * hDim));
                cStatesArr[l].AsSpan().Slice(seqLen * batch * hDim, batch * hDim)
                    .CopyTo(cn.AsSpan().Slice(l * batch * hDim, batch * hDim));
            }
            hn.RequiresGrad = needsGrad;
            cn.RequiresGrad = needsGrad;
        }

        output.RequiresGrad = needsGrad;
        if (recordTape)
        {
            var tape = AutogradTape.Current!;
            var ctx = new LstmTapeContext(this, input, h0, c0, output, batch, seqLen, BatchFirst, layerInputs, gatesArr, cStatesArr, hStatesArr);
            tape.TrackOwned(ctx);
            tape.Record(new TapeEntry(AutogradOp.LSTM, output, input, h0, 0f, c0, (int)RecurrentTapeRole.PrimaryOutput, 0, 0, ctx));
            if (hn != null)
            {
                tape.Record(new TapeEntry(AutogradOp.LSTM, hn, output, null, 0f, null, (int)RecurrentTapeRole.FinalHidden, 0, 0, ctx));
            }
            if (cn != null)
            {
                tape.Record(new TapeEntry(AutogradOp.LSTM, cn, output, null, 0f, null, (int)RecurrentTapeRole.FinalCell, 0, 0, ctx));
            }
        }
        else
        {
            foreach (var t in layerInputs) t.Dispose();
            foreach (var t in gatesArr) t.Dispose();
            foreach (var t in cStatesArr) t.Dispose();
            foreach (var t in hStatesArr) t.Dispose();
        }

        return (output, hn, cn);
    }

    internal static void Backward(
        Tensor<float> dOutput,
        LstmTapeContext ctx,
        Action<Tensor<float>, Tensor<float>> accumulateTarget)
    {
        var layer = ctx.Layer;
        int batch = ctx.Batch;
        int seqLen = ctx.SeqLen;
        int hDim = layer.HiddenSize;
        int gateStride = 4 * hDim;
        int numLayers = layer.NumLayers;

        // Convert dOutput to [S, B, H]
        using var dSeqCur = new Tensor<float>(seqLen, batch, hDim);
        if (seqLen > 0 && batch > 0)
        {
            using var dyContig = (dOutput.IsContiguous && dOutput.ElementOffset == 0) ? null : dOutput.Contiguous();
            var dySpan = (dyContig ?? dOutput).AsSpan();
            var dSeqSpan = dSeqCur.AsSpan();
            if (ctx.BatchFirst)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    for (int b = 0; b < batch; b++)
                    {
                        dySpan.Slice((b * seqLen + t) * hDim, hDim)
                              .CopyTo(dSeqSpan.Slice((t * batch + b) * hDim, hDim));
                    }
                }
            }
            else
            {
                dySpan.CopyTo(dSeqSpan);
            }
        }

        using var dH0All = ctx.H0?.RequiresGrad == true ? new Tensor<float>(numLayers, batch, hDim) : null;
        using var dC0All = ctx.C0?.RequiresGrad == true ? new Tensor<float>(numLayers, batch, hDim) : null;

        Tensor<float> curDOut = dSeqCur;
        Tensor<float>? ownedDOut = null;

        try
        {
            for (int l = numLayers - 1; l >= 0; l--)
            {
                int inDim = l == 0 ? layer.InputSize : hDim;
                var wIh = layer._weightIh[l];
                var wHh = layer._weightHh[l];
                var bIh = layer._biasIh[l];
                var bHh = layer._biasHh[l];

                var layerIn = ctx.LayerInputs[l]; // [S, B, inDim]
                var gates = ctx.Gates[l];         // [S, B, 4*H]
                var cStates = ctx.CStates[l];     // [S+1, B, H]
                var hStates = ctx.HStates[l];     // [S+1, B, H]

                using var dGatesAll = new Tensor<float>(seqLen, batch, gateStride);
                using var dHNext = new Tensor<float>(batch, hDim);
                using var dCNext = new Tensor<float>(batch, hDim);
                using var dHFromStep = new Tensor<float>(batch, hDim);

                if (ctx.PendingDHn != null && batch > 0 && hDim > 0)
                {
                    var dhnSpan = ctx.PendingDHn.AsSpan().Slice(l * batch * hDim, batch * hDim);
                    dhnSpan.CopyTo(dHNext.AsSpan());
                }
                if (ctx.PendingDCn != null && batch > 0 && hDim > 0)
                {
                    var dcnSpan = ctx.PendingDCn.AsSpan().Slice(l * batch * hDim, batch * hDim);
                    dcnSpan.CopyTo(dCNext.AsSpan());
                }

                float* pDOut = curDOut.DataPointer;
                float* pGates = gates.DataPointer;
                float* pC = cStates.DataPointer;
                float* pDGates = dGatesAll.DataPointer;
                float* pDHNext = dHNext.DataPointer;
                float* pDCNext = dCNext.DataPointer;

                for (int t = seqLen - 1; t >= 0; t--)
                {
                    float* dhOut = pDOut + (long)t * batch * hDim;
                    float* gPtr = pGates + (long)t * batch * gateStride;
                    float* cPrev = pC + (long)t * batch * hDim;
                    float* cCur = pC + (long)(t + 1) * batch * hDim;
                    float* dgPtr = pDGates + (long)t * batch * gateStride;

                    for (int b = 0; b < batch; b++)
                    {
                        float* dhO = dhOut + (long)b * hDim;
                        float* dhn = pDHNext + (long)b * hDim;
                        float* dcn = pDCNext + (long)b * hDim;
                        float* g = gPtr + (long)b * gateStride;
                        float* dg = dgPtr + (long)b * gateStride;
                        float* cp = cPrev + (long)b * hDim;
                        float* cc = cCur + (long)b * hDim;

                        for (int j = 0; j < hDim; j++)
                        {
                            float dh = dhO[j] + dhn[j];
                            float iGate = g[j];
                            float fGate = g[hDim + j];
                            float gGate = g[2 * hDim + j];
                            float oGate = g[3 * hDim + j];

                            float tanhC = MathF.Tanh(cc[j]);
                            float dO = dh * tanhC;
                            float dcTotal = dcn[j] + dh * oGate * (1.0f - tanhC * tanhC);

                            float dF = dcTotal * cp[j];
                            float dI = dcTotal * gGate;
                            float dG = dcTotal * iGate;

                            dg[j] = dI * iGate * (1.0f - iGate);
                            dg[hDim + j] = dF * fGate * (1.0f - fGate);
                            dg[2 * hDim + j] = dG * (1.0f - gGate * gGate);
                            dg[3 * hDim + j] = dO * oGate * (1.0f - oGate);

                            dcn[j] = dcTotal * fGate;
                        }
                    }

                    using var dgMat = Wrap2D(dgPtr, batch, gateStride);
                    GpuAccelerator.AcceleratedMatMul(dgMat, wHh, dHFromStep, transposeA: false, transposeB: true, GpuTarget.Auto);
                    dHFromStep.AsSpan().CopyTo(dHNext.AsSpan());
                }

                if (dH0All != null)
                {
                    dHNext.AsSpan().CopyTo(dH0All.AsSpan().Slice(l * batch * hDim, batch * hDim));
                }
                if (dC0All != null)
                {
                    dCNext.AsSpan().CopyTo(dC0All.AsSpan().Slice(l * batch * hDim, batch * hDim));
                }

                if (seqLen > 0 && batch > 0)
                {
                    using var dgFlat = Wrap2D(dGatesAll.DataPointer, seqLen * batch, gateStride);

                    if (wIh.RequiresGrad)
                    {
                        using var xFlat = Wrap2D(layerIn.DataPointer, seqLen * batch, inDim);
                        using var dwIh = new Tensor<float>(inDim, gateStride);
                        GpuAccelerator.AcceleratedMatMul(xFlat, dgFlat, dwIh, transposeA: true, transposeB: false, GpuTarget.Auto);
                        accumulateTarget(wIh, dwIh);
                    }

                    if (wHh.RequiresGrad)
                    {
                        using var hPrevFlat = Wrap2D(hStates.DataPointer, seqLen * batch, hDim);
                        using var dwHh = new Tensor<float>(hDim, gateStride);
                        GpuAccelerator.AcceleratedMatMul(hPrevFlat, dgFlat, dwHh, transposeA: true, transposeB: false, GpuTarget.Auto);
                        accumulateTarget(wHh, dwHh);
                    }

                    if (bIh?.RequiresGrad == true || bHh?.RequiresGrad == true)
                    {
                        using var db = new Tensor<float>(gateStride);
                        var dgSpan = dGatesAll.AsSpan();
                        var dbSpan = db.AsSpan();
                        int rows = seqLen * batch;
                        for (int r = 0; r < rows; r++)
                        {
                            int off = r * gateStride;
                            for (int j = 0; j < gateStride; j++) dbSpan[j] += dgSpan[off + j];
                        }
                        if (bIh?.RequiresGrad == true) accumulateTarget(bIh, db);
                        if (bHh?.RequiresGrad == true) accumulateTarget(bHh, db);
                    }
                }

                bool needDx = (l > 0) || ctx.Input.RequiresGrad;
                if (needDx)
                {
                    var dPrevLayer = new Tensor<float>(seqLen, batch, inDim);
                    if (seqLen > 0 && batch > 0)
                    {
                        using var dgFlat = Wrap2D(dGatesAll.DataPointer, seqLen * batch, gateStride);
                        using var dxFlat = Wrap2D(dPrevLayer.DataPointer, seqLen * batch, inDim);
                        GpuAccelerator.AcceleratedMatMul(dgFlat, wIh, dxFlat, transposeA: false, transposeB: true, GpuTarget.Auto);
                    }

                    ownedDOut?.Dispose();
                    ownedDOut = dPrevLayer;
                    curDOut = dPrevLayer;
                }
            }

            if (ctx.Input.RequiresGrad && ownedDOut != null)
            {
                if (ctx.BatchFirst)
                {
                    using var dIn = new Tensor<float>(batch, seqLen, layer.InputSize);
                    var srcSpan = ownedDOut.AsSpan();
                    var dstSpan = dIn.AsSpan();
                    int inSz = layer.InputSize;
                    for (int t = 0; t < seqLen; t++)
                    {
                        for (int b = 0; b < batch; b++)
                        {
                            srcSpan.Slice((t * batch + b) * inSz, inSz)
                                   .CopyTo(dstSpan.Slice((b * seqLen + t) * inSz, inSz));
                        }
                    }
                    accumulateTarget(ctx.Input, dIn);
                }
                else
                {
                    accumulateTarget(ctx.Input, ownedDOut);
                }
            }

            if (dH0All != null) accumulateTarget(ctx.H0!, dH0All);
            if (dC0All != null) accumulateTarget(ctx.C0!, dC0All);
        }
        finally
        {
            ownedDOut?.Dispose();
        }
    }

    private bool AnyParamRequiresGrad()
    {
        foreach (var p in _parameters)
        {
            if (p.RequiresGrad) return true;
        }
        return false;
    }

    private static float SigmoidScalar(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    private static Tensor<float> Wrap2D(float* ptr, int rows, int cols)
    {
        var shape = new Shape8([rows, cols]);
        var mem = new NativeMemoryBlock<float>(ptr, (long)rows * cols, ownsMemory: false);
        return new Tensor<float>(mem, shape, Strides8.ComputeContiguous(shape), 0, addRef: false);
    }

    public void ZeroGrad()
    {
        foreach (var p in _parameters) p.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            foreach (var p in _parameters) p.Dispose();
        }
    }
}

/// <summary>
/// Multi-layer Gated Recurrent Unit (GRU) neural network with full BPTT on <see cref="AutogradTape"/>.
/// Gate ordering per layer is [r, z, n] matching PyTorch conventions.
/// </summary>
public sealed unsafe class GRU : ILayer
{
    private readonly Tensor<float>[] _weightIh;
    private readonly Tensor<float>[] _weightHh;
    private readonly Tensor<float>?[] _biasIh;
    private readonly Tensor<float>?[] _biasHh;
    private readonly List<Tensor<float>> _parameters = new();
    private readonly List<Tensor<float>> _gradients = new();
    private bool _disposed;

    public int InputSize { get; }
    public int HiddenSize { get; }
    public int NumLayers { get; }
    public bool HasBias { get; }
    public bool BatchFirst { get; }

    public IReadOnlyList<Tensor<float>> WeightIh => _weightIh;
    public IReadOnlyList<Tensor<float>> WeightHh => _weightHh;
    public IReadOnlyList<Tensor<float>?> BiasIh => _biasIh;
    public IReadOnlyList<Tensor<float>?> BiasHh => _biasHh;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public GRU(
        int inputSize,
        int hiddenSize,
        int numLayers = 1,
        bool bias = true,
        bool batchFirst = true,
        int? seed = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);

        InputSize = inputSize;
        HiddenSize = hiddenSize;
        NumLayers = numLayers;
        HasBias = bias;
        BatchFirst = batchFirst;

        _weightIh = new Tensor<float>[numLayers];
        _weightHh = new Tensor<float>[numLayers];
        _biasIh = new Tensor<float>?[numLayers];
        _biasHh = new Tensor<float>?[numLayers];

        float bound = 1.0f / MathF.Sqrt(hiddenSize);
        for (int l = 0; l < numLayers; l++)
        {
            int inDim = l == 0 ? inputSize : hiddenSize;
            int? layerSeed = seed.HasValue ? seed.Value + l * 4 : null;

            var wIh = TensorFloatExtensions.RandomUniform([inDim, 3 * hiddenSize], -bound, bound, layerSeed);
            var wHh = TensorFloatExtensions.RandomUniform([hiddenSize, 3 * hiddenSize], -bound, bound, layerSeed.HasValue ? layerSeed.Value + 1 : null);
            wIh.RequiresGrad = true;
            wHh.RequiresGrad = true;
            wIh.Grad = Tensor<float>.Zeros(wIh.Shape);
            wHh.Grad = Tensor<float>.Zeros(wHh.Shape);

            _weightIh[l] = wIh;
            _weightHh[l] = wHh;
            _parameters.Add(wIh);
            _parameters.Add(wHh);
            _gradients.Add(wIh.Grad);
            _gradients.Add(wHh.Grad);

            if (bias)
            {
                var bIh = Tensor<float>.Zeros(3 * hiddenSize);
                var bHh = Tensor<float>.Zeros(3 * hiddenSize);
                bIh.RequiresGrad = true;
                bHh.RequiresGrad = true;
                bIh.Grad = Tensor<float>.Zeros(3 * hiddenSize);
                bHh.Grad = Tensor<float>.Zeros(3 * hiddenSize);

                _biasIh[l] = bIh;
                _biasHh[l] = bHh;
                _parameters.Add(bIh);
                _parameters.Add(bHh);
                _gradients.Add(bIh.Grad);
                _gradients.Add(bHh.Grad);
            }
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        var (output, hn) = ForwardCore(input, null, returnFinalState: false);
        hn?.Dispose();
        return output;
    }

    public (Tensor<float> Output, Tensor<float> Hn) Forward(Tensor<float> input, Tensor<float>? h0)
    {
        var (output, hn) = ForwardCore(input, h0, returnFinalState: true);
        return (output, hn!);
    }

    private (Tensor<float> Output, Tensor<float>? Hn) ForwardCore(Tensor<float> input, Tensor<float>? h0, bool returnFinalState)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 3)
            throw new ArgumentException($"GRU expects 3D input, got rank {input.Rank}.");

        int batch = BatchFirst ? input.Shape[0] : input.Shape[1];
        int seqLen = BatchFirst ? input.Shape[1] : input.Shape[0];
        if (input.Shape[2] != InputSize)
            throw new ArgumentException($"GRU expected input size {InputSize}, got {input.Shape[2]}.");
        if (h0 != null && (h0.Rank != 3 || h0.Shape[0] != NumLayers || h0.Shape[1] != batch || h0.Shape[2] != HiddenSize))
            throw new ArgumentException($"Expected h0 shape [{NumLayers}, {batch}, {HiddenSize}], got {h0.Shape}.");

        bool needsGrad = input.RequiresGrad || (h0?.RequiresGrad == true) || AnyParamRequiresGrad();
        bool recordTape = needsGrad && AutogradTape.Current is { IsExecutingBackward: false };

        var layerInputs = new Tensor<float>[NumLayers];
        var rznArr = new Tensor<float>[NumLayers];
        var ghNArr = new Tensor<float>[NumLayers];
        var hStatesArr = new Tensor<float>[NumLayers];

        Tensor<float> currentInput;
        if (BatchFirst)
        {
            using var transposed = input.Transpose(0, 1);
            currentInput = transposed.Contiguous();
        }
        else
        {
            currentInput = input.Contiguous();
        }

        using var h0Contig = h0 == null ? null : ((h0.IsContiguous && h0.ElementOffset == 0) ? null : h0.Contiguous());
        var h0Src = h0Contig ?? h0;

        int hDim = HiddenSize;
        int gateStride = 3 * hDim;

        for (int l = 0; l < NumLayers; l++)
        {
            int inDim = l == 0 ? InputSize : hDim;
            layerInputs[l] = currentInput;

            var rzn = new Tensor<float>(seqLen, batch, gateStride);
            var ghN = new Tensor<float>(seqLen, batch, hDim);
            var hStates = new Tensor<float>(seqLen + 1, batch, hDim);
            rznArr[l] = rzn;
            ghNArr[l] = ghN;
            hStatesArr[l] = hStates;

            if (h0Src != null)
            {
                h0Src.AsSpan().Slice(l * batch * hDim, batch * hDim).CopyTo(hStates.AsSpan().Slice(0, batch * hDim));
            }

            if (seqLen > 0 && batch > 0)
            {
                using var gi = new Tensor<float>(seqLen * batch, gateStride);
                using var xFlat = Wrap2D(currentInput.DataPointer, seqLen * batch, inDim);
                GpuAccelerator.AcceleratedMatMul(xFlat, _weightIh[l], gi, GpuTarget.Auto);

                using var gh = new Tensor<float>(batch, gateStride);
                float* pGi = gi.DataPointer;
                float* pGh = gh.DataPointer;
                float* pRzn = rzn.DataPointer;
                float* pGhN = ghN.DataPointer;
                float* pH = hStates.DataPointer;
                float* pBih = _biasIh[l] != null ? _biasIh[l]!.DataPointer : null;
                float* pBhh = _biasHh[l] != null ? _biasHh[l]!.DataPointer : null;

                for (int t = 0; t < seqLen; t++)
                {
                    float* hPrevPtr = pH + (long)t * batch * hDim;
                    float* hCurPtr = pH + (long)(t + 1) * batch * hDim;
                    float* giPtr = pGi + (long)t * batch * gateStride;
                    float* rznPtr = pRzn + (long)t * batch * gateStride;
                    float* ghNPtr = pGhN + (long)t * batch * hDim;

                    using var hPrevMat = Wrap2D(hPrevPtr, batch, hDim);
                    GpuAccelerator.AcceleratedMatMul(hPrevMat, _weightHh[l], gh, GpuTarget.Auto);

                    for (int b = 0; b < batch; b++)
                    {
                        float* gx = giPtr + (long)b * gateStride;
                        float* ghp = pGh + (long)b * gateStride;
                        float* rznRow = rznPtr + (long)b * gateStride;
                        float* ghnRow = ghNPtr + (long)b * hDim;
                        float* hp = hPrevPtr + (long)b * hDim;
                        float* hc = hCurPtr + (long)b * hDim;

                        for (int j = 0; j < hDim; j++)
                        {
                            float giR = gx[j] + (pBih != null ? pBih[j] : 0f);
                            float giZ = gx[hDim + j] + (pBih != null ? pBih[hDim + j] : 0f);
                            float giN = gx[2 * hDim + j] + (pBih != null ? pBih[2 * hDim + j] : 0f);

                            float ghR = ghp[j] + (pBhh != null ? pBhh[j] : 0f);
                            float ghZ = ghp[hDim + j] + (pBhh != null ? pBhh[hDim + j] : 0f);
                            float ghNVal = ghp[2 * hDim + j] + (pBhh != null ? pBhh[2 * hDim + j] : 0f);

                            float r = SigmoidScalar(giR + ghR);
                            float z = SigmoidScalar(giZ + ghZ);
                            float n = MathF.Tanh(giN + r * ghNVal);

                            rznRow[j] = r;
                            rznRow[hDim + j] = z;
                            rznRow[2 * hDim + j] = n;
                            ghnRow[j] = ghNVal;

                            hc[j] = (1.0f - z) * n + z * hp[j];
                        }
                    }
                }
            }

            var nextLayerIn = new Tensor<float>(seqLen, batch, hDim);
            if (seqLen > 0 && batch > 0)
            {
                hStates.AsSpan().Slice(batch * hDim, seqLen * batch * hDim).CopyTo(nextLayerIn.AsSpan());
            }
            currentInput = nextLayerIn;
        }

        Tensor<float> output;
        if (BatchFirst)
        {
            output = new Tensor<float>(batch, seqLen, hDim);
            var srcSpan = currentInput.AsSpan();
            var dstSpan = output.AsSpan();
            for (int t = 0; t < seqLen; t++)
            {
                for (int b = 0; b < batch; b++)
                {
                    srcSpan.Slice((t * batch + b) * hDim, hDim)
                           .CopyTo(dstSpan.Slice((b * seqLen + t) * hDim, hDim));
                }
            }
            currentInput.Dispose();
        }
        else
        {
            output = currentInput;
        }

        Tensor<float>? hn = null;
        if (returnFinalState)
        {
            hn = new Tensor<float>(NumLayers, batch, hDim);
            for (int l = 0; l < NumLayers; l++)
            {
                hStatesArr[l].AsSpan().Slice(seqLen * batch * hDim, batch * hDim)
                    .CopyTo(hn.AsSpan().Slice(l * batch * hDim, batch * hDim));
            }
            hn.RequiresGrad = needsGrad;
        }

        output.RequiresGrad = needsGrad;
        if (recordTape)
        {
            var tape = AutogradTape.Current!;
            var ctx = new GruTapeContext(this, input, h0, output, batch, seqLen, BatchFirst, layerInputs, rznArr, ghNArr, hStatesArr);
            tape.TrackOwned(ctx);
            tape.Record(new TapeEntry(AutogradOp.GRU, output, input, h0, 0f, null, (int)RecurrentTapeRole.PrimaryOutput, 0, 0, ctx));
            if (hn != null)
            {
                tape.Record(new TapeEntry(AutogradOp.GRU, hn, output, null, 0f, null, (int)RecurrentTapeRole.FinalHidden, 0, 0, ctx));
            }
        }
        else
        {
            foreach (var t in layerInputs) t.Dispose();
            foreach (var t in rznArr) t.Dispose();
            foreach (var t in ghNArr) t.Dispose();
            foreach (var t in hStatesArr) t.Dispose();
        }

        return (output, hn);
    }

    internal static void Backward(
        Tensor<float> dOutput,
        GruTapeContext ctx,
        Action<Tensor<float>, Tensor<float>> accumulateTarget)
    {
        var layer = ctx.Layer;
        int batch = ctx.Batch;
        int seqLen = ctx.SeqLen;
        int hDim = layer.HiddenSize;
        int gateStride = 3 * hDim;
        int numLayers = layer.NumLayers;

        using var dSeqCur = new Tensor<float>(seqLen, batch, hDim);
        if (seqLen > 0 && batch > 0)
        {
            using var dyContig = (dOutput.IsContiguous && dOutput.ElementOffset == 0) ? null : dOutput.Contiguous();
            var dySpan = (dyContig ?? dOutput).AsSpan();
            var dSeqSpan = dSeqCur.AsSpan();
            if (ctx.BatchFirst)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    for (int b = 0; b < batch; b++)
                    {
                        dySpan.Slice((b * seqLen + t) * hDim, hDim)
                              .CopyTo(dSeqSpan.Slice((t * batch + b) * hDim, hDim));
                    }
                }
            }
            else
            {
                dySpan.CopyTo(dSeqSpan);
            }
        }

        using var dH0All = ctx.H0?.RequiresGrad == true ? new Tensor<float>(numLayers, batch, hDim) : null;
        Tensor<float> curDOut = dSeqCur;
        Tensor<float>? ownedDOut = null;

        try
        {
            for (int l = numLayers - 1; l >= 0; l--)
            {
                int inDim = l == 0 ? layer.InputSize : hDim;
                var wIh = layer._weightIh[l];
                var wHh = layer._weightHh[l];
                var bIh = layer._biasIh[l];
                var bHh = layer._biasHh[l];

                var layerIn = ctx.LayerInputs[l];
                var rzn = ctx.RznStates[l];
                var ghN = ctx.GhNStates[l];
                var hStates = ctx.HStates[l];

                using var dGiAll = new Tensor<float>(seqLen, batch, gateStride);
                using var dGhAll = new Tensor<float>(seqLen, batch, gateStride);
                using var dHNext = new Tensor<float>(batch, hDim);
                using var dHFromWhh = new Tensor<float>(batch, hDim);

                if (ctx.PendingDHn != null && batch > 0 && hDim > 0)
                {
                    ctx.PendingDHn.AsSpan().Slice(l * batch * hDim, batch * hDim).CopyTo(dHNext.AsSpan());
                }

                float* pDOut = curDOut.DataPointer;
                float* pRzn = rzn.DataPointer;
                float* pGhN = ghN.DataPointer;
                float* pH = hStates.DataPointer;
                float* pDGi = dGiAll.DataPointer;
                float* pDGh = dGhAll.DataPointer;
                float* pDHNext = dHNext.DataPointer;

                for (int t = seqLen - 1; t >= 0; t--)
                {
                    float* dhOut = pDOut + (long)t * batch * hDim;
                    float* rznPtr = pRzn + (long)t * batch * gateStride;
                    float* ghnPtr = pGhN + (long)t * batch * hDim;
                    float* hPrevPtr = pH + (long)t * batch * hDim;
                    float* dgiPtr = pDGi + (long)t * batch * gateStride;
                    float* dghPtr = pDGh + (long)t * batch * gateStride;

                    for (int b = 0; b < batch; b++)
                    {
                        float* dhO = dhOut + (long)b * hDim;
                        float* dhn = pDHNext + (long)b * hDim;
                        float* rznRow = rznPtr + (long)b * gateStride;
                        float* ghnRow = ghnPtr + (long)b * hDim;
                        float* hp = hPrevPtr + (long)b * hDim;
                        float* dgi = dgiPtr + (long)b * gateStride;
                        float* dgh = dghPtr + (long)b * gateStride;

                        for (int j = 0; j < hDim; j++)
                        {
                            float dh = dhO[j] + dhn[j];
                            float r = rznRow[j];
                            float z = rznRow[hDim + j];
                            float n = rznRow[2 * hDim + j];

                            float dZ = dh * (hp[j] - n);
                            float dN = dh * (1.0f - z);
                            float dPreN = dN * (1.0f - n * n);

                            float dR = dPreN * ghnRow[j];
                            float dPreR = dR * r * (1.0f - r);
                            float dPreZ = dZ * z * (1.0f - z);

                            dgi[j] = dPreR;
                            dgi[hDim + j] = dPreZ;
                            dgi[2 * hDim + j] = dPreN;

                            dgh[j] = dPreR;
                            dgh[hDim + j] = dPreZ;
                            dgh[2 * hDim + j] = dPreN * r;

                            dhn[j] = dh * z;
                        }
                    }

                    using var dghMat = Wrap2D(dghPtr, batch, gateStride);
                    GpuAccelerator.AcceleratedMatMul(dghMat, wHh, dHFromWhh, transposeA: false, transposeB: true, GpuTarget.Auto);
                    var dhSpan = dHNext.AsSpan();
                    var whhSpan = dHFromWhh.AsSpan();
                    for (int i = 0; i < dhSpan.Length; i++) dhSpan[i] += whhSpan[i];
                }

                if (dH0All != null)
                {
                    dHNext.AsSpan().CopyTo(dH0All.AsSpan().Slice(l * batch * hDim, batch * hDim));
                }

                if (seqLen > 0 && batch > 0)
                {
                    using var dgiFlat = Wrap2D(dGiAll.DataPointer, seqLen * batch, gateStride);
                    using var dghFlat = Wrap2D(dGhAll.DataPointer, seqLen * batch, gateStride);

                    if (wIh.RequiresGrad)
                    {
                        using var xFlat = Wrap2D(layerIn.DataPointer, seqLen * batch, inDim);
                        using var dwIh = new Tensor<float>(inDim, gateStride);
                        GpuAccelerator.AcceleratedMatMul(xFlat, dgiFlat, dwIh, transposeA: true, transposeB: false, GpuTarget.Auto);
                        accumulateTarget(wIh, dwIh);
                    }

                    if (wHh.RequiresGrad)
                    {
                        using var hPrevFlat = Wrap2D(hStates.DataPointer, seqLen * batch, hDim);
                        using var dwHh = new Tensor<float>(hDim, gateStride);
                        GpuAccelerator.AcceleratedMatMul(hPrevFlat, dghFlat, dwHh, transposeA: true, transposeB: false, GpuTarget.Auto);
                        accumulateTarget(wHh, dwHh);
                    }

                    int rows = seqLen * batch;
                    if (bIh?.RequiresGrad == true)
                    {
                        using var dbIh = new Tensor<float>(gateStride);
                        var dgiSpan = dGiAll.AsSpan();
                        var dbSpan = dbIh.AsSpan();
                        for (int r = 0; r < rows; r++)
                        {
                            int off = r * gateStride;
                            for (int j = 0; j < gateStride; j++) dbSpan[j] += dgiSpan[off + j];
                        }
                        accumulateTarget(bIh, dbIh);
                    }
                    if (bHh?.RequiresGrad == true)
                    {
                        using var dbHh = new Tensor<float>(gateStride);
                        var dghSpan = dGhAll.AsSpan();
                        var dbSpan = dbHh.AsSpan();
                        for (int r = 0; r < rows; r++)
                        {
                            int off = r * gateStride;
                            for (int j = 0; j < gateStride; j++) dbSpan[j] += dghSpan[off + j];
                        }
                        accumulateTarget(bHh, dbHh);
                    }
                }

                bool needDx = (l > 0) || ctx.Input.RequiresGrad;
                if (needDx)
                {
                    var dPrevLayer = new Tensor<float>(seqLen, batch, inDim);
                    if (seqLen > 0 && batch > 0)
                    {
                        using var dgiFlat = Wrap2D(dGiAll.DataPointer, seqLen * batch, gateStride);
                        using var dxFlat = Wrap2D(dPrevLayer.DataPointer, seqLen * batch, inDim);
                        GpuAccelerator.AcceleratedMatMul(dgiFlat, wIh, dxFlat, transposeA: false, transposeB: true, GpuTarget.Auto);
                    }

                    ownedDOut?.Dispose();
                    ownedDOut = dPrevLayer;
                    curDOut = dPrevLayer;
                }
            }

            if (ctx.Input.RequiresGrad && ownedDOut != null)
            {
                if (ctx.BatchFirst)
                {
                    using var dIn = new Tensor<float>(batch, seqLen, layer.InputSize);
                    var srcSpan = ownedDOut.AsSpan();
                    var dstSpan = dIn.AsSpan();
                    int inSz = layer.InputSize;
                    for (int t = 0; t < seqLen; t++)
                    {
                        for (int b = 0; b < batch; b++)
                        {
                            srcSpan.Slice((t * batch + b) * inSz, inSz)
                                   .CopyTo(dstSpan.Slice((b * seqLen + t) * inSz, inSz));
                        }
                    }
                    accumulateTarget(ctx.Input, dIn);
                }
                else
                {
                    accumulateTarget(ctx.Input, ownedDOut);
                }
            }

            if (dH0All != null) accumulateTarget(ctx.H0!, dH0All);
        }
        finally
        {
            ownedDOut?.Dispose();
        }
    }

    private bool AnyParamRequiresGrad()
    {
        foreach (var p in _parameters)
        {
            if (p.RequiresGrad) return true;
        }
        return false;
    }

    private static float SigmoidScalar(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    private static Tensor<float> Wrap2D(float* ptr, int rows, int cols)
    {
        var shape = new Shape8([rows, cols]);
        var mem = new NativeMemoryBlock<float>(ptr, (long)rows * cols, ownsMemory: false);
        return new Tensor<float>(mem, shape, Strides8.ComputeContiguous(shape), 0, addRef: false);
    }

    public void ZeroGrad()
    {
        foreach (var p in _parameters) p.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            foreach (var p in _parameters) p.Dispose();
        }
    }
}
