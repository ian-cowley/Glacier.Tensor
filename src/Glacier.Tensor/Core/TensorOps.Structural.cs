using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Glacier.Tensor.Autograd;

namespace Glacier.Tensor.Core;

internal sealed record ConcatTapeContext(Tensor<float>[] Inputs, int Axis);
internal sealed record StackTapeContext(Tensor<float>[] Inputs, int Axis);
internal sealed record GatherTapeContext(Tensor<int> Indices, int Axis);
internal sealed record ScatterTapeContext(Tensor<int> Indices, int Axis, bool ReduceAdd);
internal sealed record EinsumTapeContext(string Equation, Tensor<float>[] Operands);

public static partial class TensorOps
{
    public static Tensor<float> Concat(int axis, params Tensor<float>[] tensors)
        => Concat((IReadOnlyList<Tensor<float>>)tensors, axis);

    public static Tensor<float> Concat(IReadOnlyList<Tensor<float>> tensors, int axis = 0)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        if (tensors.Count == 0)
            throw new ArgumentException("Concat requires at least one tensor.", nameof(tensors));

        var first = tensors[0] ?? throw new ArgumentNullException(nameof(tensors), "Tensor element cannot be null.");
        int rank = first.Rank;
        if (rank == 0)
            throw new ArgumentException("Cannot concatenate 0-dimensional scalar tensors.");

        int normAxis = NormalizeAxis(rank, axis);
        int totalAxisLen = first.Shape[normAxis];

        for (int i = 1; i < tensors.Count; i++)
        {
            var t = tensors[i] ?? throw new ArgumentNullException(nameof(tensors), "Tensor element cannot be null.");
            if (t.Rank != rank)
                throw new ArgumentException($"All tensors must have rank {rank}, but tensor {i} has rank {t.Rank}.");
            for (int d = 0; d < rank; d++)
            {
                if (d != normAxis && t.Shape[d] != first.Shape[d])
                    throw new ArgumentException($"Dimension mismatch at axis {d}: {t.Shape[d]} vs {first.Shape[d]}.");
            }
            totalAxisLen = checked(totalAxisLen + t.Shape[normAxis]);
        }

        var outShape = first.Shape.WithDimension(normAxis, totalAxisLen);
        var output = new Tensor<float>(outShape);

        ComputeReduceLayout(outShape, normAxis, out int outer, out _, out int inner);
        var outSpan = output.AsSpan();
        int axisOffset = 0;

        bool anyRequiresGrad = false;
        var inputCopy = new Tensor<float>[tensors.Count];

        for (int i = 0; i < tensors.Count; i++)
        {
            var t = tensors[i];
            inputCopy[i] = t;
            anyRequiresGrad |= t.RequiresGrad;

            int len = t.Shape[normAxis];
            if (len > 0 && outer > 0 && inner > 0)
            {
                using var tContig = (t.IsContiguous && t.ElementOffset == 0) ? null : t.Contiguous();
                var srcSpan = (tContig ?? t).AsSpan();
                int chunkInner = len * inner;
                int outAxisStride = totalAxisLen * inner;

                for (int o = 0; o < outer; o++)
                {
                    srcSpan.Slice(o * chunkInner, chunkInner)
                           .CopyTo(outSpan.Slice(o * outAxisStride + axisOffset * inner, chunkInner));
                }
            }

            axisOffset += len;
        }

        output.RequiresGrad = anyRequiresGrad;
        if (anyRequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Concat, output, null, null, 0f, null,
                normAxis, 0, 0, new ConcatTapeContext(inputCopy, normAxis)));
        }

        return output;
    }

    public static Tensor<float> Stack(int axis, params Tensor<float>[] tensors)
        => Stack((IReadOnlyList<Tensor<float>>)tensors, axis);

    public static Tensor<float> Stack(IReadOnlyList<Tensor<float>> tensors, int axis = 0)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        if (tensors.Count == 0)
            throw new ArgumentException("Stack requires at least one tensor.", nameof(tensors));

        var first = tensors[0] ?? throw new ArgumentNullException(nameof(tensors), "Tensor element cannot be null.");
        int inRank = first.Rank;
        int outRank = inRank + 1;
        if (outRank > 8)
            throw new ArgumentException("Stacked tensor rank exceeds maximum supported rank 8.");

        int normAxis = axis < 0 ? axis + outRank : axis;
        if ((uint)normAxis >= (uint)outRank)
            throw new ArgumentOutOfRangeException(nameof(axis));

        for (int i = 1; i < tensors.Count; i++)
        {
            var t = tensors[i] ?? throw new ArgumentNullException(nameof(tensors), "Tensor element cannot be null.");
            if (!t.Shape.Equals(first.Shape))
                throw new ArgumentException($"All stacked tensors must have shape {first.Shape}, but tensor {i} has shape {t.Shape}.");
        }

        Span<int> outDims = stackalloc int[outRank];
        int srcDim = 0;
        for (int d = 0; d < outRank; d++)
        {
            outDims[d] = d == normAxis ? tensors.Count : first.Shape[srcDim++];
        }

        var outShape = new Shape8(outDims);
        var output = new Tensor<float>(outShape);

        ComputeReduceLayout(outShape, normAxis, out int outer, out int stackCount, out int inner);
        var outSpan = output.AsSpan();

        bool anyRequiresGrad = false;
        var inputCopy = new Tensor<float>[tensors.Count];

        for (int i = 0; i < tensors.Count; i++)
        {
            var t = tensors[i];
            inputCopy[i] = t;
            anyRequiresGrad |= t.RequiresGrad;

            if (t.ElementCount > 0)
            {
                using var tContig = (t.IsContiguous && t.ElementOffset == 0) ? null : t.Contiguous();
                var srcSpan = (tContig ?? t).AsSpan();
                int outOuterStride = stackCount * inner;

                for (int o = 0; o < outer; o++)
                {
                    srcSpan.Slice(o * inner, inner)
                           .CopyTo(outSpan.Slice(o * outOuterStride + i * inner, inner));
                }
            }
        }

        output.RequiresGrad = anyRequiresGrad;
        if (anyRequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Stack, output, null, null, 0f, null,
                normAxis, 0, 0, new StackTapeContext(inputCopy, normAxis)));
        }

        return output;
    }

    public static Tensor<float> Gather(Tensor<float> input, int axis, Tensor<long> indices)
    {
        ArgumentNullException.ThrowIfNull(indices);
        using var intIdx = ConvertLongToIntTensor(indices);
        return Gather(input, axis, intIdx);
    }

    public static Tensor<float> Gather(Tensor<float> input, int axis, Tensor<int> indices)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(indices);
        if (input.Rank == 0)
            throw new ArgumentException("Gather requires input rank >= 1.");
        if (indices.Rank != input.Rank)
            throw new ArgumentException($"Indices rank ({indices.Rank}) must match input rank ({input.Rank}).");

        int normAxis = NormalizeAxis(input.Rank, axis);
        for (int d = 0; d < input.Rank; d++)
        {
            if (d != normAxis && indices.Shape[d] > input.Shape[d])
                throw new ArgumentException($"Indices dim {d} ({indices.Shape[d]}) exceeds input dim ({input.Shape[d]}).");
        }

        var output = new Tensor<float>(indices.Shape);
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        using var idxContig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        var inSrc = inContig ?? input;
        var idxSrc = idxContig ?? indices;

        int rank = input.Rank;
        int axisSize = input.Shape[normAxis];
        var inSpan = inSrc.AsSpan();
        var idxSpan = idxSrc.AsSpan();
        var outSpan = output.AsSpan();

        Span<int> coords = stackalloc int[rank];
        long inAxisStride = inSrc.LongStrides[normAxis];

        for (int i = 0; i < outSpan.Length; i++)
        {
            int gIdx = idxSpan[i];
            if ((uint)gIdx >= (uint)axisSize)
                throw new ArgumentOutOfRangeException(nameof(indices), $"Gather index {gIdx} out of bounds for axis size {axisSize}.");

            long inOffset = (long)gIdx * inAxisStride;
            for (int d = 0; d < rank; d++)
            {
                if (d != normAxis) inOffset += (long)coords[d] * inSrc.LongStrides[d];
            }
            outSpan[i] = inSpan[(int)inOffset];

            for (int d = rank - 1; d >= 0; d--)
            {
                coords[d]++;
                if (coords[d] < idxSrc.Shape[d]) break;
                coords[d] = 0;
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            var ownedIdx = idxSrc.Clone();
            tape.TrackOwned(ownedIdx);
            tape.Record(new TapeEntry(AutogradOp.Gather, output, input, null, 0f, null,
                normAxis, 0, 0, new GatherTapeContext(ownedIdx, normAxis)));
        }

        return output;
    }

    public static Tensor<float> ScatterAdd(Tensor<float> input, int axis, Tensor<int> indices, Tensor<float> src)
        => Scatter(input, axis, indices, src, reduceAdd: true);

    public static Tensor<float> ScatterAdd(Tensor<float> input, int axis, Tensor<long> indices, Tensor<float> src)
        => Scatter(input, axis, indices, src, reduceAdd: true);

    public static Tensor<float> Scatter(Tensor<float> input, int axis, Tensor<long> indices, Tensor<float> src, bool reduceAdd = false)
    {
        ArgumentNullException.ThrowIfNull(indices);
        using var intIdx = ConvertLongToIntTensor(indices);
        return Scatter(input, axis, intIdx, src, reduceAdd);
    }

    public static Tensor<float> Scatter(Tensor<float> input, int axis, Tensor<int> indices, Tensor<float> src, bool reduceAdd = false)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(indices);
        ArgumentNullException.ThrowIfNull(src);
        if (input.Rank == 0)
            throw new ArgumentException("Scatter requires input rank >= 1.");
        if (indices.Rank != input.Rank || src.Rank != input.Rank)
            throw new ArgumentException("Scatter input, indices, and src must have the same rank.");
        if (!indices.Shape.Equals(src.Shape))
            throw new ArgumentException($"Scatter indices shape {indices.Shape} must match src shape {src.Shape}.");

        int normAxis = NormalizeAxis(input.Rank, axis);
        for (int d = 0; d < input.Rank; d++)
        {
            if (d != normAxis && indices.Shape[d] > input.Shape[d])
                throw new ArgumentException($"Indices dim {d} ({indices.Shape[d]}) exceeds input dim ({input.Shape[d]}).");
        }

        var output = new Tensor<float>(input.Shape);
        Tensor<float>.CopyElements(input, output);

        using var idxContig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        using var srcContig = (src.IsContiguous && src.ElementOffset == 0) ? null : src.Contiguous();
        var idxSrc = idxContig ?? indices;
        var valSrc = srcContig ?? src;

        int rank = input.Rank;
        int axisSize = input.Shape[normAxis];
        var idxSpan = idxSrc.AsSpan();
        var valSpan = valSrc.AsSpan();
        var outSpan = output.AsSpan();

        Span<int> coords = stackalloc int[rank];
        long outAxisStride = output.LongStrides[normAxis];

        for (int i = 0; i < idxSpan.Length; i++)
        {
            int sIdx = idxSpan[i];
            if ((uint)sIdx >= (uint)axisSize)
                throw new ArgumentOutOfRangeException(nameof(indices), $"Scatter index {sIdx} out of bounds for axis size {axisSize}.");

            long outOffset = (long)sIdx * outAxisStride;
            for (int d = 0; d < rank; d++)
            {
                if (d != normAxis) outOffset += (long)coords[d] * output.LongStrides[d];
            }

            if (reduceAdd)
                outSpan[(int)outOffset] += valSpan[i];
            else
                outSpan[(int)outOffset] = valSpan[i];

            for (int d = rank - 1; d >= 0; d--)
            {
                coords[d]++;
                if (coords[d] < idxSrc.Shape[d]) break;
                coords[d] = 0;
            }
        }

        output.RequiresGrad = input.RequiresGrad || src.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            var ownedIdx = idxSrc.Clone();
            tape.TrackOwned(ownedIdx);
            tape.Record(new TapeEntry(AutogradOp.Scatter, output, input, src, 0f, null,
                normAxis, reduceAdd ? 1 : 0, 0, new ScatterTapeContext(ownedIdx, normAxis, reduceAdd)));
        }

        return output;
    }

    public static Tensor<float> Einsum(string equation, params Tensor<float>[] operands)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(equation);
        ArgumentNullException.ThrowIfNull(operands);
        if (operands.Length == 0)
            throw new ArgumentException("Einsum requires at least one operand.", nameof(operands));

        ParseEinsum(equation, operands, out var inputSubs, out var outSub, out var labels, out var labelSizes, out var outLabelIds);

        Span<int> outDims = stackalloc int[outLabelIds.Length];
        for (int i = 0; i < outLabelIds.Length; i++)
        {
            outDims[i] = labelSizes[outLabelIds[i]];
        }
        var output = new Tensor<float>(new Shape8(outDims));

        // Fast path for standard 2D/3D contiguous GEMM patterns
        if (!TryFastEinsumGemm(inputSubs, outSub, operands, output))
        {
            ExecuteGeneralEinsumForward(inputSubs, outLabelIds, labels, labelSizes, operands, output);
        }

        bool anyGrad = false;
        var opCopies = new Tensor<float>[operands.Length];
        for (int i = 0; i < operands.Length; i++)
        {
            opCopies[i] = operands[i];
            anyGrad |= operands[i].RequiresGrad;
        }

        output.RequiresGrad = anyGrad;
        if (anyGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Einsum, output, null, null, 0f, null,
                0, 0, 0, new EinsumTapeContext(equation, opCopies)));
        }

        return output;
    }

    private static bool TryFastEinsumGemm(
        string[] inputSubs,
        string outSub,
        Tensor<float>[] operands,
        Tensor<float> output)
    {
        if (operands.Length != 2) return false;
        var a = operands[0];
        var b = operands[1];

        if (inputSubs[0].Length == 2 && inputSubs[1].Length == 2 && outSub.Length == 2)
        {
            char a0 = inputSubs[0][0], a1 = inputSubs[0][1];
            char b0 = inputSubs[1][0], b1 = inputSubs[1][1];
            char o0 = outSub[0], o1 = outSub[1];
            if (a0 != a1 && b0 != b1 && o0 != o1 && a1 == b0 && a0 == o0 && b1 == o1)
            {
                Compute.GpuAccelerator.AcceleratedMatMul(a, b, output, Compute.GpuTarget.Auto);
                return true;
            }
        }
        return false;
    }

    private static void ParseEinsum(
        string equation,
        Tensor<float>[] operands,
        out string[] inputSubs,
        out string outSub,
        out char[] labels,
        out int[] labelSizes,
        out int[] outLabelIds)
    {
        string clean = equation.Replace(" ", string.Empty);
        int arrowIdx = clean.IndexOf("->", StringComparison.Ordinal);
        string lhs;
        string? explicitRhs = null;
        if (arrowIdx >= 0)
        {
            lhs = clean[..arrowIdx];
            explicitRhs = clean[(arrowIdx + 2)..];
            if (explicitRhs.Contains("->", StringComparison.Ordinal))
                throw new ArgumentException($"Invalid einsum equation '{equation}': multiple '->'.");
        }
        else
        {
            lhs = clean;
        }

        inputSubs = lhs.Split(',');
        if (inputSubs.Length != operands.Length)
            throw new ArgumentException($"Einsum equation expects {inputSubs.Length} operands, got {operands.Length}.");

        Span<int> charCounts = stackalloc int[128];
        Span<int> charSizes = stackalloc int[128];
        charSizes.Fill(-1);

        var labelList = new List<char>(8);
        for (int k = 0; k < operands.Length; k++)
        {
            var op = operands[k] ?? throw new ArgumentNullException(nameof(operands));
            string sub = inputSubs[k];
            if (sub.Length != op.Rank)
                throw new ArgumentException($"Operand {k} rank {op.Rank} does not match subscript '{sub}'.");

            for (int d = 0; d < sub.Length; d++)
            {
                char ch = sub[d];
                if (ch >= 128 || !char.IsAsciiLetter(ch))
                    throw new ArgumentException($"Invalid einsum index character '{ch}'.");

                int size = op.Shape[d];
                if (charSizes[ch] < 0)
                {
                    charSizes[ch] = size;
                    labelList.Add(ch);
                }
                else if (charSizes[ch] != size)
                {
                    throw new ArgumentException($"Einsum dimension mismatch for index '{ch}': {charSizes[ch]} vs {size}.");
                }
                charCounts[ch]++;
            }
        }

        if (explicitRhs != null)
        {
            outSub = explicitRhs;
            Span<bool> seenOut = stackalloc bool[128];
            for (int i = 0; i < outSub.Length; i++)
            {
                char ch = outSub[i];
                if (ch >= 128 || charSizes[ch] < 0)
                    throw new ArgumentException($"Output index '{ch}' does not appear in any input subscript.");
                if (seenOut[ch])
                    throw new ArgumentException($"Duplicate output index '{ch}' in '{equation}'.");
                seenOut[ch] = true;
            }
        }
        else
        {
            var sb = new System.Text.StringBuilder();
            for (int c = 0; c < 128; c++)
            {
                if (charCounts[c] == 1) sb.Append((char)c);
            }
            outSub = sb.ToString();
        }

        // Order labels: output labels first, then contracted labels
        var ordered = new List<char>(labelList.Count);
        Span<int> labelToId = stackalloc int[128];
        labelToId.Fill(-1);

        for (int i = 0; i < outSub.Length; i++)
        {
            char ch = outSub[i];
            labelToId[ch] = ordered.Count;
            ordered.Add(ch);
        }
        foreach (char ch in labelList)
        {
            if (labelToId[ch] < 0)
            {
                labelToId[ch] = ordered.Count;
                ordered.Add(ch);
            }
        }

        labels = ordered.ToArray();
        labelSizes = new int[labels.Length];
        for (int i = 0; i < labels.Length; i++)
        {
            labelSizes[i] = charSizes[labels[i]];
        }

        outLabelIds = new int[outSub.Length];
        for (int i = 0; i < outSub.Length; i++)
        {
            outLabelIds[i] = labelToId[outSub[i]];
        }
    }

    private static void ExecuteGeneralEinsumForward(
        string[] inputSubs,
        int[] outLabelIds,
        char[] labels,
        int[] labelSizes,
        Tensor<float>[] operands,
        Tensor<float> output)
    {
        int numLabels = labels.Length;
        int numOut = outLabelIds.Length;
        int numContract = numLabels - numOut;

        Span<int> labelToId = stackalloc int[128];
        labelToId.Fill(-1);
        for (int i = 0; i < numLabels; i++) labelToId[labels[i]] = i;

        int numOps = operands.Length;
        var contigs = new Tensor<float>?[numOps];
        var srcs = new Tensor<float>[numOps];
        var opStridesByLabel = new long[numOps][];
        for (int k = 0; k < numOps; k++)
        {
            if (!(operands[k].IsContiguous && operands[k].ElementOffset == 0))
            {
                contigs[k] = operands[k].Contiguous();
            }
            srcs[k] = contigs[k] ?? operands[k];
            var strides = new long[numLabels];
            string sub = inputSubs[k];
            for (int d = 0; d < sub.Length; d++)
            {
                strides[labelToId[sub[d]]] += srcs[k].LongStrides[d];
            }
            opStridesByLabel[k] = strides;
        }

        try
        {
            var outSpan = output.AsSpan();
            long totalOut = output.ElementCount;
            long totalContract = 1;
            for (int c = numOut; c < numLabels; c++) totalContract *= labelSizes[c];

            if (totalOut == 0 || totalContract == 0)
            {
                outSpan.Fill(0f);
                return;
            }

            Span<int> coords = stackalloc int[Math.Max(1, numLabels)];
            for (long oIdx = 0; oIdx < totalOut; oIdx++)
            {
                double sum = 0.0;
                for (int c = numOut; c < numLabels; c++) coords[c] = 0;

                for (long cIdx = 0; cIdx < totalContract; cIdx++)
                {
                    double prod = 1.0;
                    for (int k = 0; k < numOps; k++)
                    {
                        long off = 0;
                        var st = opStridesByLabel[k];
                        for (int l = 0; l < numLabels; l++)
                        {
                            off += coords[l] * st[l];
                        }
                        prod *= srcs[k].AsSpan()[(int)off];
                    }
                    sum += prod;

                    for (int c = numLabels - 1; c >= numOut; c--)
                    {
                        coords[c]++;
                        if (coords[c] < labelSizes[c]) break;
                        coords[c] = 0;
                    }
                }

                outSpan[(int)oIdx] = (float)sum;

                for (int d = numOut - 1; d >= 0; d--)
                {
                    coords[d]++;
                    if (coords[d] < labelSizes[d]) break;
                    coords[d] = 0;
                }
            }
        }
        finally
        {
            for (int k = 0; k < numOps; k++) contigs[k]?.Dispose();
        }
    }

    internal static void ComputeEinsumBackward(
        string equation,
        Tensor<float>[] operands,
        Tensor<float> dY,
        Action<Tensor<float>, Tensor<float>> accumulateTarget)
    {
        ParseEinsum(equation, operands, out var inputSubs, out var outSub, out var labels, out var labelSizes, out _);

        int numLabels = labels.Length;
        Span<int> labelToId = stackalloc int[128];
        labelToId.Fill(-1);
        for (int i = 0; i < numLabels; i++) labelToId[labels[i]] = i;

        int numOps = operands.Length;
        var contigs = new Tensor<float>?[numOps];
        var srcs = new Tensor<float>[numOps];
        var opStridesByLabel = new long[numOps][];
        for (int k = 0; k < numOps; k++)
        {
            if (!(operands[k].IsContiguous && operands[k].ElementOffset == 0))
            {
                contigs[k] = operands[k].Contiguous();
            }
            srcs[k] = contigs[k] ?? operands[k];
            var strides = new long[numLabels];
            string sub = inputSubs[k];
            for (int d = 0; d < sub.Length; d++)
            {
                strides[labelToId[sub[d]]] += srcs[k].LongStrides[d];
            }
            opStridesByLabel[k] = strides;
        }

        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        var dySrc = dyContig ?? dY;
        var dySpan = dySrc.AsSpan();
        var dyStridesByLabel = new long[numLabels];
        for (int d = 0; d < outSub.Length; d++)
        {
            dyStridesByLabel[labelToId[outSub[d]]] += dySrc.LongStrides[d];
        }

        try
        {
            long totalConfigs = 1;
            for (int l = 0; l < numLabels; l++) totalConfigs *= labelSizes[l];
            if (totalConfigs == 0) return;

            Span<int> coords = stackalloc int[Math.Max(1, numLabels)];
            for (int targetOp = 0; targetOp < numOps; targetOp++)
            {
                if (!operands[targetOp].RequiresGrad) continue;

                using var dx = new Tensor<float>(operands[targetOp].Shape);
                var dxSpan = dx.AsSpan();
                var targetStrides = opStridesByLabel[targetOp];

                coords.Clear();
                for (long cfg = 0; cfg < totalConfigs; cfg++)
                {
                    long dyOff = 0;
                    long dxOff = 0;
                    for (int l = 0; l < numLabels; l++)
                    {
                        dyOff += coords[l] * dyStridesByLabel[l];
                        dxOff += coords[l] * targetStrides[l];
                    }

                    double prod = dySpan[(int)dyOff];
                    for (int other = 0; other < numOps; other++)
                    {
                        if (other == targetOp) continue;
                        long otherOff = 0;
                        var st = opStridesByLabel[other];
                        for (int l = 0; l < numLabels; l++) otherOff += coords[l] * st[l];
                        prod *= srcs[other].AsSpan()[(int)otherOff];
                    }

                    dxSpan[(int)dxOff] += (float)prod;

                    for (int l = numLabels - 1; l >= 0; l--)
                    {
                        coords[l]++;
                        if (coords[l] < labelSizes[l]) break;
                        coords[l] = 0;
                    }
                }

                accumulateTarget(operands[targetOp], dx);
            }
        }
        finally
        {
            for (int k = 0; k < numOps; k++) contigs[k]?.Dispose();
        }
    }

    internal static void ComputeGatherBackward(Tensor<float> dY, Tensor<int> indices, int axis, Tensor<float> dInput)
    {
        if (dInput.ElementCount == 0 || indices.ElementCount == 0) return;
        dInput.Fill(0.0f);

        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var idxContig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        var dySpan = (dyContig ?? dY).AsSpan();
        var idxSrc = idxContig ?? indices;
        var idxSpan = idxSrc.AsSpan();
        var dxSpan = dInput.AsSpan();

        int rank = dInput.Rank;
        long dxAxisStride = dInput.LongStrides[axis];
        Span<int> coords = stackalloc int[rank];

        for (int i = 0; i < idxSpan.Length; i++)
        {
            int gIdx = idxSpan[i];
            long dxOff = (long)gIdx * dxAxisStride;
            for (int d = 0; d < rank; d++)
            {
                if (d != axis) dxOff += (long)coords[d] * dInput.LongStrides[d];
            }
            dxSpan[(int)dxOff] += dySpan[i];

            for (int d = rank - 1; d >= 0; d--)
            {
                coords[d]++;
                if (coords[d] < idxSrc.Shape[d]) break;
                coords[d] = 0;
            }
        }
    }

    internal static void ComputeScatterBackward(
        Tensor<float> dY,
        Tensor<int> indices,
        int axis,
        bool reduceAdd,
        Tensor<float>? dInput,
        Tensor<float>? dSrc)
    {
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var idxContig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        var dySrc = dyContig ?? dY;
        var dySpan = dySrc.AsSpan();
        var idxSrc = idxContig ?? indices;
        var idxSpan = idxSrc.AsSpan();

        int rank = dySrc.Rank;
        long dyAxisStride = dySrc.LongStrides[axis];

        if (dInput != null && dInput.ElementCount > 0)
        {
            Tensor<float>.CopyElements(dySrc, dInput);
            if (!reduceAdd)
            {
                var diSpan = dInput.AsSpan();
                Span<int> coords = stackalloc int[rank];
                for (int i = 0; i < idxSpan.Length; i++)
                {
                    long off = (long)idxSpan[i] * dInput.LongStrides[axis];
                    for (int d = 0; d < rank; d++)
                    {
                        if (d != axis) off += (long)coords[d] * dInput.LongStrides[d];
                    }
                    diSpan[(int)off] = 0.0f;

                    for (int d = rank - 1; d >= 0; d--)
                    {
                        coords[d]++;
                        if (coords[d] < idxSrc.Shape[d]) break;
                        coords[d] = 0;
                    }
                }
            }
        }

        if (dSrc != null && dSrc.ElementCount > 0)
        {
            var dsSpan = dSrc.AsSpan();
            if (reduceAdd)
            {
                Span<int> coords = stackalloc int[rank];
                for (int i = 0; i < idxSpan.Length; i++)
                {
                    long off = (long)idxSpan[i] * dyAxisStride;
                    for (int d = 0; d < rank; d++)
                    {
                        if (d != axis) off += (long)coords[d] * dySrc.LongStrides[d];
                    }
                    dsSpan[i] = dySpan[(int)off];

                    for (int d = rank - 1; d >= 0; d--)
                    {
                        coords[d]++;
                        if (coords[d] < idxSrc.Shape[d]) break;
                        coords[d] = 0;
                    }
                }
            }
            else
            {
                // For overwrite scatter, only the last write to each destination coordinate receives dY
                int[] lastWriter = new int[dySpan.Length];
                Array.Fill(lastWriter, -1);
                Span<int> coords = stackalloc int[rank];
                for (int i = 0; i < idxSpan.Length; i++)
                {
                    long off = (long)idxSpan[i] * dyAxisStride;
                    for (int d = 0; d < rank; d++)
                    {
                        if (d != axis) off += (long)coords[d] * dySrc.LongStrides[d];
                    }
                    lastWriter[(int)off] = i;

                    for (int d = rank - 1; d >= 0; d--)
                    {
                        coords[d]++;
                        if (coords[d] < idxSrc.Shape[d]) break;
                        coords[d] = 0;
                    }
                }

                dsSpan.Fill(0.0f);
                coords.Clear();
                for (int i = 0; i < idxSpan.Length; i++)
                {
                    long off = (long)idxSpan[i] * dyAxisStride;
                    for (int d = 0; d < rank; d++)
                    {
                        if (d != axis) off += (long)coords[d] * dySrc.LongStrides[d];
                    }
                    if (lastWriter[(int)off] == i)
                    {
                        dsSpan[i] = dySpan[(int)off];
                    }

                    for (int d = rank - 1; d >= 0; d--)
                    {
                        coords[d]++;
                        if (coords[d] < idxSrc.Shape[d]) break;
                        coords[d] = 0;
                    }
                }
            }
        }
    }

    private static Tensor<int> ConvertLongToIntTensor(Tensor<long> indices)
    {
        var intIdx = new Tensor<int>(indices.Shape);
        using var contig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        var src = (contig ?? indices).AsSpan();
        var dst = intIdx.AsSpan();
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = checked((int)src[i]);
        }
        return intIdx;
    }
}
