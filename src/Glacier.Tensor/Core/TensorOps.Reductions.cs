using System;
using System.Runtime.CompilerServices;
using Glacier.Tensor.Autograd;

namespace Glacier.Tensor.Core;

internal sealed record ReductionTapeContext(int? Axis, bool KeepDim, bool Unbiased);

public static partial class TensorOps
{
    public static Tensor<float> Sum(Tensor<float> input, int? axis = null, bool keepDim = false)
    {
        ArgumentNullException.ThrowIfNull(input);
        int? normAxis = NormalizeOptionalAxis(input.Rank, axis);
        var outShape = ComputeReductionShape(input.Shape, normAxis, keepDim);
        var output = new Tensor<float>(outShape);

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var src = inContig ?? input;

        if (src.ElementCount > 0)
        {
            ComputeReduceLayout(src.Shape, normAxis, out int outer, out int axisLen, out int inner);
            var srcSpan = src.AsSpan();
            var dstSpan = output.AsSpan();

            for (int o = 0; o < outer; o++)
            {
                int inBase = o * axisLen * inner;
                int outBase = o * inner;
                if (inner == 1)
                {
                    double acc = 0.0;
                    for (int a = 0; a < axisLen; a++)
                    {
                        acc += srcSpan[inBase + a];
                    }
                    dstSpan[outBase] = (float)acc;
                }
                else
                {
                    for (int k = 0; k < inner; k++)
                    {
                        double acc = 0.0;
                        for (int a = 0; a < axisLen; a++)
                        {
                            acc += srcSpan[inBase + a * inner + k];
                        }
                        dstSpan[outBase + k] = (float)acc;
                    }
                }
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Sum, output, input, context: new ReductionTapeContext(normAxis, keepDim, false),
                scalar: 0f, input1: null, input2: null, intParam0: normAxis ?? -1, intParam1: keepDim ? 1 : 0, intParam2: 0));
        }
        return output;
    }

    public static Tensor<float> Mean(Tensor<float> input, int? axis = null, bool keepDim = false)
    {
        ArgumentNullException.ThrowIfNull(input);
        int? normAxis = NormalizeOptionalAxis(input.Rank, axis);
        ComputeReduceLayout(input.Shape, normAxis, out _, out int axisLen, out _);
        if (axisLen == 0)
            throw new ArgumentException("Cannot compute Mean over a zero-length dimension.");

        var outShape = ComputeReductionShape(input.Shape, normAxis, keepDim);
        var output = new Tensor<float>(outShape);

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var src = inContig ?? input;
        ComputeReduceLayout(src.Shape, normAxis, out int outer, out _, out int inner);
        var srcSpan = src.AsSpan();
        var dstSpan = output.AsSpan();
        double invN = 1.0 / axisLen;

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            if (inner == 1)
            {
                double acc = 0.0;
                for (int a = 0; a < axisLen; a++) acc += srcSpan[inBase + a];
                dstSpan[outBase] = (float)(acc * invN);
            }
            else
            {
                for (int k = 0; k < inner; k++)
                {
                    double acc = 0.0;
                    for (int a = 0; a < axisLen; a++) acc += srcSpan[inBase + a * inner + k];
                    dstSpan[outBase + k] = (float)(acc * invN);
                }
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Mean, output, input, null, 0f, null,
                normAxis ?? -1, keepDim ? 1 : 0, 0, new ReductionTapeContext(normAxis, keepDim, false)));
        }
        return output;
    }

    public static Tensor<float> Max(Tensor<float> input, int? axis = null, bool keepDim = false)
    {
        ArgumentNullException.ThrowIfNull(input);
        int? normAxis = NormalizeOptionalAxis(input.Rank, axis);
        ComputeReduceLayout(input.Shape, normAxis, out _, out int axisLen, out _);
        if (axisLen == 0)
            throw new ArgumentException("Cannot compute Max over a zero-length dimension.");

        var outShape = ComputeReductionShape(input.Shape, normAxis, keepDim);
        var output = new Tensor<float>(outShape);

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var src = inContig ?? input;
        ComputeReduceLayout(src.Shape, normAxis, out int outer, out _, out int inner);
        var srcSpan = src.AsSpan();
        var dstSpan = output.AsSpan();

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            if (inner == 1)
            {
                float m = srcSpan[inBase];
                for (int a = 1; a < axisLen; a++)
                {
                    float v = srcSpan[inBase + a];
                    if (v > m || float.IsNaN(v)) m = v;
                }
                dstSpan[outBase] = m;
            }
            else
            {
                for (int k = 0; k < inner; k++)
                {
                    float m = srcSpan[inBase + k];
                    for (int a = 1; a < axisLen; a++)
                    {
                        float v = srcSpan[inBase + a * inner + k];
                        if (v > m || float.IsNaN(v)) m = v;
                    }
                    dstSpan[outBase + k] = m;
                }
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Max, output, input, null, 0f, null,
                normAxis ?? -1, keepDim ? 1 : 0, 0, new ReductionTapeContext(normAxis, keepDim, false)));
        }
        return output;
    }

    public static Tensor<int> ArgMax(Tensor<float> input, int? axis = null, bool keepDim = false)
    {
        ArgumentNullException.ThrowIfNull(input);
        int? normAxis = NormalizeOptionalAxis(input.Rank, axis);
        ComputeReduceLayout(input.Shape, normAxis, out _, out int axisLen, out _);
        if (axisLen == 0)
            throw new ArgumentException("Cannot compute ArgMax over a zero-length dimension.");

        var outShape = ComputeReductionShape(input.Shape, normAxis, keepDim);
        var output = new Tensor<int>(outShape);

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var src = inContig ?? input;
        ComputeReduceLayout(src.Shape, normAxis, out int outer, out _, out int inner);
        var srcSpan = src.AsSpan();
        var dstSpan = output.AsSpan();

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            if (inner == 1)
            {
                float bestVal = srcSpan[inBase];
                int bestIdx = 0;
                for (int a = 1; a < axisLen; a++)
                {
                    float v = srcSpan[inBase + a];
                    if (v > bestVal)
                    {
                        bestVal = v;
                        bestIdx = a;
                    }
                }
                dstSpan[outBase] = bestIdx;
            }
            else
            {
                for (int k = 0; k < inner; k++)
                {
                    float bestVal = srcSpan[inBase + k];
                    int bestIdx = 0;
                    for (int a = 1; a < axisLen; a++)
                    {
                        float v = srcSpan[inBase + a * inner + k];
                        if (v > bestVal)
                        {
                            bestVal = v;
                            bestIdx = a;
                        }
                    }
                    dstSpan[outBase + k] = bestIdx;
                }
            }
        }

        return output;
    }

    public static Tensor<float> Var(Tensor<float> input, int? axis = null, bool keepDim = false, bool unbiased = true)
    {
        ArgumentNullException.ThrowIfNull(input);
        int? normAxis = NormalizeOptionalAxis(input.Rank, axis);
        ComputeReduceLayout(input.Shape, normAxis, out _, out int axisLen, out _);
        if (axisLen == 0)
            throw new ArgumentException("Cannot compute Var over a zero-length dimension.");
        if (unbiased && axisLen < 2)
            throw new ArgumentException("Unbiased variance requires at least 2 elements along the reduced axis.");

        var outShape = ComputeReductionShape(input.Shape, normAxis, keepDim);
        var output = new Tensor<float>(outShape);

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var src = inContig ?? input;
        ComputeReduceLayout(src.Shape, normAxis, out int outer, out _, out int inner);
        var srcSpan = src.AsSpan();
        var dstSpan = output.AsSpan();
        double denom = unbiased ? (axisLen - 1) : axisLen;

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            for (int k = 0; k < inner; k++)
            {
                double sum = 0.0;
                for (int a = 0; a < axisLen; a++)
                {
                    sum += srcSpan[inBase + a * inner + k];
                }
                double mean = sum / axisLen;
                double sq = 0.0;
                for (int a = 0; a < axisLen; a++)
                {
                    double diff = srcSpan[inBase + a * inner + k] - mean;
                    sq += diff * diff;
                }
                dstSpan[outBase + k] = (float)(sq / denom);
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Var, output, input, null, 0f, null,
                normAxis ?? -1, keepDim ? 1 : 0, unbiased ? 1 : 0, new ReductionTapeContext(normAxis, keepDim, unbiased)));
        }
        return output;
    }

    internal static void ComputeSumBackward(Tensor<float> dY, Tensor<float> dx, int? axis)
    {
        if (dx.ElementCount == 0) return;
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        var dySpan = (dyContig ?? dY).AsSpan();
        var dxSpan = dx.AsSpan();
        ComputeReduceLayout(dx.Shape, axis, out int outer, out int axisLen, out int inner);

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            if (inner == 1)
            {
                dxSpan.Slice(inBase, axisLen).Fill(dySpan[outBase]);
            }
            else
            {
                for (int a = 0; a < axisLen; a++)
                {
                    dySpan.Slice(outBase, inner).CopyTo(dxSpan.Slice(inBase + a * inner, inner));
                }
            }
        }
    }

    internal static void ComputeMeanBackward(Tensor<float> dY, Tensor<float> dx, int? axis)
    {
        if (dx.ElementCount == 0) return;
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        var dySpan = (dyContig ?? dY).AsSpan();
        var dxSpan = dx.AsSpan();
        ComputeReduceLayout(dx.Shape, axis, out int outer, out int axisLen, out int inner);
        float invN = 1.0f / axisLen;

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            if (inner == 1)
            {
                dxSpan.Slice(inBase, axisLen).Fill(dySpan[outBase] * invN);
            }
            else
            {
                for (int a = 0; a < axisLen; a++)
                {
                    int row = inBase + a * inner;
                    for (int k = 0; k < inner; k++)
                    {
                        dxSpan[row + k] = dySpan[outBase + k] * invN;
                    }
                }
            }
        }
    }

    internal static void ComputeMaxBackward(Tensor<float> dY, Tensor<float> input, Tensor<float> output, Tensor<float> dx, int? axis)
    {
        if (dx.ElementCount == 0) return;
        dx.Fill(0.0f);
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        using var outContig = (output.IsContiguous && output.ElementOffset == 0) ? null : output.Contiguous();

        var dySpan = (dyContig ?? dY).AsSpan();
        var inSpan = (inContig ?? input).AsSpan();
        var outSpan = (outContig ?? output).AsSpan();
        var dxSpan = dx.AsSpan();

        ComputeReduceLayout(input.Shape, axis, out int outer, out int axisLen, out int inner);
        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            for (int k = 0; k < inner; k++)
            {
                float maxVal = outSpan[outBase + k];
                int ties = 0;
                for (int a = 0; a < axisLen; a++)
                {
                    if (inSpan[inBase + a * inner + k] == maxVal) ties++;
                }
                if (ties == 0) continue;
                float g = dySpan[outBase + k] / ties;
                for (int a = 0; a < axisLen; a++)
                {
                    int idx = inBase + a * inner + k;
                    if (inSpan[idx] == maxVal)
                    {
                        dxSpan[idx] = g;
                    }
                }
            }
        }
    }

    internal static void ComputeVarBackward(Tensor<float> dY, Tensor<float> input, Tensor<float> dx, int? axis, bool unbiased)
    {
        if (dx.ElementCount == 0) return;
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();

        var dySpan = (dyContig ?? dY).AsSpan();
        var inSpan = (inContig ?? input).AsSpan();
        var dxSpan = dx.AsSpan();

        ComputeReduceLayout(input.Shape, axis, out int outer, out int axisLen, out int inner);
        double denom = unbiased ? (axisLen - 1) : axisLen;
        double scale = 2.0 / denom;

        for (int o = 0; o < outer; o++)
        {
            int inBase = o * axisLen * inner;
            int outBase = o * inner;
            for (int k = 0; k < inner; k++)
            {
                double sum = 0.0;
                for (int a = 0; a < axisLen; a++)
                {
                    sum += inSpan[inBase + a * inner + k];
                }
                double mean = sum / axisLen;
                double dy = dySpan[outBase + k] * scale;
                for (int a = 0; a < axisLen; a++)
                {
                    int idx = inBase + a * inner + k;
                    dxSpan[idx] = (float)(dy * (inSpan[idx] - mean));
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int NormalizeAxis(int rank, int axis)
    {
        int norm = axis < 0 ? axis + rank : axis;
        if ((uint)norm >= (uint)rank)
            throw new ArgumentOutOfRangeException(nameof(axis), $"Axis {axis} out of range for rank {rank}.");
        return norm;
    }

    private static int? NormalizeOptionalAxis(int rank, int? axis)
    {
        if (!axis.HasValue) return null;
        if (rank == 0)
        {
            if (axis.Value == 0 || axis.Value == -1) return null;
            throw new ArgumentOutOfRangeException(nameof(axis));
        }
        return NormalizeAxis(rank, axis.Value);
    }

    internal static Shape8 ComputeReductionShape(in Shape8 inputShape, int? axis, bool keepDim)
    {
        int rank = inputShape.Rank;
        if (!axis.HasValue)
        {
            if (!keepDim || rank == 0)
            {
                return new Shape8(ReadOnlySpan<int>.Empty);
            }
            Span<int> ones = stackalloc int[rank];
            ones.Fill(1);
            return new Shape8(ones);
        }

        int ax = axis.Value;
        if (keepDim)
        {
            return inputShape.WithDimension(ax, 1);
        }

        if (rank == 1)
        {
            return new Shape8(ReadOnlySpan<int>.Empty);
        }

        Span<int> dims = stackalloc int[rank - 1];
        int j = 0;
        for (int i = 0; i < rank; i++)
        {
            if (i != ax) dims[j++] = inputShape[i];
        }
        return new Shape8(dims);
    }

    internal static void ComputeReduceLayout(in Shape8 shape, int? axis, out int outer, out int axisLen, out int inner)
    {
        if (!axis.HasValue)
        {
            outer = 1;
            axisLen = checked((int)shape.ElementCount);
            inner = 1;
            return;
        }

        int ax = axis.Value;
        long o = 1;
        for (int i = 0; i < ax; i++) o = checked(o * shape[i]);
        outer = checked((int)o);
        axisLen = shape[ax];
        long inn = 1;
        for (int i = ax + 1; i < shape.Rank; i++) inn = checked(inn * shape[i]);
        inner = checked((int)inn);
    }
}
