using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers;

internal sealed record MaxPool2DTapeContext(
    Tensor<int> MaxIndices,
    int KernelH, int KernelW,
    int StrideH, int StrideW,
    int PadH, int PadW,
    int DilationH, int DilationW);

internal sealed record AvgPool2DTapeContext(
    int KernelH, int KernelW,
    int StrideH, int StrideW,
    int PadH, int PadW,
    bool CountIncludePad);

/// <summary>
/// 2D Max Pooling layer over [N, C, H, W] inputs with exact argmax backward routing.
/// </summary>
public sealed unsafe class MaxPool2D : ILayer
{
    private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();

    public int KernelH { get; }
    public int KernelW { get; }
    public int StrideH { get; }
    public int StrideW { get; }
    public int PaddingH { get; }
    public int PaddingW { get; }
    public int DilationH { get; }
    public int DilationW { get; }

    public IReadOnlyList<Tensor<float>> Parameters => s_empty;
    public IReadOnlyList<Tensor<float>> Gradients => s_empty;

    public MaxPool2D(int kernelSize, int? stride = null, int padding = 0, int dilation = 1)
        : this((kernelSize, kernelSize), stride.HasValue ? (stride.Value, stride.Value) : null, (padding, padding), (dilation, dilation))
    {
    }

    public MaxPool2D(
        (int Height, int Width) kernelSize,
        (int Height, int Width)? stride = null,
        (int Height, int Width)? padding = null,
        (int Height, int Width)? dilation = null)
    {
        var st = stride ?? kernelSize;
        var pd = padding ?? (0, 0);
        var dl = dilation ?? (1, 1);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Width);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Height);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dl.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dl.Width);

        KernelH = kernelSize.Height;
        KernelW = kernelSize.Width;
        StrideH = st.Height;
        StrideW = st.Width;
        PaddingH = pd.Height;
        PaddingW = pd.Width;
        DilationH = dl.Height;
        DilationW = dl.Width;
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 4)
            throw new ArgumentException($"MaxPool2D expects 4D input [N, C, H, W], got rank {input.Rank}.");

        int batch = input.Shape[0];
        int channels = input.Shape[1];
        int inH = input.Shape[2];
        int inW = input.Shape[3];
        int outH = ConvKernels.ComputeConvOutDim(inH, KernelH, StrideH, PaddingH, DilationH);
        int outW = ConvKernels.ComputeConvOutDim(inW, KernelW, StrideW, PaddingW, DilationW);

        var output = new Tensor<float>(batch, channels, outH, outW);
        bool recordTape = input.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false };
        var maxIndices = recordTape ? new Tensor<int>(batch, channels, outH, outW) : null;

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var inSrc = inContig ?? input;

        float* pIn = inSrc.DataPointer;
        float* pOut = output.DataPointer;
        int* pIdx = maxIndices != null ? maxIndices.DataPointer : null;
        int spatialIn = inH * inW;
        int spatialOut = outH * outW;

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                long planeIn = ((long)n * channels + c) * spatialIn;
                long planeOut = ((long)n * channels + c) * spatialOut;
                float* srcPlane = pIn + planeIn;
                float* dstPlane = pOut + planeOut;
                int* idxPlane = pIdx != null ? pIdx + planeOut : null;

                for (int oh = 0; oh < outH; oh++)
                {
                    int hStart = oh * StrideH - PaddingH;
                    for (int ow = 0; ow < outW; ow++)
                    {
                        int wStart = ow * StrideW - PaddingW;
                        float best = float.NegativeInfinity;
                        int bestIdx = -1;

                        for (int kh = 0; kh < KernelH; kh++)
                        {
                            int ih = hStart + kh * DilationH;
                            if ((uint)ih >= (uint)inH) continue;
                            for (int kw = 0; kw < KernelW; kw++)
                            {
                                int iw = wStart + kw * DilationW;
                                if ((uint)iw >= (uint)inW) continue;
                                int sIdx = ih * inW + iw;
                                float val = srcPlane[sIdx];
                                if (bestIdx < 0 || val > best)
                                {
                                    best = val;
                                    bestIdx = sIdx;
                                }
                            }
                        }

                        int outOff = oh * outW + ow;
                        dstPlane[outOff] = bestIdx >= 0 ? best : 0.0f;
                        if (idxPlane != null) idxPlane[outOff] = bestIdx;
                    }
                }
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (recordTape && maxIndices != null)
        {
            var tape = AutogradTape.Current!;
            tape.TrackOwned(maxIndices);
            tape.Record(new TapeEntry(AutogradOp.MaxPool2D, output, input, null, 0f, null,
                0, 0, 0, new MaxPool2DTapeContext(maxIndices, KernelH, KernelW, StrideH, StrideW, PaddingH, PaddingW, DilationH, DilationW)));
        }

        return output;
    }

    internal static void Backward(Tensor<float> dY, Tensor<int> maxIndices, Tensor<float> dInput)
    {
        dInput.Fill(0.0f);
        if (dY.ElementCount == 0 || dInput.ElementCount == 0) return;

        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        var dySrc = dyContig ?? dY;

        int batch = dInput.Shape[0];
        int channels = dInput.Shape[1];
        int spatialIn = dInput.Shape[2] * dInput.Shape[3];
        int spatialOut = dySrc.Shape[2] * dySrc.Shape[3];

        float* pDy = dySrc.DataPointer;
        int* pIdx = maxIndices.DataPointer;
        float* pDx = dInput.DataPointer;

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                long planeIn = ((long)n * channels + c) * spatialIn;
                long planeOut = ((long)n * channels + c) * spatialOut;
                float* dyPlane = pDy + planeOut;
                int* idxPlane = pIdx + planeOut;
                float* dxPlane = pDx + planeIn;

                for (int i = 0; i < spatialOut; i++)
                {
                    int mIdx = idxPlane[i];
                    if (mIdx >= 0)
                    {
                        dxPlane[mIdx] += dyPlane[i];
                    }
                }
            }
        }
    }

    public void ZeroGrad() { }
    public void Dispose() { }
}

/// <summary>
/// 2D Average Pooling layer over [N, C, H, W] inputs.
/// </summary>
public sealed unsafe class AvgPool2D : ILayer
{
    private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();

    public int KernelH { get; }
    public int KernelW { get; }
    public int StrideH { get; }
    public int StrideW { get; }
    public int PaddingH { get; }
    public int PaddingW { get; }
    public bool CountIncludePad { get; }

    public IReadOnlyList<Tensor<float>> Parameters => s_empty;
    public IReadOnlyList<Tensor<float>> Gradients => s_empty;

    public AvgPool2D(int kernelSize, int? stride = null, int padding = 0, bool countIncludePad = true)
        : this((kernelSize, kernelSize), stride.HasValue ? (stride.Value, stride.Value) : null, (padding, padding), countIncludePad)
    {
    }

    public AvgPool2D(
        (int Height, int Width) kernelSize,
        (int Height, int Width)? stride = null,
        (int Height, int Width)? padding = null,
        bool countIncludePad = true)
    {
        var st = stride ?? kernelSize;
        var pd = padding ?? (0, 0);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Width);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Height);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Width);

        KernelH = kernelSize.Height;
        KernelW = kernelSize.Width;
        StrideH = st.Height;
        StrideW = st.Width;
        PaddingH = pd.Height;
        PaddingW = pd.Width;
        CountIncludePad = countIncludePad;
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 4)
            throw new ArgumentException($"AvgPool2D expects 4D input [N, C, H, W], got rank {input.Rank}.");

        int batch = input.Shape[0];
        int channels = input.Shape[1];
        int inH = input.Shape[2];
        int inW = input.Shape[3];
        int outH = ConvKernels.ComputeConvOutDim(inH, KernelH, StrideH, PaddingH, dilation: 1);
        int outW = ConvKernels.ComputeConvOutDim(inW, KernelW, StrideW, PaddingW, dilation: 1);

        var output = new Tensor<float>(batch, channels, outH, outW);
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var inSrc = inContig ?? input;

        float* pIn = inSrc.DataPointer;
        float* pOut = output.DataPointer;
        int spatialIn = inH * inW;
        int spatialOut = outH * outW;
        int kernelArea = KernelH * KernelW;

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                float* srcPlane = pIn + ((long)n * channels + c) * spatialIn;
                float* dstPlane = pOut + ((long)n * channels + c) * spatialOut;

                for (int oh = 0; oh < outH; oh++)
                {
                    int hStart = oh * StrideH - PaddingH;
                    int hEnd = Math.Min(hStart + KernelH, inH);
                    int hBegin = Math.Max(hStart, 0);

                    for (int ow = 0; ow < outW; ow++)
                    {
                        int wStart = ow * StrideW - PaddingW;
                        int wEnd = Math.Min(wStart + KernelW, inW);
                        int wBegin = Math.Max(wStart, 0);

                        double sum = 0.0;
                        int validCount = 0;
                        for (int ih = hBegin; ih < hEnd; ih++)
                        {
                            for (int iw = wBegin; iw < wEnd; iw++)
                            {
                                sum += srcPlane[ih * inW + iw];
                                validCount++;
                            }
                        }

                        int denom = CountIncludePad ? kernelArea : Math.Max(1, validCount);
                        dstPlane[oh * outW + ow] = validCount > 0 ? (float)(sum / denom) : 0.0f;
                    }
                }
            }
        }

        output.RequiresGrad = input.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.AvgPool2D, output, input, null, 0f, null,
                0, 0, 0, new AvgPool2DTapeContext(KernelH, KernelW, StrideH, StrideW, PaddingH, PaddingW, CountIncludePad)));
        }

        return output;
    }

    internal static void Backward(Tensor<float> dY, AvgPool2DTapeContext ctx, Tensor<float> dInput)
    {
        dInput.Fill(0.0f);
        if (dY.ElementCount == 0 || dInput.ElementCount == 0) return;

        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        var dySrc = dyContig ?? dY;

        int batch = dInput.Shape[0];
        int channels = dInput.Shape[1];
        int inH = dInput.Shape[2];
        int inW = dInput.Shape[3];
        int outH = dySrc.Shape[2];
        int outW = dySrc.Shape[3];
        int spatialIn = inH * inW;
        int spatialOut = outH * outW;
        int kernelArea = ctx.KernelH * ctx.KernelW;

        float* pDy = dySrc.DataPointer;
        float* pDx = dInput.DataPointer;

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                float* dyPlane = pDy + ((long)n * channels + c) * spatialOut;
                float* dxPlane = pDx + ((long)n * channels + c) * spatialIn;

                for (int oh = 0; oh < outH; oh++)
                {
                    int hStart = oh * ctx.StrideH - ctx.PadH;
                    int hEnd = Math.Min(hStart + ctx.KernelH, inH);
                    int hBegin = Math.Max(hStart, 0);

                    for (int ow = 0; ow < outW; ow++)
                    {
                        int wStart = ow * ctx.StrideW - ctx.PadW;
                        int wEnd = Math.Min(wStart + ctx.KernelW, inW);
                        int wBegin = Math.Max(wStart, 0);

                        int validCount = Math.Max(0, hEnd - hBegin) * Math.Max(0, wEnd - wBegin);
                        if (validCount == 0) continue;

                        int denom = ctx.CountIncludePad ? kernelArea : validCount;
                        float gradVal = dyPlane[oh * outW + ow] / denom;

                        for (int ih = hBegin; ih < hEnd; ih++)
                        {
                            for (int iw = wBegin; iw < wEnd; iw++)
                            {
                                dxPlane[ih * inW + iw] += gradVal;
                            }
                        }
                    }
                }
            }
        }
    }

    public void ZeroGrad() { }
    public void Dispose() { }
}
