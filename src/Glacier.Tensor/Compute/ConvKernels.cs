using System;
using System.Runtime.CompilerServices;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Compute;

/// <summary>
/// High-performance im2col / col2im + GEMM kernels for 1D, 2D, depthwise, and transposed convolutions,
/// plus 2D pooling and BatchNorm / GroupNorm kernels.
/// </summary>
internal static unsafe class ConvKernels
{
    internal static int ComputeConvOutDim(int inputSize, int kernelSize, int stride, int padding, int dilation)
    {
        int effK = dilation * (kernelSize - 1) + 1;
        int num = inputSize + 2 * padding - effK;
        if (num < 0)
            throw new ArgumentException($"Invalid convolution geometry: input={inputSize}, kernel={kernelSize}, stride={stride}, padding={padding}, dilation={dilation}.");
        return num / stride + 1;
    }

    internal static int ComputeConvTransposeOutDim(int inputSize, int kernelSize, int stride, int padding, int outputPadding, int dilation)
    {
        int outDim = (inputSize - 1) * stride - 2 * padding + dilation * (kernelSize - 1) + outputPadding + 1;
        if (outDim <= 0)
            throw new ArgumentException($"Invalid transposed convolution geometry resulting in non-positive output size {outDim}.");
        return outDim;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Im2Col2D(
        float* dataIm,
        int channels,
        int height,
        int width,
        int kernelH,
        int kernelW,
        int padH,
        int padW,
        int strideH,
        int strideW,
        int dilationH,
        int dilationW,
        int outH,
        int outW,
        float* dataCol)
    {
        int channelsCol = channels * kernelH * kernelW;
        int spatialOut = outH * outW;

        for (int cCol = 0; cCol < channelsCol; cCol++)
        {
            int kw = cCol % kernelW;
            int kh = (cCol / kernelW) % kernelH;
            int cIm = cCol / (kernelH * kernelW);

            float* imChan = dataIm + (long)cIm * height * width;
            float* colRow = dataCol + (long)cCol * spatialOut;

            for (int oh = 0; oh < outH; oh++)
            {
                int ih = oh * strideH - padH + kh * dilationH;
                if ((uint)ih >= (uint)height)
                {
                    new Span<float>(colRow + (long)oh * outW, outW).Clear();
                    continue;
                }

                float* imRow = imChan + (long)ih * width;
                float* dstRow = colRow + (long)oh * outW;
                for (int ow = 0; ow < outW; ow++)
                {
                    int iw = ow * strideW - padW + kw * dilationW;
                    dstRow[ow] = (uint)iw < (uint)width ? imRow[iw] : 0.0f;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Col2Im2D(
        float* dataCol,
        int channels,
        int height,
        int width,
        int kernelH,
        int kernelW,
        int padH,
        int padW,
        int strideH,
        int strideW,
        int dilationH,
        int dilationW,
        int outH,
        int outW,
        float* dataIm)
    {
        new Span<float>(dataIm, channels * height * width).Clear();
        int channelsCol = channels * kernelH * kernelW;
        int spatialOut = outH * outW;

        for (int cCol = 0; cCol < channelsCol; cCol++)
        {
            int kw = cCol % kernelW;
            int kh = (cCol / kernelW) % kernelH;
            int cIm = cCol / (kernelH * kernelW);

            float* imChan = dataIm + (long)cIm * height * width;
            float* colRow = dataCol + (long)cCol * spatialOut;

            for (int oh = 0; oh < outH; oh++)
            {
                int ih = oh * strideH - padH + kh * dilationH;
                if ((uint)ih >= (uint)height) continue;

                float* imRow = imChan + (long)ih * width;
                float* srcRow = colRow + (long)oh * outW;
                for (int ow = 0; ow < outW; ow++)
                {
                    int iw = ow * strideW - padW + kw * dilationW;
                    if ((uint)iw < (uint)width)
                    {
                        imRow[iw] += srcRow[ow];
                    }
                }
            }
        }
    }

    internal static void Conv2DForward(
        Tensor<float> input,
        Tensor<float> weight,
        Tensor<float>? bias,
        Tensor<float> output,
        int strideH, int strideW,
        int padH, int padW,
        int dilationH, int dilationW,
        int groups)
    {
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        using var wContig = (weight.IsContiguous && weight.ElementOffset == 0) ? null : weight.Contiguous();
        using var bContig = (bias == null || (bias.IsContiguous && bias.ElementOffset == 0)) ? null : bias.Contiguous();

        var inSrc = inContig ?? input;
        var wSrc = wContig ?? weight;
        var bSrc = bContig ?? bias;

        int batch = inSrc.Shape[0];
        int inChannels = inSrc.Shape[1];
        int inH = inSrc.Shape[2];
        int inW = inSrc.Shape[3];

        int outChannels = wSrc.Shape[0];
        int inPerGroup = wSrc.Shape[1];
        int kH = wSrc.Shape[2];
        int kW = wSrc.Shape[3];
        int outPerGroup = outChannels / groups;

        int outH = output.Shape[2];
        int outW = output.Shape[3];
        int spatialOut = outH * outW;
        int colRows = inPerGroup * kH * kW;

        if (batch == 0 || outChannels == 0 || spatialOut == 0) return;

        using var colBuf = new Tensor<float>(colRows, spatialOut);
        float* pIn = inSrc.DataPointer;
        float* pW = wSrc.DataPointer;
        float* pOut = output.DataPointer;
        float* pBias = bSrc != null ? bSrc.DataPointer : null;
        float* pCol = colBuf.DataPointer;

        for (int n = 0; n < batch; n++)
        {
            for (int g = 0; g < groups; g++)
            {
                float* imPtr = pIn + ((long)n * inChannels + g * inPerGroup) * inH * inW;
                Im2Col2D(imPtr, inPerGroup, inH, inW, kH, kW, padH, padW, strideH, strideW, dilationH, dilationW, outH, outW, pCol);

                float* wPtr = pW + (long)g * outPerGroup * colRows;
                float* outPtr = pOut + ((long)n * outChannels + g * outPerGroup) * spatialOut;

                using var wMat = WrapPointer2D(wPtr, outPerGroup, colRows);
                using var outMat = WrapPointer2D(outPtr, outPerGroup, spatialOut);
                GpuAccelerator.AcceleratedMatMul(wMat, colBuf, outMat, GpuTarget.Auto);

                if (pBias != null)
                {
                    AddChannelBias(outPtr, pBias + g * outPerGroup, outPerGroup, spatialOut);
                }
            }
        }
    }

    internal static void Conv2DBackward(
        Tensor<float> dY,
        Tensor<float> input,
        Tensor<float> weight,
        Tensor<float>? dInput,
        Tensor<float>? dWeight,
        Tensor<float>? dBias,
        int strideH, int strideW,
        int padH, int padW,
        int dilationH, int dilationW,
        int groups)
    {
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        using var wContig = (weight.IsContiguous && weight.ElementOffset == 0) ? null : weight.Contiguous();

        var dySrc = dyContig ?? dY;
        var inSrc = inContig ?? input;
        var wSrc = wContig ?? weight;

        int batch = inSrc.Shape[0];
        int inChannels = inSrc.Shape[1];
        int inH = inSrc.Shape[2];
        int inW = inSrc.Shape[3];

        int outChannels = wSrc.Shape[0];
        int inPerGroup = wSrc.Shape[1];
        int kH = wSrc.Shape[2];
        int kW = wSrc.Shape[3];
        int outPerGroup = outChannels / groups;

        int outH = dySrc.Shape[2];
        int outW = dySrc.Shape[3];
        int spatialOut = outH * outW;
        int colRows = inPerGroup * kH * kW;

        if (dInput != null) dInput.Fill(0.0f);
        if (dWeight != null) dWeight.Fill(0.0f);
        if (dBias != null) dBias.Fill(0.0f);

        if (batch == 0 || outChannels == 0 || spatialOut == 0) return;

        float* pDy = dySrc.DataPointer;
        float* pIn = inSrc.DataPointer;
        float* pW = wSrc.DataPointer;
        float* pDx = dInput != null ? dInput.DataPointer : null;
        float* pDw = dWeight != null ? dWeight.DataPointer : null;
        float* pDb = dBias != null ? dBias.DataPointer : null;

        using var colBuf = (dWeight != null) ? new Tensor<float>(colRows, spatialOut) : null;
        using var dColBuf = (dInput != null) ? new Tensor<float>(colRows, spatialOut) : null;
        using var dwTemp = (dWeight != null) ? new Tensor<float>(outPerGroup, colRows) : null;

        for (int n = 0; n < batch; n++)
        {
            if (pDb != null)
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    float* dyChan = pDy + ((long)n * outChannels + oc) * spatialOut;
                    double sum = 0.0;
                    for (int s = 0; s < spatialOut; s++) sum += dyChan[s];
                    pDb[oc] += (float)sum;
                }
            }

            for (int g = 0; g < groups; g++)
            {
                float* dyPtr = pDy + ((long)n * outChannels + g * outPerGroup) * spatialOut;
                using var dyMat = WrapPointer2D(dyPtr, outPerGroup, spatialOut);
                float* wPtr = pW + (long)g * outPerGroup * colRows;

                if (pDw != null && colBuf != null && dwTemp != null)
                {
                    float* imPtr = pIn + ((long)n * inChannels + g * inPerGroup) * inH * inW;
                    Im2Col2D(imPtr, inPerGroup, inH, inW, kH, kW, padH, padW, strideH, strideW, dilationH, dilationW, outH, outW, colBuf.DataPointer);
                    GpuAccelerator.AcceleratedMatMul(dyMat, colBuf, dwTemp, transposeA: false, transposeB: true, GpuTarget.Auto);

                    float* dwDst = pDw + (long)g * outPerGroup * colRows;
                    var dwSpan = dwTemp.AsSpan();
                    for (int i = 0; i < dwSpan.Length; i++) dwDst[i] += dwSpan[i];
                }

                if (pDx != null && dColBuf != null)
                {
                    using var wMat = WrapPointer2D(wPtr, outPerGroup, colRows);
                    GpuAccelerator.AcceleratedMatMul(wMat, dyMat, dColBuf, transposeA: true, transposeB: false, GpuTarget.Auto);

                    float* dxPtr = pDx + ((long)n * inChannels + g * inPerGroup) * inH * inW;
                    Col2Im2D(dColBuf.DataPointer, inPerGroup, inH, inW, kH, kW, padH, padW, strideH, strideW, dilationH, dilationW, outH, outW, dxPtr);
                }
            }
        }
    }

    internal static void ConvTranspose2DForward(
        Tensor<float> input,
        Tensor<float> weight,
        Tensor<float>? bias,
        Tensor<float> output,
        int strideH, int strideW,
        int padH, int padW,
        int dilationH, int dilationW,
        int groups)
    {
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        using var wContig = (weight.IsContiguous && weight.ElementOffset == 0) ? null : weight.Contiguous();
        using var bContig = (bias == null || (bias.IsContiguous && bias.ElementOffset == 0)) ? null : bias.Contiguous();

        var inSrc = inContig ?? input;
        var wSrc = wContig ?? weight;
        var bSrc = bContig ?? bias;

        int batch = inSrc.Shape[0];
        int inChannels = inSrc.Shape[1];
        int inH = inSrc.Shape[2];
        int inW = inSrc.Shape[3];

        // Weight layout: [inChannels, outPerGroup, kH, kW]
        int inPerGroup = inChannels / groups;
        int outPerGroup = wSrc.Shape[1];
        int kH = wSrc.Shape[2];
        int kW = wSrc.Shape[3];
        int outChannels = outPerGroup * groups;

        int outH = output.Shape[2];
        int outW = output.Shape[3];
        int spatialIn = inH * inW;
        int spatialOut = outH * outW;
        int colRows = outPerGroup * kH * kW;

        if (batch == 0 || outChannels == 0 || spatialOut == 0) return;

        using var colBuf = new Tensor<float>(colRows, spatialIn);
        float* pIn = inSrc.DataPointer;
        float* pW = wSrc.DataPointer;
        float* pOut = output.DataPointer;
        float* pBias = bSrc != null ? bSrc.DataPointer : null;

        for (int n = 0; n < batch; n++)
        {
            for (int g = 0; g < groups; g++)
            {
                float* wPtr = pW + (long)g * inPerGroup * colRows;
                float* inPtr = pIn + ((long)n * inChannels + g * inPerGroup) * spatialIn;

                using var wMat = WrapPointer2D(wPtr, inPerGroup, colRows);
                using var inMat = WrapPointer2D(inPtr, inPerGroup, spatialIn);
                GpuAccelerator.AcceleratedMatMul(wMat, inMat, colBuf, transposeA: true, transposeB: false, GpuTarget.Auto);

                float* outPtr = pOut + ((long)n * outChannels + g * outPerGroup) * spatialOut;
                Col2Im2D(colBuf.DataPointer, outPerGroup, outH, outW, kH, kW, padH, padW, strideH, strideW, dilationH, dilationW, inH, inW, outPtr);

                if (pBias != null)
                {
                    AddChannelBias(outPtr, pBias + g * outPerGroup, outPerGroup, spatialOut);
                }
            }
        }
    }

    internal static void ConvTranspose2DBackward(
        Tensor<float> dY,
        Tensor<float> input,
        Tensor<float> weight,
        Tensor<float>? dInput,
        Tensor<float>? dWeight,
        Tensor<float>? dBias,
        int strideH, int strideW,
        int padH, int padW,
        int dilationH, int dilationW,
        int groups)
    {
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        using var wContig = (weight.IsContiguous && weight.ElementOffset == 0) ? null : weight.Contiguous();

        var dySrc = dyContig ?? dY;
        var inSrc = inContig ?? input;
        var wSrc = wContig ?? weight;

        int batch = inSrc.Shape[0];
        int inChannels = inSrc.Shape[1];
        int inH = inSrc.Shape[2];
        int inW = inSrc.Shape[3];

        int inPerGroup = inChannels / groups;
        int outPerGroup = wSrc.Shape[1];
        int kH = wSrc.Shape[2];
        int kW = wSrc.Shape[3];
        int outChannels = outPerGroup * groups;

        int outH = dySrc.Shape[2];
        int outW = dySrc.Shape[3];
        int spatialIn = inH * inW;
        int spatialOut = outH * outW;
        int colRows = outPerGroup * kH * kW;

        if (dInput != null) dInput.Fill(0.0f);
        if (dWeight != null) dWeight.Fill(0.0f);
        if (dBias != null) dBias.Fill(0.0f);

        if (batch == 0 || outChannels == 0 || spatialOut == 0) return;

        float* pDy = dySrc.DataPointer;
        float* pIn = inSrc.DataPointer;
        float* pW = wSrc.DataPointer;
        float* pDx = dInput != null ? dInput.DataPointer : null;
        float* pDw = dWeight != null ? dWeight.DataPointer : null;
        float* pDb = dBias != null ? dBias.DataPointer : null;

        using var colBuf = (dInput != null || dWeight != null) ? new Tensor<float>(colRows, spatialIn) : null;
        using var dwTemp = (dWeight != null) ? new Tensor<float>(inPerGroup, colRows) : null;

        for (int n = 0; n < batch; n++)
        {
            if (pDb != null)
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    float* dyChan = pDy + ((long)n * outChannels + oc) * spatialOut;
                    double sum = 0.0;
                    for (int s = 0; s < spatialOut; s++) sum += dyChan[s];
                    pDb[oc] += (float)sum;
                }
            }

            for (int g = 0; g < groups; g++)
            {
                if (colBuf == null) continue;
                float* dyPtr = pDy + ((long)n * outChannels + g * outPerGroup) * spatialOut;
                Im2Col2D(dyPtr, outPerGroup, outH, outW, kH, kW, padH, padW, strideH, strideW, dilationH, dilationW, inH, inW, colBuf.DataPointer);

                if (pDx != null)
                {
                    float* wPtr = pW + (long)g * inPerGroup * colRows;
                    float* dxPtr = pDx + ((long)n * inChannels + g * inPerGroup) * spatialIn;
                    using var wMat = WrapPointer2D(wPtr, inPerGroup, colRows);
                    using var dxMat = WrapPointer2D(dxPtr, inPerGroup, spatialIn);
                    GpuAccelerator.AcceleratedMatMul(wMat, colBuf, dxMat, transposeA: false, transposeB: false, GpuTarget.Auto);
                }

                if (pDw != null && dwTemp != null)
                {
                    float* inPtr = pIn + ((long)n * inChannels + g * inPerGroup) * spatialIn;
                    using var inMat = WrapPointer2D(inPtr, inPerGroup, spatialIn);
                    GpuAccelerator.AcceleratedMatMul(inMat, colBuf, dwTemp, transposeA: false, transposeB: true, GpuTarget.Auto);

                    float* dwDst = pDw + (long)g * inPerGroup * colRows;
                    var dwSpan = dwTemp.AsSpan();
                    for (int i = 0; i < dwSpan.Length; i++) dwDst[i] += dwSpan[i];
                }
            }
        }
    }

    private static Tensor<float> WrapPointer2D(float* ptr, int rows, int cols)
    {
        var shape = new Shape8([rows, cols]);
        var mem = new NativeMemoryBlock<float>(ptr, (long)rows * cols, ownsMemory: false);
        return new Tensor<float>(mem, shape, Strides8.ComputeContiguous(shape), 0, addRef: false);
    }

    private static void AddChannelBias(float* outPtr, float* biasPtr, int channels, int spatial)
    {
        for (int c = 0; c < channels; c++)
        {
            float b = biasPtr[c];
            if (b == 0.0f) continue;
            float* row = outPtr + (long)c * spatial;
            for (int s = 0; s < spatial; s++)
            {
                row[s] += b;
            }
        }
    }
}
