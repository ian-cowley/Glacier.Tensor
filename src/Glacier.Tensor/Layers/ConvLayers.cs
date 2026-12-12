using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers;

internal sealed record Conv2DTapeContext(
    int StrideH, int StrideW,
    int PadH, int PadW,
    int DilationH, int DilationW,
    int Groups);

/// <summary>
/// 1D Convolution layer over [N, C_in, L] inputs using im2col + GEMM.
/// </summary>
public sealed class Conv1D : ILayer
{
    private readonly Tensor<float> _weight;
    private readonly Tensor<float>? _bias;
    private readonly List<Tensor<float>> _parameters;
    private readonly List<Tensor<float>> _gradients;
    private bool _disposed;

    public int InChannels { get; }
    public int OutChannels { get; }
    public int KernelSize { get; }
    public int Stride { get; }
    public int Padding { get; }
    public int Dilation { get; }
    public int Groups { get; }
    public bool HasBias => _bias != null;

    public Tensor<float> Weight => _weight;
    public Tensor<float>? Bias => _bias;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public Conv1D(
        int inChannels,
        int outChannels,
        int kernelSize,
        int stride = 1,
        int padding = 0,
        int dilation = 1,
        int groups = 1,
        bool bias = true,
        int? seed = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inChannels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outChannels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        ArgumentOutOfRangeException.ThrowIfNegative(padding);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dilation);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(groups);
        if (inChannels % groups != 0 || outChannels % groups != 0)
            throw new ArgumentException("inChannels and outChannels must be divisible by groups.");

        InChannels = inChannels;
        OutChannels = outChannels;
        KernelSize = kernelSize;
        Stride = stride;
        Padding = padding;
        Dilation = dilation;
        Groups = groups;

        int fanIn = (inChannels / groups) * kernelSize;
        _weight = TensorFloatExtensions.KaimingUniform([outChannels, inChannels / groups, kernelSize], fanIn, seed);
        _weight.RequiresGrad = true;
        _weight.Grad = Tensor<float>.Zeros(_weight.Shape);

        _parameters = new List<Tensor<float>>(2) { _weight };
        _gradients = new List<Tensor<float>>(2) { _weight.Grad };

        if (bias)
        {
            _bias = Tensor<float>.Zeros(outChannels);
            _bias.RequiresGrad = true;
            _bias.Grad = Tensor<float>.Zeros(outChannels);
            _parameters.Add(_bias);
            _gradients.Add(_bias.Grad);
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 3)
            throw new ArgumentException($"Conv1D expects 3D input [N, C, L], got rank {input.Rank}.");
        if (input.Shape[1] != InChannels)
            throw new ArgumentException($"Conv1D expected {InChannels} input channels, got {input.Shape[1]}.");

        int batch = input.Shape[0];
        int inLen = input.Shape[2];
        int outLen = ConvKernels.ComputeConvOutDim(inLen, KernelSize, Stride, Padding, Dilation);

        var output = new Tensor<float>(batch, OutChannels, outLen);

        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var inSrc = inContig ?? input;

        using var in4d = WrapAs4D(inSrc, batch, InChannels, 1, inLen);
        using var w4d = WrapAs4D(_weight, OutChannels, InChannels / Groups, 1, KernelSize);
        using var out4d = WrapAs4D(output, batch, OutChannels, 1, outLen);

        ConvKernels.Conv2DForward(in4d, w4d, _bias, out4d, 1, Stride, 0, Padding, 1, Dilation, Groups);

        output.RequiresGrad = input.RequiresGrad || _weight.RequiresGrad || (_bias?.RequiresGrad == true);
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Conv1D, output, input, _weight, 0f, _bias,
                Stride, Padding, Dilation, new Conv2DTapeContext(1, Stride, 0, Padding, 1, Dilation, Groups)));
        }
        return output;
    }

    internal static void Backward(
        Tensor<float> dY,
        Tensor<float> input,
        Tensor<float> weight,
        Tensor<float>? bias,
        Conv2DTapeContext ctx,
        Tensor<float>? dInput,
        Tensor<float>? dWeight,
        Tensor<float>? dBias)
    {
        int batch = input.Shape[0];
        int inC = input.Shape[1];
        int inL = input.Shape[2];
        int outC = weight.Shape[0];
        int inPerG = weight.Shape[1];
        int k = weight.Shape[2];
        int outL = dY.Shape[2];

        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var dySrc = dyContig ?? dY;
        var inSrc = inContig ?? input;

        using var dy4d = WrapAs4D(dySrc, batch, outC, 1, outL);
        using var in4d = WrapAs4D(inSrc, batch, inC, 1, inL);
        using var w4d = WrapAs4D(weight, outC, inPerG, 1, k);
        using var dx4d = dInput != null ? WrapAs4D(dInput, batch, inC, 1, inL) : null;
        using var dw4d = dWeight != null ? WrapAs4D(dWeight, outC, inPerG, 1, k) : null;

        ConvKernels.Conv2DBackward(dy4d, in4d, w4d, dx4d, dw4d, dBias,
            ctx.StrideH, ctx.StrideW, ctx.PadH, ctx.PadW, ctx.DilationH, ctx.DilationW, ctx.Groups);
    }

    private static Tensor<float> WrapAs4D(Tensor<float> t, int d0, int d1, int d2, int d3)
    {
        var shape = new Shape8([d0, d1, d2, d3]);
        return new Tensor<float>(t.MemoryBlock, shape, Strides8.ComputeContiguous(shape), t.ElementOffset, addRef: true);
    }

    public void ZeroGrad()
    {
        _weight.Grad?.Fill(0.0f);
        _bias?.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight.Dispose();
            _bias?.Dispose();
        }
    }
}

/// <summary>
/// 2D Convolution layer over [N, C_in, H, W] inputs implemented via im2col + GEMM.
/// </summary>
public sealed class Conv2D : ILayer
{
    private readonly Tensor<float> _weight;
    private readonly Tensor<float>? _bias;
    private readonly List<Tensor<float>> _parameters;
    private readonly List<Tensor<float>> _gradients;
    private bool _disposed;

    public int InChannels { get; }
    public int OutChannels { get; }
    public int KernelH { get; }
    public int KernelW { get; }
    public int StrideH { get; }
    public int StrideW { get; }
    public int PaddingH { get; }
    public int PaddingW { get; }
    public int DilationH { get; }
    public int DilationW { get; }
    public int Groups { get; }
    public bool HasBias => _bias != null;

    public Tensor<float> Weight => _weight;
    public Tensor<float>? Bias => _bias;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public Conv2D(
        int inChannels,
        int outChannels,
        int kernelSize,
        int stride = 1,
        int padding = 0,
        int dilation = 1,
        int groups = 1,
        bool bias = true,
        int? seed = null)
        : this(inChannels, outChannels, (kernelSize, kernelSize), (stride, stride), (padding, padding), (dilation, dilation), groups, bias, seed)
    {
    }

    public Conv2D(
        int inChannels,
        int outChannels,
        (int Height, int Width) kernelSize,
        (int Height, int Width)? stride = null,
        (int Height, int Width)? padding = null,
        (int Height, int Width)? dilation = null,
        int groups = 1,
        bool bias = true,
        int? seed = null)
    {
        var st = stride ?? (1, 1);
        var pd = padding ?? (0, 0);
        var dl = dilation ?? (1, 1);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inChannels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outChannels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Width);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Height);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dl.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dl.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(groups);
        if (inChannels % groups != 0 || outChannels % groups != 0)
            throw new ArgumentException("inChannels and outChannels must be divisible by groups.");

        InChannels = inChannels;
        OutChannels = outChannels;
        KernelH = kernelSize.Height;
        KernelW = kernelSize.Width;
        StrideH = st.Height;
        StrideW = st.Width;
        PaddingH = pd.Height;
        PaddingW = pd.Width;
        DilationH = dl.Height;
        DilationW = dl.Width;
        Groups = groups;

        int fanIn = (inChannels / groups) * KernelH * KernelW;
        _weight = TensorFloatExtensions.KaimingUniform([outChannels, inChannels / groups, KernelH, KernelW], fanIn, seed);
        _weight.RequiresGrad = true;
        _weight.Grad = Tensor<float>.Zeros(_weight.Shape);

        _parameters = new List<Tensor<float>>(2) { _weight };
        _gradients = new List<Tensor<float>>(2) { _weight.Grad };

        if (bias)
        {
            _bias = Tensor<float>.Zeros(outChannels);
            _bias.RequiresGrad = true;
            _bias.Grad = Tensor<float>.Zeros(outChannels);
            _parameters.Add(_bias);
            _gradients.Add(_bias.Grad);
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 4)
            throw new ArgumentException($"Conv2D expects 4D input [N, C, H, W], got rank {input.Rank}.");
        if (input.Shape[1] != InChannels)
            throw new ArgumentException($"Conv2D expected {InChannels} input channels, got {input.Shape[1]}.");

        int batch = input.Shape[0];
        int outH = ConvKernels.ComputeConvOutDim(input.Shape[2], KernelH, StrideH, PaddingH, DilationH);
        int outW = ConvKernels.ComputeConvOutDim(input.Shape[3], KernelW, StrideW, PaddingW, DilationW);

        var output = new Tensor<float>(batch, OutChannels, outH, outW);
        ConvKernels.Conv2DForward(input, _weight, _bias, output, StrideH, StrideW, PaddingH, PaddingW, DilationH, DilationW, Groups);

        output.RequiresGrad = input.RequiresGrad || _weight.RequiresGrad || (_bias?.RequiresGrad == true);
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.Conv2D, output, input, _weight, 0f, _bias,
                0, 0, 0, new Conv2DTapeContext(StrideH, StrideW, PaddingH, PaddingW, DilationH, DilationW, Groups)));
        }
        return output;
    }

    public void ZeroGrad()
    {
        _weight.Grad?.Fill(0.0f);
        _bias?.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight.Dispose();
            _bias?.Dispose();
        }
    }
}

/// <summary>
/// Depthwise separable 2D convolution (<c>groups == inChannels</c>).
/// </summary>
public sealed class DepthwiseConv2D : ILayer
{
    private readonly Conv2D _inner;

    public int InChannels => _inner.InChannels;
    public int OutChannels => _inner.OutChannels;
    public int DepthMultiplier { get; }
    public int KernelH => _inner.KernelH;
    public int KernelW => _inner.KernelW;
    public int StrideH => _inner.StrideH;
    public int StrideW => _inner.StrideW;
    public int PaddingH => _inner.PaddingH;
    public int PaddingW => _inner.PaddingW;
    public int DilationH => _inner.DilationH;
    public int DilationW => _inner.DilationW;

    public Tensor<float> Weight => _inner.Weight;
    public Tensor<float>? Bias => _inner.Bias;
    public IReadOnlyList<Tensor<float>> Parameters => _inner.Parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _inner.Gradients;

    public DepthwiseConv2D(
        int inChannels,
        int kernelSize,
        int depthMultiplier = 1,
        int stride = 1,
        int padding = 0,
        int dilation = 1,
        bool bias = true,
        int? seed = null)
        : this(inChannels, (kernelSize, kernelSize), depthMultiplier, (stride, stride), (padding, padding), (dilation, dilation), bias, seed)
    {
    }

    public DepthwiseConv2D(
        int inChannels,
        (int Height, int Width) kernelSize,
        int depthMultiplier = 1,
        (int Height, int Width)? stride = null,
        (int Height, int Width)? padding = null,
        (int Height, int Width)? dilation = null,
        bool bias = true,
        int? seed = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(depthMultiplier);
        DepthMultiplier = depthMultiplier;
        _inner = new Conv2D(
            inChannels,
            inChannels * depthMultiplier,
            kernelSize,
            stride,
            padding,
            dilation,
            groups: inChannels,
            bias: bias,
            seed: seed);
    }

    public Tensor<float> Forward(Tensor<float> input) => _inner.Forward(input);
    public void ZeroGrad() => _inner.ZeroGrad();
    public void Dispose() => _inner.Dispose();
}

/// <summary>
/// 2D Transposed Convolution (fractionally-strided convolution / deconvolution) over [N, C_in, H, W].
/// </summary>
public sealed class ConvTranspose2D : ILayer
{
    private readonly Tensor<float> _weight;
    private readonly Tensor<float>? _bias;
    private readonly List<Tensor<float>> _parameters;
    private readonly List<Tensor<float>> _gradients;
    private bool _disposed;

    public int InChannels { get; }
    public int OutChannels { get; }
    public int KernelH { get; }
    public int KernelW { get; }
    public int StrideH { get; }
    public int StrideW { get; }
    public int PaddingH { get; }
    public int PaddingW { get; }
    public int OutputPaddingH { get; }
    public int OutputPaddingW { get; }
    public int DilationH { get; }
    public int DilationW { get; }
    public int Groups { get; }
    public bool HasBias => _bias != null;

    public Tensor<float> Weight => _weight;
    public Tensor<float>? Bias => _bias;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public ConvTranspose2D(
        int inChannels,
        int outChannels,
        int kernelSize,
        int stride = 1,
        int padding = 0,
        int outputPadding = 0,
        int dilation = 1,
        int groups = 1,
        bool bias = true,
        int? seed = null)
        : this(inChannels, outChannels, (kernelSize, kernelSize), (stride, stride), (padding, padding), (outputPadding, outputPadding), (dilation, dilation), groups, bias, seed)
    {
    }

    public ConvTranspose2D(
        int inChannels,
        int outChannels,
        (int Height, int Width) kernelSize,
        (int Height, int Width)? stride = null,
        (int Height, int Width)? padding = null,
        (int Height, int Width)? outputPadding = null,
        (int Height, int Width)? dilation = null,
        int groups = 1,
        bool bias = true,
        int? seed = null)
    {
        var st = stride ?? (1, 1);
        var pd = padding ?? (0, 0);
        var op = outputPadding ?? (0, 0);
        var dl = dilation ?? (1, 1);

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inChannels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outChannels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kernelSize.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(st.Width);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Height);
        ArgumentOutOfRangeException.ThrowIfNegative(pd.Width);
        ArgumentOutOfRangeException.ThrowIfNegative(op.Height);
        ArgumentOutOfRangeException.ThrowIfNegative(op.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dl.Height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dl.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(groups);
        if (inChannels % groups != 0 || outChannels % groups != 0)
            throw new ArgumentException("inChannels and outChannels must be divisible by groups.");
        if (op.Height >= Math.Max(st.Height, dl.Height) || op.Width >= Math.Max(st.Width, dl.Width))
            throw new ArgumentException("outputPadding must be smaller than max(stride, dilation).");

        InChannels = inChannels;
        OutChannels = outChannels;
        KernelH = kernelSize.Height;
        KernelW = kernelSize.Width;
        StrideH = st.Height;
        StrideW = st.Width;
        PaddingH = pd.Height;
        PaddingW = pd.Width;
        OutputPaddingH = op.Height;
        OutputPaddingW = op.Width;
        DilationH = dl.Height;
        DilationW = dl.Width;
        Groups = groups;

        int fanIn = (outChannels / groups) * KernelH * KernelW;
        _weight = TensorFloatExtensions.KaimingUniform([inChannels, outChannels / groups, KernelH, KernelW], fanIn, seed);
        _weight.RequiresGrad = true;
        _weight.Grad = Tensor<float>.Zeros(_weight.Shape);

        _parameters = new List<Tensor<float>>(2) { _weight };
        _gradients = new List<Tensor<float>>(2) { _weight.Grad };

        if (bias)
        {
            _bias = Tensor<float>.Zeros(outChannels);
            _bias.RequiresGrad = true;
            _bias.Grad = Tensor<float>.Zeros(outChannels);
            _parameters.Add(_bias);
            _gradients.Add(_bias.Grad);
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 4)
            throw new ArgumentException($"ConvTranspose2D expects 4D input [N, C, H, W], got rank {input.Rank}.");
        if (input.Shape[1] != InChannels)
            throw new ArgumentException($"ConvTranspose2D expected {InChannels} input channels, got {input.Shape[1]}.");

        int batch = input.Shape[0];
        int outH = ConvKernels.ComputeConvTransposeOutDim(input.Shape[2], KernelH, StrideH, PaddingH, OutputPaddingH, DilationH);
        int outW = ConvKernels.ComputeConvTransposeOutDim(input.Shape[3], KernelW, StrideW, PaddingW, OutputPaddingW, DilationW);

        var output = new Tensor<float>(batch, OutChannels, outH, outW);
        ConvKernels.ConvTranspose2DForward(input, _weight, _bias, output, StrideH, StrideW, PaddingH, PaddingW, DilationH, DilationW, Groups);

        output.RequiresGrad = input.RequiresGrad || _weight.RequiresGrad || (_bias?.RequiresGrad == true);
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.Record(new TapeEntry(AutogradOp.ConvTranspose2D, output, input, _weight, 0f, _bias,
                0, 0, 0, new Conv2DTapeContext(StrideH, StrideW, PaddingH, PaddingW, DilationH, DilationW, Groups)));
        }
        return output;
    }

    public void ZeroGrad()
    {
        _weight.Grad?.Fill(0.0f);
        _bias?.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight.Dispose();
            _bias?.Dispose();
        }
    }
}
