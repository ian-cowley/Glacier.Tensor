using System;
using System.Collections.Generic;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers;

/// <summary>
/// Elementwise ReLU activation layer (<c>max(0, x)</c>).
/// </summary>
public sealed class ReLU : ILayer
{
    private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();
    public IReadOnlyList<Tensor<float>> Parameters => s_empty;
    public IReadOnlyList<Tensor<float>> Gradients => s_empty;

    public Tensor<float> Forward(Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(input);
        return TensorOps.ReLU(input);
    }

    public void ZeroGrad() { }
    public void Dispose() { }
}

/// <summary>
/// Elementwise tanh-approximated GELU activation layer matching <see cref="TensorOps.GELU"/>.
/// </summary>
public sealed class GELU : ILayer
{
    private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();
    public IReadOnlyList<Tensor<float>> Parameters => s_empty;
    public IReadOnlyList<Tensor<float>> Gradients => s_empty;

    public Tensor<float> Forward(Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(input);
        return TensorOps.GELU(input);
    }

    public void ZeroGrad() { }
    public void Dispose() { }
}

/// <summary>
/// Elementwise SiLU / Swish activation layer (<c>x * sigmoid(x)</c>).
/// </summary>
public sealed class SiLU : ILayer
{
    private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();
    public IReadOnlyList<Tensor<float>> Parameters => s_empty;
    public IReadOnlyList<Tensor<float>> Gradients => s_empty;

    public Tensor<float> Forward(Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(input);
        return TensorOps.SiLU(input);
    }

    public void ZeroGrad() { }
    public void Dispose() { }
}

/// <summary>
/// Elementwise Sigmoid activation layer (<c>1 / (1 + exp(-x))</c>).
/// </summary>
public sealed class Sigmoid : ILayer
{
    private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();
    public IReadOnlyList<Tensor<float>> Parameters => s_empty;
    public IReadOnlyList<Tensor<float>> Gradients => s_empty;

    public Tensor<float> Forward(Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(input);
        return TensorOps.Sigmoid(input);
    }

    public void ZeroGrad() { }
    public void Dispose() { }
}
