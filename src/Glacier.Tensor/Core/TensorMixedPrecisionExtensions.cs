using System;
using System.Runtime.CompilerServices;
using Glacier.Tensor.Autograd;

namespace Glacier.Tensor.Core;

/// <summary>
/// Mixed-precision casting helpers for FP32, FP16 (<see cref="Half"/>), and BF16 (<see cref="BFloat16"/>) tensors.
/// </summary>
public static class TensorMixedPrecisionExtensions
{
    public static Tensor<Half> ToHalf(this Tensor<float> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        var result = new Tensor<Half>(tensor.Shape);
        using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
        var src = (contig ?? tensor).AsSpan();
        var dst = result.AsSpan();
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (Half)src[i];
        }
        return result;
    }

    public static Tensor<float> ToFloat32(this Tensor<Half> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        var result = new Tensor<float>(tensor.Shape);
        using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
        var src = (contig ?? tensor).AsSpan();
        var dst = result.AsSpan();
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (float)src[i];
        }
        return result;
    }

    public static Tensor<BFloat16> ToBFloat16(this Tensor<float> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        var result = new Tensor<BFloat16>(tensor.Shape);
        using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
        var src = (contig ?? tensor).AsSpan();
        var dst = result.AsSpan();
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = BFloat16.FromSingle(src[i]);
        }
        return result;
    }

    public static Tensor<float> ToFloat32(this Tensor<BFloat16> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        var result = new Tensor<float>(tensor.Shape);
        using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
        var src = (contig ?? tensor).AsSpan();
        var dst = result.AsSpan();
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = src[i].ToSingle();
        }
        return result;
    }

    /// <summary>
    /// Quantizes a float32 tensor through FP16 or BF16 precision and back to float32,
    /// preserving autograd connectivity via straight-through estimation on the active <see cref="AutogradTape"/>.
    /// </summary>
    public static Tensor<float> QuantizePrecision(this Tensor<float> tensor, AmpDType dtype)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (dtype == AmpDType.Float32)
        {
            return tensor.Clone();
        }

        var result = new Tensor<float>(tensor.Shape);
        using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
        var src = (contig ?? tensor).AsSpan();
        var dst = result.AsSpan();

        if (dtype == AmpDType.Float16)
        {
            for (int i = 0; i < src.Length; i++)
            {
                dst[i] = (float)(Half)src[i];
            }
        }
        else
        {
            for (int i = 0; i < src.Length; i++)
            {
                dst[i] = BFloat16.FromSingle(src[i]).ToSingle();
            }
        }

        if (tensor.RequiresGrad)
        {
            result.RequiresGrad = true;
            if (AutogradTape.Current is { IsExecutingBackward: false } tape)
            {
                tape.Record(new TapeEntry(AutogradOp.Contiguous, result, tensor));
            }
        }

        return result;
    }
}
