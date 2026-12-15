using System;
using System.Buffers;
using System.Collections.Generic;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Autograd;

/// <summary>
/// Precision mode for <see cref="AmpContext"/> automatic mixed precision.
/// </summary>
public enum AmpDType
{
    Float32 = 0,
    Float16 = 1,
    BFloat16 = 2
}

/// <summary>
/// Thread-local Automatic Mixed Precision (AMP) execution scope.
/// Downcasts compute operands to FP16 (<see cref="Half"/>) or BF16 (<see cref="BFloat16"/>) while retaining FP32 master parameters and autograd flow.
/// </summary>
public sealed class AmpContext : IDisposable
{
    [ThreadStatic]
    private static Stack<AmpContext>? t_stack;

    private bool _disposed;

    public static AmpContext? Current => t_stack is { Count: > 0 } stack ? stack.Peek() : null;

    public AmpDType DType { get; }
    public bool Enabled { get; }

    public AmpContext(AmpDType dtype = AmpDType.Float16, bool enabled = true)
    {
        DType = dtype;
        Enabled = enabled;
        (t_stack ??= new Stack<AmpContext>(4)).Push(this);
    }

    public static Tensor<float> Autocast(Tensor<float> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        var current = Current;
        if (current is not { Enabled: true } || current.DType == AmpDType.Float32)
        {
            return tensor.Clone();
        }
        return tensor.QuantizePrecision(current.DType);
    }

    public static Tensor<float> MatMul(Tensor<float> a, Tensor<float> b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        var current = Current;
        if (current is not { Enabled: true } || current.DType == AmpDType.Float32)
        {
            return TensorOps.MatMul(a, b);
        }

        if (a.Rank == 2 && b.Rank == 2)
        {
            int k = a.Shape[1];
            if (k != b.Shape[0])
                throw new ArgumentException($"Inner dimension mismatch: {k} != {b.Shape[0]}.");

            var output = new Tensor<float>(a.Shape[0], b.Shape[1]);
            if (current.DType == AmpDType.Float16)
            {
                using var aHalf = a.ToHalf();
                using var bHalf = b.ToHalf();
                using var outHalf = new Tensor<Half>(output.Shape);
                Compute.GpuAccelerator.AcceleratedMatMul(aHalf, bHalf, outHalf);
                Compute.GemmKernels.ConvertToFloat32(outHalf.AsSpan(), output.AsSpan());
            }
            else
            {
                using var aBf = a.ToBFloat16();
                using var bBf = b.ToBFloat16();
                using var outBf = new Tensor<BFloat16>(output.Shape);
                Compute.GpuAccelerator.AcceleratedMatMul(aBf, bBf, outBf);
                Compute.GemmKernels.ConvertToFloat32(outBf.AsSpan(), output.AsSpan());
            }

            if (a.RequiresGrad || b.RequiresGrad)
            {
                output.RequiresGrad = true;
                if (AutogradTape.Current is { IsExecutingBackward: false } tape)
                {
                    var aQuant = a.QuantizePrecision(current.DType);
                    var bQuant = b.QuantizePrecision(current.DType);
                    tape.TrackOwned(aQuant);
                    tape.TrackOwned(bQuant);
                    tape.Record(new TapeEntry(AutogradOp.MatMul, output, aQuant, bQuant));
                }
            }
            return output;
        }

        var aCast = a.QuantizePrecision(current.DType);
        var bCast = b.QuantizePrecision(current.DType);
        var activeTape = (a.RequiresGrad || b.RequiresGrad) && AutogradTape.Current is { IsExecutingBackward: false } t ? t : null;
        if (activeTape != null)
        {
            activeTape.TrackOwned(aCast);
            activeTape.TrackOwned(bCast);
            var rawOut = TensorOps.MatMul(aCast, bCast);
            activeTape.TrackOwned(rawOut);
            return rawOut.QuantizePrecision(current.DType);
        }

        using (aCast)
        using (bCast)
        using (var rawOut = TensorOps.MatMul(aCast, bCast))
        {
            return rawOut.QuantizePrecision(current.DType);
        }
    }

    public static Tensor<Half> CastToHalf(Tensor<float> tensor) => tensor.ToHalf();
    public static Tensor<BFloat16> CastToBFloat16(Tensor<float> tensor) => tensor.ToBFloat16();
    public static Tensor<float> CastToFloat32(Tensor<Half> tensor) => tensor.ToFloat32();
    public static Tensor<float> CastToFloat32(Tensor<BFloat16> tensor) => tensor.ToFloat32();

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (t_stack is { Count: > 0 } stack)
        {
            if (ReferenceEquals(stack.Peek(), this))
            {
                stack.Pop();
            }
            else if (stack.Contains(this))
            {
                var remaining = ArrayPool<AmpContext>.Shared.Rent(stack.Count);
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
                    ArrayPool<AmpContext>.Shared.Return(remaining, clearArray: true);
                }
            }
        }
    }
}
