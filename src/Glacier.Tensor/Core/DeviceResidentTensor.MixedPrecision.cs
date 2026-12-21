// <copyright file="DeviceResidentTensor.MixedPrecision.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Core;

using System;
using Glacier.Gpu.Common;
using Glacier.Tensor.Compute;

/// <summary>
/// Native FP16 (<see cref="Half"/>) resident GPU matrix multiplication extensions for <see cref="DeviceResidentTensor{T}"/>.
/// </summary>
public static class DeviceResidentTensorHalfExtensions
{
    /// <summary>
    /// Executes native FP16 matrix multiplication directly on GPU resident memory (<c>Half * Half -> Half</c>).
    /// </summary>
    public static DeviceResidentTensor<Half> MatMul(
        this DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> other,
        DeviceResidentTensor<Half>? destination = null,
        IntPtr stream = default)
    {
        return ExecuteMixedResidentMatMul(
            a,
            other,
            destination,
            stream,
            cudaExec: CudaTensorV2Module.ExecuteResidentHalf,
            hipExec: HipGemmKernel.ExecuteResidentHalf,
            metalExec: MetalGemmKernel.ExecuteResidentHalf);
    }

    /// <summary>
    /// Executes native FP16 matrix multiplication with FP32 output directly on GPU resident memory (<c>Half * Half -> float</c>).
    /// </summary>
    public static DeviceResidentTensor<float> MatMulToFloat32(
        this DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> other,
        DeviceResidentTensor<float>? destination = null,
        IntPtr stream = default)
    {
        return ExecuteMixedResidentMatMul(
            a,
            other,
            destination,
            stream,
            cudaExec: CudaTensorV2Module.ExecuteResidentHalfToFloat,
            hipExec: HipGemmKernel.ExecuteResidentHalfToFloat,
            metalExec: MetalGemmKernel.ExecuteResidentHalfToFloat);
    }

    internal static DeviceResidentTensor<TOut> ExecuteMixedResidentMatMul<TIn, TOut>(
        DeviceResidentTensor<TIn> a,
        DeviceResidentTensor<TIn> other,
        DeviceResidentTensor<TOut>? destination,
        IntPtr stream,
        Func<DeviceResidentTensor<TIn>, DeviceResidentTensor<TIn>, DeviceResidentTensor<TOut>, IntPtr, bool> cudaExec,
        Func<DeviceResidentTensor<TIn>, DeviceResidentTensor<TIn>, DeviceResidentTensor<TOut>, IntPtr, bool> hipExec,
        Func<DeviceResidentTensor<TIn>, DeviceResidentTensor<TIn>, DeviceResidentTensor<TOut>, IntPtr, bool>? metalExec = null)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        ArgumentNullException.ThrowIfNull(a);
        ObjectDisposedException.ThrowIf(a.IsDisposed, a);
        ArgumentNullException.ThrowIfNull(other);
        ObjectDisposedException.ThrowIf(other.IsDisposed, other);

        if (a.Rank != 2 || other.Rank != 2)
            throw new ArgumentException("MatMul requires Rank 2 matrices.");
        if (a.Shape[1] != other.Shape[0])
            throw new ArgumentException($"Inner dimension mismatch: {a.Shape[1]} != {other.Shape[0]}");
        if (!a.IsContiguous || !other.IsContiguous)
            throw new InvalidOperationException("DeviceResidentTensor.MatMul requires contiguous tensors.");
        if (a.BackendKind != other.BackendKind)
            throw new NotSupportedException($"Resident MatMul requires both operands on the same GPU backend (got {a.BackendKind} and {other.BackendKind}).");

        int m = a.Shape[0];
        int n = other.Shape[1];

        bool ownsDest = destination == null;
        if (destination != null)
        {
            ObjectDisposedException.ThrowIf(destination.IsDisposed, destination);
            if (destination.Rank != 2)
                throw new ArgumentException("MatMul destination must be a Rank 2 matrix.", nameof(destination));
            if (destination.Shape[0] != m || destination.Shape[1] != n)
                throw new ArgumentException($"Destination tensor shape [{destination.Shape[0]}, {destination.Shape[1]}] does not match product dimensions [{m}, {n}].", nameof(destination));
            if (!destination.IsContiguous)
                throw new InvalidOperationException("DeviceResidentTensor.MatMul requires a contiguous destination tensor.");
            if (destination.BackendKind != a.BackendKind)
                throw new NotSupportedException($"Resident MatMul destination must reside on the same GPU backend as operands (expected {a.BackendKind}, got {destination.BackendKind}).");
        }
        else
        {
            destination = DeviceResidentTensor<TOut>.AllocateLike(a.Buffer, m, n);
        }

        try
        {
            switch (a.BackendKind)
            {
                case GpuBackendKind.Metal:
                    if (metalExec != null && metalExec(a, other, destination, stream))
                        return destination;
                    break;

                case GpuBackendKind.Cuda:
                    if (cudaExec(a, other, destination, stream))
                        return destination;
                    break;

                case GpuBackendKind.Hip:
                    if (hipExec(a, other, destination, stream))
                        return destination;
                    break;

                case GpuBackendKind.Vulkan:
                case GpuBackendKind.D3D12:
                    if (ExecuteFallbackViaFloat32Resident(a, other, destination, stream))
                        return destination;
                    break;
            }

            throw new InvalidOperationException($"Resident {typeof(TIn).Name}->{typeof(TOut).Name} GPU GEMM execution failed on backend {a.BackendKind}.");
        }
        catch
        {
            if (ownsDest) destination.Dispose();
            throw;
        }
    }

    private static bool ExecuteFallbackViaFloat32Resident<TIn, TOut>(
        DeviceResidentTensor<TIn> a,
        DeviceResidentTensor<TIn> b,
        DeviceResidentTensor<TOut> c,
        IntPtr stream)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        using var aHost = a.ToHost(stream);
        using var bHost = b.ToHost(stream);
        using var aF32 = new Tensor<float>(a.Shape);
        using var bF32 = new Tensor<float>(b.Shape);
        GemmKernels.ConvertToFloat32(aHost.AsSpan(), aF32.AsSpan());
        GemmKernels.ConvertToFloat32(bHost.AsSpan(), bF32.AsSpan());

        using var aDevF32 = DeviceResidentTensor<float>.AllocateLike(a.Buffer, a.Shape.AsSpan());
        using var bDevF32 = DeviceResidentTensor<float>.AllocateLike(b.Buffer, b.Shape.AsSpan());
        aDevF32.CopyFrom(aF32, stream);
        bDevF32.CopyFrom(bF32, stream);

        if (typeof(TOut) == typeof(float))
        {
            var cF32 = (DeviceResidentTensor<float>)(object)c;
            aDevF32.MatMul(bDevF32, cF32, stream);
            return true;
        }

        using var cDevF32 = DeviceResidentTensor<float>.AllocateLike(c.Buffer, c.Shape.AsSpan());
        aDevF32.MatMul(bDevF32, cDevF32, stream);
        using var cHostF32 = cDevF32.ToHost(stream);
        using var cHostOut = new Tensor<TOut>(c.Shape);
        GemmKernels.ConvertFromFloat32(cHostF32.AsSpan(), cHostOut.AsSpan());
        c.CopyFrom(cHostOut, stream);
        return true;
    }
}

/// <summary>
/// Native <see cref="BFloat16"/> resident GPU matrix multiplication extensions for <see cref="DeviceResidentTensor{T}"/>.
/// </summary>
public static class DeviceResidentTensorBFloat16Extensions
{
    /// <summary>
    /// Executes native BF16 matrix multiplication directly on GPU resident memory (<c>BFloat16 * BFloat16 -> BFloat16</c>).
    /// </summary>
    public static DeviceResidentTensor<BFloat16> MatMul(
        this DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> other,
        DeviceResidentTensor<BFloat16>? destination = null,
        IntPtr stream = default)
    {
        return DeviceResidentTensorHalfExtensions.ExecuteMixedResidentMatMul(
            a,
            other,
            destination,
            stream,
            cudaExec: CudaTensorV2Module.ExecuteResidentBFloat16,
            hipExec: HipGemmKernel.ExecuteResidentBFloat16,
            metalExec: MetalGemmKernel.ExecuteResidentBFloat16);
    }

    /// <summary>
    /// Executes native BF16 matrix multiplication with FP32 output directly on GPU resident memory (<c>BFloat16 * BFloat16 -> float</c>).
    /// </summary>
    public static DeviceResidentTensor<float> MatMulToFloat32(
        this DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> other,
        DeviceResidentTensor<float>? destination = null,
        IntPtr stream = default)
    {
        return DeviceResidentTensorHalfExtensions.ExecuteMixedResidentMatMul(
            a,
            other,
            destination,
            stream,
            cudaExec: CudaTensorV2Module.ExecuteResidentBFloat16ToFloat,
            hipExec: HipGemmKernel.ExecuteResidentBFloat16ToFloat,
            metalExec: MetalGemmKernel.ExecuteResidentBFloat16ToFloat);
    }
}
