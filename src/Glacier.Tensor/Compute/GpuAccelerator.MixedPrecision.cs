// <copyright file="GpuAccelerator.MixedPrecision.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.Runtime.CompilerServices;
using Glacier.Gpu.Drivers;
using Glacier.Tensor.Core;

public static unsafe partial class GpuAccelerator
{
    /// <summary>
    /// Executes fused FlashAttention-style tiled scaled dot-product attention on the selected hardware target.
    /// </summary>
    public static void ExecuteFlashAttention(
        Tensor<float> query,
        Tensor<float> key,
        Tensor<float> value,
        Tensor<float> output,
        Tensor<float>? attnMask = null,
        bool isCausal = false,
        float? scale = null,
        GpuTarget target = GpuTarget.Auto)
    {
        FlashAttentionKernels.Forward(query, key, value, output, attnMask, isCausal, scale, logSumExpOut: null, target);
    }

    /// <summary>
    /// Executes native FP16 (<see cref="Half"/>) GEMM (<c>op(A) * op(B) = C</c>) with FP32 accumulation on the selected hardware target.
    /// </summary>
    public static void AcceleratedMatMul(
        Tensor<Half> a,
        Tensor<Half> b,
        Tensor<Half> c,
        bool transposeA = false,
        bool transposeB = false,
        GpuTarget target = GpuTarget.Auto)
    {
        ValidateMixedMatMulOperands(a, b, c, transposeA, transposeB, out int m, out int k, out int n);
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.AsSpan().Clear();
            return;
        }

        ExecuteMixedMatMulDispatch(a, b, c, transposeA, transposeB, target, m, k, n);
    }

    /// <summary>
    /// Executes native FP16 (<see cref="Half"/>) GEMM (<c>op(A) * op(B) = C</c>) outputting FP32 (<see cref="float"/>).
    /// </summary>
    public static void AcceleratedMatMul(
        Tensor<Half> a,
        Tensor<Half> b,
        Tensor<float> c,
        bool transposeA = false,
        bool transposeB = false,
        GpuTarget target = GpuTarget.Auto)
    {
        ValidateMixedMatMulOperands(a, b, c, transposeA, transposeB, out int m, out int k, out int n);
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.Fill(0.0f);
            return;
        }

        ExecuteMixedMatMulDispatch(a, b, c, transposeA, transposeB, target, m, k, n);
    }

    /// <summary>
    /// Executes native <see cref="BFloat16"/> GEMM (<c>op(A) * op(B) = C</c>) with FP32 accumulation on the selected hardware target.
    /// </summary>
    public static void AcceleratedMatMul(
        Tensor<BFloat16> a,
        Tensor<BFloat16> b,
        Tensor<BFloat16> c,
        bool transposeA = false,
        bool transposeB = false,
        GpuTarget target = GpuTarget.Auto)
    {
        ValidateMixedMatMulOperands(a, b, c, transposeA, transposeB, out int m, out int k, out int n);
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.AsSpan().Clear();
            return;
        }

        ExecuteMixedMatMulDispatch(a, b, c, transposeA, transposeB, target, m, k, n);
    }

    /// <summary>
    /// Executes native <see cref="BFloat16"/> GEMM (<c>op(A) * op(B) = C</c>) outputting FP32 (<see cref="float"/>).
    /// </summary>
    public static void AcceleratedMatMul(
        Tensor<BFloat16> a,
        Tensor<BFloat16> b,
        Tensor<float> c,
        bool transposeA = false,
        bool transposeB = false,
        GpuTarget target = GpuTarget.Auto)
    {
        ValidateMixedMatMulOperands(a, b, c, transposeA, transposeB, out int m, out int k, out int n);
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.Fill(0.0f);
            return;
        }

        ExecuteMixedMatMulDispatch(a, b, c, transposeA, transposeB, target, m, k, n);
    }

    private static void ExecuteMixedMatMulDispatch<TIn, TOut>(
        Tensor<TIn> a,
        Tensor<TIn> b,
        Tensor<TOut> c,
        bool transposeA,
        bool transposeB,
        GpuTarget target,
        int m,
        int k,
        int n)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        switch (target)
        {
            case GpuTarget.Cpu:
                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;

            case GpuTarget.Nvidia:
                if (EnsureNvidiaInitialized() && CudaTensorV2Module.ExecuteHostGemm(a, b, c, transposeA, transposeB, preferTensorCore: false))
                    return;
                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;

            case GpuTarget.NvidiaTensorCore:
                if (!transposeA && !transposeB &&
                    typeof(TIn) == typeof(Half) && typeof(TOut) == typeof(float) &&
                    ExecuteNvidiaTensorCoreGemm((Tensor<Half>)(object)a, (Tensor<Half>)(object)b, (Tensor<float>)(object)c))
                {
                    return;
                }
                if (MetalGemmKernel.IsSupported && MetalGemmKernel.Execute(a, b, c, transposeA, transposeB))
                    return;

                if (EnsureNvidiaInitialized() && CudaTensorV2Module.ExecuteHostGemm(a, b, c, transposeA, transposeB, preferTensorCore: true))
                    return;
                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;

            case GpuTarget.Amd:
                if (HipGemmKernel.IsSupported && HipGemmKernel.Execute(a, b, c, transposeA, transposeB))
                    return;
                if (ExecuteFp32StagedMixedMatMul(a, b, c, transposeA, transposeB, GpuTarget.Amd))
                    return;
                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;

            case GpuTarget.Metal:
                if (MetalGemmKernel.IsSupported && MetalGemmKernel.Execute(a, b, c, transposeA, transposeB))
                    return;
                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;

            case GpuTarget.Direct3D12:
            case GpuTarget.Vulkan:
                if (ExecuteFp32StagedMixedMatMul(a, b, c, transposeA, transposeB, target))
                    return;
                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;

            case GpuTarget.Auto:
            default:
                long flops = 2L * m * n * k;
                if (flops < 2_000_000L || (m <= 128 && n <= 128 && k <= 128))
                {
                    DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                    return;
                }

                if (MetalGemmKernel.IsSupported && MetalGemmKernel.Execute(a, b, c, transposeA, transposeB))
                    return;

                if (EnsureNvidiaInitialized() && CudaTensorV2Module.ExecuteHostGemm(a, b, c, transposeA, transposeB, preferTensorCore: true))
                    return;

                if (HipGemmKernel.IsSupported && HipGemmKernel.Execute(a, b, c, transposeA, transposeB))
                    return;

                if (ExecuteFp32StagedMixedMatMul(a, b, c, transposeA, transposeB, GpuTarget.Auto))
                    return;

                DispatchCpuMixedMatMul(a, b, c, transposeA, transposeB);
                return;
        }
    }

    private static bool ExecuteFp32StagedMixedMatMul<TIn, TOut>(
        Tensor<TIn> a,
        Tensor<TIn> b,
        Tensor<TOut> c,
        bool transposeA,
        bool transposeB,
        GpuTarget target)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        if (target == GpuTarget.Direct3D12 && !D3D12GemmKernel.IsSupported) return false;
        if (target == GpuTarget.Vulkan && !VulkanGemmKernel.IsSupported) return false;
        if (target == GpuTarget.Amd && !HasAmdGpu) return false;

        using var aContig = (a.IsContiguous && a.ElementOffset == 0) ? null : a.Contiguous();
        using var bContig = (b.IsContiguous && b.ElementOffset == 0) ? null : b.Contiguous();
        var aSrc = aContig ?? a;
        var bSrc = bContig ?? b;

        using var aF32 = new Tensor<float>(aSrc.Shape);
        using var bF32 = new Tensor<float>(bSrc.Shape);
        using var cF32 = typeof(TOut) == typeof(float) ? null : new Tensor<float>(c.Shape);

        GemmKernels.ConvertToFloat32(aSrc.AsSpan(), aF32.AsSpan());
        GemmKernels.ConvertToFloat32(bSrc.AsSpan(), bF32.AsSpan());
        var cTarget = cF32 ?? (Tensor<float>)(object)c;

        AcceleratedMatMul(aF32, bF32, cTarget, transposeA, transposeB, target);

        if (cF32 != null)
        {
            if (c.IsContiguous && c.ElementOffset == 0)
            {
                GemmKernels.ConvertFromFloat32(cF32.AsSpan(), c.AsSpan());
            }
            else
            {
                using var cContig = new Tensor<TOut>(c.Shape);
                GemmKernels.ConvertFromFloat32(cF32.AsSpan(), cContig.AsSpan());
                Tensor<TOut>.CopyElements(cContig, c);
            }
        }
        return true;
    }

    private static void DispatchCpuMixedMatMul<TIn, TOut>(
        Tensor<TIn> a,
        Tensor<TIn> b,
        Tensor<TOut> c,
        bool transposeA,
        bool transposeB)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        if (typeof(TIn) == typeof(Half) && typeof(TOut) == typeof(Half))
        {
            GemmKernels.MatMul((Tensor<Half>)(object)a, (Tensor<Half>)(object)b, (Tensor<Half>)(object)c, transposeA, transposeB);
        }
        else if (typeof(TIn) == typeof(Half) && typeof(TOut) == typeof(float))
        {
            GemmKernels.MatMul((Tensor<Half>)(object)a, (Tensor<Half>)(object)b, (Tensor<float>)(object)c, transposeA, transposeB);
        }
        else if (typeof(TIn) == typeof(BFloat16) && typeof(TOut) == typeof(BFloat16))
        {
            GemmKernels.MatMul((Tensor<BFloat16>)(object)a, (Tensor<BFloat16>)(object)b, (Tensor<BFloat16>)(object)c, transposeA, transposeB);
        }
        else if (typeof(TIn) == typeof(BFloat16) && typeof(TOut) == typeof(float))
        {
            GemmKernels.MatMul((Tensor<BFloat16>)(object)a, (Tensor<BFloat16>)(object)b, (Tensor<float>)(object)c, transposeA, transposeB);
        }
    }

    private static void ValidateMixedMatMulOperands<TIn, TOut>(
        Tensor<TIn> a,
        Tensor<TIn> b,
        Tensor<TOut> c,
        bool transposeA,
        bool transposeB,
        out int m,
        out int k,
        out int n)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);

        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            throw new ArgumentException("Inputs must be 2D matrices.");

        m = transposeA ? a.Shape[1] : a.Shape[0];
        k = transposeA ? a.Shape[0] : a.Shape[1];
        int kb = transposeB ? b.Shape[1] : b.Shape[0];
        n = transposeB ? b.Shape[0] : b.Shape[1];

        if (k != kb)
            throw new ArgumentException($"Inner matrix dimensions mismatch: op(A) is [{m},{k}], op(B) is [{kb},{n}].");
        if (c.Shape[0] != m || c.Shape[1] != n)
            throw new ArgumentException($"Result tensor shape [{c.Shape[0]}, {c.Shape[1]}] does not match product dimensions [{m}, {n}].");
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static bool ExecuteNvidiaTensorCoreGemmHalfResident(
        IntPtr devA,
        IntPtr devB,
        IntPtr devC,
        int m,
        int n,
        int k,
        IntPtr stream = default)
    {
        if (m < 0 || n < 0 || k < 0) return false;
        if (m == 0 || n == 0 || k == 0) return true;
        if (!EnsureNvidiaInitialized() || s_cuTensorCoreFp16Fn == IntPtr.Zero) return false;
        if (devA == IntPtr.Zero || devB == IntPtr.Zero || devC == IntPtr.Zero) return false;

        CuDriver.CtxSetCurrent(s_cuContext);
        IntPtr actualStream = stream;
        CudaExecutionContext? rented = null;
        if (actualStream == IntPtr.Zero)
        {
            try
            {
                rented = CudaExecutionContext.Rent();
                actualStream = rented.Stream;
            }
            catch
            {
                return false;
            }
        }

        try
        {
            void** kParams = stackalloc void*[6];
            kParams[0] = &devA;
            kParams[1] = &devB;
            kParams[2] = &devC;
            kParams[3] = &m;
            kParams[4] = &n;
            kParams[5] = &k;

            uint gX = (uint)(((long)m + 15L) / 16L);
            uint gY = (uint)(((long)n + 15L) / 16L);
            int res = CuDriver.LaunchKernel(s_cuTensorCoreFp16Fn, gX, gY, 1u, 32u, 1u, 1u, 0u, actualStream, (IntPtr)kParams, IntPtr.Zero);
            if (res != 0) return false;

            if (stream == IntPtr.Zero)
            {
                CuDriver.Check(CuDriver.StreamSynchronize(actualStream), "cuStreamSynchronize");
            }
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (rented != null) CudaExecutionContext.Return(rented);
        }
    }
}
