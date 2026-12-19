// <copyright file="HipGemmKernel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Core;

/// <summary>
/// Bare-metal AMD ROCm / HIP compute kernels backed by an embedded multi-architecture Code Object V5 (<c>.hsaco</c>) bundle.
/// Supports Wave32 (RDNA 2/3/3.5/4, including Radeon 890M <c>gfx1150</c>) and Wave64 (CDNA <c>gfx90a/942/950</c>)
/// for FP32, FP16 (<see cref="Half"/>), and BF16 (<see cref="BFloat16"/>) GEMM as well as FlashAttention-style tiled attention.
/// </summary>
internal static unsafe class HipGemmKernel
{
    private const string EmbeddedHsacoSuffix = "glacier_tensor_kernels.hsaco";

    private static readonly Lock s_lock = new();
    private static volatile bool s_initialized;
    private static bool s_available;
    private static AmdRdnaEngine? s_engine;
    private static IntPtr s_module;
    private static IntPtr s_fnGemmFp32;
    private static IntPtr s_fnGemmFp16F16;
    private static IntPtr s_fnGemmFp16F32;
    private static IntPtr s_fnGemmBf16Bf16;
    private static IntPtr s_fnGemmBf16F32;
    private static IntPtr s_fnFlashAttentionF32;

    static HipGemmKernel()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Cleanup();
    }

    public static bool IsSupported => EnsureInitialized();
    public static string DeviceName => EnsureInitialized() && s_engine != null ? s_engine.DeviceInfo.DeviceName : string.Empty;
    internal static AmdRdnaEngine? Engine => EnsureInitialized() ? s_engine : null;

    private static void Cleanup()
    {
        lock (s_lock)
        {
            if (s_engine != null && s_module != IntPtr.Zero)
            {
                try { s_engine.UnloadModule(s_module); }
                catch (Exception ex) { _ = ex; }
                s_module = IntPtr.Zero;
            }
            s_fnGemmFp32 = IntPtr.Zero;
            s_fnGemmFp16F16 = IntPtr.Zero;
            s_fnGemmFp16F32 = IntPtr.Zero;
            s_fnGemmBf16Bf16 = IntPtr.Zero;
            s_fnGemmBf16F32 = IntPtr.Zero;
            s_fnFlashAttentionF32 = IntPtr.Zero;

            if (s_engine != null)
            {
                try { s_engine.Dispose(); }
                catch (Exception ex) { _ = ex; }
                s_engine = null;
            }
            s_available = false;
            s_initialized = false;
        }
    }

    internal static bool EnsureInitialized()
    {
        if (s_initialized) return s_available;
        lock (s_lock)
        {
            if (s_initialized) return s_available;
            try
            {
                if (!HipDriver.IsAvailable())
                {
                    s_available = false;
                    s_initialized = true;
                    return false;
                }

                s_available = InitializeCore();
            }
            catch
            {
                CleanupHandlesLocked();
                s_available = false;
            }
            finally
            {
                s_initialized = true;
            }
            return s_available;
        }
    }

    private static void CleanupHandlesLocked()
    {
        if (s_engine != null && s_module != IntPtr.Zero)
        {
            try { s_engine.UnloadModule(s_module); }
            catch (Exception ex) { _ = ex; }
            s_module = IntPtr.Zero;
        }
        if (s_engine != null)
        {
            try { s_engine.Dispose(); }
            catch (Exception ex) { _ = ex; }
            s_engine = null;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool InitializeCore()
    {
        var engine = new AmdRdnaEngine();
        engine.Initialize();
        byte[]? hsaco = LoadEmbeddedHsaco();
        if (hsaco is null || hsaco.Length == 0)
        {
            engine.Dispose();
            return false;
        }

        IntPtr mod = engine.LoadModuleForCurrentArch(hsaco);
        if (mod == IntPtr.Zero)
        {
            engine.Dispose();
            return false;
        }

        s_engine = engine;
        s_module = mod;
        s_fnGemmFp32 = engine.GetFunction(mod, "gemm_fp32");
        s_fnGemmFp16F16 = engine.GetFunction(mod, "gemm_fp16_f16");
        s_fnGemmFp16F32 = engine.GetFunction(mod, "gemm_fp16_f32");
        s_fnGemmBf16Bf16 = engine.GetFunction(mod, "gemm_bf16_bf16");
        s_fnGemmBf16F32 = engine.GetFunction(mod, "gemm_bf16_f32");
        s_fnFlashAttentionF32 = engine.GetFunction(mod, "flash_attention_fwd_f32");

        return s_fnGemmFp32 != IntPtr.Zero;
    }

    private static byte[]? LoadEmbeddedHsaco()
    {
        var asm = typeof(HipGemmKernel).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(EmbeddedHsacoSuffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) return null;
                byte[] bytes = new byte[stream.Length];
                stream.ReadExactly(bytes);
                return bytes;
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", EmbeddedHsacoSuffix);
        return File.Exists(diskPath) ? File.ReadAllBytes(diskPath) : null;
    }

    public static bool ExecuteResident(
        DeviceResidentTensor<float> a,
        DeviceResidentTensor<float> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
    {
        return ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false, stream);
    }

    public static bool ExecuteResidentHalf(
        DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> b,
        DeviceResidentTensor<Half> c,
        IntPtr stream = default)
    {
        return ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false, stream);
    }

    public static bool ExecuteResidentHalfToFloat(
        DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
    {
        return ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false, stream);
    }

    public static bool ExecuteResidentBFloat16(
        DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> b,
        DeviceResidentTensor<BFloat16> c,
        IntPtr stream = default)
    {
        return ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false, stream);
    }

    public static bool ExecuteResidentBFloat16ToFloat(
        DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
    {
        return ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false, stream);
    }

    private static bool ExecuteResidentGemmTyped<TA, TB, TC>(
        DeviceResidentTensor<TA> a,
        DeviceResidentTensor<TB> b,
        DeviceResidentTensor<TC> c,
        bool transposeA,
        bool transposeB,
        IntPtr stream)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (!EnsureInitialized() || s_engine == null)
            return false;

        IntPtr fn = ResolveHostGemmFunction<TA, TB, TC>();
        if (fn == IntPtr.Zero)
            return false;

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int n = transposeB ? b.Shape[0] : b.Shape[1];
        if (m == 0 || k == 0 || n == 0)
            return true;

        IntPtr devA = a.DevicePointer;
        IntPtr devB = b.DevicePointer;
        IntPtr devC = c.DevicePointer;
        if (devA == IntPtr.Zero || devB == IntPtr.Zero || devC == IntPtr.Zero)
            return false;

        return LaunchGemmKernel(fn, devA, devB, devC, (uint)m, (uint)n, (uint)k, transposeA, transposeB, stream);
    }

    public static bool Execute<TA, TB, TC>(
        Tensor<TA> a,
        Tensor<TB> b,
        Tensor<TC> c,
        bool transposeA,
        bool transposeB)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (!EnsureInitialized() || s_engine == null)
            return false;

        IntPtr fn = ResolveHostGemmFunction<TA, TB, TC>();
        if (fn == IntPtr.Zero)
            return false;

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int n = transposeB ? b.Shape[0] : b.Shape[1];
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.AsSpan().Clear();
            return true;
        }

        Tensor<TA>? aContig = (a.IsContiguous && a.ElementOffset == 0) ? null : a.Contiguous();
        Tensor<TB>? bContig = (b.IsContiguous && b.ElementOffset == 0) ? null : b.Contiguous();
        Tensor<TC>? cContig = (c.IsContiguous && c.ElementOffset == 0) ? null : new Tensor<TC>(c.Shape);

        try
        {
            var aSrc = aContig ?? a;
            var bSrc = bContig ?? b;
            var cDst = cContig ?? c;

            using var bufA = GpuBuffer<TA>.AllocateHip(s_engine, checked((int)aSrc.ElementCount));
            using var bufB = GpuBuffer<TB>.AllocateHip(s_engine, checked((int)bSrc.ElementCount));
            using var bufC = GpuBuffer<TC>.AllocateHip(s_engine, checked((int)cDst.ElementCount));

            bufA.CopyFromHost(aSrc.AsSpan());
            bufB.CopyFromHost(bSrc.AsSpan());

            if (!LaunchGemmKernel(fn, bufA.DevicePointer, bufB.DevicePointer, bufC.DevicePointer, (uint)m, (uint)n, (uint)k, transposeA, transposeB, IntPtr.Zero))
            {
                return false;
            }

            bufC.CopyToHost(cDst.AsSpan());
            if (cContig != null)
            {
                Tensor<TC>.CopyElements(cContig, c);
            }
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            aContig?.Dispose();
            bContig?.Dispose();
            cContig?.Dispose();
        }
    }

    private static IntPtr ResolveHostGemmFunction<TA, TB, TC>()
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (typeof(TA) == typeof(float) && typeof(TB) == typeof(float) && typeof(TC) == typeof(float))
            return s_fnGemmFp32;
        if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(Half))
            return s_fnGemmFp16F16;
        if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(float))
            return s_fnGemmFp16F32;
        if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(BFloat16))
            return s_fnGemmBf16Bf16;
        if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(float))
            return s_fnGemmBf16F32;
        return IntPtr.Zero;
    }

    private static bool LaunchGemmKernel(
        IntPtr fn,
        IntPtr devA,
        IntPtr devB,
        IntPtr devC,
        uint m,
        uint n,
        uint k,
        bool transposeA,
        bool transposeB,
        IntPtr stream)
    {
        if (s_engine == null || !s_engine.IsInitialized)
            return false;

        uint tA = transposeA ? 1u : 0u;
        uint tB = transposeB ? 1u : 0u;
        uint gridX = (n + 63u) / 64u;
        uint gridY = (m + 63u) / 64u;

        lock (s_lock)
        {
            try
            {
                Span<IntPtr> kParams = stackalloc IntPtr[8];
                kParams[0] = (IntPtr)(&devA);
                kParams[1] = (IntPtr)(&devB);
                kParams[2] = (IntPtr)(&devC);
                kParams[3] = (IntPtr)(&m);
                kParams[4] = (IntPtr)(&n);
                kParams[5] = (IntPtr)(&k);
                kParams[6] = (IntPtr)(&tA);
                kParams[7] = (IntPtr)(&tB);

                s_engine.LaunchKernel(
                    fn,
                    gridX, gridY, 1u,
                    16u, 16u, 1u,
                    sharedMemBytes: 0u,
                    stream: stream,
                    kernelParams: kParams);

                if (stream == IntPtr.Zero)
                {
                    DeviceSync.SynchronizeHip(deviceOrdinal: s_engine.DeviceOrdinal);
                }
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    public static bool ExecuteFlashAttention(
        IntPtr devQ,
        IntPtr devK,
        IntPtr devV,
        IntPtr devMask,
        IntPtr devOut,
        IntPtr devLogSumExp,
        int batch,
        int headsQ,
        int headsKv,
        int seqQ,
        int seqK,
        int headDimK,
        int headDimV,
        float scale,
        bool isCausal,
        bool hasMask,
        int maskRank,
        int maskDim0,
        int maskDim1,
        int maskDim2,
        int maskDim3,
        IntPtr stream = default)
    {
        if (!EnsureInitialized() || s_engine == null || s_fnFlashAttentionF32 == IntPtr.Zero)
            return false;
        if (headDimK > 256 || headDimV > 256)
            return false;

        uint uBatch = (uint)batch;
        uint uHeadsQ = (uint)headsQ;
        uint uHeadsKv = (uint)headsKv;
        uint uSeqQ = (uint)seqQ;
        uint uSeqK = (uint)seqK;
        uint uHeadDimK = (uint)headDimK;
        uint uHeadDimV = (uint)headDimV;
        uint uCausal = isCausal ? 1u : 0u;
        uint uHasMask = hasMask ? 1u : 0u;
        uint uMaskRank = (uint)maskRank;
        uint uMaskD0 = (uint)maskDim0;
        uint uMaskD1 = (uint)maskDim1;
        uint uMaskD2 = (uint)maskDim2;
        uint uMaskD3 = (uint)maskDim3;

        int warpSize = Math.Max(32, s_engine.DeviceInfo.WarpSize);
        uint warpsPerBlock = (uint)(128 / warpSize);
        uint gridX = (uSeqQ + warpsPerBlock - 1u) / warpsPerBlock;

        lock (s_lock)
        {
            try
            {
                Span<IntPtr> kParams = stackalloc IntPtr[21];
                kParams[0] = (IntPtr)(&devQ);
                kParams[1] = (IntPtr)(&devK);
                kParams[2] = (IntPtr)(&devV);
                kParams[3] = (IntPtr)(&devMask);
                kParams[4] = (IntPtr)(&devOut);
                kParams[5] = (IntPtr)(&devLogSumExp);
                kParams[6] = (IntPtr)(&uBatch);
                kParams[7] = (IntPtr)(&uHeadsQ);
                kParams[8] = (IntPtr)(&uHeadsKv);
                kParams[9] = (IntPtr)(&uSeqQ);
                kParams[10] = (IntPtr)(&uSeqK);
                kParams[11] = (IntPtr)(&uHeadDimK);
                kParams[12] = (IntPtr)(&uHeadDimV);
                kParams[13] = (IntPtr)(&scale);
                kParams[14] = (IntPtr)(&uCausal);
                kParams[15] = (IntPtr)(&uHasMask);
                kParams[16] = (IntPtr)(&uMaskRank);
                kParams[17] = (IntPtr)(&uMaskD0);
                kParams[18] = (IntPtr)(&uMaskD1);
                kParams[19] = (IntPtr)(&uMaskD2);
                kParams[20] = (IntPtr)(&uMaskD3);

                s_engine.LaunchKernel(
                    s_fnFlashAttentionF32,
                    gridX, uHeadsQ, uBatch,
                    128u, 1u, 1u,
                    sharedMemBytes: 0u,
                    stream: stream,
                    kernelParams: kParams);

                if (stream == IntPtr.Zero)
                {
                    DeviceSync.SynchronizeHip(deviceOrdinal: s_engine.DeviceOrdinal);
                }
                return true;
            }
            catch
            {
                return false;
            }
        }
    }
}
