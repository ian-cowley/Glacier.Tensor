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
/// Supports Wave32 (RDNA 3/3.5/4 WMMA, including Radeon 890M <c>gfx1150</c>) and Wave64 (CDNA <c>gfx90a/942/950</c> MFMA)
/// for FP32, FP16 (<see cref="Half"/>), and BF16 (<see cref="BFloat16"/>) GEMM as well as FlashAttention-style tiled attention.
/// </summary>
internal static unsafe class HipGemmKernel
{
    private const string EmbeddedHsacoSuffix = "glacier_tensor_kernels.hsaco";
    private const nuint MinScratchAllocBytes = 4096u;
    private const nuint MaxCachedScratchBytes = 256u * 1024u * 1024u;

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
    private static IntPtr s_fnFlashAttentionD64;
    private static HipScratchWorkspace? s_scratch;

    private sealed class HipScratchWorkspace
    {
        public IntPtr DevA;
        public IntPtr DevB;
        public IntPtr DevC;
        public nuint CapA;
        public nuint CapB;
        public nuint CapC;
        public IntPtr Stream;

        public nuint TotalCapacityBytes => CapA + CapB + CapC;

        public void EnsureCapacity(AmdRdnaEngine engine, nuint bytesA, nuint bytesB, nuint bytesC)
        {
            EnsureEngineContextCurrent(engine);
            if (Stream == IntPtr.Zero)
            {
                if (HipDriver.StreamCreateWithFlags(out IntPtr newStream, HipDriver.HIP_STREAM_NON_BLOCKING) == 0 && newStream != IntPtr.Zero)
                {
                    Stream = newStream;
                }
            }

            EnsureBuffer(ref DevA, ref CapA, bytesA);
            EnsureBuffer(ref DevB, ref CapB, bytesB);
            EnsureBuffer(ref DevC, ref CapC, bytesC);
        }

        private static void EnsureBuffer(ref IntPtr devPtr, ref nuint capacity, nuint requiredBytes)
        {
            if (devPtr != IntPtr.Zero && capacity >= requiredBytes)
                return;

            if (devPtr != IntPtr.Zero)
            {
                HipDriver.Free(devPtr);
                devPtr = IntPtr.Zero;
                capacity = 0;
            }

            nuint alignedBytes = Math.Max(MinScratchAllocBytes, (requiredBytes + 4095u) & ~(nuint)4095u);
            int res = HipDriver.Malloc(out IntPtr newPtr, alignedBytes);
            if (res != 0 || newPtr == IntPtr.Zero)
                throw new OutOfMemoryException($"Failed to allocate {alignedBytes} bytes in AMD HIP scratch memory (error {res}).");

            devPtr = newPtr;
            capacity = alignedBytes;
        }

        public void Dispose(AmdRdnaEngine? engine)
        {
            if (DevA == IntPtr.Zero && DevB == IntPtr.Zero && DevC == IntPtr.Zero && Stream == IntPtr.Zero)
                return;

            if (engine != null && engine.IsInitialized && HipDriver.IsAvailable())
            {
                EnsureEngineContextCurrent(engine);
                if (Stream != IntPtr.Zero)
                {
                    HipDriver.StreamSynchronize(Stream);
                    HipDriver.StreamDestroy(Stream);
                }
                if (DevC != IntPtr.Zero) HipDriver.Free(DevC);
                if (DevB != IntPtr.Zero) HipDriver.Free(DevB);
                if (DevA != IntPtr.Zero) HipDriver.Free(DevA);
            }

            Stream = IntPtr.Zero;
            DevA = IntPtr.Zero;
            DevB = IntPtr.Zero;
            DevC = IntPtr.Zero;
            CapA = 0;
            CapB = 0;
            CapC = 0;
        }
    }

    static HipGemmKernel()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Cleanup();
    }

    public static bool IsSupported => EnsureInitialized();
    public static string DeviceName => EnsureInitialized() && s_engine != null ? s_engine.DeviceInfo.DeviceName : string.Empty;
    internal static AmdRdnaEngine? Engine => EnsureInitialized() ? s_engine : null;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EnsureEngineContextCurrent(AmdRdnaEngine engine)
    {
        if (engine.ContextHandle != IntPtr.Zero)
        {
            HipDriver.CtxSetCurrent(engine.ContextHandle);
        }
        else
        {
            HipDriver.SetDevice(engine.DeviceOrdinal);
        }
    }

    private static void Cleanup()
    {
        lock (s_lock)
        {
            s_available = false;
            if (s_scratch != null)
            {
                try { s_scratch.Dispose(s_engine); }
                catch (Exception ex) { _ = ex; }
                s_scratch = null;
            }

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
            s_fnFlashAttentionD64 = IntPtr.Zero;

            if (s_engine != null)
            {
                try { s_engine.Dispose(); }
                catch (Exception ex) { _ = ex; }
                s_engine = null;
            }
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
        if (s_scratch != null)
        {
            try { s_scratch.Dispose(s_engine); }
            catch (Exception ex) { _ = ex; }
            s_scratch = null;
        }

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
        s_fnFlashAttentionD64 = IntPtr.Zero;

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
        if (HipDriver.ModuleGetFunction(out IntPtr fnFaD64, mod, "flash_attention_fwd_f32_d64") == 0)
        {
            s_fnFlashAttentionD64 = fnFaD64;
        }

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

            ReadOnlySpan<TA> spanA = aSrc.AsSpan();
            ReadOnlySpan<TB> spanB = bSrc.AsSpan();
            Span<TC> spanC = cDst.AsSpan();

            nuint bytesA = checked((nuint)((ulong)spanA.Length * (ulong)sizeof(TA)));
            nuint bytesB = checked((nuint)((ulong)spanB.Length * (ulong)sizeof(TB)));
            nuint bytesC = checked((nuint)((ulong)spanC.Length * (ulong)sizeof(TC)));

            lock (s_lock)
            {
                if (!s_available || s_engine == null || !s_engine.IsInitialized)
                    return false;

                HipScratchWorkspace ws = s_scratch ??= new HipScratchWorkspace();
                try
                {
                    ws.EnsureCapacity(s_engine, bytesA, bytesB, bytesC);
                    IntPtr stream = ws.Stream;

                    fixed (TA* pA = spanA)
                    fixed (TB* pB = spanB)
                    fixed (TC* pC = spanC)
                    {
                        bool asyncInFlight = false;
                        try
                        {
                            HipDriver.Check(HipDriver.MemcpyHtoDAsync(ws.DevA, (IntPtr)pA, bytesA, stream), "hipMemcpyHtoDAsync(A)");
                            asyncInFlight = true;
                            HipDriver.Check(HipDriver.MemcpyHtoDAsync(ws.DevB, (IntPtr)pB, bytesB, stream), "hipMemcpyHtoDAsync(B)");

                            if (!LaunchGemmKernelLocked(s_engine, fn, ws.DevA, ws.DevB, ws.DevC, (uint)m, (uint)n, (uint)k, transposeA, transposeB, stream, synchronizeWhenDefaultStream: false))
                            {
                                return false;
                            }

                            HipDriver.Check(HipDriver.MemcpyDtoHAsync((IntPtr)pC, ws.DevC, bytesC, stream), "hipMemcpyDtoHAsync(C)");
                            HipDriver.Check(HipDriver.StreamSynchronize(stream), "hipStreamSynchronize");
                            asyncInFlight = false;
                        }
                        finally
                        {
                            if (asyncInFlight)
                            {
                                HipDriver.StreamSynchronize(stream);
                            }
                        }
                    }
                }
                finally
                {
                    if (ws.TotalCapacityBytes > MaxCachedScratchBytes)
                    {
                        ws.Dispose(s_engine);
                        s_scratch = null;
                    }
                }
            }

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
        lock (s_lock)
        {
            if (s_engine == null || !s_engine.IsInitialized)
                return false;

            return LaunchGemmKernelLocked(s_engine, fn, devA, devB, devC, m, n, k, transposeA, transposeB, stream, synchronizeWhenDefaultStream: true);
        }
    }

    private static bool LaunchGemmKernelLocked(
        AmdRdnaEngine engine,
        IntPtr fn,
        IntPtr devA,
        IntPtr devB,
        IntPtr devC,
        uint m,
        uint n,
        uint k,
        bool transposeA,
        bool transposeB,
        IntPtr stream,
        bool synchronizeWhenDefaultStream)
    {
        uint tA = transposeA ? 1u : 0u;
        uint tB = transposeB ? 1u : 0u;

        bool isFp32 = fn == s_fnGemmFp32;
        uint tileM = isFp32 ? 64u : 128u;
        uint tileN = 128u;
        uint blockX = isFp32 ? 128u : 256u;
        uint gridX = (n + tileN - 1u) / tileN;
        uint gridY = (m + tileM - 1u) / tileM;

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

            engine.LaunchKernel(
                fn,
                gridX, gridY, 1u,
                blockX, 1u, 1u,
                sharedMemBytes: 0u,
                stream: stream,
                kernelParams: kParams);

            if (synchronizeWhenDefaultStream && stream == IntPtr.Zero)
            {
                HipDriver.Check(HipDriver.StreamSynchronize(IntPtr.Zero), "hipStreamSynchronize");
            }
            return true;
        }
        catch
        {
            return false;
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
        if (headDimK <= 0 || headDimV <= 0 || headDimK > 256 || headDimV > 256)
            return false;
        if (batch <= 0 || headsQ <= 0 || headsKv <= 0 || seqQ <= 0 || seqK <= 0 || (headsQ % headsKv) != 0)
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

        bool useD64 = headDimK <= 64 && headDimV <= 64 && s_fnFlashAttentionD64 != IntPtr.Zero;
        IntPtr fn = useD64 ? s_fnFlashAttentionD64 : s_fnFlashAttentionF32;
        uint qRowsPerBlock = useD64 ? 64u : 32u;
        uint gridX = (uSeqQ + qRowsPerBlock - 1u) / qRowsPerBlock;

        lock (s_lock)
        {
            if (s_engine == null || !s_engine.IsInitialized)
                return false;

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
                    fn,
                    gridX, uHeadsQ, uBatch,
                    128u, 1u, 1u,
                    sharedMemBytes: 0u,
                    stream: stream,
                    kernelParams: kParams);

                if (stream == IntPtr.Zero)
                {
                    HipDriver.Check(HipDriver.StreamSynchronize(IntPtr.Zero), "hipStreamSynchronize");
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
