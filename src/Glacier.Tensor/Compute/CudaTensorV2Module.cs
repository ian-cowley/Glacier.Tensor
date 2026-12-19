// <copyright file="CudaTensorV2Module.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Tensor.Core;

/// <summary>
/// Manages CUDA v2.0 PTX modules (<c>glacier_tensor_sm75.ptx</c> and <c>glacier_tensor_sm80.ptx</c>)
/// for native FP16/BF16 Tensor Core GEMM and FlashAttention-style tiled scaled dot-product attention.
/// </summary>
internal static unsafe class CudaTensorV2Module
{
    private const string Sm75ResourceSuffix = "glacier_tensor_sm75.ptx";
    private const string Sm80ResourceSuffix = "glacier_tensor_sm80.ptx";

    private static readonly Lock s_initLock = new();
    private static volatile bool s_initialized;
    private static bool s_available;
    private static bool s_hasSm80Bf16;

    private static IntPtr s_modSm75;
    private static IntPtr s_modSm80;

    private static IntPtr s_fnTcFp16F16;
    private static IntPtr s_fnGemmFp16F16T;
    private static IntPtr s_fnGemmFp16F32T;
    private static IntPtr s_fnGemmBf16Bf16T;
    private static IntPtr s_fnGemmBf16F32T;
    private static IntPtr s_fnFlashAttentionF32;

    private static IntPtr s_fnTcBf16F32;
    private static IntPtr s_fnTcBf16Bf16;

    static CudaTensorV2Module()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Cleanup();
    }

    public static bool IsAvailable => EnsureInitialized();
    public static bool HasBf16TensorCore => EnsureInitialized() && s_hasSm80Bf16;
    public static bool HasFlashAttention => EnsureInitialized() && s_fnFlashAttentionF32 != IntPtr.Zero;

    private static void Cleanup()
    {
        lock (s_initLock)
        {
            if (CuDriver.IsAvailable())
            {
                if (s_modSm80 != IntPtr.Zero)
                {
                    try { CuDriver.ModuleUnload(s_modSm80); } catch (Exception ex) { _ = ex; }
                    s_modSm80 = IntPtr.Zero;
                }
                if (s_modSm75 != IntPtr.Zero)
                {
                    try { CuDriver.ModuleUnload(s_modSm75); } catch (Exception ex) { _ = ex; }
                    s_modSm75 = IntPtr.Zero;
                }
            }

            s_fnTcFp16F16 = IntPtr.Zero;
            s_fnGemmFp16F16T = IntPtr.Zero;
            s_fnGemmFp16F32T = IntPtr.Zero;
            s_fnGemmBf16Bf16T = IntPtr.Zero;
            s_fnGemmBf16F32T = IntPtr.Zero;
            s_fnFlashAttentionF32 = IntPtr.Zero;
            s_fnTcBf16F32 = IntPtr.Zero;
            s_fnTcBf16Bf16 = IntPtr.Zero;
            s_hasSm80Bf16 = false;
            s_available = false;
            s_initialized = false;
        }
    }

    private static bool EnsureInitialized()
    {
        if (s_initialized) return s_available;
        lock (s_initLock)
        {
            if (s_initialized) return s_available;
            try
            {
                s_available = InitializeCore();
            }
            catch
            {
                s_available = false;
            }
            finally
            {
                s_initialized = true;
            }
            return s_available;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool InitializeCore()
    {
        if (!GpuAccelerator.BindNvidiaContext())
            return false;

        string? ptxSm75 = LoadEmbeddedPtx(Sm75ResourceSuffix);
        if (string.IsNullOrEmpty(ptxSm75))
            return false;

        if (CuDriver.ModuleLoadData(out s_modSm75, ptxSm75) != 0 || s_modSm75 == IntPtr.Zero)
            return false;

        CuDriver.ModuleGetFunction(out s_fnTcFp16F16, s_modSm75, "tensor_core_gemm_fp16_f16");
        CuDriver.ModuleGetFunction(out s_fnGemmFp16F16T, s_modSm75, "gemm_fp16_f16_t");
        CuDriver.ModuleGetFunction(out s_fnGemmFp16F32T, s_modSm75, "gemm_fp16_f32_t");
        CuDriver.ModuleGetFunction(out s_fnGemmBf16Bf16T, s_modSm75, "gemm_bf16_bf16_t");
        CuDriver.ModuleGetFunction(out s_fnGemmBf16F32T, s_modSm75, "gemm_bf16_f32_t");
        CuDriver.ModuleGetFunction(out s_fnFlashAttentionF32, s_modSm75, "flash_attention_fwd_f32");

        if (CuDriver.DeviceGet(out int dev, 0) == 0 &&
            CuDriver.DeviceGetAttribute(out int ccMajor, CuDriver.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == 0 &&
            ccMajor >= 8)
        {
            string? ptxSm80 = LoadEmbeddedPtx(Sm80ResourceSuffix);
            if (!string.IsNullOrEmpty(ptxSm80) && CuDriver.ModuleLoadData(out s_modSm80, ptxSm80) == 0 && s_modSm80 != IntPtr.Zero)
            {
                if (CuDriver.ModuleGetFunction(out s_fnTcBf16F32, s_modSm80, "tensor_core_gemm_bf16_f32") == 0 &&
                    CuDriver.ModuleGetFunction(out s_fnTcBf16Bf16, s_modSm80, "tensor_core_gemm_bf16_bf16") == 0 &&
                    s_fnTcBf16F32 != IntPtr.Zero &&
                    s_fnTcBf16Bf16 != IntPtr.Zero)
                {
                    s_hasSm80Bf16 = true;
                }
            }
        }

        return s_fnGemmFp16F16T != IntPtr.Zero || s_fnFlashAttentionF32 != IntPtr.Zero;
    }

    private static string? LoadEmbeddedPtx(string suffix)
    {
        var asm = typeof(CudaTensorV2Module).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) return null;
                using var reader = new StreamReader(stream, Encoding.UTF8);
                return reader.ReadToEnd();
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", suffix);
        return File.Exists(diskPath) ? File.ReadAllText(diskPath, Encoding.UTF8) : null;
    }

    public static bool ExecuteResidentHalf(
        DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> b,
        DeviceResidentTensor<Half> c,
        IntPtr stream = default)
    {
        if (!EnsureInitialized()) return false;
        int m = a.Shape[0];
        int k = a.Shape[1];
        int n = b.Shape[1];
        if (m == 0 || k == 0 || n == 0) return true;

        return LaunchGemm16(
            a.DevicePointer, b.DevicePointer, c.DevicePointer,
            m, n, k,
            transposeA: false, transposeB: false,
            tensorCoreFn: s_fnTcFp16F16,
            tiledFn: s_fnGemmFp16F16T,
            stream: stream);
    }

    public static bool ExecuteResidentHalfToFloat(
        DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
    {
        if (!EnsureInitialized()) return false;
        int m = a.Shape[0];
        int k = a.Shape[1];
        int n = b.Shape[1];
        if (m == 0 || k == 0 || n == 0) return true;

        return GpuAccelerator.ExecuteNvidiaTensorCoreGemmHalfResident(a.DevicePointer, b.DevicePointer, c.DevicePointer, m, n, k, stream)
            || LaunchGemm16(
                a.DevicePointer, b.DevicePointer, c.DevicePointer,
                m, n, k,
                transposeA: false, transposeB: false,
                tensorCoreFn: IntPtr.Zero,
                tiledFn: s_fnGemmFp16F32T,
                stream: stream);
    }

    public static bool ExecuteResidentBFloat16(
        DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> b,
        DeviceResidentTensor<BFloat16> c,
        IntPtr stream = default)
    {
        if (!EnsureInitialized()) return false;
        int m = a.Shape[0];
        int k = a.Shape[1];
        int n = b.Shape[1];
        if (m == 0 || k == 0 || n == 0) return true;

        return LaunchGemm16(
            a.DevicePointer, b.DevicePointer, c.DevicePointer,
            m, n, k,
            transposeA: false, transposeB: false,
            tensorCoreFn: s_hasSm80Bf16 ? s_fnTcBf16Bf16 : IntPtr.Zero,
            tiledFn: s_fnGemmBf16Bf16T,
            stream: stream);
    }

    public static bool ExecuteResidentBFloat16ToFloat(
        DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
    {
        if (!EnsureInitialized()) return false;
        int m = a.Shape[0];
        int k = a.Shape[1];
        int n = b.Shape[1];
        if (m == 0 || k == 0 || n == 0) return true;

        return LaunchGemm16(
            a.DevicePointer, b.DevicePointer, c.DevicePointer,
            m, n, k,
            transposeA: false, transposeB: false,
            tensorCoreFn: s_hasSm80Bf16 ? s_fnTcBf16F32 : IntPtr.Zero,
            tiledFn: s_fnGemmBf16F32T,
            stream: stream);
    }

    public static bool ExecuteHostGemm<TA, TB, TC>(
        Tensor<TA> a,
        Tensor<TB> b,
        Tensor<TC> c,
        bool transposeA,
        bool transposeB,
        bool preferTensorCore)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (!EnsureInitialized()) return false;

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int n = transposeB ? b.Shape[0] : b.Shape[1];
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.AsSpan().Clear();
            return true;
        }

        (IntPtr tcFn, IntPtr tiledFn) = ResolveHostFunctions<TA, TB, TC>(preferTensorCore && !transposeA && !transposeB);
        if (tcFn == IntPtr.Zero && tiledFn == IntPtr.Zero) return false;

        Tensor<TA>? aContig = (a.IsContiguous && a.ElementOffset == 0) ? null : a.Contiguous();
        Tensor<TB>? bContig = (b.IsContiguous && b.ElementOffset == 0) ? null : b.Contiguous();
        Tensor<TC>? cContig = (c.IsContiguous && c.ElementOffset == 0) ? null : new Tensor<TC>(c.Shape);

        try
        {
            var aSrc = aContig ?? a;
            var bSrc = bContig ?? b;
            var cDst = cContig ?? c;

            if (!GpuAccelerator.BindNvidiaContext()) return false;
            var ctx = CudaExecutionContext.Rent();
            try
            {
                nuint bytesA = checked((nuint)aSrc.ElementCount * (nuint)sizeof(TA));
                nuint bytesB = checked((nuint)bSrc.ElementCount * (nuint)sizeof(TB));
                nuint bytesC = checked((nuint)cDst.ElementCount * (nuint)sizeof(TC));

                ctx.EnsureCapacityA(bytesA);
                ctx.EnsureCapacityB(bytesB);
                ctx.EnsureCapacityC(bytesC);

                fixed (TA* pA = aSrc.AsSpan())
                fixed (TB* pB = bSrc.AsSpan())
                fixed (TC* pC = cDst.AsSpan())
                {
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(ctx.DevA, (IntPtr)pA, bytesA, ctx.Stream), "cuMemcpyHtoDAsync(A)");
                    CuDriver.Check(CuDriver.MemcpyHtoDAsync(ctx.DevB, (IntPtr)pB, bytesB, ctx.Stream), "cuMemcpyHtoDAsync(B)");

                    if (!LaunchGemm16(ctx.DevA, ctx.DevB, ctx.DevC, m, n, k, transposeA, transposeB, tcFn, tiledFn, ctx.Stream))
                        return false;

                    CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)pC, ctx.DevC, bytesC, ctx.Stream), "cuMemcpyDtoHAsync(C)");
                    CuDriver.Check(CuDriver.StreamSynchronize(ctx.Stream), "cuStreamSynchronize");
                }

                if (cContig != null)
                {
                    Tensor<TC>.CopyElements(cContig, c);
                }
                return true;
            }
            finally
            {
                CudaExecutionContext.Return(ctx);
            }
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

    private static (IntPtr tcFn, IntPtr tiledFn) ResolveHostFunctions<TA, TB, TC>(bool allowTensorCore)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(Half))
        {
            return (allowTensorCore ? s_fnTcFp16F16 : IntPtr.Zero, s_fnGemmFp16F16T);
        }
        if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(float))
        {
            return (IntPtr.Zero, s_fnGemmFp16F32T);
        }
        if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(BFloat16))
        {
            return (allowTensorCore && s_hasSm80Bf16 ? s_fnTcBf16Bf16 : IntPtr.Zero, s_fnGemmBf16Bf16T);
        }
        if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(float))
        {
            return (allowTensorCore && s_hasSm80Bf16 ? s_fnTcBf16F32 : IntPtr.Zero, s_fnGemmBf16F32T);
        }
        return (IntPtr.Zero, IntPtr.Zero);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool LaunchGemm16(
        IntPtr devA,
        IntPtr devB,
        IntPtr devC,
        int m,
        int n,
        int k,
        bool transposeA,
        bool transposeB,
        IntPtr tensorCoreFn,
        IntPtr tiledFn,
        IntPtr stream)
    {
        if (!GpuAccelerator.BindNvidiaContext()) return false;
        if (devA == IntPtr.Zero || devB == IntPtr.Zero || devC == IntPtr.Zero) return false;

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
            uint uM = (uint)m;
            uint uN = (uint)n;
            uint uK = (uint)k;

            if (!transposeA && !transposeB && tensorCoreFn != IntPtr.Zero)
            {
                void** kParams = stackalloc void*[6];
                kParams[0] = &devA;
                kParams[1] = &devB;
                kParams[2] = &devC;
                kParams[3] = &uM;
                kParams[4] = &uN;
                kParams[5] = &uK;

                uint gX = (uM + 15u) / 16u;
                uint gY = (uN + 15u) / 16u;
                int tcRes = CuDriver.LaunchKernel(tensorCoreFn, gX, gY, 1u, 32u, 1u, 1u, 0u, actualStream, (IntPtr)kParams, IntPtr.Zero);
                if (tcRes == 0)
                {
                    if (stream == IntPtr.Zero)
                    {
                        CuDriver.Check(CuDriver.StreamSynchronize(actualStream), "cuStreamSynchronize");
                    }
                    return true;
                }
            }

            if (tiledFn == IntPtr.Zero)
                return false;

            uint tA = transposeA ? 1u : 0u;
            uint tB = transposeB ? 1u : 0u;

            void** tParams = stackalloc void*[8];
            tParams[0] = &devA;
            tParams[1] = &devB;
            tParams[2] = &devC;
            tParams[3] = &uM;
            tParams[4] = &uN;
            tParams[5] = &uK;
            tParams[6] = &tA;
            tParams[7] = &tB;

            uint gridX = (uN + 63u) / 64u;
            uint gridY = (uM + 63u) / 64u;
            int res = CuDriver.LaunchKernel(tiledFn, gridX, gridY, 1u, 16u, 16u, 1u, 0u, actualStream, (IntPtr)tParams, IntPtr.Zero);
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
            if (rented != null)
            {
                CudaExecutionContext.Return(rented);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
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
        if (!EnsureInitialized() || s_fnFlashAttentionF32 == IntPtr.Zero)
            return false;
        if (headDimK > 256 || headDimV > 256)
            return false;
        if (!GpuAccelerator.BindNvidiaContext())
            return false;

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

            void** kParams = stackalloc void*[21];
            kParams[0] = &devQ;
            kParams[1] = &devK;
            kParams[2] = &devV;
            kParams[3] = &devMask;
            kParams[4] = &devOut;
            kParams[5] = &devLogSumExp;
            kParams[6] = &uBatch;
            kParams[7] = &uHeadsQ;
            kParams[8] = &uHeadsKv;
            kParams[9] = &uSeqQ;
            kParams[10] = &uSeqK;
            kParams[11] = &uHeadDimK;
            kParams[12] = &uHeadDimV;
            kParams[13] = &scale;
            kParams[14] = &uCausal;
            kParams[15] = &uHasMask;
            kParams[16] = &uMaskRank;
            kParams[17] = &uMaskD0;
            kParams[18] = &uMaskD1;
            kParams[19] = &uMaskD2;
            kParams[20] = &uMaskD3;

            uint gridX = (uSeqQ + 3u) / 4u;
            int res = CuDriver.LaunchKernel(
                s_fnFlashAttentionF32,
                gridX, uHeadsQ, uBatch,
                128u, 1u, 1u,
                0u, actualStream,
                (IntPtr)kParams,
                IntPtr.Zero);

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
            if (rented != null)
            {
                CudaExecutionContext.Return(rented);
            }
        }
    }
}
