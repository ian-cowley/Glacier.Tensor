using System;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Compute;

/// <summary>
/// Selects execution strategy for IEEE FP64 (<c>double</c>) matrix multiplication.
/// </summary>
public enum Fp64GemmMode
{
    /// <summary>
    /// Automatically dispatches to Ozaki-II INT8-CRT on large matrices, native <c>cublasDgemm</c> at small-to-medium GPU sizes, or CPU AVX-512 below GPU crossover.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// Forces Ozaki Scheme II INT8 Chinese Remainder Theorem emulation over <c>cublasGemmStridedBatchedEx</c>.
    /// </summary>
    OzakiInt8 = 1,

    /// <summary>
    /// Forces native GPU FP64 <c>cublasDgemm_v2</c>.
    /// </summary>
    NativeFp64 = 2,

    /// <summary>
    /// Forces multi-threaded CPU cache-blocked SIMD (<c>DoubleGemmKernels</c>).
    /// </summary>
    CpuSimd = 3
}

public static unsafe partial class GpuAccelerator
{
    private const long HostOzakiCrossoverFlops = 134_217_728L;   // ~512x512x512 * 1 (512^3 = 134.2M elements)
    private const long ResidentOzakiCrossoverFlops = 56_623_104L; // ~384^3 where Ozaki-II passes native cuBLAS DGEMM

    /// <summary>
    /// Gets whether NVIDIA Ozaki Scheme II INT8-CRT FP64 GPU GEMM is available on the active GPU.
    /// </summary>
    public static bool IsOzakiFp64Supported => EnsureNvidiaInitialized() && OzakiFp64GemmKernel.IsSupported;

    /// <summary>
    /// Executes IEEE FP64 GEMM (<c>C = A * B</c>) on the selected backend with automatic fallback.
    /// </summary>
    public static void AcceleratedMatMul(
        Tensor<double> a,
        Tensor<double> b,
        Tensor<double> c,
        Fp64GemmMode mode = Fp64GemmMode.Auto)
        => AcceleratedMatMul(a, b, c, transposeA: false, transposeB: false, mode);

    /// <summary>
    /// Executes optionally transposed IEEE FP64 GEMM (<c>C = op(A) * op(B)</c>) with automatic fallback.
    /// </summary>
    public static void AcceleratedMatMul(
        Tensor<double> a,
        Tensor<double> b,
        Tensor<double> c,
        bool transposeA,
        bool transposeB,
        Fp64GemmMode mode = Fp64GemmMode.Auto,
        int modulusCount = OzakiFp64GemmKernel.DefaultModulusCount)
    {
        ValidateDoubleMatMulOperands(a, b, c, transposeA, transposeB, out int m, out int k, out int n);
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.Fill(0.0);
            return;
        }

        if (mode == Fp64GemmMode.CpuSimd)
        {
            DoubleGemmKernels.MatMul(a, b, c, transposeA, transposeB);
            return;
        }

        long work = (long)m * n * k;
        if (mode == Fp64GemmMode.Auto && work < HostOzakiCrossoverFlops)
        {
            DoubleGemmKernels.MatMul(a, b, c, transposeA, transposeB);
            return;
        }

        if (EnsureNvidiaInitialized() && ExecuteNvidiaDoubleGemm(a, b, c, transposeA, transposeB, mode, modulusCount))
        {
            return;
        }

        DoubleGemmKernels.MatMul(a, b, c, transposeA, transposeB);
    }

    /// <summary>
    /// Executes IEEE FP64 GEMM on NVIDIA CUDA (copying host operands and returning results synchronously).
    /// </summary>
    public static bool ExecuteNvidiaDoubleGemm(
        Tensor<double> a,
        Tensor<double> b,
        Tensor<double> c,
        bool transposeA = false,
        bool transposeB = false,
        Fp64GemmMode mode = Fp64GemmMode.Auto,
        int modulusCount = OzakiFp64GemmKernel.DefaultModulusCount)
    {
        if (mode == Fp64GemmMode.CpuSimd) return false;
        ValidateDoubleMatMulOperands(a, b, c, transposeA, transposeB, out int m, out int k, out int n);
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.Fill(0.0);
            return true;
        }
        if (!EnsureNvidiaInitialized()) return false;

        Tensor<double>? aContig = null;
        Tensor<double>? bContig = null;
        Tensor<double>? cContig = null;
        CudaExecutionContext? ctx = null;

        try
        {
            Tensor<double> aSrc = (a.IsContiguous && a.ElementOffset == 0) ? a : (aContig = a.Contiguous());
            Tensor<double> bSrc = (b.IsContiguous && b.ElementOffset == 0) ? b : (bContig = b.Contiguous());
            Tensor<double> cDst = (c.IsContiguous && c.ElementOffset == 0) ? c : (cContig = new Tensor<double>(m, n));

            nuint sizeA = checked((nuint)aSrc.ElementCount * sizeof(double));
            nuint sizeB = checked((nuint)bSrc.ElementCount * sizeof(double));
            nuint sizeC = checked((nuint)cDst.ElementCount * sizeof(double));

            ctx = CudaExecutionContext.Rent();
            ctx.EnsureCapacityA(sizeA);
            ctx.EnsureCapacityB(sizeB);
            ctx.EnsureCapacityC(sizeC);

            CuDriver.Check(CuDriver.MemcpyHtoDAsync(ctx.DevA, (IntPtr)aSrc.DataPointer, sizeA, ctx.Stream), "cuMemcpyHtoDAsync(A_f64)");
            CuDriver.Check(CuDriver.MemcpyHtoDAsync(ctx.DevB, (IntPtr)bSrc.DataPointer, sizeB, ctx.Stream), "cuMemcpyHtoDAsync(B_f64)");

            bool ok = ExecuteNvidiaDoublePointers(
                ctx, ctx.Stream,
                ctx.DevA, ctx.DevB, ctx.DevC,
                m, n, k, transposeA, transposeB,
                mode, modulusCount);
            if (!ok)
            {
                return false;
            }

            CuDriver.Check(CuDriver.MemcpyDtoHAsync((IntPtr)cDst.DataPointer, ctx.DevC, sizeC, ctx.Stream), "cuMemcpyDtoHAsync(C_f64)");
            CuDriver.Check(CuDriver.StreamSynchronize(ctx.Stream), "cuStreamSynchronize(F64)");

            if (cContig != null)
            {
                Tensor<double>.CopyElements(cContig, c);
            }
            return true;
        }
        catch (Exception ex) when (ex is InvalidOperationException or OutOfMemoryException or DllNotFoundException or EntryPointNotFoundException)
        {
            System.Diagnostics.Trace.TraceWarning($"[GpuAccelerator] FP64 CUDA GEMM fallback: {ex.Message}");
            return false;
        }
        finally
        {
            CudaExecutionContext.Return(ctx);
            aContig?.Dispose();
            bContig?.Dispose();
            cContig?.Dispose();
        }
    }

    /// <summary>
    /// Executes IEEE FP64 GEMM directly on device-resident <see cref="DeviceResidentTensor{T}"/> operands with zero host staging.
    /// </summary>
    public static bool ExecuteNvidiaDoubleGemmResident(
        DeviceResidentTensor<double> a,
        DeviceResidentTensor<double> b,
        DeviceResidentTensor<double> c,
        IntPtr stream = default,
        Fp64GemmMode mode = Fp64GemmMode.Auto,
        int modulusCount = OzakiFp64GemmKernel.DefaultModulusCount)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);
        if (mode == Fp64GemmMode.CpuSimd) return false;
        if (a.DeviceType != GpuDeviceType.NvidiaDiscrete || b.DeviceType != GpuDeviceType.NvidiaDiscrete || c.DeviceType != GpuDeviceType.NvidiaDiscrete)
            return false;
        if (a.DevicePointer == IntPtr.Zero || b.DevicePointer == IntPtr.Zero || c.DevicePointer == IntPtr.Zero)
            return false;
        if (!a.IsContiguous || !b.IsContiguous || !c.IsContiguous)
            return false;
        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            return false;

        int m = a.Shape[0];
        int k = a.Shape[1];
        int n = b.Shape[1];
        if (b.Shape[0] != k || c.Shape[0] != m || c.Shape[1] != n)
            return false;
        if (m == 0 || k == 0 || n == 0)
            return true;
        if (!EnsureNvidiaInitialized())
            return false;

        CudaExecutionContext? ctx = null;
        try
        {
            ctx = CudaExecutionContext.Rent();
            IntPtr execStream = stream != IntPtr.Zero ? stream : ctx.Stream;
            bool ok = ExecuteNvidiaDoublePointers(
                ctx, execStream,
                a.DevicePointer, b.DevicePointer, c.DevicePointer,
                m, n, k, transposeA: false, transposeB: false,
                mode, modulusCount);

            if (ok && stream == IntPtr.Zero)
            {
                CuDriver.Check(CuDriver.StreamSynchronize(execStream), "cuStreamSynchronize(ResidentF64)");
            }
            return ok;
        }
        catch (Exception ex) when (ex is InvalidOperationException or OutOfMemoryException or DllNotFoundException or EntryPointNotFoundException)
        {
            System.Diagnostics.Trace.TraceWarning($"[GpuAccelerator] Resident FP64 CUDA GEMM failed: {ex.Message}");
            return false;
        }
        finally
        {
            CudaExecutionContext.Return(ctx);
        }
    }

    private static bool ExecuteNvidiaDoublePointers(
        CudaExecutionContext ctx,
        IntPtr stream,
        IntPtr devA,
        IntPtr devB,
        IntPtr devC,
        int m,
        int n,
        int k,
        bool transposeA,
        bool transposeB,
        Fp64GemmMode mode,
        int modulusCount)
    {
        bool preferOzaki = mode switch
        {
            Fp64GemmMode.OzakiInt8 => true,
            Fp64GemmMode.NativeFp64 => false,
            _ => ((long)m * n * k >= ResidentOzakiCrossoverFlops || !CublasDriver.HasDgemm) && OzakiFp64GemmKernel.IsSupported
        };

        if (preferOzaki)
        {
            if (OzakiFp64GemmKernel.TryExecuteResident(ctx, devA, devB, devC, m, n, k, transposeA, transposeB, stream, modulusCount))
            {
                return true;
            }
            if (mode == Fp64GemmMode.OzakiInt8)
            {
                return false;
            }
        }

        return CublasDriver.TryDgemm(stream, transposeA, transposeB, m, n, k, devA, devB, devC);
    }

    private static void ValidateDoubleMatMulOperands(
        Tensor<double> a,
        Tensor<double> b,
        Tensor<double> c,
        bool transposeA,
        bool transposeB,
        out int m,
        out int k,
        out int n)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);

        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            throw new ArgumentException("Inputs must be 2D matrices.");

        m = transposeA ? a.Shape[1] : a.Shape[0];
        k = transposeA ? a.Shape[0] : a.Shape[1];
        int kB = transposeB ? b.Shape[1] : b.Shape[0];
        n = transposeB ? b.Shape[0] : b.Shape[1];

        if (k != kB)
            throw new ArgumentException($"Inner matrix dimensions mismatch: op(A) is [{m},{k}], op(B) is [{kB},{n}].");
        if (c.Shape[0] != m || c.Shape[1] != n)
            throw new ArgumentException($"Output dimension mismatch: C is [{c.Shape[0]},{c.Shape[1]}], expected [{m},{n}].");
    }
}
