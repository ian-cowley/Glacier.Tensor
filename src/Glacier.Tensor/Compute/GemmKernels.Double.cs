using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Compute;

/// <summary>
/// Cache-blocked, SIMD-vectorized IEEE FP64 (<c>double</c>) CPU GEMM kernels
/// with AVX-512 FMA, AVX2 FMA, ARM64 AdvSimd, and scalar fallbacks.
/// </summary>
public static unsafe class DoubleGemmKernels
{
    private const int BlockM = 32;
    private const int BlockN = 128;
    private const int BlockK = 128;

    /// <summary>
    /// Computes <c>C = A * B</c> on CPU using cache-blocked SIMD microkernels.
    /// </summary>
    public static void MatMul(Tensor<double> a, Tensor<double> b, Tensor<double> c, int maxDegreeOfParallelism = 0)
        => MatMul(a, b, c, transposeA: false, transposeB: false, maxDegreeOfParallelism);

    /// <summary>
    /// Computes <c>C = op(A) * op(B)</c> on CPU using cache-blocked SIMD microkernels.
    /// </summary>
    public static void MatMul(
        Tensor<double> a,
        Tensor<double> b,
        Tensor<double> c,
        bool transposeA,
        bool transposeB,
        int maxDegreeOfParallelism = 0)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);

        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            throw new ArgumentException("Inputs must be 2D matrices.");

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int kB = transposeB ? b.Shape[1] : b.Shape[0];
        int n = transposeB ? b.Shape[0] : b.Shape[1];

        if (k != kB)
            throw new ArgumentException($"Inner dimension mismatch: op(A) is [{m},{k}], op(B) is [{kB},{n}].");
        if (c.Shape[0] != m || c.Shape[1] != n)
            throw new ArgumentException($"Output dimension mismatch: C is [{c.Shape[0]},{c.Shape[1]}], expected [{m},{n}].");

        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.Fill(0.0);
            return;
        }

        Tensor<double>? aContig = null;
        Tensor<double>? bContig = null;
        Tensor<double>? cContig = null;

        try
        {
            double* pA = (a.IsContiguous && a.ElementOffset == 0) ? a.DataPointer : (aContig = a.Contiguous()).DataPointer;
            double* pB = (b.IsContiguous && b.ElementOffset == 0) ? b.DataPointer : (bContig = b.Contiguous()).DataPointer;
            double* pC = (c.IsContiguous && c.ElementOffset == 0) ? c.DataPointer : (cContig = c.Contiguous()).DataPointer;

            int lda = (aContig ?? a).Shape[1];
            int ldb = (bContig ?? b).Shape[1];
            int ldc = n;

            // Clear output once before K-blocked accumulation
            for (int i = 0; i < m; i++)
            {
                NativeMemory.Clear(pC + (long)i * ldc, (nuint)n * sizeof(double));
            }

            long work = (long)m * n * k;
            int workers = maxDegreeOfParallelism > 0 ? maxDegreeOfParallelism : Environment.ProcessorCount;
            if (workers == 1 || work < 1_048_576L || m < 16)
            {
                ComputeRange(pA, pB, pC, 0, m, n, k, lda, ldb, ldc, transposeA, transposeB);
            }
            else
            {
                int rowBlocks = (m + BlockM - 1) / BlockM;
                var opts = new ParallelOptions { MaxDegreeOfParallelism = Math.Min(workers, rowBlocks) };
                Parallel.For(0, rowBlocks, opts, blockIdx =>
                {
                    int mStart = blockIdx * BlockM;
                    int mEnd = Math.Min(mStart + BlockM, m);
                    ComputeRange(pA, pB, pC, mStart, mEnd, n, k, lda, ldb, ldc, transposeA, transposeB);
                });
            }

            if (cContig != null)
            {
                Tensor<double>.CopyElements(cContig, c);
            }
        }
        finally
        {
            aContig?.Dispose();
            bContig?.Dispose();
            cContig?.Dispose();
        }
    }

    private static void ComputeRange(
        double* pA,
        double* pB,
        double* pC,
        int mStart,
        int mEnd,
        int n,
        int k,
        int lda,
        int ldb,
        int ldc,
        bool transposeA,
        bool transposeB)
    {
        int packedLen = BlockK * BlockN;
        double[] packB = ArrayPool<double>.Shared.Rent(packedLen);
        try
        {
            fixed (double* pPackB = packB)
            {
                for (int n0 = 0; n0 < n; n0 += BlockN)
                {
                    int nb = Math.Min(BlockN, n - n0);
                    for (int k0 = 0; k0 < k; k0 += BlockK)
                    {
                        int kb = Math.Min(BlockK, k - k0);
                        PackPanelB(pB, pPackB, k0, kb, n0, nb, ldb, transposeB);

                        int i = mStart;
                        for (; i + 3 < mEnd; i += 4)
                        {
                            Accumulate4Rows(pA, pPackB, pC, i, n0, nb, k0, kb, lda, ldc, transposeA);
                        }
                        for (; i < mEnd; i++)
                        {
                            Accumulate1Row(pA, pPackB, pC, i, n0, nb, k0, kb, lda, ldc, transposeA);
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(packB);
        }
    }

    private static void PackPanelB(
        double* pB,
        double* dst,
        int k0,
        int kb,
        int n0,
        int nb,
        int ldb,
        bool transposeB)
    {
        if (!transposeB)
        {
            nuint copyBytes = (nuint)nb * sizeof(double);
            for (int kk = 0; kk < kb; kk++)
            {
                Buffer.MemoryCopy(
                    pB + (long)(k0 + kk) * ldb + n0,
                    dst + (long)kk * nb,
                    copyBytes,
                    copyBytes);
            }
        }
        else
        {
            for (int kk = 0; kk < kb; kk++)
            {
                double* dRow = dst + (long)kk * nb;
                int kIdx = k0 + kk;
                for (int jj = 0; jj < nb; jj++)
                {
                    dRow[jj] = pB[(long)(n0 + jj) * ldb + kIdx];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Accumulate4Rows(
        double* pA,
        double* pPackB,
        double* pC,
        int i,
        int n0,
        int nb,
        int k0,
        int kb,
        int lda,
        int ldc,
        bool transposeA)
    {
        double* c0 = pC + (long)i * ldc + n0;
        double* c1 = c0 + ldc;
        double* c2 = c1 + ldc;
        double* c3 = c2 + ldc;

        int j = 0;
        if (Avx512F.IsSupported)
        {
            for (; j + 7 < nb; j += 8)
            {
                var acc0 = Vector512.Load(c0 + j);
                var acc1 = Vector512.Load(c1 + j);
                var acc2 = Vector512.Load(c2 + j);
                var acc3 = Vector512.Load(c3 + j);

                for (int kk = 0; kk < kb; kk++)
                {
                    double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                    double a1 = transposeA ? pA[(long)(k0 + kk) * lda + i + 1] : pA[(long)(i + 1) * lda + (k0 + kk)];
                    double a2 = transposeA ? pA[(long)(k0 + kk) * lda + i + 2] : pA[(long)(i + 2) * lda + (k0 + kk)];
                    double a3 = transposeA ? pA[(long)(k0 + kk) * lda + i + 3] : pA[(long)(i + 3) * lda + (k0 + kk)];

                    var vb = Vector512.Load(pPackB + (long)kk * nb + j);
                    acc0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0), vb, acc0);
                    acc1 = Avx512F.FusedMultiplyAdd(Vector512.Create(a1), vb, acc1);
                    acc2 = Avx512F.FusedMultiplyAdd(Vector512.Create(a2), vb, acc2);
                    acc3 = Avx512F.FusedMultiplyAdd(Vector512.Create(a3), vb, acc3);
                }

                Vector512.Store(acc0, c0 + j);
                Vector512.Store(acc1, c1 + j);
                Vector512.Store(acc2, c2 + j);
                Vector512.Store(acc3, c3 + j);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported)
        {
            for (; j + 3 < nb; j += 4)
            {
                var acc0 = Vector256.Load(c0 + j);
                var acc1 = Vector256.Load(c1 + j);
                var acc2 = Vector256.Load(c2 + j);
                var acc3 = Vector256.Load(c3 + j);

                for (int kk = 0; kk < kb; kk++)
                {
                    double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                    double a1 = transposeA ? pA[(long)(k0 + kk) * lda + i + 1] : pA[(long)(i + 1) * lda + (k0 + kk)];
                    double a2 = transposeA ? pA[(long)(k0 + kk) * lda + i + 2] : pA[(long)(i + 2) * lda + (k0 + kk)];
                    double a3 = transposeA ? pA[(long)(k0 + kk) * lda + i + 3] : pA[(long)(i + 3) * lda + (k0 + kk)];

                    var vb = Vector256.Load(pPackB + (long)kk * nb + j);
                    acc0 = Fma.MultiplyAdd(Vector256.Create(a0), vb, acc0);
                    acc1 = Fma.MultiplyAdd(Vector256.Create(a1), vb, acc1);
                    acc2 = Fma.MultiplyAdd(Vector256.Create(a2), vb, acc2);
                    acc3 = Fma.MultiplyAdd(Vector256.Create(a3), vb, acc3);
                }

                Vector256.Store(acc0, c0 + j);
                Vector256.Store(acc1, c1 + j);
                Vector256.Store(acc2, c2 + j);
                Vector256.Store(acc3, c3 + j);
            }
        }
        else if (AdvSimd.Arm64.IsSupported)
        {
            for (; j + 1 < nb; j += 2)
            {
                var acc0 = Vector128.Load(c0 + j);
                var acc1 = Vector128.Load(c1 + j);
                var acc2 = Vector128.Load(c2 + j);
                var acc3 = Vector128.Load(c3 + j);

                for (int kk = 0; kk < kb; kk++)
                {
                    double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                    double a1 = transposeA ? pA[(long)(k0 + kk) * lda + i + 1] : pA[(long)(i + 1) * lda + (k0 + kk)];
                    double a2 = transposeA ? pA[(long)(k0 + kk) * lda + i + 2] : pA[(long)(i + 2) * lda + (k0 + kk)];
                    double a3 = transposeA ? pA[(long)(k0 + kk) * lda + i + 3] : pA[(long)(i + 3) * lda + (k0 + kk)];

                    var vb = Vector128.Load(pPackB + (long)kk * nb + j);
                    acc0 = AdvSimd.Arm64.FusedMultiplyAdd(acc0, Vector128.Create(a0), vb);
                    acc1 = AdvSimd.Arm64.FusedMultiplyAdd(acc1, Vector128.Create(a1), vb);
                    acc2 = AdvSimd.Arm64.FusedMultiplyAdd(acc2, Vector128.Create(a2), vb);
                    acc3 = AdvSimd.Arm64.FusedMultiplyAdd(acc3, Vector128.Create(a3), vb);
                }

                Vector128.Store(acc0, c0 + j);
                Vector128.Store(acc1, c1 + j);
                Vector128.Store(acc2, c2 + j);
                Vector128.Store(acc3, c3 + j);
            }
        }

        for (; j < nb; j++)
        {
            double s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
            for (int kk = 0; kk < kb; kk++)
            {
                double b = pPackB[(long)kk * nb + j];
                double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                double a1 = transposeA ? pA[(long)(k0 + kk) * lda + i + 1] : pA[(long)(i + 1) * lda + (k0 + kk)];
                double a2 = transposeA ? pA[(long)(k0 + kk) * lda + i + 2] : pA[(long)(i + 2) * lda + (k0 + kk)];
                double a3 = transposeA ? pA[(long)(k0 + kk) * lda + i + 3] : pA[(long)(i + 3) * lda + (k0 + kk)];
                s0 = Math.FusedMultiplyAdd(a0, b, s0);
                s1 = Math.FusedMultiplyAdd(a1, b, s1);
                s2 = Math.FusedMultiplyAdd(a2, b, s2);
                s3 = Math.FusedMultiplyAdd(a3, b, s3);
            }
            c0[j] = s0;
            c1[j] = s1;
            c2[j] = s2;
            c3[j] = s3;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Accumulate1Row(
        double* pA,
        double* pPackB,
        double* pC,
        int i,
        int n0,
        int nb,
        int k0,
        int kb,
        int lda,
        int ldc,
        bool transposeA)
    {
        double* c0 = pC + (long)i * ldc + n0;
        int j = 0;

        if (Avx512F.IsSupported)
        {
            for (; j + 7 < nb; j += 8)
            {
                var acc = Vector512.Load(c0 + j);
                for (int kk = 0; kk < kb; kk++)
                {
                    double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                    acc = Avx512F.FusedMultiplyAdd(Vector512.Create(a0), Vector512.Load(pPackB + (long)kk * nb + j), acc);
                }
                Vector512.Store(acc, c0 + j);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported)
        {
            for (; j + 3 < nb; j += 4)
            {
                var acc = Vector256.Load(c0 + j);
                for (int kk = 0; kk < kb; kk++)
                {
                    double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                    acc = Fma.MultiplyAdd(Vector256.Create(a0), Vector256.Load(pPackB + (long)kk * nb + j), acc);
                }
                Vector256.Store(acc, c0 + j);
            }
        }

        for (; j < nb; j++)
        {
            double s0 = c0[j];
            for (int kk = 0; kk < kb; kk++)
            {
                double a0 = transposeA ? pA[(long)(k0 + kk) * lda + i] : pA[(long)i * lda + (k0 + kk)];
                s0 = Math.FusedMultiplyAdd(a0, pPackB[(long)kk * nb + j], s0);
            }
            c0[j] = s0;
        }
    }
}
