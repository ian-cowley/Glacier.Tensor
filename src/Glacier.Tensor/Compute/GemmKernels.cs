using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics.Arm;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Compute;

/// <summary>
/// Hardware-intrinsic Cache-Blocked GEMM (General Matrix Multiply) Microkernels.
/// Implements AVX-512 FMA (8x16 / 4x16 tile), AVX2 FMA (8x8 / 4x8 tile), ARM64 AdvSimd / Vector128 (4x4 tile),
/// and cache-friendly panel packing for contiguous and transposed operands.
/// </summary>
public static unsafe partial class GemmKernels
{
    private const int DefaultBlockM = 64;
    private const int LargeBlockN = 128;
    private const int SmallBlockN = 64;
    private const int LargeBlockK = 128;
    private const int SmallBlockK = 64;

    [ThreadStatic]
    private static float[]? t_packA;

    [ThreadStatic]
    private static float[]? t_packB;

    private static readonly System.Threading.Tasks.ParallelOptions[] s_parallelOptionsCache = CreateParallelOptionsCache();

    private static System.Threading.Tasks.ParallelOptions[] CreateParallelOptionsCache()
    {
        var arr = new System.Threading.Tasks.ParallelOptions[65];
        for (int i = 1; i < arr.Length; i++)
        {
            arr[i] = new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = i };
        }
        return arr;
    }

    private static System.Threading.Tasks.ParallelOptions GetParallelOptions(int parallelism) =>
        (uint)parallelism < (uint)s_parallelOptionsCache.Length
            ? s_parallelOptionsCache[parallelism]
            : new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = parallelism };

    private static float[] GetPackBufferA(int minElements)
    {
        var buf = t_packA;
        if (buf == null || buf.Length < minElements)
        {
            buf = new float[minElements];
            t_packA = buf;
        }
        return buf;
    }

    private static float[] GetPackBufferB(int minElements)
    {
        var buf = t_packB;
        if (buf == null || buf.Length < minElements)
        {
            buf = new float[minElements];
            t_packB = buf;
        }
        return buf;
    }

    public static void MatMul(Tensor<float> a, Tensor<float> b, Tensor<float> c, int maxDegreeOfParallelism = 0)
        => MatMul(a, b, c, transposeA: false, transposeB: false, maxDegreeOfParallelism);

    public static void MatMul(
        Tensor<float> a,
        Tensor<float> b,
        Tensor<float> c,
        bool transposeA,
        bool transposeB,
        int maxDegreeOfParallelism = 0)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);

        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            throw new ArgumentException("Inputs must be 2D matrices.");

        int M = transposeA ? a.Shape[1] : a.Shape[0];
        int K = transposeA ? a.Shape[0] : a.Shape[1];
        int K_b = transposeB ? b.Shape[1] : b.Shape[0];
        int N = transposeB ? b.Shape[0] : b.Shape[1];

        if (K != K_b)
            throw new ArgumentException($"Inner dimension mismatch: op(A) is [{M},{K}], op(B) is [{K_b},{N}].");
        if (c.Shape[0] != M || c.Shape[1] != N)
            throw new ArgumentException($"Output dimension mismatch: C is [{c.Shape[0]},{c.Shape[1]}], expected [{M},{N}].");

        if (M == 0 || K == 0 || N == 0)
        {
            if (M > 0 && N > 0)
            {
                c.Fill(0.0f);
            }

            return;
        }

        Tensor<float>? aContig = null;
        Tensor<float>? bContig = null;
        Tensor<float>? cContig = null;

        try
        {
            float* pA = (a.IsContiguous && a.ElementOffset == 0) ? a.DataPointer : (aContig = a.Contiguous()).DataPointer;
            float* pB = (b.IsContiguous && b.ElementOffset == 0) ? b.DataPointer : (bContig = b.Contiguous()).DataPointer;
            float* pC = (c.IsContiguous && c.ElementOffset == 0) ? c.DataPointer : (cContig = c.Contiguous()).DataPointer;

            int ldaRaw = a.Shape[1];
            int ldbRaw = b.Shape[1];
            int ldc = N;

            if (cContig != null)
                cContig.Fill(0.0f);
            else
                c.Fill(0.0f);

            int parallelism = TensorConcurrency.GetEffectiveParallelism(maxDegreeOfParallelism);
            long totalOps = (long)M * N * K;

            int blockM = DefaultBlockM;
            int blockN = (Vector512.IsHardwareAccelerated && N >= 512) ? LargeBlockN : SmallBlockN;
            int blockK = (K >= 512 && N >= 512) ? LargeBlockK : SmallBlockK;

            int numMBlocks = (M + blockM - 1) / blockM;
            int numNBlocks = (N + blockN - 1) / blockN;
            bool usePackB = transposeB || ldbRaw > blockN;
            int packACap = blockM * blockK;
            int packBCap = blockK * blockN;

            if (parallelism <= 1 || totalOps < 64 * 64 * 64 || (numMBlocks * numNBlocks) <= 1)
            {
                float[]? packABuf = transposeA ? GetPackBufferA(packACap) : null;
                float[]? packBBuf = usePackB ? GetPackBufferB(packBCap) : null;

                fixed (float* pPackA = packABuf)
                fixed (float* pPackB = packBBuf)
                {
                    for (int n0 = 0; n0 < N; n0 += blockN)
                    {
                        int n_len = Math.Min(blockN, N - n0);
                        for (int k0 = 0; k0 < K; k0 += blockK)
                        {
                            int k_len = Math.Min(blockK, K - k0);
                            float* blockB;
                            int ldb;
                            if (usePackB)
                            {
                                PackBPanel(pB, ldbRaw, pPackB, k0, n0, k_len, n_len, transposeB);
                                blockB = pPackB;
                                ldb = n_len;
                            }
                            else
                            {
                                blockB = pB + (long)k0 * ldbRaw + n0;
                                ldb = ldbRaw;
                            }

                            bool accumulateC = k0 > 0;
                            for (int m0 = 0; m0 < M; m0 += blockM)
                            {
                                int m_len = Math.Min(blockM, M - m0);
                                ExecuteBlockWithPackedB(
                                    pA, blockB, pC,
                                    ldaRaw, ldb, ldc,
                                    m0, n0, k0, m_len, n_len, k_len,
                                    transposeA, accumulateC, pPackA);
                            }
                        }
                    }
                }
            }
            else
            {
                int targetTasks = Math.Min(numMBlocks * numNBlocks, Math.Max(parallelism * 2, numNBlocks));
                int mSplits = Math.Clamp((targetTasks + numNBlocks - 1) / numNBlocks, 1, numMBlocks);
                int mBlocksPerSplit = (numMBlocks + mSplits - 1) / mSplits;
                mSplits = (numMBlocks + mBlocksPerSplit - 1) / mBlocksPerSplit;
                int totalTasks = numNBlocks * mSplits;

                var parallelOptions = GetParallelOptions(parallelism);

                System.Threading.Tasks.Parallel.For(0, totalTasks, parallelOptions, taskIdx =>
                {
                    int nBlock = taskIdx / mSplits;
                    int mSplit = taskIdx % mSplits;

                    int n0 = nBlock * blockN;
                    int n_len = Math.Min(blockN, N - n0);

                    int mBlockStart = mSplit * mBlocksPerSplit;
                    int mBlockEnd = Math.Min(numMBlocks, mBlockStart + mBlocksPerSplit);

                    float[]? packABuf = transposeA ? GetPackBufferA(packACap) : null;
                    float[]? packBBuf = usePackB ? GetPackBufferB(packBCap) : null;

                    fixed (float* pPackA = packABuf)
                    fixed (float* pPackB = packBBuf)
                    {
                        for (int k0 = 0; k0 < K; k0 += blockK)
                        {
                            int k_len = Math.Min(blockK, K - k0);
                            float* blockB;
                            int ldb;
                            if (usePackB)
                            {
                                PackBPanel(pB, ldbRaw, pPackB, k0, n0, k_len, n_len, transposeB);
                                blockB = pPackB;
                                ldb = n_len;
                            }
                            else
                            {
                                blockB = pB + (long)k0 * ldbRaw + n0;
                                ldb = ldbRaw;
                            }

                            bool accumulateC = k0 > 0;
                            for (int mb = mBlockStart; mb < mBlockEnd; mb++)
                            {
                                int m0 = mb * blockM;
                                int m_len = Math.Min(blockM, M - m0);
                                ExecuteBlockWithPackedB(
                                    pA, blockB, pC,
                                    ldaRaw, ldb, ldc,
                                    m0, n0, k0, m_len, n_len, k_len,
                                    transposeA, accumulateC, pPackA);
                            }
                        }
                    }
                });
            }

            if (cContig != null)
            {
                Tensor<float>.CopyElements(cContig, c);
            }
        }
        finally
        {
            aContig?.Dispose();
            bContig?.Dispose();
            cContig?.Dispose();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ExecuteBlockWithPackedB(
        float* pA,
        float* blockB,
        float* pC,
        int ldaRaw,
        int ldb,
        int ldc,
        int m0,
        int n0,
        int k0,
        int m_len,
        int n_len,
        int k_len,
        bool transposeA,
        bool accumulateC,
        float* pPackA)
    {
        float* blockA;
        int lda;
        if (transposeA)
        {
            PackTransposedAPanel(pA, ldaRaw, pPackA, m0, k0, m_len, k_len);
            blockA = pPackA;
            lda = k_len;
        }
        else
        {
            blockA = pA + (long)m0 * ldaRaw + k0;
            lda = ldaRaw;
        }

        BlockMultiply(
            blockA,
            blockB,
            pC + (long)m0 * ldc + n0,
            lda, ldb, ldc,
            m_len, n_len, k_len,
            accumulateC);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackTransposedAPanel(float* srcA, int ldaSrc, float* dst, int m0, int k0, int mLen, int kLen)
    {
        // A is stored as [K, M]; block is A^T[m0..m0+mLen, k0..k0+kLen] = A[k0..k0+kLen, m0..m0+mLen]
        for (int m = 0; m < mLen; m++)
        {
            float* dstRow = dst + (long)m * kLen;
            int colSrc = m0 + m;
            for (int k = 0; k < kLen; k++)
            {
                dstRow[k] = srcA[(long)(k0 + k) * ldaSrc + colSrc];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackBPanel(float* srcB, int ldbSrc, float* dst, int k0, int n0, int kLen, int nLen, bool transposeB)
    {
        if (!transposeB)
        {
            for (int k = 0; k < kLen; k++)
            {
                Unsafe.CopyBlockUnaligned(
                    dst + (long)k * nLen,
                    srcB + (long)(k0 + k) * ldbSrc + n0,
                    (uint)(nLen * sizeof(float)));
            }
        }
        else
        {
            // B is stored as [N, K]; pack B^T[k0..k0+kLen, n0..n0+nLen] into [kLen, nLen]
            for (int k = 0; k < kLen; k++)
            {
                float* dstRow = dst + (long)k * nLen;
                int colSrc = k0 + k;
                for (int n = 0; n < nLen; n++)
                {
                    dstRow[n] = srcB[(long)(n0 + n) * ldbSrc + colSrc];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BlockMultiply(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int M, int N, int K,
        bool accumulateC)
    {
        int m = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            for (; m + 8 <= M; m += 8)
            {
                int n = 0;
                for (; n + 32 <= N; n += 32)
                {
                    MicroKernelGemmAvx512_8x32(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K, accumulateC);
                }

                for (; n + 16 <= N; n += 16)
                {
                    MicroKernelGemmAvx512_8x16(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 8 <= N; n += 8)
                {
                    MicroKernelGemmAvx2_8x8(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmVec128_4x4(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, K);
                    MicroKernelGemmVec128_4x4(A + (long)(m + 4) * lda, B + n, C + (long)(m + 4) * ldc + n, lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 8, K);
                }
            }

            for (; m + 4 <= M; m += 4)
            {
                int n = 0;
                for (; n + 16 <= N; n += 16)
                {
                    MicroKernelGemmAvx512_4x16(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 8 <= N; n += 8)
                {
                    MicroKernelGemmAvx2_4x8(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmVec128_4x4(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 4, K);
                }
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            for (; m + 8 <= M; m += 8)
            {
                int n = 0;
                for (; n + 8 <= N; n += 8)
                {
                    MicroKernelGemmAvx2_8x8(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmVec128_4x4(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, K);
                    MicroKernelGemmVec128_4x4(A + (long)(m + 4) * lda, B + n, C + (long)(m + 4) * ldc + n, lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 8, K);
                }
            }

            for (; m + 4 <= M; m += 4)
            {
                int n = 0;
                for (; n + 8 <= N; n += 8)
                {
                    MicroKernelGemmAvx2_4x8(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmVec128_4x4(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 4, K);
                }
            }
        }
        else if (AdvSimd.Arm64.IsSupported)
        {
            for (; m + 8 <= M; m += 8)
            {
                int n = 0;
                for (; n + 12 <= N; n += 12)
                {
                    MicroKernelGemmAdvSimd_8x12(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 8 <= N; n += 8)
                {
                    MicroKernelGemmAdvSimd_8x8(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmAdvSimd_4x4(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                    MicroKernelGemmAdvSimd_4x4(
                        A + (long)(m + 4) * lda,
                        B + n,
                        C + (long)(m + 4) * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 8, K);
                }
            }

            for (; m + 4 <= M; m += 4)
            {
                int n = 0;
                for (; n + 8 <= N; n += 8)
                {
                    MicroKernelGemmAdvSimd_4x8(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmAdvSimd_4x4(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 4, K);
                }
            }
        }
        else if (AdvSimd.IsSupported || Vector128.IsHardwareAccelerated)
        {
            for (; m + 4 <= M; m += 4)
            {
                int n = 0;
                for (; n + 4 <= N; n += 4)
                {
                    MicroKernelGemmAdvSimd_4x4(
                        A + (long)m * lda,
                        B + n,
                        C + (long)m * ldc + n,
                        lda, ldb, ldc, K);
                }

                for (; n < N; n++)
                {
                    ScalarColumn(A + (long)m * lda, B + n, C + (long)m * ldc + n, lda, ldb, ldc, 4, K);
                }
            }
        }

        // Vectorized remainder rows
        for (; m < M; m++)
        {
            float* aRow = A + (long)m * lda;
            float* cRow = C + (long)m * ldc;
            int n = 0;

            if (Vector512.IsHardwareAccelerated)
            {
                for (; n + 16 <= N; n += 16)
                {
                    var acc = Vector512.Load(cRow + n);
                    for (int k = 0; k < K; k++)
                    {
                        var va = Vector512.Create(aRow[k]);
                        var vb = Vector512.Load(B + (long)k * ldb + n);
                        acc = Avx512F.IsSupported ? Avx512F.FusedMultiplyAdd(va, vb, acc) : acc + va * vb;
                    }
                    Vector512.Store(acc, cRow + n);
                }
            }

            if (Vector256.IsHardwareAccelerated)
            {
                for (; n + 8 <= N; n += 8)
                {
                    var acc = Vector256.Load(cRow + n);
                    for (int k = 0; k < K; k++)
                    {
                        var va = Vector256.Create(aRow[k]);
                        var vb = Vector256.Load(B + (long)k * ldb + n);
                        acc = Fma.IsSupported ? Fma.MultiplyAdd(va, vb, acc) : acc + va * vb;
                    }
                    Vector256.Store(acc, cRow + n);
                }
            }

            if (Vector128.IsHardwareAccelerated)
            {
                for (; n + 4 <= N; n += 4)
                {
                    var acc = Vector128.Load(cRow + n);
                    for (int k = 0; k < K; k++)
                    {
                        var va = Vector128.Create(aRow[k]);
                        var vb = Vector128.Load(B + (long)k * ldb + n);
                        acc = acc + va * vb;
                    }
                    Vector128.Store(acc, cRow + n);
                }
            }

            for (; n < N; n++)
            {
                float sum = 0f;
                for (int k = 0; k < K; k++)
                {
                    sum += aRow[k] * B[(long)k * ldb + n];
                }
                cRow[n] += sum;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAdvSimd_8x12(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        // 24 accumulator regs + 3 B regs + 1 broadcast A reg = 28 <= 32 ARM64 NEON regs.
        float* c0Ptr = C;
        float* c1Ptr = c0Ptr + ldc;
        float* c2Ptr = c1Ptr + ldc;
        float* c3Ptr = c2Ptr + ldc;
        float* c4Ptr = c3Ptr + ldc;
        float* c5Ptr = c4Ptr + ldc;
        float* c6Ptr = c5Ptr + ldc;
        float* c7Ptr = c6Ptr + ldc;

        Vector128<float> c00 = Vector128.Load(c0Ptr); Vector128<float> c01 = Vector128.Load(c0Ptr + 4); Vector128<float> c02 = Vector128.Load(c0Ptr + 8);
        Vector128<float> c10 = Vector128.Load(c1Ptr); Vector128<float> c11 = Vector128.Load(c1Ptr + 4); Vector128<float> c12 = Vector128.Load(c1Ptr + 8);
        Vector128<float> c20 = Vector128.Load(c2Ptr); Vector128<float> c21 = Vector128.Load(c2Ptr + 4); Vector128<float> c22 = Vector128.Load(c2Ptr + 8);
        Vector128<float> c30 = Vector128.Load(c3Ptr); Vector128<float> c31 = Vector128.Load(c3Ptr + 4); Vector128<float> c32 = Vector128.Load(c3Ptr + 8);
        Vector128<float> c40 = Vector128.Load(c4Ptr); Vector128<float> c41 = Vector128.Load(c4Ptr + 4); Vector128<float> c42 = Vector128.Load(c4Ptr + 8);
        Vector128<float> c50 = Vector128.Load(c5Ptr); Vector128<float> c51 = Vector128.Load(c5Ptr + 4); Vector128<float> c52 = Vector128.Load(c5Ptr + 8);
        Vector128<float> c60 = Vector128.Load(c6Ptr); Vector128<float> c61 = Vector128.Load(c6Ptr + 4); Vector128<float> c62 = Vector128.Load(c6Ptr + 8);
        Vector128<float> c70 = Vector128.Load(c7Ptr); Vector128<float> c71 = Vector128.Load(c7Ptr + 4); Vector128<float> c72 = Vector128.Load(c7Ptr + 8);

        float* a0 = A;
        float* a1 = a0 + lda;
        float* a2 = a1 + lda;
        float* a3 = a2 + lda;
        float* a4 = a3 + lda;
        float* a5 = a4 + lda;
        float* a6 = a5 + lda;
        float* a7 = a6 + lda;
        float* bPtr = B;

        for (int k = 0; k < K; k++)
        {
            Vector128<float> b0 = Vector128.Load(bPtr);
            Vector128<float> b1 = Vector128.Load(bPtr + 4);
            Vector128<float> b2 = Vector128.Load(bPtr + 8);
            bPtr += ldb;

            Vector128<float> va = Vector128.Create(a0[k]);
            c00 = AdvSimd.FusedMultiplyAdd(c00, va, b0); c01 = AdvSimd.FusedMultiplyAdd(c01, va, b1); c02 = AdvSimd.FusedMultiplyAdd(c02, va, b2);
            va = Vector128.Create(a1[k]);
            c10 = AdvSimd.FusedMultiplyAdd(c10, va, b0); c11 = AdvSimd.FusedMultiplyAdd(c11, va, b1); c12 = AdvSimd.FusedMultiplyAdd(c12, va, b2);
            va = Vector128.Create(a2[k]);
            c20 = AdvSimd.FusedMultiplyAdd(c20, va, b0); c21 = AdvSimd.FusedMultiplyAdd(c21, va, b1); c22 = AdvSimd.FusedMultiplyAdd(c22, va, b2);
            va = Vector128.Create(a3[k]);
            c30 = AdvSimd.FusedMultiplyAdd(c30, va, b0); c31 = AdvSimd.FusedMultiplyAdd(c31, va, b1); c32 = AdvSimd.FusedMultiplyAdd(c32, va, b2);
            va = Vector128.Create(a4[k]);
            c40 = AdvSimd.FusedMultiplyAdd(c40, va, b0); c41 = AdvSimd.FusedMultiplyAdd(c41, va, b1); c42 = AdvSimd.FusedMultiplyAdd(c42, va, b2);
            va = Vector128.Create(a5[k]);
            c50 = AdvSimd.FusedMultiplyAdd(c50, va, b0); c51 = AdvSimd.FusedMultiplyAdd(c51, va, b1); c52 = AdvSimd.FusedMultiplyAdd(c52, va, b2);
            va = Vector128.Create(a6[k]);
            c60 = AdvSimd.FusedMultiplyAdd(c60, va, b0); c61 = AdvSimd.FusedMultiplyAdd(c61, va, b1); c62 = AdvSimd.FusedMultiplyAdd(c62, va, b2);
            va = Vector128.Create(a7[k]);
            c70 = AdvSimd.FusedMultiplyAdd(c70, va, b0); c71 = AdvSimd.FusedMultiplyAdd(c71, va, b1); c72 = AdvSimd.FusedMultiplyAdd(c72, va, b2);
        }

        Vector128.Store(c00, c0Ptr); Vector128.Store(c01, c0Ptr + 4); Vector128.Store(c02, c0Ptr + 8);
        Vector128.Store(c10, c1Ptr); Vector128.Store(c11, c1Ptr + 4); Vector128.Store(c12, c1Ptr + 8);
        Vector128.Store(c20, c2Ptr); Vector128.Store(c21, c2Ptr + 4); Vector128.Store(c22, c2Ptr + 8);
        Vector128.Store(c30, c3Ptr); Vector128.Store(c31, c3Ptr + 4); Vector128.Store(c32, c3Ptr + 8);
        Vector128.Store(c40, c4Ptr); Vector128.Store(c41, c4Ptr + 4); Vector128.Store(c42, c4Ptr + 8);
        Vector128.Store(c50, c5Ptr); Vector128.Store(c51, c5Ptr + 4); Vector128.Store(c52, c5Ptr + 8);
        Vector128.Store(c60, c6Ptr); Vector128.Store(c61, c6Ptr + 4); Vector128.Store(c62, c6Ptr + 8);
        Vector128.Store(c70, c7Ptr); Vector128.Store(c71, c7Ptr + 4); Vector128.Store(c72, c7Ptr + 8);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAdvSimd_8x8(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        float* c0Ptr = C;
        float* c1Ptr = c0Ptr + ldc;
        float* c2Ptr = c1Ptr + ldc;
        float* c3Ptr = c2Ptr + ldc;
        float* c4Ptr = c3Ptr + ldc;
        float* c5Ptr = c4Ptr + ldc;
        float* c6Ptr = c5Ptr + ldc;
        float* c7Ptr = c6Ptr + ldc;

        Vector128<float> c00 = Vector128.Load(c0Ptr); Vector128<float> c01 = Vector128.Load(c0Ptr + 4);
        Vector128<float> c10 = Vector128.Load(c1Ptr); Vector128<float> c11 = Vector128.Load(c1Ptr + 4);
        Vector128<float> c20 = Vector128.Load(c2Ptr); Vector128<float> c21 = Vector128.Load(c2Ptr + 4);
        Vector128<float> c30 = Vector128.Load(c3Ptr); Vector128<float> c31 = Vector128.Load(c3Ptr + 4);
        Vector128<float> c40 = Vector128.Load(c4Ptr); Vector128<float> c41 = Vector128.Load(c4Ptr + 4);
        Vector128<float> c50 = Vector128.Load(c5Ptr); Vector128<float> c51 = Vector128.Load(c5Ptr + 4);
        Vector128<float> c60 = Vector128.Load(c6Ptr); Vector128<float> c61 = Vector128.Load(c6Ptr + 4);
        Vector128<float> c70 = Vector128.Load(c7Ptr); Vector128<float> c71 = Vector128.Load(c7Ptr + 4);

        float* a0 = A;
        float* a1 = a0 + lda;
        float* a2 = a1 + lda;
        float* a3 = a2 + lda;
        float* a4 = a3 + lda;
        float* a5 = a4 + lda;
        float* a6 = a5 + lda;
        float* a7 = a6 + lda;
        float* bPtr = B;

        for (int k = 0; k < K; k++)
        {
            Vector128<float> b0 = Vector128.Load(bPtr);
            Vector128<float> b1 = Vector128.Load(bPtr + 4);
            bPtr += ldb;

            Vector128<float> va = Vector128.Create(a0[k]);
            c00 = AdvSimd.FusedMultiplyAdd(c00, va, b0); c01 = AdvSimd.FusedMultiplyAdd(c01, va, b1);
            va = Vector128.Create(a1[k]);
            c10 = AdvSimd.FusedMultiplyAdd(c10, va, b0); c11 = AdvSimd.FusedMultiplyAdd(c11, va, b1);
            va = Vector128.Create(a2[k]);
            c20 = AdvSimd.FusedMultiplyAdd(c20, va, b0); c21 = AdvSimd.FusedMultiplyAdd(c21, va, b1);
            va = Vector128.Create(a3[k]);
            c30 = AdvSimd.FusedMultiplyAdd(c30, va, b0); c31 = AdvSimd.FusedMultiplyAdd(c31, va, b1);
            va = Vector128.Create(a4[k]);
            c40 = AdvSimd.FusedMultiplyAdd(c40, va, b0); c41 = AdvSimd.FusedMultiplyAdd(c41, va, b1);
            va = Vector128.Create(a5[k]);
            c50 = AdvSimd.FusedMultiplyAdd(c50, va, b0); c51 = AdvSimd.FusedMultiplyAdd(c51, va, b1);
            va = Vector128.Create(a6[k]);
            c60 = AdvSimd.FusedMultiplyAdd(c60, va, b0); c61 = AdvSimd.FusedMultiplyAdd(c61, va, b1);
            va = Vector128.Create(a7[k]);
            c70 = AdvSimd.FusedMultiplyAdd(c70, va, b0); c71 = AdvSimd.FusedMultiplyAdd(c71, va, b1);
        }

        Vector128.Store(c00, c0Ptr); Vector128.Store(c01, c0Ptr + 4);
        Vector128.Store(c10, c1Ptr); Vector128.Store(c11, c1Ptr + 4);
        Vector128.Store(c20, c2Ptr); Vector128.Store(c21, c2Ptr + 4);
        Vector128.Store(c30, c3Ptr); Vector128.Store(c31, c3Ptr + 4);
        Vector128.Store(c40, c4Ptr); Vector128.Store(c41, c4Ptr + 4);
        Vector128.Store(c50, c5Ptr); Vector128.Store(c51, c5Ptr + 4);
        Vector128.Store(c60, c6Ptr); Vector128.Store(c61, c6Ptr + 4);
        Vector128.Store(c70, c7Ptr); Vector128.Store(c71, c7Ptr + 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAdvSimd_4x8(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        float* c0Ptr = C;
        float* c1Ptr = c0Ptr + ldc;
        float* c2Ptr = c1Ptr + ldc;
        float* c3Ptr = c2Ptr + ldc;

        Vector128<float> c00 = Vector128.Load(c0Ptr); Vector128<float> c01 = Vector128.Load(c0Ptr + 4);
        Vector128<float> c10 = Vector128.Load(c1Ptr); Vector128<float> c11 = Vector128.Load(c1Ptr + 4);
        Vector128<float> c20 = Vector128.Load(c2Ptr); Vector128<float> c21 = Vector128.Load(c2Ptr + 4);
        Vector128<float> c30 = Vector128.Load(c3Ptr); Vector128<float> c31 = Vector128.Load(c3Ptr + 4);

        float* a0 = A;
        float* a1 = a0 + lda;
        float* a2 = a1 + lda;
        float* a3 = a2 + lda;
        float* bPtr = B;

        for (int k = 0; k < K; k++)
        {
            Vector128<float> b0 = Vector128.Load(bPtr);
            Vector128<float> b1 = Vector128.Load(bPtr + 4);
            bPtr += ldb;

            Vector128<float> va = Vector128.Create(a0[k]);
            c00 = AdvSimd.FusedMultiplyAdd(c00, va, b0); c01 = AdvSimd.FusedMultiplyAdd(c01, va, b1);
            va = Vector128.Create(a1[k]);
            c10 = AdvSimd.FusedMultiplyAdd(c10, va, b0); c11 = AdvSimd.FusedMultiplyAdd(c11, va, b1);
            va = Vector128.Create(a2[k]);
            c20 = AdvSimd.FusedMultiplyAdd(c20, va, b0); c21 = AdvSimd.FusedMultiplyAdd(c21, va, b1);
            va = Vector128.Create(a3[k]);
            c30 = AdvSimd.FusedMultiplyAdd(c30, va, b0); c31 = AdvSimd.FusedMultiplyAdd(c31, va, b1);
        }

        Vector128.Store(c00, c0Ptr); Vector128.Store(c01, c0Ptr + 4);
        Vector128.Store(c10, c1Ptr); Vector128.Store(c11, c1Ptr + 4);
        Vector128.Store(c20, c2Ptr); Vector128.Store(c21, c2Ptr + 4);
        Vector128.Store(c30, c3Ptr); Vector128.Store(c31, c3Ptr + 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAdvSimd_4x4(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        if (AdvSimd.IsSupported)
        {
            Vector128<float> c0 = Vector128.Load(C + 0 * ldc);
            Vector128<float> c1 = Vector128.Load(C + 1 * ldc);
            Vector128<float> c2 = Vector128.Load(C + 2 * ldc);
            Vector128<float> c3 = Vector128.Load(C + 3 * ldc);

            for (int k = 0; k < K; k++)
            {
                Vector128<float> bRow = Vector128.Load(B + (long)k * ldb);
                c0 = AdvSimd.FusedMultiplyAdd(c0, Vector128.Create(*(A + 0 * lda + k)), bRow);
                c1 = AdvSimd.FusedMultiplyAdd(c1, Vector128.Create(*(A + 1 * lda + k)), bRow);
                c2 = AdvSimd.FusedMultiplyAdd(c2, Vector128.Create(*(A + 2 * lda + k)), bRow);
                c3 = AdvSimd.FusedMultiplyAdd(c3, Vector128.Create(*(A + 3 * lda + k)), bRow);
            }

            Vector128.Store(c0, C + 0 * ldc);
            Vector128.Store(c1, C + 1 * ldc);
            Vector128.Store(c2, C + 2 * ldc);
            Vector128.Store(c3, C + 3 * ldc);
        }
        else
        {
            MicroKernelGemmVec128_4x4(A, B, C, lda, ldb, ldc, K);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MicroKernelGemmVec128_4x4(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        Vector128<float> c0 = Vector128.Load(C + 0 * ldc);
        Vector128<float> c1 = Vector128.Load(C + 1 * ldc);
        Vector128<float> c2 = Vector128.Load(C + 2 * ldc);
        Vector128<float> c3 = Vector128.Load(C + 3 * ldc);

        for (int k = 0; k < K; k++)
        {
            Vector128<float> bRow = Vector128.Load(B + (long)k * ldb);
            if (Fma.IsSupported)
            {
                c0 = Fma.MultiplyAdd(Vector128.Create(*(A + 0 * lda + k)), bRow, c0);
                c1 = Fma.MultiplyAdd(Vector128.Create(*(A + 1 * lda + k)), bRow, c1);
                c2 = Fma.MultiplyAdd(Vector128.Create(*(A + 2 * lda + k)), bRow, c2);
                c3 = Fma.MultiplyAdd(Vector128.Create(*(A + 3 * lda + k)), bRow, c3);
            }
            else
            {
                c0 = Vector128.Add(c0, Vector128.Multiply(Vector128.Create(*(A + 0 * lda + k)), bRow));
                c1 = Vector128.Add(c1, Vector128.Multiply(Vector128.Create(*(A + 1 * lda + k)), bRow));
                c2 = Vector128.Add(c2, Vector128.Multiply(Vector128.Create(*(A + 2 * lda + k)), bRow));
                c3 = Vector128.Add(c3, Vector128.Multiply(Vector128.Create(*(A + 3 * lda + k)), bRow));
            }
        }

        Vector128.Store(c0, C + 0 * ldc);
        Vector128.Store(c1, C + 1 * ldc);
        Vector128.Store(c2, C + 2 * ldc);
        Vector128.Store(c3, C + 3 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScalarColumn(float* A, float* B, float* C, int lda, int ldb, int ldc, int rows, int K)
    {
        for (int r = 0; r < rows; r++)
        {
            float sum = 0f;
            for (int k = 0; k < K; k++)
            {
                sum += A[(long)r * lda + k] * B[(long)k * ldb];
            }
            C[(long)r * ldc] += sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MicroKernelGemmAvx512_8x32(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K,
        bool accumulateC)
    {
        Vector512<float> c00, c01, c10, c11, c20, c21, c30, c31;
        Vector512<float> c40, c41, c50, c51, c60, c61, c70, c71;

        float* c0Ptr = C;
        float* c1Ptr = c0Ptr + ldc;
        float* c2Ptr = c1Ptr + ldc;
        float* c3Ptr = c2Ptr + ldc;
        float* c4Ptr = c3Ptr + ldc;
        float* c5Ptr = c4Ptr + ldc;
        float* c6Ptr = c5Ptr + ldc;
        float* c7Ptr = c6Ptr + ldc;

        if (accumulateC)
        {
            c00 = Vector512.Load(c0Ptr);      c01 = Vector512.Load(c0Ptr + 16);
            c10 = Vector512.Load(c1Ptr);      c11 = Vector512.Load(c1Ptr + 16);
            c20 = Vector512.Load(c2Ptr);      c21 = Vector512.Load(c2Ptr + 16);
            c30 = Vector512.Load(c3Ptr);      c31 = Vector512.Load(c3Ptr + 16);
            c40 = Vector512.Load(c4Ptr);      c41 = Vector512.Load(c4Ptr + 16);
            c50 = Vector512.Load(c5Ptr);      c51 = Vector512.Load(c5Ptr + 16);
            c60 = Vector512.Load(c6Ptr);      c61 = Vector512.Load(c6Ptr + 16);
            c70 = Vector512.Load(c7Ptr);      c71 = Vector512.Load(c7Ptr + 16);
        }
        else
        {
            c00 = Vector512<float>.Zero; c01 = Vector512<float>.Zero;
            c10 = Vector512<float>.Zero; c11 = Vector512<float>.Zero;
            c20 = Vector512<float>.Zero; c21 = Vector512<float>.Zero;
            c30 = Vector512<float>.Zero; c31 = Vector512<float>.Zero;
            c40 = Vector512<float>.Zero; c41 = Vector512<float>.Zero;
            c50 = Vector512<float>.Zero; c51 = Vector512<float>.Zero;
            c60 = Vector512<float>.Zero; c61 = Vector512<float>.Zero;
            c70 = Vector512<float>.Zero; c71 = Vector512<float>.Zero;
        }

        float* a0 = A;
        float* a1 = a0 + lda;
        float* a2 = a1 + lda;
        float* a3 = a2 + lda;
        float* a4 = a3 + lda;
        float* a5 = a4 + lda;
        float* a6 = a5 + lda;
        float* a7 = a6 + lda;
        float* bPtr = B;

        int k = 0;
        for (; k + 4 <= K; k += 4)
        {
            for (int u = 0; u < 4; u++)
            {
                Vector512<float> b0 = Vector512.Load(bPtr);
                Vector512<float> b1 = Vector512.Load(bPtr + 16);
                bPtr += ldb;

                var va0 = Vector512.Create(a0[k + u]);
                c00 = Avx512F.FusedMultiplyAdd(va0, b0, c00);
                c01 = Avx512F.FusedMultiplyAdd(va0, b1, c01);

                var va1 = Vector512.Create(a1[k + u]);
                c10 = Avx512F.FusedMultiplyAdd(va1, b0, c10);
                c11 = Avx512F.FusedMultiplyAdd(va1, b1, c11);

                var va2 = Vector512.Create(a2[k + u]);
                c20 = Avx512F.FusedMultiplyAdd(va2, b0, c20);
                c21 = Avx512F.FusedMultiplyAdd(va2, b1, c21);

                var va3 = Vector512.Create(a3[k + u]);
                c30 = Avx512F.FusedMultiplyAdd(va3, b0, c30);
                c31 = Avx512F.FusedMultiplyAdd(va3, b1, c31);

                var va4 = Vector512.Create(a4[k + u]);
                c40 = Avx512F.FusedMultiplyAdd(va4, b0, c40);
                c41 = Avx512F.FusedMultiplyAdd(va4, b1, c41);

                var va5 = Vector512.Create(a5[k + u]);
                c50 = Avx512F.FusedMultiplyAdd(va5, b0, c50);
                c51 = Avx512F.FusedMultiplyAdd(va5, b1, c51);

                var va6 = Vector512.Create(a6[k + u]);
                c60 = Avx512F.FusedMultiplyAdd(va6, b0, c60);
                c61 = Avx512F.FusedMultiplyAdd(va6, b1, c61);

                var va7 = Vector512.Create(a7[k + u]);
                c70 = Avx512F.FusedMultiplyAdd(va7, b0, c70);
                c71 = Avx512F.FusedMultiplyAdd(va7, b1, c71);
            }
        }

        for (; k < K; k++)
        {
            Vector512<float> b0 = Vector512.Load(bPtr);
            Vector512<float> b1 = Vector512.Load(bPtr + 16);
            bPtr += ldb;

            var va0 = Vector512.Create(a0[k]);
            c00 = Avx512F.FusedMultiplyAdd(va0, b0, c00);
            c01 = Avx512F.FusedMultiplyAdd(va0, b1, c01);

            var va1 = Vector512.Create(a1[k]);
            c10 = Avx512F.FusedMultiplyAdd(va1, b0, c10);
            c11 = Avx512F.FusedMultiplyAdd(va1, b1, c11);

            var va2 = Vector512.Create(a2[k]);
            c20 = Avx512F.FusedMultiplyAdd(va2, b0, c20);
            c21 = Avx512F.FusedMultiplyAdd(va2, b1, c21);

            var va3 = Vector512.Create(a3[k]);
            c30 = Avx512F.FusedMultiplyAdd(va3, b0, c30);
            c31 = Avx512F.FusedMultiplyAdd(va3, b1, c31);

            var va4 = Vector512.Create(a4[k]);
            c40 = Avx512F.FusedMultiplyAdd(va4, b0, c40);
            c41 = Avx512F.FusedMultiplyAdd(va4, b1, c41);

            var va5 = Vector512.Create(a5[k]);
            c50 = Avx512F.FusedMultiplyAdd(va5, b0, c50);
            c51 = Avx512F.FusedMultiplyAdd(va5, b1, c51);

            var va6 = Vector512.Create(a6[k]);
            c60 = Avx512F.FusedMultiplyAdd(va6, b0, c60);
            c61 = Avx512F.FusedMultiplyAdd(va6, b1, c61);

            var va7 = Vector512.Create(a7[k]);
            c70 = Avx512F.FusedMultiplyAdd(va7, b0, c70);
            c71 = Avx512F.FusedMultiplyAdd(va7, b1, c71);
        }

        Vector512.Store(c00, c0Ptr); Vector512.Store(c01, c0Ptr + 16);
        Vector512.Store(c10, c1Ptr); Vector512.Store(c11, c1Ptr + 16);
        Vector512.Store(c20, c2Ptr); Vector512.Store(c21, c2Ptr + 16);
        Vector512.Store(c30, c3Ptr); Vector512.Store(c31, c3Ptr + 16);
        Vector512.Store(c40, c4Ptr); Vector512.Store(c41, c4Ptr + 16);
        Vector512.Store(c50, c5Ptr); Vector512.Store(c51, c5Ptr + 16);
        Vector512.Store(c60, c6Ptr); Vector512.Store(c61, c6Ptr + 16);
        Vector512.Store(c70, c7Ptr); Vector512.Store(c71, c7Ptr + 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAvx512_8x16(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        Vector512<float> c0 = Vector512.Load(C + 0 * ldc);
        Vector512<float> c1 = Vector512.Load(C + 1 * ldc);
        Vector512<float> c2 = Vector512.Load(C + 2 * ldc);
        Vector512<float> c3 = Vector512.Load(C + 3 * ldc);
        Vector512<float> c4 = Vector512.Load(C + 4 * ldc);
        Vector512<float> c5 = Vector512.Load(C + 5 * ldc);
        Vector512<float> c6 = Vector512.Load(C + 6 * ldc);
        Vector512<float> c7 = Vector512.Load(C + 7 * ldc);

        for (int k = 0; k < K; k++)
        {
            Vector512<float> b_row = Vector512.Load(B + (long)k * ldb);
            c0 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 0 * lda + k)), b_row, c0);
            c1 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 1 * lda + k)), b_row, c1);
            c2 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 2 * lda + k)), b_row, c2);
            c3 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 3 * lda + k)), b_row, c3);
            c4 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 4 * lda + k)), b_row, c4);
            c5 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 5 * lda + k)), b_row, c5);
            c6 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 6 * lda + k)), b_row, c6);
            c7 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 7 * lda + k)), b_row, c7);
        }

        Vector512.Store(c0, C + 0 * ldc);
        Vector512.Store(c1, C + 1 * ldc);
        Vector512.Store(c2, C + 2 * ldc);
        Vector512.Store(c3, C + 3 * ldc);
        Vector512.Store(c4, C + 4 * ldc);
        Vector512.Store(c5, C + 5 * ldc);
        Vector512.Store(c6, C + 6 * ldc);
        Vector512.Store(c7, C + 7 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAvx512_4x16(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        Vector512<float> c0 = Vector512.Load(C + 0 * ldc);
        Vector512<float> c1 = Vector512.Load(C + 1 * ldc);
        Vector512<float> c2 = Vector512.Load(C + 2 * ldc);
        Vector512<float> c3 = Vector512.Load(C + 3 * ldc);

        for (int k = 0; k < K; k++)
        {
            Vector512<float> b_row = Vector512.Load(B + (long)k * ldb);
            c0 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 0 * lda + k)), b_row, c0);
            c1 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 1 * lda + k)), b_row, c1);
            c2 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 2 * lda + k)), b_row, c2);
            c3 = Avx512F.FusedMultiplyAdd(Vector512.Create(*(A + 3 * lda + k)), b_row, c3);
        }

        Vector512.Store(c0, C + 0 * ldc);
        Vector512.Store(c1, C + 1 * ldc);
        Vector512.Store(c2, C + 2 * ldc);
        Vector512.Store(c3, C + 3 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAvx2_8x8(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        Vector256<float> c0 = Vector256.Load(C + 0 * ldc);
        Vector256<float> c1 = Vector256.Load(C + 1 * ldc);
        Vector256<float> c2 = Vector256.Load(C + 2 * ldc);
        Vector256<float> c3 = Vector256.Load(C + 3 * ldc);
        Vector256<float> c4 = Vector256.Load(C + 4 * ldc);
        Vector256<float> c5 = Vector256.Load(C + 5 * ldc);
        Vector256<float> c6 = Vector256.Load(C + 6 * ldc);
        Vector256<float> c7 = Vector256.Load(C + 7 * ldc);

        for (int k = 0; k < K; k++)
        {
            Vector256<float> b_row = Vector256.Load(B + (long)k * ldb);
            if (Fma.IsSupported)
            {
                c0 = Fma.MultiplyAdd(Vector256.Create(*(A + 0 * lda + k)), b_row, c0);
                c1 = Fma.MultiplyAdd(Vector256.Create(*(A + 1 * lda + k)), b_row, c1);
                c2 = Fma.MultiplyAdd(Vector256.Create(*(A + 2 * lda + k)), b_row, c2);
                c3 = Fma.MultiplyAdd(Vector256.Create(*(A + 3 * lda + k)), b_row, c3);
                c4 = Fma.MultiplyAdd(Vector256.Create(*(A + 4 * lda + k)), b_row, c4);
                c5 = Fma.MultiplyAdd(Vector256.Create(*(A + 5 * lda + k)), b_row, c5);
                c6 = Fma.MultiplyAdd(Vector256.Create(*(A + 6 * lda + k)), b_row, c6);
                c7 = Fma.MultiplyAdd(Vector256.Create(*(A + 7 * lda + k)), b_row, c7);
            }
            else
            {
                c0 = Vector256.Add(c0, Vector256.Multiply(Vector256.Create(*(A + 0 * lda + k)), b_row));
                c1 = Vector256.Add(c1, Vector256.Multiply(Vector256.Create(*(A + 1 * lda + k)), b_row));
                c2 = Vector256.Add(c2, Vector256.Multiply(Vector256.Create(*(A + 2 * lda + k)), b_row));
                c3 = Vector256.Add(c3, Vector256.Multiply(Vector256.Create(*(A + 3 * lda + k)), b_row));
                c4 = Vector256.Add(c4, Vector256.Multiply(Vector256.Create(*(A + 4 * lda + k)), b_row));
                c5 = Vector256.Add(c5, Vector256.Multiply(Vector256.Create(*(A + 5 * lda + k)), b_row));
                c6 = Vector256.Add(c6, Vector256.Multiply(Vector256.Create(*(A + 6 * lda + k)), b_row));
                c7 = Vector256.Add(c7, Vector256.Multiply(Vector256.Create(*(A + 7 * lda + k)), b_row));
            }
        }

        Vector256.Store(c0, C + 0 * ldc);
        Vector256.Store(c1, C + 1 * ldc);
        Vector256.Store(c2, C + 2 * ldc);
        Vector256.Store(c3, C + 3 * ldc);
        Vector256.Store(c4, C + 4 * ldc);
        Vector256.Store(c5, C + 5 * ldc);
        Vector256.Store(c6, C + 6 * ldc);
        Vector256.Store(c7, C + 7 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MicroKernelGemmAvx2_4x8(
        float* A, float* B, float* C,
        int lda, int ldb, int ldc,
        int K)
    {
        Vector256<float> c0 = Vector256.Load(C + 0 * ldc);
        Vector256<float> c1 = Vector256.Load(C + 1 * ldc);
        Vector256<float> c2 = Vector256.Load(C + 2 * ldc);
        Vector256<float> c3 = Vector256.Load(C + 3 * ldc);

        for (int k = 0; k < K; k++)
        {
            Vector256<float> b_row = Vector256.Load(B + (long)k * ldb);
            if (Fma.IsSupported)
            {
                c0 = Fma.MultiplyAdd(Vector256.Create(*(A + 0 * lda + k)), b_row, c0);
                c1 = Fma.MultiplyAdd(Vector256.Create(*(A + 1 * lda + k)), b_row, c1);
                c2 = Fma.MultiplyAdd(Vector256.Create(*(A + 2 * lda + k)), b_row, c2);
                c3 = Fma.MultiplyAdd(Vector256.Create(*(A + 3 * lda + k)), b_row, c3);
            }
            else
            {
                c0 = Vector256.Add(c0, Vector256.Multiply(Vector256.Create(*(A + 0 * lda + k)), b_row));
                c1 = Vector256.Add(c1, Vector256.Multiply(Vector256.Create(*(A + 1 * lda + k)), b_row));
                c2 = Vector256.Add(c2, Vector256.Multiply(Vector256.Create(*(A + 2 * lda + k)), b_row));
                c3 = Vector256.Add(c3, Vector256.Multiply(Vector256.Create(*(A + 3 * lda + k)), b_row));
            }
        }

        Vector256.Store(c0, C + 0 * ldc);
        Vector256.Store(c1, C + 1 * ldc);
        Vector256.Store(c2, C + 2 * ldc);
        Vector256.Store(c3, C + 3 * ldc);
    }
}
