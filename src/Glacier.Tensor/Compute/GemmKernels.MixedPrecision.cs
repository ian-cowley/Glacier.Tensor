// <copyright file="GemmKernels.MixedPrecision.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Tensor.Core;

public static unsafe partial class GemmKernels
{
    private const int MpTileM = 64;
    private const int MpTileN = 64;
    private const int MpTileK = 128;

    /// <summary>
    /// Cache-blocked CPU GEMM over <see cref="Half"/> (FP16) inputs with FP32 accumulation and <see cref="Half"/> output.
    /// </summary>
    public static void MatMul(
        Tensor<Half> a,
        Tensor<Half> b,
        Tensor<Half> c,
        bool transposeA = false,
        bool transposeB = false,
        int maxDegreeOfParallelism = 0)
    {
        MatMulMixedCore(a, b, c, transposeA, transposeB, maxDegreeOfParallelism);
    }

    /// <summary>
    /// Cache-blocked CPU GEMM over <see cref="Half"/> (FP16) inputs with FP32 accumulation and <see cref="float"/> output.
    /// </summary>
    public static void MatMul(
        Tensor<Half> a,
        Tensor<Half> b,
        Tensor<float> c,
        bool transposeA = false,
        bool transposeB = false,
        int maxDegreeOfParallelism = 0)
    {
        MatMulMixedCore(a, b, c, transposeA, transposeB, maxDegreeOfParallelism);
    }

    /// <summary>
    /// Cache-blocked CPU GEMM over <see cref="BFloat16"/> inputs with FP32 accumulation and <see cref="BFloat16"/> output.
    /// </summary>
    public static void MatMul(
        Tensor<BFloat16> a,
        Tensor<BFloat16> b,
        Tensor<BFloat16> c,
        bool transposeA = false,
        bool transposeB = false,
        int maxDegreeOfParallelism = 0)
    {
        MatMulMixedCore(a, b, c, transposeA, transposeB, maxDegreeOfParallelism);
    }

    /// <summary>
    /// Cache-blocked CPU GEMM over <see cref="BFloat16"/> inputs with FP32 accumulation and <see cref="float"/> output.
    /// </summary>
    public static void MatMul(
        Tensor<BFloat16> a,
        Tensor<BFloat16> b,
        Tensor<float> c,
        bool transposeA = false,
        bool transposeB = false,
        int maxDegreeOfParallelism = 0)
    {
        MatMulMixedCore(a, b, c, transposeA, transposeB, maxDegreeOfParallelism);
    }

    private static void MatMulMixedCore<TIn, TOut>(
        Tensor<TIn> a,
        Tensor<TIn> b,
        Tensor<TOut> c,
        bool transposeA,
        bool transposeB,
        int maxDegreeOfParallelism)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ArgumentNullException.ThrowIfNull(c);

        if (a.Rank != 2 || b.Rank != 2 || c.Rank != 2)
            throw new ArgumentException("Inputs must be 2D matrices.");

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int kb = transposeB ? b.Shape[1] : b.Shape[0];
        int n = transposeB ? b.Shape[0] : b.Shape[1];

        if (k != kb)
            throw new ArgumentException($"Inner dimension mismatch: op(A) is [{m},{k}], op(B) is [{kb},{n}].");
        if (c.Shape[0] != m || c.Shape[1] != n)
            throw new ArgumentException($"Output dimension mismatch: C is [{c.Shape[0]},{c.Shape[1]}], expected [{m},{n}].");

        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.AsSpan().Clear();
            return;
        }

        using var aContig = (a.IsContiguous && a.ElementOffset == 0) ? null : a.Contiguous();
        using var bContig = (b.IsContiguous && b.ElementOffset == 0) ? null : b.Contiguous();
        using var cContig = (c.IsContiguous && c.ElementOffset == 0) ? null : new Tensor<TOut>(c.Shape);

        var aSrc = aContig ?? a;
        var bSrc = bContig ?? b;
        var cDst = cContig ?? c;

        // Convert to float32 temporary buffers when large enough to leverage the AVX-512/AVX2 FP32 microkernel,
        // or run zero-heap-alloc blocked tiling for small/medium matrices.
        long totalElems = (long)m * k + (long)k * n + (long)m * n;
        if (totalElems >= 16_384)
        {
            using var aF32 = new Tensor<float>(aSrc.Shape);
            using var bF32 = new Tensor<float>(bSrc.Shape);
            using var cF32 = typeof(TOut) == typeof(float) ? null : new Tensor<float>(cDst.Shape);

            ConvertToFloat32(aSrc.AsSpan(), aF32.AsSpan());
            ConvertToFloat32(bSrc.AsSpan(), bF32.AsSpan());
            var cTarget = cF32 ?? (Tensor<float>)(object)cDst;

            MatMul(aF32, bF32, cTarget, transposeA, transposeB, maxDegreeOfParallelism);
            if (cF32 != null)
            {
                ConvertFromFloat32(cF32.AsSpan(), cDst.AsSpan());
            }
        }
        else
        {
            ExecuteSmallMixedMatMul(aSrc.DataPointer, bSrc.DataPointer, cDst.DataPointer, m, k, n, transposeA, transposeB);
        }

        if (cContig != null)
        {
            Tensor<TOut>.CopyElements(cContig, c);
        }
    }

    private static void ExecuteSmallMixedMatMul<TIn, TOut>(
        TIn* pA,
        TIn* pB,
        TOut* pC,
        int m,
        int k,
        int n,
        bool transposeA,
        bool transposeB)
        where TIn : unmanaged
        where TOut : unmanaged
    {
        float* rowBuf = stackalloc float[Math.Min(n, 256)];
        bool useStack = n <= 256;
        float[]? rentedRow = useStack ? null : new float[n];
        fixed (float* pRented = rentedRow)
        {
            float* accRow = useStack ? rowBuf : pRented;
            for (int r = 0; r < m; r++)
            {
                new Span<float>(accRow, n).Clear();
                for (int p = 0; p < k; p++)
                {
                    TIn aRaw = transposeA ? pA[(long)p * m + r] : pA[(long)r * k + p];
                    float aVal = ReadAsFloat(aRaw);

                    if (!transposeB)
                    {
                        TIn* bRow = pB + (long)p * n;
                        for (int c = 0; c < n; c++)
                        {
                            accRow[c] = MathF.FusedMultiplyAdd(aVal, ReadAsFloat(bRow[c]), accRow[c]);
                        }
                    }
                    else
                    {
                        for (int c = 0; c < n; c++)
                        {
                            accRow[c] = MathF.FusedMultiplyAdd(aVal, ReadAsFloat(pB[(long)c * k + p]), accRow[c]);
                        }
                    }
                }

                TOut* cRow = pC + (long)r * n;
                WriteFromFloat(accRow, cRow, n);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ReadAsFloat<T>(T value) where T : unmanaged
    {
        if (typeof(T) == typeof(Half))
            return (float)(Half)(object)value;
        if (typeof(T) == typeof(BFloat16))
            return ((BFloat16)(object)value).ToSingle();
        return (float)(object)value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteFromFloat<TOut>(float* src, TOut* dst, int count) where TOut : unmanaged
    {
        if (typeof(TOut) == typeof(float))
        {
            Buffer.MemoryCopy(src, dst, (nuint)count * sizeof(float), (nuint)count * sizeof(float));
        }
        else if (typeof(TOut) == typeof(Half))
        {
            Half* dstH = (Half*)dst;
            for (int i = 0; i < count; i++) dstH[i] = (Half)src[i];
        }
        else if (typeof(TOut) == typeof(BFloat16))
        {
            BFloat16* dstBf = (BFloat16*)dst;
            for (int i = 0; i < count; i++) dstBf[i] = BFloat16.FromSingle(src[i]);
        }
    }

    internal static void ConvertToFloat32<TIn>(ReadOnlySpan<TIn> src, Span<float> dst) where TIn : unmanaged
    {
        if (typeof(TIn) == typeof(Half))
        {
            ReadOnlySpan<Half> hSrc = MemoryMarshal.Cast<TIn, Half>(src);
            for (int i = 0; i < hSrc.Length; i++)
            {
                dst[i] = (float)hSrc[i];
            }
        }
        else if (typeof(TIn) == typeof(BFloat16))
        {
            ReadOnlySpan<ushort> uSrc = MemoryMarshal.Cast<TIn, ushort>(src);
            int i = 0;
            if (Vector256.IsHardwareAccelerated && uSrc.Length >= 8)
            {
                ref ushort rSrc = ref MemoryMarshal.GetReference(uSrc);
                ref float rDst = ref MemoryMarshal.GetReference(dst);
                int limit = uSrc.Length - 8;
                for (; i <= limit; i += 8)
                {
                    var v16 = Vector128.LoadUnsafe(ref rSrc, (nuint)i);
                    var (lo, hi) = Vector128.Widen(v16);
                    var v32 = Vector256.Create(lo, hi);
                    var shifted = Vector256.ShiftLeft(v32, 16);
                    shifted.AsSingle().StoreUnsafe(ref rDst, (nuint)i);
                }
            }
            for (; i < uSrc.Length; i++)
            {
                dst[i] = BitConverter.UInt32BitsToSingle((uint)uSrc[i] << 16);
            }
        }
    }

    internal static void ConvertFromFloat32<TOut>(ReadOnlySpan<float> src, Span<TOut> dst) where TOut : unmanaged
    {
        if (typeof(TOut) == typeof(float))
        {
            src.CopyTo(MemoryMarshal.Cast<TOut, float>(dst));
        }
        else if (typeof(TOut) == typeof(Half))
        {
            Span<Half> hDst = MemoryMarshal.Cast<TOut, Half>(dst);
            for (int i = 0; i < src.Length; i++)
            {
                hDst[i] = (Half)src[i];
            }
        }
        else if (typeof(TOut) == typeof(BFloat16))
        {
            Span<BFloat16> bfDst = MemoryMarshal.Cast<TOut, BFloat16>(dst);
            for (int i = 0; i < src.Length; i++)
            {
                bfDst[i] = BFloat16.FromSingle(src[i]);
            }
        }
    }
}
