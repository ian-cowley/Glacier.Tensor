using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Tensor.Compute;

#pragma warning disable SYSLIB5003, SYSLIB5004

/// <summary>
/// Portable .NET 10 multi-ISA kernels covering Armv9 <see cref="Sve"/> / <see cref="Sve2"/>,
/// x86 <see cref="Avx10v2"/>, <see cref="AvxVnni"/>, <see cref="AvxVnniInt8"/>, and <see cref="AvxVnniInt16"/>,
/// with exact overflow-free integer dot products and IEEE-754 parity across every hardware tier and scalar fallback.
/// </summary>
public static unsafe class Net10SimdKernels
{
    private const int DrainIntervalInt8 = 4096;
    private const int DrainIntervalInt16Hi = 4096;
    private const byte Avx10MinPropagateNaN = 0x04; // imm8[4]=0 (min1, NaN prop), imm8[3:2]=01 (sign from cmp), imm8[1:0]=00 (min)
    private const byte Avx10MaxPropagateNaN = 0x05; // imm8[4]=0 (max1, NaN prop), imm8[3:2]=01 (sign from cmp), imm8[1:0]=01 (max)

    // =========================================================================
    // Exact widening INT16 x INT16 -> INT64 dot product
    // =========================================================================

    /// <summary>Computes the exact widened <see cref="long"/> dot product of two <see cref="short"/> spans.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long DotInt16(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (Sve2.IsSupported) return DotInt16Sve2(left, right);
        if (Sve.IsSupported) return DotInt16Sve(left, right);
        if (AvxVnni.IsSupported) return DotInt16AvxVnni(left, right);
        if (Avx2.IsSupported && Vector256.IsHardwareAccelerated) return DotInt16Vector256(left, right);
        if (Sse2.IsSupported && Vector128.IsHardwareAccelerated) return DotInt16Vector128(left, right);
        return DotInt16Scalar(left, right);
    }

    /// <summary>Scalar exact reference implementation for <see cref="DotInt16"/>.</summary>
    public static long DotInt16Scalar(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        long acc = 0;
        for (int i = 0; i < left.Length; i++)
        {
            acc += (long)left[i] * right[i];
        }
        return acc;
    }

    /// <summary>Arm SVE2 widening even/odd INT16 dot product (falls back to scalar when SVE2 is unavailable).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16Sve2(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Sve2.IsSupported || left.Length == 0)
        {
            return DotInt16Scalar(left, right);
        }

        long n = left.Length;
        long step16 = (long)Sve.Count16BitElements(SveMaskPattern.All);
        long total = 0;
        long i = 0;

        fixed (short* pL = left)
        fixed (short* pR = right)
        {
            while (i < n)
            {
                Vector<short> mask = Vector.AsVectorInt16(Sve.CreateWhileLessThanMask16Bit(i, n));
                Vector<short> va = Sve.LoadVector(mask, pL + i);
                Vector<short> vb = Sve.LoadVector(mask, pR + i);

                // Single pair max |(-32768)*(-32768)| = 2^30; even/odd lanes hold 1 product per lane,
                // so drain each iteration via AddAcross (widens int32 -> int64) before accumulating.
                Vector<int> accEven = Sve2.MultiplyWideningEvenAndAdd(Vector<int>.Zero, va, vb);
                Vector<int> accOdd = Sve2.MultiplyWideningOddAndAdd(Vector<int>.Zero, va, vb);
                total += Sve.AddAcross(accEven).ToScalar();
                total += Sve.AddAcross(accOdd).ToScalar();
                i += step16;
            }
        }

        return total;
    }

    /// <summary>Arm SVE INT16 dot product using <c>SDOT.D.H</c> (falls back to scalar when SVE is unavailable).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16Sve(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Sve.IsSupported || left.Length == 0)
        {
            return DotInt16Scalar(left, right);
        }

        long n = left.Length;
        long step16 = (long)Sve.Count16BitElements(SveMaskPattern.All);
        Vector<long> acc = Vector<long>.Zero;
        long i = 0;

        fixed (short* pL = left)
        fixed (short* pR = right)
        {
            while (i < n)
            {
                Vector<short> mask = Vector.AsVectorInt16(Sve.CreateWhileLessThanMask16Bit(i, n));
                Vector<short> va = Sve.LoadVector(mask, pL + i);
                Vector<short> vb = Sve.LoadVector(mask, pR + i);
                acc = Sve.DotProduct(acc, va, vb);
                i += step16;
            }
        }

        return Sve.AddAcross(acc).ToScalar();
    }

    /// <summary>x86 AVX-VNNI (<c>VPDPWSSD</c>) INT16 dot product with exact <c>short.MinValue</c> overflow correction.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16AvxVnni(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!AvxVnni.IsSupported || left.Length < Vector256<short>.Count)
        {
            return DotInt16Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<long> accLo = Vector256<long>.Zero;
        Vector256<long> accHi = Vector256<long>.Zero;
        Vector256<int> intMin = Vector256.Create(int.MinValue);
        Vector256<int> zero = Vector256<int>.Zero;

        ref short rL = ref MemoryMarshal.GetReference(left);
        ref short rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<short>.Count;
        for (; i <= limit; i += Vector256<short>.Count)
        {
            Vector256<short> va = Vector256.LoadUnsafe(ref rL, (nuint)i);
            Vector256<short> vb = Vector256.LoadUnsafe(ref rR, (nuint)i);
            Vector256<int> pairSum = AvxVnni.MultiplyWideningAndAdd(zero, va, vb);

            // Two (-32768)*(-32768) products sum to +2^31 which wraps to int.MinValue (-2^31).
            // The minimum non-wrapping sum is 2*(-32768)*32767 = -2,147,418,112 > int.MinValue.
            Vector256<int> isWrap = Vector256.Equals(pairSum, intMin);
            var (lo, hi) = Vector256.Widen(pairSum);
            var (ovLo, ovHi) = Vector256.Widen(isWrap);
            accLo += lo - (ovLo << 32);
            accHi += hi - (ovHi << 32);
        }

        long total = Vector256.Sum(accLo + accHi);
        for (; i < n; i++)
        {
            total += (long)left[i] * right[i];
        }
        return total;
    }

    /// <summary>x86 AVX2 (<c>VPMADDWD</c>) INT16 dot product with exact <c>short.MinValue</c> overflow correction.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16Vector256(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Avx2.IsSupported || !Vector256.IsHardwareAccelerated || left.Length < Vector256<short>.Count)
        {
            return DotInt16Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<long> accLo = Vector256<long>.Zero;
        Vector256<long> accHi = Vector256<long>.Zero;
        Vector256<int> intMin = Vector256.Create(int.MinValue);

        ref short rL = ref MemoryMarshal.GetReference(left);
        ref short rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<short>.Count;
        for (; i <= limit; i += Vector256<short>.Count)
        {
            Vector256<short> va = Vector256.LoadUnsafe(ref rL, (nuint)i);
            Vector256<short> vb = Vector256.LoadUnsafe(ref rR, (nuint)i);
            Vector256<int> pairSum = Avx2.MultiplyAddAdjacent(va, vb);

            Vector256<int> isWrap = Vector256.Equals(pairSum, intMin);
            var (lo, hi) = Vector256.Widen(pairSum);
            var (ovLo, ovHi) = Vector256.Widen(isWrap);
            accLo += lo - (ovLo << 32);
            accHi += hi - (ovHi << 32);
        }

        long total = Vector256.Sum(accLo + accHi);
        for (; i < n; i++)
        {
            total += (long)left[i] * right[i];
        }
        return total;
    }

    /// <summary>x86 SSE2 (<c>PMADDWD</c>) INT16 dot product with exact <c>short.MinValue</c> overflow correction.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16Vector128(ReadOnlySpan<short> left, ReadOnlySpan<short> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Sse2.IsSupported || !Vector128.IsHardwareAccelerated || left.Length < Vector128<short>.Count)
        {
            return DotInt16Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector128<long> accLo = Vector128<long>.Zero;
        Vector128<long> accHi = Vector128<long>.Zero;
        Vector128<int> intMin = Vector128.Create(int.MinValue);

        ref short rL = ref MemoryMarshal.GetReference(left);
        ref short rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector128<short>.Count;
        for (; i <= limit; i += Vector128<short>.Count)
        {
            Vector128<short> va = Vector128.LoadUnsafe(ref rL, (nuint)i);
            Vector128<short> vb = Vector128.LoadUnsafe(ref rR, (nuint)i);
            Vector128<int> pairSum = Sse2.MultiplyAddAdjacent(va, vb);

            Vector128<int> isWrap = Vector128.Equals(pairSum, intMin);
            var (lo, hi) = Vector128.Widen(pairSum);
            var (ovLo, ovHi) = Vector128.Widen(isWrap);
            accLo += lo - (ovLo << 32);
            accHi += hi - (ovHi << 32);
        }

        long total = Vector128.Sum(accLo + accHi);
        for (; i < n; i++)
        {
            total += (long)left[i] * right[i];
        }
        return total;
    }

    // =========================================================================
    // Exact widening INT16 x UINT16 -> INT64 dot product (AVX-VNNI-INT16)
    // =========================================================================

    /// <summary>Computes the exact widened <see cref="long"/> dot product of signed <see cref="short"/> and unsigned <see cref="ushort"/> spans.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long DotInt16UInt16(ReadOnlySpan<short> signedLeft, ReadOnlySpan<ushort> unsignedRight)
    {
        EnsureSameLength(signedLeft.Length, unsignedRight.Length);
        if (AvxVnniInt16.IsSupported) return DotInt16UInt16AvxVnniInt16(signedLeft, unsignedRight);
        if (Vector256.IsHardwareAccelerated) return DotInt16UInt16Vector256(signedLeft, unsignedRight);
        return DotInt16UInt16Scalar(signedLeft, unsignedRight);
    }

    /// <summary>Scalar exact reference implementation for <see cref="DotInt16UInt16"/>.</summary>
    public static long DotInt16UInt16Scalar(ReadOnlySpan<short> signedLeft, ReadOnlySpan<ushort> unsignedRight)
    {
        EnsureSameLength(signedLeft.Length, unsignedRight.Length);
        long acc = 0;
        for (int i = 0; i < signedLeft.Length; i++)
        {
            acc += (long)signedLeft[i] * unsignedRight[i];
        }
        return acc;
    }

    /// <summary>
    /// Exact x86 AVX-VNNI-INT16 (<c>VPDPWSUD</c>) signed-INT16 by unsigned-UINT16 dot product.
    /// Splits each <see cref="ushort"/> into 14-bit low (<c>[0..16383]</c>) and 2-bit high (<c>[0..3]</c>) parts
    /// to guarantee zero 32-bit lane saturation across the full operand domain.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16UInt16AvxVnniInt16(ReadOnlySpan<short> signedLeft, ReadOnlySpan<ushort> unsignedRight)
    {
        EnsureSameLength(signedLeft.Length, unsignedRight.Length);
        if (!AvxVnniInt16.IsSupported || signedLeft.Length < Vector256<short>.Count)
        {
            return DotInt16UInt16Scalar(signedLeft, unsignedRight);
        }

        int n = signedLeft.Length;
        int i = 0;
        Vector256<ushort> lowMask = Vector256.Create((ushort)0x3FFF);
        Vector256<int> accLo32 = Vector256<int>.Zero;
        Vector256<int> accHi32 = Vector256<int>.Zero;
        Vector256<long> totalLo = Vector256<long>.Zero;
        Vector256<long> totalHi = Vector256<long>.Zero;
        int loCount = 0;
        int hiCount = 0;

        ref short rL = ref MemoryMarshal.GetReference(signedLeft);
        ref ushort rR = ref MemoryMarshal.GetReference(unsignedRight);
        int limit = n - Vector256<short>.Count;

        for (; i <= limit; i += Vector256<short>.Count)
        {
            Vector256<short> va = Vector256.LoadUnsafe(ref rL, (nuint)i);
            Vector256<ushort> vb = Vector256.LoadUnsafe(ref rR, (nuint)i);
            Vector256<ushort> vbLo = Vector256.BitwiseAnd(vb, lowMask);
            Vector256<ushort> vbHi = Vector256.ShiftRightLogical(vb, 14);

            accLo32 = AvxVnniInt16.MultiplyWideningAndAdd(accLo32, va, vbLo);
            accHi32 = AvxVnniInt16.MultiplyWideningAndAdd(accHi32, va, vbHi);
            loCount++;
            hiCount++;

            // Max |2 * (-32768) * 16383| = 1,073,676,288 => 2 iterations fit safely inside signed int32.
            if (loCount == 2)
            {
                var (w0, w1) = Vector256.Widen(accLo32);
                totalLo += w0 + w1;
                accLo32 = Vector256<int>.Zero;
                loCount = 0;
            }

            if (hiCount == DrainIntervalInt16Hi)
            {
                var (w0, w1) = Vector256.Widen(accHi32);
                totalHi += w0 + w1;
                accHi32 = Vector256<int>.Zero;
                hiCount = 0;
            }
        }

        if (loCount > 0)
        {
            var (w0, w1) = Vector256.Widen(accLo32);
            totalLo += w0 + w1;
        }
        if (hiCount > 0)
        {
            var (w0, w1) = Vector256.Widen(accHi32);
            totalHi += w0 + w1;
        }

        long total = Vector256.Sum(totalLo) + (Vector256.Sum(totalHi) << 14);
        for (; i < n; i++)
        {
            total += (long)signedLeft[i] * unsignedRight[i];
        }
        return total;
    }

    /// <summary>Portable <see cref="Vector256"/> widening signed-INT16 by unsigned-UINT16 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt16UInt16Vector256(ReadOnlySpan<short> signedLeft, ReadOnlySpan<ushort> unsignedRight)
    {
        EnsureSameLength(signedLeft.Length, unsignedRight.Length);
        if (!Vector256.IsHardwareAccelerated || signedLeft.Length < Vector256<short>.Count)
        {
            return DotInt16UInt16Scalar(signedLeft, unsignedRight);
        }

        int n = signedLeft.Length;
        int i = 0;
        Vector256<long> acc0 = Vector256<long>.Zero;
        Vector256<long> acc1 = Vector256<long>.Zero;
        Vector256<long> acc2 = Vector256<long>.Zero;
        Vector256<long> acc3 = Vector256<long>.Zero;

        ref short rL = ref MemoryMarshal.GetReference(signedLeft);
        ref ushort rR = ref MemoryMarshal.GetReference(unsignedRight);
        int limit = n - Vector256<short>.Count;
        for (; i <= limit; i += Vector256<short>.Count)
        {
            var (aLo, aHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rL, (nuint)i));
            var (bLo, bHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rR, (nuint)i));
            var (a0, a1) = Vector256.Widen(aLo);
            var (a2, a3) = Vector256.Widen(aHi);
            var (b0, b1) = Vector256.Widen(Vector256.AsInt32(bLo));
            var (b2, b3) = Vector256.Widen(Vector256.AsInt32(bHi));
            acc0 += a0 * b0;
            acc1 += a1 * b1;
            acc2 += a2 * b2;
            acc3 += a3 * b3;
        }

        long total = Vector256.Sum((acc0 + acc1) + (acc2 + acc3));
        for (; i < n; i++)
        {
            total += (long)signedLeft[i] * unsignedRight[i];
        }
        return total;
    }

    // =========================================================================
    // Exact widening UINT16 x UINT16 -> UINT64 dot product (AVX-VNNI-INT16 / SVE)
    // =========================================================================

    /// <summary>Computes the exact widened <see cref="ulong"/> dot product of two <see cref="ushort"/> spans.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ulong DotUInt16(ReadOnlySpan<ushort> left, ReadOnlySpan<ushort> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (Sve.IsSupported) return DotUInt16Sve(left, right);
        if (AvxVnniInt16.IsSupported) return DotUInt16AvxVnniInt16(left, right);
        if (Vector256.IsHardwareAccelerated) return DotUInt16Vector256(left, right);
        return DotUInt16Scalar(left, right);
    }

    /// <summary>Scalar exact reference implementation for <see cref="DotUInt16"/>.</summary>
    public static ulong DotUInt16Scalar(ReadOnlySpan<ushort> left, ReadOnlySpan<ushort> right)
    {
        EnsureSameLength(left.Length, right.Length);
        ulong acc = 0;
        for (int i = 0; i < left.Length; i++)
        {
            acc += (ulong)left[i] * right[i];
        }
        return acc;
    }

    /// <summary>Arm SVE unsigned INT16 dot product using <c>UDOT.D.H</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static ulong DotUInt16Sve(ReadOnlySpan<ushort> left, ReadOnlySpan<ushort> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Sve.IsSupported || left.Length == 0)
        {
            return DotUInt16Scalar(left, right);
        }

        long n = left.Length;
        long step16 = (long)Sve.Count16BitElements(SveMaskPattern.All);
        Vector<ulong> acc = Vector<ulong>.Zero;
        long i = 0;

        fixed (ushort* pL = left)
        fixed (ushort* pR = right)
        {
            while (i < n)
            {
                Vector<ushort> mask = Sve.CreateWhileLessThanMask16Bit(i, n);
                Vector<ushort> va = Sve.LoadVector(mask, pL + i);
                Vector<ushort> vb = Sve.LoadVector(mask, pR + i);
                acc = Sve.DotProduct(acc, va, vb);
                i += step16;
            }
        }

        return Sve.AddAcross(acc).ToScalar();
    }

    /// <summary>
    /// Exact x86 AVX-VNNI-INT16 (<c>VPDPWUUD</c>) unsigned 16-bit dot product.
    /// Splits <paramref name="right"/> into 14-bit low and 2-bit high halves so two iterations fit in <see cref="uint"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static ulong DotUInt16AvxVnniInt16(ReadOnlySpan<ushort> left, ReadOnlySpan<ushort> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!AvxVnniInt16.IsSupported || left.Length < Vector256<ushort>.Count)
        {
            return DotUInt16Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<ushort> lowMask = Vector256.Create((ushort)0x3FFF);
        Vector256<uint> accLo32 = Vector256<uint>.Zero;
        Vector256<uint> accHi32 = Vector256<uint>.Zero;
        Vector256<ulong> totalLo = Vector256<ulong>.Zero;
        Vector256<ulong> totalHi = Vector256<ulong>.Zero;
        int loCount = 0;
        int hiCount = 0;

        ref ushort rL = ref MemoryMarshal.GetReference(left);
        ref ushort rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<ushort>.Count;

        for (; i <= limit; i += Vector256<ushort>.Count)
        {
            Vector256<ushort> va = Vector256.LoadUnsafe(ref rL, (nuint)i);
            Vector256<ushort> vb = Vector256.LoadUnsafe(ref rR, (nuint)i);
            Vector256<ushort> vbLo = Vector256.BitwiseAnd(vb, lowMask);
            Vector256<ushort> vbHi = Vector256.ShiftRightLogical(vb, 14);

            accLo32 = AvxVnniInt16.MultiplyWideningAndAdd(accLo32, va, vbLo);
            accHi32 = AvxVnniInt16.MultiplyWideningAndAdd(accHi32, va, vbHi);
            loCount++;
            hiCount++;

            // 2 * 65535 * 16383 = 2,147,319,810; 2 iterations = 4,294,639,620 <= uint.MaxValue.
            if (loCount == 2)
            {
                var (w0, w1) = Vector256.Widen(accLo32);
                totalLo += w0 + w1;
                accLo32 = Vector256<uint>.Zero;
                loCount = 0;
            }

            if (hiCount == DrainIntervalInt16Hi)
            {
                var (w0, w1) = Vector256.Widen(accHi32);
                totalHi += w0 + w1;
                accHi32 = Vector256<uint>.Zero;
                hiCount = 0;
            }
        }

        if (loCount > 0)
        {
            var (w0, w1) = Vector256.Widen(accLo32);
            totalLo += w0 + w1;
        }
        if (hiCount > 0)
        {
            var (w0, w1) = Vector256.Widen(accHi32);
            totalHi += w0 + w1;
        }

        ulong total = Vector256.Sum(totalLo) + (Vector256.Sum(totalHi) << 14);
        for (; i < n; i++)
        {
            total += (ulong)left[i] * right[i];
        }
        return total;
    }

    /// <summary>Portable <see cref="Vector256"/> widening unsigned 16-bit dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static ulong DotUInt16Vector256(ReadOnlySpan<ushort> left, ReadOnlySpan<ushort> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Vector256.IsHardwareAccelerated || left.Length < Vector256<ushort>.Count)
        {
            return DotUInt16Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<ulong> acc0 = Vector256<ulong>.Zero;
        Vector256<ulong> acc1 = Vector256<ulong>.Zero;
        Vector256<ulong> acc2 = Vector256<ulong>.Zero;
        Vector256<ulong> acc3 = Vector256<ulong>.Zero;

        ref ushort rL = ref MemoryMarshal.GetReference(left);
        ref ushort rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<ushort>.Count;
        for (; i <= limit; i += Vector256<ushort>.Count)
        {
            var (aLo, aHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rL, (nuint)i));
            var (bLo, bHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rR, (nuint)i));
            var (a0, a1) = Vector256.Widen(aLo);
            var (a2, a3) = Vector256.Widen(aHi);
            var (b0, b1) = Vector256.Widen(bLo);
            var (b2, b3) = Vector256.Widen(bHi);
            acc0 += a0 * b0;
            acc1 += a1 * b1;
            acc2 += a2 * b2;
            acc3 += a3 * b3;
        }

        ulong total = Vector256.Sum((acc0 + acc1) + (acc2 + acc3));
        for (; i < n; i++)
        {
            total += (ulong)left[i] * right[i];
        }
        return total;
    }

    // =========================================================================
    // Exact widening INT8 x INT8 -> INT64 dot product (AVX-VNNI-INT8 / AVX-VNNI / SVE / AVX2)
    // =========================================================================

    /// <summary>Computes the exact widened <see cref="long"/> dot product of two <see cref="sbyte"/> spans.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long DotInt8(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (Sve.IsSupported) return DotInt8Sve(left, right);
        if (AvxVnniInt8.IsSupported) return DotInt8AvxVnniInt8(left, right);
        if (AvxVnni.IsSupported) return DotInt8AvxVnni(left, right);
        if (Avx2.IsSupported && Vector256.IsHardwareAccelerated) return DotInt8Vector256(left, right);
        return DotInt8Scalar(left, right);
    }

    /// <summary>Scalar exact reference implementation for <see cref="DotInt8"/>.</summary>
    public static long DotInt8Scalar(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        EnsureSameLength(left.Length, right.Length);
        long acc = 0;
        for (int i = 0; i < left.Length; i++)
        {
            acc += (long)left[i] * right[i];
        }
        return acc;
    }

    /// <summary>x86 AVX-VNNI-INT8 (<c>VPDPBSSD</c>) signed INT8 dot product with periodic widening drain.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt8AvxVnniInt8(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!AvxVnniInt8.IsSupported || left.Length < Vector256<sbyte>.Count)
        {
            return DotInt8Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<int> acc32 = Vector256<int>.Zero;
        Vector256<long> total64 = Vector256<long>.Zero;
        int sinceDrain = 0;

        ref sbyte rL = ref MemoryMarshal.GetReference(left);
        ref sbyte rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<sbyte>.Count;
        for (; i <= limit; i += Vector256<sbyte>.Count)
        {
            Vector256<sbyte> va = Vector256.LoadUnsafe(ref rL, (nuint)i);
            Vector256<sbyte> vb = Vector256.LoadUnsafe(ref rR, (nuint)i);
            acc32 = AvxVnniInt8.MultiplyWideningAndAdd(acc32, va, vb);
            sinceDrain++;

            if (sinceDrain == DrainIntervalInt8)
            {
                var (lo, hi) = Vector256.Widen(acc32);
                total64 += lo + hi;
                acc32 = Vector256<int>.Zero;
                sinceDrain = 0;
            }
        }

        if (sinceDrain > 0)
        {
            var (lo, hi) = Vector256.Widen(acc32);
            total64 += lo + hi;
        }

        long total = Vector256.Sum(total64);
        for (; i < n; i++)
        {
            total += (long)left[i] * right[i];
        }
        return total;
    }

    /// <summary>
    /// x86 AVX-VNNI (<c>VPDPBUSD</c>) signed INT8 dot product using the exact unsigned bias identity
    /// <c>sum(a_i * b_i) = sum((a_i + 128) * b_i) - 128 * sum(b_i)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt8AvxVnni(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!AvxVnni.IsSupported || left.Length < Vector256<sbyte>.Count)
        {
            return DotInt8Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<byte> bias = Vector256.Create((byte)0x80);
        Vector256<byte> onesU8 = Vector256.Create((byte)1);
        Vector256<int> acc32 = Vector256<int>.Zero;
        Vector256<int> sumB32 = Vector256<int>.Zero;
        Vector256<long> total64 = Vector256<long>.Zero;
        Vector256<long> sumB64 = Vector256<long>.Zero;
        int sinceDrain = 0;

        ref sbyte rL = ref MemoryMarshal.GetReference(left);
        ref sbyte rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<sbyte>.Count;
        for (; i <= limit; i += Vector256<sbyte>.Count)
        {
            Vector256<byte> vaBiased = Vector256.Xor(Vector256.LoadUnsafe(ref rL, (nuint)i).AsByte(), bias);
            Vector256<sbyte> vb = Vector256.LoadUnsafe(ref rR, (nuint)i);
            acc32 = AvxVnni.MultiplyWideningAndAdd(acc32, vaBiased, vb);
            sumB32 = AvxVnni.MultiplyWideningAndAdd(sumB32, onesU8, vb);
            sinceDrain++;

            // Max lane delta for VPDPBUSD is 4 * 255 * 128 = 130,560 => 4096 iters = 5.34e8 < int.MaxValue.
            if (sinceDrain == DrainIntervalInt8)
            {
                var (lo, hi) = Vector256.Widen(acc32);
                var (blo, bhi) = Vector256.Widen(sumB32);
                total64 += lo + hi;
                sumB64 += blo + bhi;
                acc32 = Vector256<int>.Zero;
                sumB32 = Vector256<int>.Zero;
                sinceDrain = 0;
            }
        }

        if (sinceDrain > 0)
        {
            var (lo, hi) = Vector256.Widen(acc32);
            var (blo, bhi) = Vector256.Widen(sumB32);
            total64 += lo + hi;
            sumB64 += blo + bhi;
        }

        long total = Vector256.Sum(total64) - (Vector256.Sum(sumB64) << 7);
        for (; i < n; i++)
        {
            total += (long)left[i] * right[i];
        }
        return total;
    }

    /// <summary>Arm SVE signed INT8 dot product using <c>SDOT.S.B</c> with periodic widening drain to <see cref="long"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt8Sve(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Sve.IsSupported || left.Length == 0)
        {
            return DotInt8Scalar(left, right);
        }

        long n = left.Length;
        long step8 = (long)Sve.Count8BitElements(SveMaskPattern.All);
        Vector<int> acc32 = Vector<int>.Zero;
        long total = 0;
        long i = 0;
        int sinceDrain = 0;

        fixed (sbyte* pL = left)
        fixed (sbyte* pR = right)
        {
            while (i < n)
            {
                Vector<sbyte> mask = Vector.AsVectorSByte(Sve.CreateWhileLessThanMask8Bit(i, n));
                Vector<sbyte> va = Sve.LoadVector(mask, pL + i);
                Vector<sbyte> vb = Sve.LoadVector(mask, pR + i);
                acc32 = Sve.DotProduct(acc32, va, vb);
                i += step8;
                sinceDrain++;

                if (sinceDrain == DrainIntervalInt8)
                {
                    total += Sve.AddAcross(acc32).ToScalar();
                    acc32 = Vector<int>.Zero;
                    sinceDrain = 0;
                }
            }
        }

        if (sinceDrain > 0)
        {
            total += Sve.AddAcross(acc32).ToScalar();
        }
        return total;
    }

    /// <summary>
    /// Exact x86 AVX2 signed INT8 dot product widening <see cref="Vector128{SByte}"/> to <see cref="Vector256{Int16}"/>
    /// and multiplying via <c>VPMADDWD</c> (avoids <c>VPMADDUBSW</c> 16-bit saturation on <c>255 * -128 * 2</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long DotInt8Vector256(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Avx2.IsSupported || !Vector256.IsHardwareAccelerated || left.Length < Vector128<sbyte>.Count)
        {
            return DotInt8Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<int> acc32 = Vector256<int>.Zero;
        Vector256<long> total64 = Vector256<long>.Zero;
        int sinceDrain = 0;

        ref sbyte rL = ref MemoryMarshal.GetReference(left);
        ref sbyte rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector128<sbyte>.Count;
        for (; i <= limit; i += Vector128<sbyte>.Count)
        {
            Vector256<short> va = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref rL, (nuint)i));
            Vector256<short> vb = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref rR, (nuint)i));
            acc32 = Avx2.Add(acc32, Avx2.MultiplyAddAdjacent(va, vb));
            sinceDrain++;

            if (sinceDrain == DrainIntervalInt8)
            {
                var (lo, hi) = Vector256.Widen(acc32);
                total64 += lo + hi;
                acc32 = Vector256<int>.Zero;
                sinceDrain = 0;
            }
        }

        if (sinceDrain > 0)
        {
            var (lo, hi) = Vector256.Widen(acc32);
            total64 += lo + hi;
        }

        long total = Vector256.Sum(total64);
        for (; i < n; i++)
        {
            total += (long)left[i] * right[i];
        }
        return total;
    }

    // =========================================================================
    // AVX10.2 / SVE Saturating FP32 -> INT8 / UINT8 Quantization
    // =========================================================================

    /// <summary>Quantizes FP32 values to signed INT8 (<c>NaN -> 0</c>, round-to-nearest-even, saturate to <c>[-128, 127]</c>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void QuantizeFp32ToInt8Saturating(ReadOnlySpan<float> source, float invScale, Span<sbyte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (Avx10v2.IsSupported) { QuantizeFp32ToInt8SaturatingAvx10v2(source, invScale, destination); return; }
        if (Sve.IsSupported) { QuantizeFp32ToInt8SaturatingSve(source, invScale, destination); return; }
        if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported && Avx512BW.IsSupported) { QuantizeFp32ToInt8SaturatingVector512(source, invScale, destination); return; }
        if (Vector256.IsHardwareAccelerated) { QuantizeFp32ToInt8SaturatingVector256(source, invScale, destination); return; }
        QuantizeFp32ToInt8SaturatingScalar(source, invScale, destination);
    }

    /// <summary>Scalar reference matching AVX10.2 <c>VCVTPS2IBS</c> semantics.</summary>
    public static void QuantizeFp32ToInt8SaturatingScalar(ReadOnlySpan<float> source, float invScale, Span<sbyte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        for (int i = 0; i < source.Length; i++)
        {
            float scaled = source[i] * invScale;
            destination[i] = FloatToSByteSaturating(scaled);
        }
    }

    /// <summary>x86 AVX10.2 (<c>VCVTPS2IBS</c>) saturating FP32-to-INT8 quantization.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToInt8SaturatingAvx10v2(ReadOnlySpan<float> source, float invScale, Span<sbyte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Avx10v2.IsSupported || source.Length < Vector256<float>.Count)
        {
            QuantizeFp32ToInt8SaturatingScalar(source, invScale, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector256<float> vScale = Vector256.Create(invScale);
        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref sbyte rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector256<float>.Count;

        for (; i <= limit; i += Vector256<float>.Count)
        {
            Vector256<float> v = Vector256.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale);
            // Zero-extended bytes in int32 lanes: Narrow truncates low bits cleanly without saturating 0xFF -> 127.
            Vector256<int> q = Avx10v2.ConvertToSByteWithSaturationAndZeroExtendToInt32(v);
            Vector128<short> s = Vector128.Narrow(q.GetLower(), q.GetUpper());
            Vector128<sbyte> b = Vector128.Narrow(s, s);
            Unsafe.WriteUnaligned(ref Unsafe.As<sbyte, byte>(ref Unsafe.Add(ref rDst, i)), b.AsUInt64().ToScalar());
        }

        for (; i < n; i++)
        {
            destination[i] = FloatToSByteSaturating(source[i] * invScale);
        }
    }

    /// <summary>x86 AVX-512F+BW saturating FP32-to-INT8 quantization using <c>VPMOVSDB</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToInt8SaturatingVector512(ReadOnlySpan<float> source, float invScale, Span<sbyte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Vector512.IsHardwareAccelerated || !Avx512F.IsSupported || !Avx512BW.IsSupported || source.Length < Vector512<float>.Count)
        {
            QuantizeFp32ToInt8SaturatingVector256(source, invScale, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector512<float> vScale = Vector512.Create(invScale);
        Vector512<float> vMin = Vector512.Create(-128.0f);
        Vector512<float> vMax = Vector512.Create(127.0f);
        Vector512<float> vZero = Vector512<float>.Zero;

        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref sbyte rDst = ref MemoryMarshal.GetReference(destination);

        int limit32 = n - 32;
        for (; i <= limit32; i += 32)
        {
            Vector512<float> v0 = Avx512F.Multiply(Vector512.LoadUnsafe(ref rSrc, (nuint)i), vScale);
            Vector512<float> v1 = Avx512F.Multiply(Vector512.LoadUnsafe(ref rSrc, (nuint)(i + 16)), vScale);
            v0 = Vector512.ConditionalSelect(Vector512.Equals(v0, v0), v0, vZero);
            v1 = Vector512.ConditionalSelect(Vector512.Equals(v1, v1), v1, vZero);
            v0 = Avx512F.Min(Avx512F.Max(v0, vMin), vMax);
            v1 = Avx512F.Min(Avx512F.Max(v1, vMin), vMax);
            Vector512<int> q0 = Avx512F.ConvertToVector512Int32(Avx512F.RoundScale(v0, 0x08));
            Vector512<int> q1 = Avx512F.ConvertToVector512Int32(Avx512F.RoundScale(v1, 0x08));
            Avx512F.ConvertToVector128SByteWithSaturation(q0).StoreUnsafe(ref rDst, (nuint)i);
            Avx512F.ConvertToVector128SByteWithSaturation(q1).StoreUnsafe(ref rDst, (nuint)(i + 16));
        }

        int limit16 = n - 16;
        for (; i <= limit16; i += 16)
        {
            Vector512<float> v = Avx512F.Multiply(Vector512.LoadUnsafe(ref rSrc, (nuint)i), vScale);
            v = Vector512.ConditionalSelect(Vector512.Equals(v, v), v, vZero);
            v = Avx512F.Min(Avx512F.Max(v, vMin), vMax);
            Vector512<int> q = Avx512F.ConvertToVector512Int32(Avx512F.RoundScale(v, 0x08));
            Avx512F.ConvertToVector128SByteWithSaturation(q).StoreUnsafe(ref rDst, (nuint)i);
        }

        if (i < n)
        {
            QuantizeFp32ToInt8SaturatingVector256(source.Slice(i), invScale, destination.Slice(i));
        }
    }

    /// <summary>Arm SVE predicated saturating FP32-to-INT8 quantization (<c>FRINTN</c> + <c>FCVTZS</c>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToInt8SaturatingSve(ReadOnlySpan<float> source, float invScale, Span<sbyte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Sve.IsSupported || source.Length == 0)
        {
            QuantizeFp32ToInt8SaturatingScalar(source, invScale, destination);
            return;
        }

        long n = source.Length;
        long step = (long)Sve.Count32BitElements(SveMaskPattern.All);
        Vector<float> vScale = new(invScale);
        Vector<int> vMin = new(-128);
        Vector<int> vMax = new(127);
        long i = 0;

        fixed (float* pSrc = source)
        {
            while (i < n)
            {
                Vector<float> mask = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
                Vector<float> v = Sve.LoadVector(mask, pSrc + i) * vScale;
                Vector<int> q = Sve.ConvertToInt32(Sve.RoundToNearest(v));
                q = Sve.Min(Sve.Max(q, vMin), vMax);
                int take = (int)Math.Min(step, n - i);
                for (int lane = 0; lane < take; lane++)
                {
                    destination[(int)i + lane] = (sbyte)q[lane];
                }
                i += step;
            }
        }
    }

    /// <summary>Portable <see cref="Vector256"/> saturating FP32-to-INT8 quantization matching <c>VCVTPS2IBS</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToInt8SaturatingVector256(ReadOnlySpan<float> source, float invScale, Span<sbyte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Vector256.IsHardwareAccelerated || source.Length < Vector256<float>.Count)
        {
            QuantizeFp32ToInt8SaturatingScalar(source, invScale, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector256<float> vScale = Vector256.Create(invScale);
        Vector256<float> vMin = Vector256.Create(-128.0f);
        Vector256<float> vMax = Vector256.Create(127.0f);

        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref sbyte rDst = ref MemoryMarshal.GetReference(destination);

        if (Avx2.IsSupported)
        {
            int limit32 = n - 32;
            for (; i <= limit32; i += 32)
            {
                Vector256<float> v0 = Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale);
                Vector256<float> v1 = Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)(i + 8)), vScale);
                Vector256<float> v2 = Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)(i + 16)), vScale);
                Vector256<float> v3 = Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)(i + 24)), vScale);

                // Replace NaN with +0.0f before clamping via ordered comparison mask.
                v0 = Avx.And(v0, Avx.Compare(v0, v0, FloatComparisonMode.OrderedNonSignaling));
                v1 = Avx.And(v1, Avx.Compare(v1, v1, FloatComparisonMode.OrderedNonSignaling));
                v2 = Avx.And(v2, Avx.Compare(v2, v2, FloatComparisonMode.OrderedNonSignaling));
                v3 = Avx.And(v3, Avx.Compare(v3, v3, FloatComparisonMode.OrderedNonSignaling));

                v0 = Avx.Min(Avx.Max(v0, vMin), vMax);
                v1 = Avx.Min(Avx.Max(v1, vMin), vMax);
                v2 = Avx.Min(Avx.Max(v2, vMin), vMax);
                v3 = Avx.Min(Avx.Max(v3, vMin), vMax);

                Vector256<int> q0 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v0));
                Vector256<int> q1 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v1));
                Vector256<int> q2 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v2));
                Vector256<int> q3 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v3));

                Vector256<short> s01 = Avx2.PackSignedSaturate(q0, q1);
                Vector256<short> s23 = Avx2.PackSignedSaturate(q2, q3);
                s01 = Avx2.Permute4x64(s01.AsInt64(), 0b11_01_10_00).AsInt16();
                s23 = Avx2.Permute4x64(s23.AsInt64(), 0b11_01_10_00).AsInt16();
                Vector256<sbyte> b0123 = Avx2.PackSignedSaturate(s01, s23);
                b0123 = Avx2.Permute4x64(b0123.AsInt64(), 0b11_01_10_00).AsSByte();
                b0123.StoreUnsafe(ref rDst, (nuint)i);
            }

            int limit8 = n - 8;
            for (; i <= limit8; i += 8)
            {
                Vector256<float> v = Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale);
                v = Avx.And(v, Avx.Compare(v, v, FloatComparisonMode.OrderedNonSignaling));
                v = Avx.Min(Avx.Max(v, vMin), vMax);
                Vector256<int> q = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v));
                Vector128<short> s = Sse2.PackSignedSaturate(q.GetLower(), q.GetUpper());
                Vector128<sbyte> b = Sse2.PackSignedSaturate(s, s);
                Unsafe.WriteUnaligned(ref Unsafe.As<sbyte, byte>(ref Unsafe.Add(ref rDst, i)), b.AsUInt64().ToScalar());
            }
        }
        else
        {
            Vector256<float> vZero = Vector256<float>.Zero;
            int limit = n - Vector256<float>.Count;
            for (; i <= limit; i += Vector256<float>.Count)
            {
                Vector256<float> v = Vector256.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale);
                v = Vector256.Round(v, MidpointRounding.ToEven);
                v = Vector256.ConditionalSelect(Vector256.Equals(v, v), v, vZero);
                v = Vector256.Min(Vector256.Max(v, vMin), vMax);
                Vector256<int> q = Vector256.ConvertToInt32(v);
                Vector128<short> s = Vector128.Narrow(q.GetLower(), q.GetUpper());
                Vector128<sbyte> b = Vector128.Narrow(s, s);
                Unsafe.WriteUnaligned(ref Unsafe.As<sbyte, byte>(ref Unsafe.Add(ref rDst, i)), b.AsUInt64().ToScalar());
            }
        }

        for (; i < n; i++)
        {
            destination[i] = FloatToSByteSaturating(source[i] * invScale);
        }
    }

    /// <summary>Quantizes FP32 values to unsigned UINT8 (<c>NaN -> 0</c>, round-to-nearest-even, saturate to <c>[0, 255]</c>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void QuantizeFp32ToUInt8Saturating(ReadOnlySpan<float> source, float invScale, float zeroPoint, Span<byte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (Avx10v2.IsSupported) { QuantizeFp32ToUInt8SaturatingAvx10v2(source, invScale, zeroPoint, destination); return; }
        if (Sve.IsSupported) { QuantizeFp32ToUInt8SaturatingSve(source, invScale, zeroPoint, destination); return; }
        if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported && Avx512BW.IsSupported) { QuantizeFp32ToUInt8SaturatingVector512(source, invScale, zeroPoint, destination); return; }
        if (Vector256.IsHardwareAccelerated) { QuantizeFp32ToUInt8SaturatingVector256(source, invScale, zeroPoint, destination); return; }
        QuantizeFp32ToUInt8SaturatingScalar(source, invScale, zeroPoint, destination);
    }

    /// <summary>Scalar reference matching AVX10.2 <c>VCVTPS2IUBS</c> semantics using standard multiply + add.</summary>
    public static void QuantizeFp32ToUInt8SaturatingScalar(ReadOnlySpan<float> source, float invScale, float zeroPoint, Span<byte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        for (int i = 0; i < source.Length; i++)
        {
            float scaled = (source[i] * invScale) + zeroPoint;
            destination[i] = FloatToByteSaturating(scaled);
        }
    }

    /// <summary>x86 AVX10.2 (<c>VCVTPS2IUBS</c>) saturating FP32-to-UINT8 quantization.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToUInt8SaturatingAvx10v2(ReadOnlySpan<float> source, float invScale, float zeroPoint, Span<byte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Avx10v2.IsSupported || source.Length < Vector256<float>.Count)
        {
            QuantizeFp32ToUInt8SaturatingScalar(source, invScale, zeroPoint, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector256<float> vScale = Vector256.Create(invScale);
        Vector256<float> vZp = Vector256.Create(zeroPoint);
        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref byte rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector256<float>.Count;

        for (; i <= limit; i += Vector256<float>.Count)
        {
            Vector256<float> v = Vector256.Add(Vector256.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale), vZp);
            Vector256<int> q = Avx10v2.ConvertToByteWithSaturationAndZeroExtendToInt32(v);
            Vector128<ushort> s = Vector128.Narrow(q.GetLower().AsUInt32(), q.GetUpper().AsUInt32());
            Vector128<byte> b = Vector128.Narrow(s, s);
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref rDst, i), b.AsUInt64().ToScalar());
        }

        for (; i < n; i++)
        {
            destination[i] = FloatToByteSaturating((source[i] * invScale) + zeroPoint);
        }
    }

    /// <summary>x86 AVX-512F+BW saturating FP32-to-UINT8 quantization using <c>VPMOVUSDB</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToUInt8SaturatingVector512(ReadOnlySpan<float> source, float invScale, float zeroPoint, Span<byte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Vector512.IsHardwareAccelerated || !Avx512F.IsSupported || !Avx512BW.IsSupported || source.Length < Vector512<float>.Count)
        {
            QuantizeFp32ToUInt8SaturatingVector256(source, invScale, zeroPoint, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector512<float> vScale = Vector512.Create(invScale);
        Vector512<float> vZp = Vector512.Create(zeroPoint);
        Vector512<float> vZero = Vector512<float>.Zero;
        Vector512<float> vMax = Vector512.Create(255.0f);

        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref byte rDst = ref MemoryMarshal.GetReference(destination);

        int limit32 = n - 32;
        for (; i <= limit32; i += 32)
        {
            Vector512<float> v0 = Avx512F.Add(Avx512F.Multiply(Vector512.LoadUnsafe(ref rSrc, (nuint)i), vScale), vZp);
            Vector512<float> v1 = Avx512F.Add(Avx512F.Multiply(Vector512.LoadUnsafe(ref rSrc, (nuint)(i + 16)), vScale), vZp);
            v0 = Vector512.ConditionalSelect(Vector512.Equals(v0, v0), v0, vZero);
            v1 = Vector512.ConditionalSelect(Vector512.Equals(v1, v1), v1, vZero);
            v0 = Avx512F.Min(Avx512F.Max(v0, vZero), vMax);
            v1 = Avx512F.Min(Avx512F.Max(v1, vZero), vMax);
            Vector512<int> q0 = Avx512F.ConvertToVector512Int32(Avx512F.RoundScale(v0, 0x08));
            Vector512<int> q1 = Avx512F.ConvertToVector512Int32(Avx512F.RoundScale(v1, 0x08));
            Avx512F.ConvertToVector128ByteWithSaturation(q0.AsUInt32()).StoreUnsafe(ref rDst, (nuint)i);
            Avx512F.ConvertToVector128ByteWithSaturation(q1.AsUInt32()).StoreUnsafe(ref rDst, (nuint)(i + 16));
        }

        int limit16 = n - 16;
        for (; i <= limit16; i += 16)
        {
            Vector512<float> v = Avx512F.Add(Avx512F.Multiply(Vector512.LoadUnsafe(ref rSrc, (nuint)i), vScale), vZp);
            v = Vector512.ConditionalSelect(Vector512.Equals(v, v), v, vZero);
            v = Avx512F.Min(Avx512F.Max(v, vZero), vMax);
            Vector512<int> q = Avx512F.ConvertToVector512Int32(Avx512F.RoundScale(v, 0x08));
            Avx512F.ConvertToVector128ByteWithSaturation(q.AsUInt32()).StoreUnsafe(ref rDst, (nuint)i);
        }

        if (i < n)
        {
            QuantizeFp32ToUInt8SaturatingVector256(source.Slice(i), invScale, zeroPoint, destination.Slice(i));
        }
    }

    /// <summary>Arm SVE predicated saturating FP32-to-UINT8 quantization.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToUInt8SaturatingSve(ReadOnlySpan<float> source, float invScale, float zeroPoint, Span<byte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Sve.IsSupported || source.Length == 0)
        {
            QuantizeFp32ToUInt8SaturatingScalar(source, invScale, zeroPoint, destination);
            return;
        }

        long n = source.Length;
        long step = (long)Sve.Count32BitElements(SveMaskPattern.All);
        Vector<float> vScale = new(invScale);
        Vector<float> vZp = new(zeroPoint);
        Vector<int> vMin = Vector<int>.Zero;
        Vector<int> vMax = new(255);
        long i = 0;

        fixed (float* pSrc = source)
        {
            while (i < n)
            {
                Vector<float> mask = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
                Vector<float> v = (Sve.LoadVector(mask, pSrc + i) * vScale) + vZp;
                Vector<int> q = Sve.ConvertToInt32(Sve.RoundToNearest(v));
                q = Sve.Min(Sve.Max(q, vMin), vMax);
                int take = (int)Math.Min(step, n - i);
                for (int lane = 0; lane < take; lane++)
                {
                    destination[(int)i + lane] = (byte)q[lane];
                }
                i += step;
            }
        }
    }

    /// <summary>Portable <see cref="Vector256"/> saturating FP32-to-UINT8 quantization matching <c>VCVTPS2IUBS</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeFp32ToUInt8SaturatingVector256(ReadOnlySpan<float> source, float invScale, float zeroPoint, Span<byte> destination)
    {
        EnsureDestination(source.Length, destination.Length);
        if (!Vector256.IsHardwareAccelerated || source.Length < Vector256<float>.Count)
        {
            QuantizeFp32ToUInt8SaturatingScalar(source, invScale, zeroPoint, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector256<float> vScale = Vector256.Create(invScale);
        Vector256<float> vZp = Vector256.Create(zeroPoint);
        Vector256<float> vZero = Vector256<float>.Zero;
        Vector256<float> vMax = Vector256.Create(255.0f);

        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref byte rDst = ref MemoryMarshal.GetReference(destination);

        if (Avx2.IsSupported)
        {
            int limit32 = n - 32;
            for (; i <= limit32; i += 32)
            {
                Vector256<float> v0 = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale), vZp);
                Vector256<float> v1 = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)(i + 8)), vScale), vZp);
                Vector256<float> v2 = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)(i + 16)), vScale), vZp);
                Vector256<float> v3 = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)(i + 24)), vScale), vZp);

                v0 = Avx.And(v0, Avx.Compare(v0, v0, FloatComparisonMode.OrderedNonSignaling));
                v1 = Avx.And(v1, Avx.Compare(v1, v1, FloatComparisonMode.OrderedNonSignaling));
                v2 = Avx.And(v2, Avx.Compare(v2, v2, FloatComparisonMode.OrderedNonSignaling));
                v3 = Avx.And(v3, Avx.Compare(v3, v3, FloatComparisonMode.OrderedNonSignaling));

                v0 = Avx.Min(Avx.Max(v0, vZero), vMax);
                v1 = Avx.Min(Avx.Max(v1, vZero), vMax);
                v2 = Avx.Min(Avx.Max(v2, vZero), vMax);
                v3 = Avx.Min(Avx.Max(v3, vZero), vMax);

                Vector256<int> q0 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v0));
                Vector256<int> q1 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v1));
                Vector256<int> q2 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v2));
                Vector256<int> q3 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v3));

                Vector256<ushort> s01 = Avx2.PackUnsignedSaturate(q0, q1);
                Vector256<ushort> s23 = Avx2.PackUnsignedSaturate(q2, q3);
                s01 = Avx2.Permute4x64(s01.AsInt64(), 0b11_01_10_00).AsUInt16();
                s23 = Avx2.Permute4x64(s23.AsInt64(), 0b11_01_10_00).AsUInt16();
                Vector256<byte> b0123 = Avx2.PackUnsignedSaturate(s01.AsInt16(), s23.AsInt16());
                b0123 = Avx2.Permute4x64(b0123.AsInt64(), 0b11_01_10_00).AsByte();
                b0123.StoreUnsafe(ref rDst, (nuint)i);
            }

            int limit8 = n - 8;
            for (; i <= limit8; i += 8)
            {
                Vector256<float> v = Avx.Add(Avx.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale), vZp);
                v = Avx.And(v, Avx.Compare(v, v, FloatComparisonMode.OrderedNonSignaling));
                v = Avx.Min(Avx.Max(v, vZero), vMax);
                Vector256<int> q = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(v));
                Vector128<ushort> s = Sse41.PackUnsignedSaturate(q.GetLower(), q.GetUpper());
                Vector128<byte> b = Sse2.PackUnsignedSaturate(s.AsInt16(), s.AsInt16());
                Unsafe.WriteUnaligned(ref Unsafe.Add(ref rDst, i), b.AsUInt64().ToScalar());
            }
        }
        else
        {
            int limit = n - Vector256<float>.Count;
            for (; i <= limit; i += Vector256<float>.Count)
            {
                Vector256<float> v = Vector256.Add(Vector256.Multiply(Vector256.LoadUnsafe(ref rSrc, (nuint)i), vScale), vZp);
                v = Vector256.Round(v, MidpointRounding.ToEven);
                v = Vector256.ConditionalSelect(Vector256.Equals(v, v), v, vZero);
                v = Vector256.Min(Vector256.Max(v, vZero), vMax);
                Vector256<int> q = Vector256.ConvertToInt32(v);
                Vector128<ushort> s = Vector128.Narrow(q.GetLower().AsUInt32(), q.GetUpper().AsUInt32());
                Vector128<byte> b = Vector128.Narrow(s, s);
                Unsafe.WriteUnaligned(ref Unsafe.Add(ref rDst, i), b.AsUInt64().ToScalar());
            }
        }

        for (; i < n; i++)
        {
            destination[i] = FloatToByteSaturating((source[i] * invScale) + zeroPoint);
        }
    }

    // =========================================================================
    // AVX10.2 / SVE IEEE-754 NaN-propagating & signed-zero-exact ClampFp32
    // =========================================================================

    /// <summary>Clamps FP32 elements into <c>[min, max]</c> propagating <c>NaN</c> and preserving signed zero order (<c>-0.0 &lt; +0.0</c>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ClampFp32(ReadOnlySpan<float> source, float min, float max, Span<float> destination)
    {
        ValidateClampBounds(min, max);
        EnsureDestination(source.Length, destination.Length);
        if (Avx10v2.IsSupported) { ClampFp32Avx10v2(source, min, max, destination); return; }
        if (Sve.IsSupported) { ClampFp32Sve(source, min, max, destination); return; }
        if (Vector256.IsHardwareAccelerated) { ClampFp32Vector256(source, min, max, destination); return; }
        ClampFp32Scalar(source, min, max, destination);
    }

    /// <summary>Scalar IEEE-754 exact reference implementation for <see cref="ClampFp32"/>.</summary>
    public static void ClampFp32Scalar(ReadOnlySpan<float> source, float min, float max, Span<float> destination)
    {
        ValidateClampBounds(min, max);
        EnsureDestination(source.Length, destination.Length);
        for (int i = 0; i < source.Length; i++)
        {
            float v = source[i];
            if (float.IsNaN(v))
            {
                destination[i] = v;
                continue;
            }
            if (v < min || (v == 0.0f && min == 0.0f && float.IsNegative(v) && !float.IsNegative(min)))
            {
                v = min;
            }
            if (v > max || (v == 0.0f && max == 0.0f && !float.IsNegative(v) && float.IsNegative(max)))
            {
                v = max;
            }
            destination[i] = v;
        }
    }

    /// <summary>x86 AVX10.2 (<c>VMINMAXPS</c>) IEEE-754 exact FP32 clamp.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ClampFp32Avx10v2(ReadOnlySpan<float> source, float min, float max, Span<float> destination)
    {
        ValidateClampBounds(min, max);
        EnsureDestination(source.Length, destination.Length);
        if (!Avx10v2.IsSupported || source.Length < Vector256<float>.Count)
        {
            ClampFp32Scalar(source, min, max, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector256<float> vMin = Vector256.Create(min);
        Vector256<float> vMax = Vector256.Create(max);
        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref float rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector256<float>.Count;

        for (; i <= limit; i += Vector256<float>.Count)
        {
            Vector256<float> v = Vector256.LoadUnsafe(ref rSrc, (nuint)i);
            v = Avx10v2.MinMax(v, vMin, Avx10MaxPropagateNaN);
            v = Avx10v2.MinMax(v, vMax, Avx10MinPropagateNaN);
            v.StoreUnsafe(ref rDst, (nuint)i);
        }

        if (i < n)
        {
            ClampFp32Scalar(source.Slice(i), min, max, destination.Slice(i));
        }
    }

    /// <summary>Arm SVE predicated IEEE-754 exact FP32 clamp.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ClampFp32Sve(ReadOnlySpan<float> source, float min, float max, Span<float> destination)
    {
        ValidateClampBounds(min, max);
        EnsureDestination(source.Length, destination.Length);
        if (!Sve.IsSupported || source.Length == 0)
        {
            ClampFp32Scalar(source, min, max, destination);
            return;
        }

        long n = source.Length;
        long step = (long)Sve.Count32BitElements(SveMaskPattern.All);
        Vector<float> vMin = new(min);
        Vector<float> vMax = new(max);
        long i = 0;

        fixed (float* pSrc = source)
        fixed (float* pDst = destination)
        {
            while (i < n)
            {
                Vector<float> mask = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
                Vector<float> v = Sve.LoadVector(mask, pSrc + i);
                // SVE CompareEqual produces predicate-native masks for Sve.ConditionalSelect; preserve NaN payload & signed zero.
                Vector<float> isValid = Sve.CompareEqual(v, v);
                Vector<float> eqMin = Sve.CompareEqual(v, vMin);
                Vector<float> clampedLow = Sve.ConditionalSelect(eqMin, Vector.BitwiseAnd(v, vMin), Sve.Max(v, vMin));
                Vector<float> eqMax = Sve.CompareEqual(clampedLow, vMax);
                Vector<float> clamped = Sve.ConditionalSelect(eqMax, Vector.BitwiseOr(clampedLow, vMax), Sve.Min(clampedLow, vMax));
                Vector<float> res = Sve.ConditionalSelect(isValid, clamped, v);
                Sve.StoreAndZip(mask, pDst + i, res);
                i += step;
            }
        }
    }

    /// <summary>Portable <see cref="Vector256"/> IEEE-754 exact FP32 clamp.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ClampFp32Vector256(ReadOnlySpan<float> source, float min, float max, Span<float> destination)
    {
        ValidateClampBounds(min, max);
        EnsureDestination(source.Length, destination.Length);
        if (!Vector256.IsHardwareAccelerated || source.Length < Vector256<float>.Count)
        {
            ClampFp32Scalar(source, min, max, destination);
            return;
        }

        int n = source.Length;
        int i = 0;
        Vector256<float> vMin = Vector256.Create(min);
        Vector256<float> vMax = Vector256.Create(max);
        ref float rSrc = ref MemoryMarshal.GetReference(source);
        ref float rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector256<float>.Count;

        for (; i <= limit; i += Vector256<float>.Count)
        {
            Vector256<float> v = Vector256.LoadUnsafe(ref rSrc, (nuint)i);
            Vector256<float> isValid = Vector256.Equals(v, v);
            // If v == vMin (both 0), max(-0.0, +0.0) = +0.0 via BitwiseAnd(sign bits: 0 & 1 = 0).
            Vector256<float> low = Vector256.ConditionalSelect(
                Vector256.Equals(v, vMin),
                Vector256.BitwiseAnd(v, vMin),
                Vector256.Max(v, vMin));
            // If low == vMax (both 0), min(+0.0, -0.0) = -0.0 via BitwiseOr(sign bits: 0 | 1 = 1).
            Vector256<float> clamped = Vector256.ConditionalSelect(
                Vector256.Equals(low, vMax),
                Vector256.BitwiseOr(low, vMax),
                Vector256.Min(low, vMax));
            Vector256.ConditionalSelect(isValid, clamped, v).StoreUnsafe(ref rDst, (nuint)i);
        }

        if (i < n)
        {
            ClampFp32Scalar(source.Slice(i), min, max, destination.Slice(i));
        }
    }

    // =========================================================================
    // Predicated Arm SVE / Multi-ISA FP32 Widening Dot & FMA
    // =========================================================================

    /// <summary>Computes the widening <see cref="double"/>-accumulated dot product of two FP32 spans.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double DotFp32(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (Vector512.IsHardwareAccelerated) return DotFp32Vector512(left, right);
        if (Sve.IsSupported) return DotFp32Sve(left, right);
        if (Vector256.IsHardwareAccelerated) return DotFp32Vector256(left, right);
        if (Vector128.IsHardwareAccelerated) return DotFp32Vector128(left, right);
        return DotFp32Scalar(left, right);
    }

    /// <summary>Scalar widening <see cref="double"/> reference implementation for <see cref="DotFp32"/>.</summary>
    public static double DotFp32Scalar(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        EnsureSameLength(left.Length, right.Length);
        double acc = 0.0;
        for (int i = 0; i < left.Length; i++)
        {
            acc += (double)left[i] * right[i];
        }
        return acc;
    }

    /// <summary>Arm SVE predicated widening <see cref="double"/> dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double DotFp32Sve(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Sve.IsSupported || left.Length == 0)
        {
            return DotFp32Scalar(left, right);
        }

        long n = left.Length;
        long step32 = (long)Sve.Count32BitElements(SveMaskPattern.All);
        Vector<double> accEven = Vector<double>.Zero;
        Vector<double> accOdd = Vector<double>.Zero;
        Vector<ulong> shift32 = new(32UL);
        long i = 0;

        fixed (float* pL = left)
        fixed (float* pR = right)
        {
            while (i < n)
            {
                Vector<float> mask32 = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
                Vector<float> va = Sve.LoadVector(mask32, pL + i);
                Vector<float> vb = Sve.LoadVector(mask32, pR + i);

                Vector<double> aEven = Sve.ConvertToDouble(va);
                Vector<double> bEven = Sve.ConvertToDouble(vb);
                Vector<double> aOdd = Sve2.IsSupported
                    ? Sve2.ConvertToDoubleOdd(va)
                    : Sve.ConvertToDouble(Vector.AsVectorSingle(Sve.ShiftRightLogical(Vector.AsVectorUInt64(va), shift32)));
                Vector<double> bOdd = Sve2.IsSupported
                    ? Sve2.ConvertToDoubleOdd(vb)
                    : Sve.ConvertToDouble(Vector.AsVectorSingle(Sve.ShiftRightLogical(Vector.AsVectorUInt64(vb), shift32)));

                accEven = Sve.FusedMultiplyAdd(accEven, aEven, bEven);
                accOdd = Sve.FusedMultiplyAdd(accOdd, aOdd, bOdd);
                i += step32;
            }
        }

        return Sve.AddAcross(accEven + accOdd).ToScalar();
    }

    /// <summary>Portable <see cref="Vector512"/> widening <see cref="double"/> FP32 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double DotFp32Vector512(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Vector512.IsHardwareAccelerated || left.Length < Vector512<float>.Count)
        {
            return DotFp32Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector512<double> accLo = Vector512<double>.Zero;
        Vector512<double> accHi = Vector512<double>.Zero;
        ref float rL = ref MemoryMarshal.GetReference(left);
        ref float rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector512<float>.Count;

        for (; i <= limit; i += Vector512<float>.Count)
        {
            var (aLo, aHi) = Vector512.Widen(Vector512.LoadUnsafe(ref rL, (nuint)i));
            var (bLo, bHi) = Vector512.Widen(Vector512.LoadUnsafe(ref rR, (nuint)i));
            accLo += aLo * bLo;
            accHi += aHi * bHi;
        }

        double total = Vector512.Sum(accLo + accHi);
        for (; i < n; i++)
        {
            total += (double)left[i] * right[i];
        }
        return total;
    }

    /// <summary>Portable <see cref="Vector256"/> widening <see cref="double"/> FP32 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double DotFp32Vector256(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Vector256.IsHardwareAccelerated || left.Length < Vector256<float>.Count)
        {
            return DotFp32Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector256<double> accLo = Vector256<double>.Zero;
        Vector256<double> accHi = Vector256<double>.Zero;
        ref float rL = ref MemoryMarshal.GetReference(left);
        ref float rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector256<float>.Count;

        for (; i <= limit; i += Vector256<float>.Count)
        {
            var (aLo, aHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rL, (nuint)i));
            var (bLo, bHi) = Vector256.Widen(Vector256.LoadUnsafe(ref rR, (nuint)i));
            accLo += aLo * bLo;
            accHi += aHi * bHi;
        }

        double total = Vector256.Sum(accLo + accHi);
        for (; i < n; i++)
        {
            total += (double)left[i] * right[i];
        }
        return total;
    }

    /// <summary>Portable <see cref="Vector128"/> widening <see cref="double"/> FP32 dot product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double DotFp32Vector128(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        EnsureSameLength(left.Length, right.Length);
        if (!Vector128.IsHardwareAccelerated || left.Length < Vector128<float>.Count)
        {
            return DotFp32Scalar(left, right);
        }

        int n = left.Length;
        int i = 0;
        Vector128<double> accLo = Vector128<double>.Zero;
        Vector128<double> accHi = Vector128<double>.Zero;
        ref float rL = ref MemoryMarshal.GetReference(left);
        ref float rR = ref MemoryMarshal.GetReference(right);
        int limit = n - Vector128<float>.Count;

        for (; i <= limit; i += Vector128<float>.Count)
        {
            var (aLo, aHi) = Vector128.Widen(Vector128.LoadUnsafe(ref rL, (nuint)i));
            var (bLo, bHi) = Vector128.Widen(Vector128.LoadUnsafe(ref rR, (nuint)i));
            accLo += aLo * bLo;
            accHi += aHi * bHi;
        }

        double total = Vector128.Sum(accLo + accHi);
        for (; i < n; i++)
        {
            total += (double)left[i] * right[i];
        }
        return total;
    }

    /// <summary>Computes single-rounded fused multiply-add <c>destination[i] = fma(a[i], b[i], c[i])</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void FusedMultiplyAddFp32(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> destination)
    {
        EnsureSameLength(a.Length, b.Length);
        EnsureSameLength(a.Length, c.Length);
        EnsureDestination(a.Length, destination.Length);
        if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported) { FusedMultiplyAddFp32Vector512(a, b, c, destination); return; }
        if (Sve.IsSupported) { FusedMultiplyAddFp32Sve(a, b, c, destination); return; }
        if (Vector256.IsHardwareAccelerated && Fma.IsSupported) { FusedMultiplyAddFp32Vector256(a, b, c, destination); return; }
        if (Vector128.IsHardwareAccelerated && AdvSimd.IsSupported) { FusedMultiplyAddFp32Vector128(a, b, c, destination); return; }
        FusedMultiplyAddFp32Scalar(a, b, c, destination);
    }

    /// <summary>Scalar exact reference implementation using <see cref="MathF.FusedMultiplyAdd"/>.</summary>
    public static void FusedMultiplyAddFp32Scalar(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> destination)
    {
        EnsureSameLength(a.Length, b.Length);
        EnsureSameLength(a.Length, c.Length);
        EnsureDestination(a.Length, destination.Length);
        for (int i = 0; i < a.Length; i++)
        {
            destination[i] = MathF.FusedMultiplyAdd(a[i], b[i], c[i]);
        }
    }

    /// <summary>Arm SVE predicated single-rounded FP32 fused multiply-add.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FusedMultiplyAddFp32Sve(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> destination)
    {
        EnsureSameLength(a.Length, b.Length);
        EnsureSameLength(a.Length, c.Length);
        EnsureDestination(a.Length, destination.Length);
        if (!Sve.IsSupported || a.Length == 0)
        {
            FusedMultiplyAddFp32Scalar(a, b, c, destination);
            return;
        }

        long n = a.Length;
        long step = (long)Sve.Count32BitElements(SveMaskPattern.All);
        long i = 0;
        fixed (float* pA = a)
        fixed (float* pB = b)
        fixed (float* pC = c)
        fixed (float* pDst = destination)
        {
            while (i < n)
            {
                Vector<float> mask = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
                Vector<float> va = Sve.LoadVector(mask, pA + i);
                Vector<float> vb = Sve.LoadVector(mask, pB + i);
                Vector<float> vc = Sve.LoadVector(mask, pC + i);
                Sve.StoreAndZip(mask, pDst + i, Sve.FusedMultiplyAdd(vc, va, vb));
                i += step;
            }
        }
    }

    /// <summary>x86 AVX-512F single-rounded FP32 fused multiply-add.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FusedMultiplyAddFp32Vector512(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> destination)
    {
        EnsureSameLength(a.Length, b.Length);
        EnsureSameLength(a.Length, c.Length);
        EnsureDestination(a.Length, destination.Length);
        if (!Vector512.IsHardwareAccelerated || !Avx512F.IsSupported || a.Length < Vector512<float>.Count)
        {
            FusedMultiplyAddFp32Scalar(a, b, c, destination);
            return;
        }

        int n = a.Length;
        int i = 0;
        ref float rA = ref MemoryMarshal.GetReference(a);
        ref float rB = ref MemoryMarshal.GetReference(b);
        ref float rC = ref MemoryMarshal.GetReference(c);
        ref float rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector512<float>.Count;
        for (; i <= limit; i += Vector512<float>.Count)
        {
            Vector512<float> va = Vector512.LoadUnsafe(ref rA, (nuint)i);
            Vector512<float> vb = Vector512.LoadUnsafe(ref rB, (nuint)i);
            Vector512<float> vc = Vector512.LoadUnsafe(ref rC, (nuint)i);
            Avx512F.FusedMultiplyAdd(va, vb, vc).StoreUnsafe(ref rDst, (nuint)i);
        }
        if (i < n)
        {
            FusedMultiplyAddFp32Scalar(a.Slice(i), b.Slice(i), c.Slice(i), destination.Slice(i));
        }
    }

    /// <summary>x86 AVX2+FMA single-rounded FP32 fused multiply-add.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FusedMultiplyAddFp32Vector256(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> destination)
    {
        EnsureSameLength(a.Length, b.Length);
        EnsureSameLength(a.Length, c.Length);
        EnsureDestination(a.Length, destination.Length);
        if (!Vector256.IsHardwareAccelerated || !Fma.IsSupported || a.Length < Vector256<float>.Count)
        {
            FusedMultiplyAddFp32Scalar(a, b, c, destination);
            return;
        }

        int n = a.Length;
        int i = 0;
        ref float rA = ref MemoryMarshal.GetReference(a);
        ref float rB = ref MemoryMarshal.GetReference(b);
        ref float rC = ref MemoryMarshal.GetReference(c);
        ref float rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector256<float>.Count;
        for (; i <= limit; i += Vector256<float>.Count)
        {
            Vector256<float> va = Vector256.LoadUnsafe(ref rA, (nuint)i);
            Vector256<float> vb = Vector256.LoadUnsafe(ref rB, (nuint)i);
            Vector256<float> vc = Vector256.LoadUnsafe(ref rC, (nuint)i);
            Fma.MultiplyAdd(va, vb, vc).StoreUnsafe(ref rDst, (nuint)i);
        }
        if (i < n)
        {
            FusedMultiplyAddFp32Scalar(a.Slice(i), b.Slice(i), c.Slice(i), destination.Slice(i));
        }
    }

    /// <summary>ARM64 AdvSimd single-rounded FP32 fused multiply-add.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FusedMultiplyAddFp32Vector128(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> destination)
    {
        EnsureSameLength(a.Length, b.Length);
        EnsureSameLength(a.Length, c.Length);
        EnsureDestination(a.Length, destination.Length);
        if (!Vector128.IsHardwareAccelerated || !AdvSimd.IsSupported || a.Length < Vector128<float>.Count)
        {
            FusedMultiplyAddFp32Scalar(a, b, c, destination);
            return;
        }

        int n = a.Length;
        int i = 0;
        ref float rA = ref MemoryMarshal.GetReference(a);
        ref float rB = ref MemoryMarshal.GetReference(b);
        ref float rC = ref MemoryMarshal.GetReference(c);
        ref float rDst = ref MemoryMarshal.GetReference(destination);
        int limit = n - Vector128<float>.Count;
        for (; i <= limit; i += Vector128<float>.Count)
        {
            Vector128<float> va = Vector128.LoadUnsafe(ref rA, (nuint)i);
            Vector128<float> vb = Vector128.LoadUnsafe(ref rB, (nuint)i);
            Vector128<float> vc = Vector128.LoadUnsafe(ref rC, (nuint)i);
            AdvSimd.FusedMultiplyAdd(vc, va, vb).StoreUnsafe(ref rDst, (nuint)i);
        }
        if (i < n)
        {
            FusedMultiplyAddFp32Scalar(a.Slice(i), b.Slice(i), c.Slice(i), destination.Slice(i));
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static sbyte FloatToSByteSaturating(float value)
    {
        if (float.IsNaN(value)) return 0;
        float rounded = MathF.Round(value, MidpointRounding.ToEven);
        if (rounded <= -128.0f) return -128;
        if (rounded >= 127.0f) return 127;
        return (sbyte)rounded;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte FloatToByteSaturating(float value)
    {
        if (float.IsNaN(value)) return 0;
        float rounded = MathF.Round(value, MidpointRounding.ToEven);
        if (rounded <= 0.0f) return 0;
        if (rounded >= 255.0f) return 255;
        return (byte)rounded;
    }

    private static void EnsureSameLength(int left, int right)
    {
        if (left != right)
        {
            throw new ArgumentException($"Input span lengths must match ({left} != {right}).");
        }
    }

    private static void EnsureDestination(int sourceLength, int destinationLength)
    {
        if (destinationLength < sourceLength)
        {
            throw new ArgumentException($"Destination span length ({destinationLength}) must be at least source length ({sourceLength}).");
        }
    }

    private static void ValidateClampBounds(float min, float max)
    {
        if (float.IsNaN(min) || float.IsNaN(max) || min > max || (min == 0.0f && max == 0.0f && !float.IsNegative(min) && float.IsNegative(max)))
        {
            throw new ArgumentException($"Invalid clamp bounds [{min}, {max}].");
        }
    }
}

#pragma warning restore SYSLIB5003, SYSLIB5004
