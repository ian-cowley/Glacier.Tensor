using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Tensor.Compute;

/// <summary>
/// Vectorized Cody-Waite range-reduced transcendental math and widening double-precision reductions.
/// Supports AVX-512, AVX2, ARM64 AdvSimd / Vector128, and scalar execution with zero managed allocations.
/// </summary>
public static unsafe class SimdMath
{
    private const float C1 = 0.693359375f;
    private const float C2 = -2.1219444005469058e-4f;
    private const float Log2e = 1.4426950408889634f;
    private const float UnderflowThreshold = -87.33f;
    private const float OverflowThreshold = 88.72f;

    // -------------------------------------------------------------------------
    // FastExpNonPositive (optimized for x <= 0: Softmax x - max, Sigmoid -|x|, Tanh -2|x|)
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float FastExpNonPositiveScalar(float x)
    {
        if (float.IsNaN(x)) return x;
        if (x < UnderflowThreshold) return 0f;
        if (x > 0f) x = 0f;

        float z = x * Log2e;
        int k = (int)MathF.Round(z);
        float r = (x - k * C1) - k * C2;

        float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333333f + r * 0.0013888889f)))));
        float scale = BitConverter.Int32BitsToSingle((k + 127) << 23);
        return p * scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> FastExpNonPositiveAvx512(Vector512<float> x)
    {
        var vUnderflow = Vector512.Create(UnderflowThreshold);
        var vZero = Vector512<float>.Zero;
        var vClamped = Vector512.Min(Vector512.Max(x, vUnderflow), vZero);

        var z = Vector512.Multiply(vClamped, Vector512.Create(Log2e));
        var k = Vector512.ConvertToInt32(Vector512.Round(z));
        var kSingle = Vector512.ConvertToSingle(k);

        var r = Avx512F.IsSupported
            ? Avx512F.FusedMultiplyAdd(kSingle, Vector512.Create(-C2), Avx512F.FusedMultiplyAdd(kSingle, Vector512.Create(-C1), vClamped))
            : Vector512.Subtract(Vector512.Subtract(vClamped, Vector512.Multiply(kSingle, Vector512.Create(C1))), Vector512.Multiply(kSingle, Vector512.Create(C2)));

        var p = EvaluateExpPolyAvx512(r);
        var expBits = Vector512.ShiftLeft(Vector512.Add(k, Vector512.Create(127)), 23);
        var result = Vector512.Multiply(p, Vector512.AsSingle(expBits));
        result = Vector512.ConditionalSelect(Vector512.LessThan(x, vUnderflow), vZero, result);
        return Vector512.ConditionalSelect(Vector512.Equals(x, x), result, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> FastExpNonPositiveAvx2(Vector256<float> x)
    {
        var vUnderflow = Vector256.Create(UnderflowThreshold);
        var vZero = Vector256<float>.Zero;
        var vClamped = Vector256.Min(Vector256.Max(x, vUnderflow), vZero);

        var z = Vector256.Multiply(vClamped, Vector256.Create(Log2e));
        var k = Vector256.ConvertToInt32(Vector256.Round(z));
        var kSingle = Vector256.ConvertToSingle(k);

        var r = Fma.IsSupported
            ? Fma.MultiplyAdd(kSingle, Vector256.Create(-C2), Fma.MultiplyAdd(kSingle, Vector256.Create(-C1), vClamped))
            : Vector256.Subtract(Vector256.Subtract(vClamped, Vector256.Multiply(kSingle, Vector256.Create(C1))), Vector256.Multiply(kSingle, Vector256.Create(C2)));

        var p = EvaluateExpPolyAvx2(r);
        var expBits = Vector256.ShiftLeft(Vector256.Add(k, Vector256.Create(127)), 23);
        var result = Vector256.Multiply(p, Vector256.AsSingle(expBits));
        result = Vector256.ConditionalSelect(Vector256.LessThan(x, vUnderflow), vZero, result);
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), result, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> FastExpNonPositiveAdvSimd(Vector128<float> x)
    {
        var vUnderflow = Vector128.Create(UnderflowThreshold);
        var vZero = Vector128<float>.Zero;
        var vClamped = Vector128.Min(Vector128.Max(x, vUnderflow), vZero);

        var z = Vector128.Multiply(vClamped, Vector128.Create(Log2e));
        var k = Vector128.ConvertToInt32(Vector128.Round(z));
        var kSingle = Vector128.ConvertToSingle(k);

        var r = Vector128.Subtract(
            Vector128.Subtract(vClamped, Vector128.Multiply(kSingle, Vector128.Create(C1))),
            Vector128.Multiply(kSingle, Vector128.Create(C2)));

        var p = EvaluateExpPolyVector128(r);
        var expBits = Vector128.ShiftLeft(Vector128.Add(k, Vector128.Create(127)), 23);
        var result = Vector128.Multiply(p, Vector128.AsSingle(expBits));
        result = Vector128.ConditionalSelect(Vector128.LessThan(x, vUnderflow), vZero, result);
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), result, x);
    }

    // -------------------------------------------------------------------------
    // General FastExp across [-87.33f, +88.72f] (clamps positive overflow safely)
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float FastExpScalar(float x)
    {
        if (float.IsNaN(x)) return x;
        if (x < UnderflowThreshold) return 0f;
        if (x > OverflowThreshold) return float.PositiveInfinity;

        float z = x * Log2e;
        int k = (int)MathF.Round(z);
        float r = (x - k * C1) - k * C2;

        float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333333f + r * 0.0013888889f)))));
        int kHalf = k >> 1;
        int kRem = k - kHalf;
        float s1 = BitConverter.Int32BitsToSingle((kHalf + 127) << 23);
        float s2 = BitConverter.Int32BitsToSingle((kRem + 127) << 23);
        return (p * s1) * s2;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> FastExpAvx512(Vector512<float> x)
    {
        var vUnderflow = Vector512.Create(UnderflowThreshold);
        var vOverflow = Vector512.Create(OverflowThreshold);
        var vZero = Vector512<float>.Zero;
        var vClamped = Vector512.Min(Vector512.Max(x, vUnderflow), vOverflow);

        var z = Vector512.Multiply(vClamped, Vector512.Create(Log2e));
        var k = Vector512.ConvertToInt32(Vector512.Round(z));
        var kSingle = Vector512.ConvertToSingle(k);

        var r = Avx512F.IsSupported
            ? Avx512F.FusedMultiplyAdd(kSingle, Vector512.Create(-C2), Avx512F.FusedMultiplyAdd(kSingle, Vector512.Create(-C1), vClamped))
            : Vector512.Subtract(Vector512.Subtract(vClamped, Vector512.Multiply(kSingle, Vector512.Create(C1))), Vector512.Multiply(kSingle, Vector512.Create(C2)));

        var p = EvaluateExpPolyAvx512(r);
        var kHalf = Vector512.ShiftRightArithmetic(k, 1);
        var kRem = Vector512.Subtract(k, kHalf);
        var bias = Vector512.Create(127);
        var s1 = Vector512.AsSingle(Vector512.ShiftLeft(Vector512.Add(kHalf, bias), 23));
        var s2 = Vector512.AsSingle(Vector512.ShiftLeft(Vector512.Add(kRem, bias), 23));
        var result = Vector512.Multiply(Vector512.Multiply(p, s1), s2);
        result = Vector512.ConditionalSelect(Vector512.LessThan(x, vUnderflow), vZero, result);
        result = Vector512.ConditionalSelect(Vector512.GreaterThan(x, vOverflow), Vector512.Create(float.PositiveInfinity), result);
        return Vector512.ConditionalSelect(Vector512.Equals(x, x), result, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> FastExpAvx2(Vector256<float> x)
    {
        var vUnderflow = Vector256.Create(UnderflowThreshold);
        var vOverflow = Vector256.Create(OverflowThreshold);
        var vZero = Vector256<float>.Zero;
        var vClamped = Vector256.Min(Vector256.Max(x, vUnderflow), vOverflow);

        var z = Vector256.Multiply(vClamped, Vector256.Create(Log2e));
        var k = Vector256.ConvertToInt32(Vector256.Round(z));
        var kSingle = Vector256.ConvertToSingle(k);

        var r = Fma.IsSupported
            ? Fma.MultiplyAdd(kSingle, Vector256.Create(-C2), Fma.MultiplyAdd(kSingle, Vector256.Create(-C1), vClamped))
            : Vector256.Subtract(Vector256.Subtract(vClamped, Vector256.Multiply(kSingle, Vector256.Create(C1))), Vector256.Multiply(kSingle, Vector256.Create(C2)));

        var p = EvaluateExpPolyAvx2(r);
        var kHalf = Vector256.ShiftRightArithmetic(k, 1);
        var kRem = Vector256.Subtract(k, kHalf);
        var bias = Vector256.Create(127);
        var s1 = Vector256.AsSingle(Vector256.ShiftLeft(Vector256.Add(kHalf, bias), 23));
        var s2 = Vector256.AsSingle(Vector256.ShiftLeft(Vector256.Add(kRem, bias), 23));
        var result = Vector256.Multiply(Vector256.Multiply(p, s1), s2);
        result = Vector256.ConditionalSelect(Vector256.LessThan(x, vUnderflow), vZero, result);
        result = Vector256.ConditionalSelect(Vector256.GreaterThan(x, vOverflow), Vector256.Create(float.PositiveInfinity), result);
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), result, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> FastExpAdvSimd(Vector128<float> x)
    {
        var vUnderflow = Vector128.Create(UnderflowThreshold);
        var vOverflow = Vector128.Create(OverflowThreshold);
        var vZero = Vector128<float>.Zero;
        var vClamped = Vector128.Min(Vector128.Max(x, vUnderflow), vOverflow);

        var z = Vector128.Multiply(vClamped, Vector128.Create(Log2e));
        var k = Vector128.ConvertToInt32(Vector128.Round(z));
        var kSingle = Vector128.ConvertToSingle(k);

        var r = Vector128.Subtract(
            Vector128.Subtract(vClamped, Vector128.Multiply(kSingle, Vector128.Create(C1))),
            Vector128.Multiply(kSingle, Vector128.Create(C2)));

        var p = EvaluateExpPolyVector128(r);
        var kHalf = Vector128.ShiftRightArithmetic(k, 1);
        var kRem = Vector128.Subtract(k, kHalf);
        var bias = Vector128.Create(127);
        var s1 = Vector128.AsSingle(Vector128.ShiftLeft(Vector128.Add(kHalf, bias), 23));
        var s2 = Vector128.AsSingle(Vector128.ShiftLeft(Vector128.Add(kRem, bias), 23));
        var result = Vector128.Multiply(Vector128.Multiply(p, s1), s2);
        result = Vector128.ConditionalSelect(Vector128.LessThan(x, vUnderflow), vZero, result);
        result = Vector128.ConditionalSelect(Vector128.GreaterThan(x, vOverflow), Vector128.Create(float.PositiveInfinity), result);
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), result, x);
    }

    // -------------------------------------------------------------------------
    // FastTanh via exp(-2|x|) identity
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float FastTanhScalar(float x)
    {
        float absX = MathF.Abs(x);
        float e = FastExpNonPositiveScalar(-2.0f * absX);
        float t = (1.0f - e) / (1.0f + e);
        return MathF.CopySign(t, x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> FastTanhAvx512(Vector512<float> x)
    {
        var vAbs = Vector512.Abs(x);
        var e = FastExpNonPositiveAvx512(Vector512.Multiply(vAbs, Vector512.Create(-2.0f)));
        var vOne = Vector512.Create(1.0f);
        var t = Vector512.Divide(Vector512.Subtract(vOne, e), Vector512.Add(vOne, e));
        var signMask = Vector512.Create(-0.0f);
        return Vector512.BitwiseOr(t, Vector512.BitwiseAnd(x, signMask));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> FastTanhAvx2(Vector256<float> x)
    {
        var vAbs = Vector256.Abs(x);
        var e = FastExpNonPositiveAvx2(Vector256.Multiply(vAbs, Vector256.Create(-2.0f)));
        var vOne = Vector256.Create(1.0f);
        var t = Vector256.Divide(Vector256.Subtract(vOne, e), Vector256.Add(vOne, e));
        var signMask = Vector256.Create(-0.0f);
        return Vector256.BitwiseOr(t, Vector256.BitwiseAnd(x, signMask));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> FastTanhAdvSimd(Vector128<float> x)
    {
        var vAbs = Vector128.Abs(x);
        var e = FastExpNonPositiveAdvSimd(Vector128.Multiply(vAbs, Vector128.Create(-2.0f)));
        var vOne = Vector128.Create(1.0f);
        var t = Vector128.Divide(Vector128.Subtract(vOne, e), Vector128.Add(vOne, e));
        var signMask = Vector128.Create(-0.0f);
        return Vector128.BitwiseOr(t, Vector128.BitwiseAnd(x, signMask));
    }

    // -------------------------------------------------------------------------
    // Widening Float->Double Sum & SumSquares
    // -------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double WidenSum(float* data, int count)
    {
        int i = 0;
        double total = 0.0;

        if (Vector512.IsHardwareAccelerated && count >= Vector512<float>.Count)
        {
            var accLo = Vector512<double>.Zero;
            var accHi = Vector512<double>.Zero;
            int step = Vector512<float>.Count;
            int limit = count - step;
            for (; i <= limit; i += step)
            {
                var v = Vector512.Load(data + i);
                var (lo, hi) = Vector512.Widen(v);
                accLo += lo;
                accHi += hi;
            }
            total += Vector512.Sum(accLo + accHi);
        }
        else if (Vector256.IsHardwareAccelerated && count >= Vector256<float>.Count)
        {
            var accLo = Vector256<double>.Zero;
            var accHi = Vector256<double>.Zero;
            int step = Vector256<float>.Count;
            int limit = count - step;
            for (; i <= limit; i += step)
            {
                var v = Vector256.Load(data + i);
                var (lo, hi) = Vector256.Widen(v);
                accLo += lo;
                accHi += hi;
            }
            total += Vector256.Sum(accLo + accHi);
        }
#pragma warning disable SYSLIB5003
        else if (Sve.IsSupported && count > 0)
        {
            return WidenSumSve(data, count);
        }
#pragma warning restore SYSLIB5003
        else if (Vector128.IsHardwareAccelerated && count >= Vector128<float>.Count)
        {
            var accLo = Vector128<double>.Zero;
            var accHi = Vector128<double>.Zero;
            int step = Vector128<float>.Count;
            int limit = count - step;
            for (; i <= limit; i += step)
            {
                var v = Vector128.Load(data + i);
                var (lo, hi) = Vector128.Widen(v);
                accLo += lo;
                accHi += hi;
            }
            total += Vector128.Sum(accLo + accHi);
        }

        for (; i < count; i++)
        {
            total += data[i];
        }
        return total;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double WidenSumSquares(float* data, int count)
    {
        int i = 0;
        double total = 0.0;

        if (Vector512.IsHardwareAccelerated && count >= Vector512<float>.Count)
        {
            var accLo = Vector512<double>.Zero;
            var accHi = Vector512<double>.Zero;
            int step = Vector512<float>.Count;
            int limit = count - step;
            for (; i <= limit; i += step)
            {
                var v = Vector512.Load(data + i);
                var (lo, hi) = Vector512.Widen(v);
                accLo += lo * lo;
                accHi += hi * hi;
            }
            total += Vector512.Sum(accLo + accHi);
        }
        else if (Vector256.IsHardwareAccelerated && count >= Vector256<float>.Count)
        {
            var accLo = Vector256<double>.Zero;
            var accHi = Vector256<double>.Zero;
            int step = Vector256<float>.Count;
            int limit = count - step;
            for (; i <= limit; i += step)
            {
                var v = Vector256.Load(data + i);
                var (lo, hi) = Vector256.Widen(v);
                accLo += lo * lo;
                accHi += hi * hi;
            }
            total += Vector256.Sum(accLo + accHi);
        }
#pragma warning disable SYSLIB5003
        else if (Sve.IsSupported && count > 0)
        {
            return WidenSumSquaresSve(data, count);
        }
#pragma warning restore SYSLIB5003
        else if (Vector128.IsHardwareAccelerated && count >= Vector128<float>.Count)
        {
            var accLo = Vector128<double>.Zero;
            var accHi = Vector128<double>.Zero;
            int step = Vector128<float>.Count;
            int limit = count - step;
            for (; i <= limit; i += step)
            {
                var v = Vector128.Load(data + i);
                var (lo, hi) = Vector128.Widen(v);
                accLo += lo * lo;
                accHi += hi * hi;
            }
            total += Vector128.Sum(accLo + accHi);
        }

        for (; i < count; i++)
        {
            double v = data[i];
            total += v * v;
        }
        return total;
    }

#pragma warning disable SYSLIB5003
    /// <summary>Arm SVE predicated widening FP32-to-FP64 sum.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double WidenSumSve(float* data, int count)
    {
        if (!Sve.IsSupported || count <= 0)
        {
            double scalar = 0.0;
            for (int j = 0; j < count; j++) scalar += data[j];
            return scalar;
        }

        long n = count;
        long step32 = (long)Sve.Count32BitElements(SveMaskPattern.All);
        Vector<double> accEven = Vector<double>.Zero;
        Vector<double> accOdd = Vector<double>.Zero;
        Vector<ulong> shift32 = new(32UL);
        long i = 0;
        while (i < n)
        {
            Vector<float> mask32 = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
            Vector<float> v = Sve.LoadVector(mask32, data + i);
            accEven += Sve.ConvertToDouble(v);
            accOdd += Sve2.IsSupported
                ? Sve2.ConvertToDoubleOdd(v)
                : Sve.ConvertToDouble(Vector.AsVectorSingle(Sve.ShiftRightLogical(Vector.AsVectorUInt64(v), shift32)));
            i += step32;
        }
        return Sve.AddAcross(accEven + accOdd).ToScalar();
    }

    /// <summary>Arm SVE predicated widening FP32-to-FP64 sum of squares.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double WidenSumSquaresSve(float* data, int count)
    {
        if (!Sve.IsSupported || count <= 0)
        {
            double scalar = 0.0;
            for (int j = 0; j < count; j++) { double x = data[j]; scalar += x * x; }
            return scalar;
        }

        long n = count;
        long step32 = (long)Sve.Count32BitElements(SveMaskPattern.All);
        Vector<double> accEven = Vector<double>.Zero;
        Vector<double> accOdd = Vector<double>.Zero;
        Vector<ulong> shift32 = new(32UL);
        long i = 0;
        while (i < n)
        {
            Vector<float> mask32 = Vector.AsVectorSingle(Sve.CreateWhileLessThanMask32Bit(i, n));
            Vector<float> v = Sve.LoadVector(mask32, data + i);
            Vector<double> ev = Sve.ConvertToDouble(v);
            Vector<double> od = Sve2.IsSupported
                ? Sve2.ConvertToDoubleOdd(v)
                : Sve.ConvertToDouble(Vector.AsVectorSingle(Sve.ShiftRightLogical(Vector.AsVectorUInt64(v), shift32)));
            accEven = Sve.FusedMultiplyAdd(accEven, ev, ev);
            accOdd = Sve.FusedMultiplyAdd(accOdd, od, od);
            i += step32;
        }
        return Sve.AddAcross(accEven + accOdd).ToScalar();
    }
#pragma warning restore SYSLIB5003

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> EvaluateExpPolyAvx512(Vector512<float> r)
    {
        var c6 = Vector512.Create(0.0013888889f);
        var c5 = Vector512.Create(0.008333333f);
        var c4 = Vector512.Create(0.041666668f);
        var c3 = Vector512.Create(0.16666667f);
        var c2 = Vector512.Create(0.5f);
        var c1 = Vector512.Create(1.0f);

        if (Avx512F.IsSupported)
        {
            var p = Avx512F.FusedMultiplyAdd(r, c6, c5);
            p = Avx512F.FusedMultiplyAdd(r, p, c4);
            p = Avx512F.FusedMultiplyAdd(r, p, c3);
            p = Avx512F.FusedMultiplyAdd(r, p, c2);
            p = Avx512F.FusedMultiplyAdd(r, p, c1);
            return Avx512F.FusedMultiplyAdd(r, p, c1);
        }

        var res = Vector512.Add(c5, Vector512.Multiply(r, c6));
        res = Vector512.Add(c4, Vector512.Multiply(r, res));
        res = Vector512.Add(c3, Vector512.Multiply(r, res));
        res = Vector512.Add(c2, Vector512.Multiply(r, res));
        res = Vector512.Add(c1, Vector512.Multiply(r, res));
        return Vector512.Add(c1, Vector512.Multiply(r, res));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> EvaluateExpPolyAvx2(Vector256<float> r)
    {
        var c6 = Vector256.Create(0.0013888889f);
        var c5 = Vector256.Create(0.008333333f);
        var c4 = Vector256.Create(0.041666668f);
        var c3 = Vector256.Create(0.16666667f);
        var c2 = Vector256.Create(0.5f);
        var c1 = Vector256.Create(1.0f);

        if (Fma.IsSupported)
        {
            var p = Fma.MultiplyAdd(r, c6, c5);
            p = Fma.MultiplyAdd(r, p, c4);
            p = Fma.MultiplyAdd(r, p, c3);
            p = Fma.MultiplyAdd(r, p, c2);
            p = Fma.MultiplyAdd(r, p, c1);
            return Fma.MultiplyAdd(r, p, c1);
        }

        var res = Vector256.Add(c5, Vector256.Multiply(r, c6));
        res = Vector256.Add(c4, Vector256.Multiply(r, res));
        res = Vector256.Add(c3, Vector256.Multiply(r, res));
        res = Vector256.Add(c2, Vector256.Multiply(r, res));
        res = Vector256.Add(c1, Vector256.Multiply(r, res));
        return Vector256.Add(c1, Vector256.Multiply(r, res));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> EvaluateExpPolyVector128(Vector128<float> r)
    {
        var c6 = Vector128.Create(0.0013888889f);
        var c5 = Vector128.Create(0.008333333f);
        var c4 = Vector128.Create(0.041666668f);
        var c3 = Vector128.Create(0.16666667f);
        var c2 = Vector128.Create(0.5f);
        var c1 = Vector128.Create(1.0f);

        if (AdvSimd.IsSupported)
        {
            var p = AdvSimd.FusedMultiplyAdd(c5, r, c6);
            p = AdvSimd.FusedMultiplyAdd(c4, r, p);
            p = AdvSimd.FusedMultiplyAdd(c3, r, p);
            p = AdvSimd.FusedMultiplyAdd(c2, r, p);
            p = AdvSimd.FusedMultiplyAdd(c1, r, p);
            return AdvSimd.FusedMultiplyAdd(c1, r, p);
        }

        var res = Vector128.Add(c5, Vector128.Multiply(r, c6));
        res = Vector128.Add(c4, Vector128.Multiply(r, res));
        res = Vector128.Add(c3, Vector128.Multiply(r, res));
        res = Vector128.Add(c2, Vector128.Multiply(r, res));
        res = Vector128.Add(c1, Vector128.Multiply(r, res));
        return Vector128.Add(c1, Vector128.Multiply(r, res));
    }
}
