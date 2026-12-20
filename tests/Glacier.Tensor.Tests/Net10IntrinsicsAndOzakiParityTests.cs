using System;
using System.Numerics;
using System.Runtime.Intrinsics;
using CsCheck;
using Glacier.Tensor.Compute;
using Xunit;

namespace Glacier.Tensor.Tests;

public sealed unsafe class Net10IntrinsicsAndOzakiParityTests
{
    private static readonly int[] BoundaryLengths =
        [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257, 1025];

    private static Gen<int> LengthGen() => Gen.OneOf(
        Gen.OneOf(BoundaryLengths),
        Gen.Int[0, 513]);

    private static Gen<float> AdversarialFloatGen() => Gen.OneOf(
        Gen.Float[-1000f, 1000f],
        Gen.OneOf(
            float.NaN,
            BitConverter.UInt32BitsToSingle(0x7FC01234u), // positive quiet payload NaN
            BitConverter.UInt32BitsToSingle(0xFFC01234u), // negative quiet payload NaN
            BitConverter.UInt32BitsToSingle(0x7F800001u), // signaling NaN
            float.PositiveInfinity,
            float.NegativeInfinity,
            float.MaxValue,
            -float.MaxValue,
            1e20f,
            -1e20f,
            -0.0f,
            +0.0f,
            -128.5f, -127.5f, -1.5f, -0.5f, 0.5f, 1.5f, 126.5f, 127.5f, 254.5f, 255.5f,
            float.Epsilon,
            -float.Epsilon
        ));

    [Fact]
    public void Capabilities_ReportValidSummary()
    {
        string summary = Net10SimdCapabilities.GetActiveIsaSummary();
        Assert.False(string.IsNullOrWhiteSpace(summary));
        int sveLanes = Net10SimdCapabilities.GetSve32BitLaneCount();
        if (Net10SimdCapabilities.IsArmSveSupported)
        {
            Assert.True(sveLanes >= 4 && (sveLanes & (sveLanes - 1)) == 0);
        }
        else
        {
            Assert.Equal(0, sveLanes);
        }
    }

    [Fact]
    public void DotInt16_AdversarialMinValue_MatchesExactOracleAcrossAllTiers()
    {
        foreach (int len in new[] { 1, 2, 7, 8, 15, 16, 17, 32, 33, 128, 4100 })
        {
            var a = new short[len];
            var b = new short[len];
            Array.Fill(a, short.MinValue);
            Array.Fill(b, short.MinValue);

            long expected = (long)len * short.MinValue * short.MinValue;
            Assert.Equal(expected, Net10SimdKernels.DotInt16Scalar(a, b));
            Assert.Equal(expected, Net10SimdKernels.DotInt16(a, b));
            Assert.Equal(expected, Net10SimdKernels.DotInt16Vector256(a, b));
            Assert.Equal(expected, Net10SimdKernels.DotInt16Vector128(a, b));
            Assert.Equal(expected, Net10SimdKernels.DotInt16AvxVnni(a, b));
            Assert.Equal(expected, Net10SimdKernels.DotInt16Sve(a, b));
            Assert.Equal(expected, Net10SimdKernels.DotInt16Sve2(a, b));
        }

        // Mixed boundary: (-32768 * -32768) + (-32768 * 32767) = 32768 (must NOT trigger wrap fixup).
        short[] mixA = [short.MinValue, short.MinValue, short.MinValue, short.MaxValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue,
                        short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue];
        short[] mixB = [short.MinValue, short.MaxValue, short.MaxValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue,
                        short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue, short.MinValue];
        long mixExpected = Net10SimdKernels.DotInt16Scalar(mixA, mixB);
        Assert.Equal(mixExpected, Net10SimdKernels.DotInt16Vector256(mixA, mixB));
        Assert.Equal(mixExpected, Net10SimdKernels.DotInt16Vector128(mixA, mixB));
        Assert.Equal(mixExpected, Net10SimdKernels.DotInt16AvxVnni(mixA, mixB));
        Assert.Equal(mixExpected, Net10SimdKernels.DotInt16(mixA, mixB));
    }

    [Fact]
    public void DotInt16UInt16_And_DotUInt16_And_DotInt8_ExtremeDrainBoundaries()
    {
        const int n = 8201; // > 2 * DrainInterval (4096) and odd tail.

        var s16 = new short[n];
        var u16a = new ushort[n];
        var u16b = new ushort[n];
        var s8a = new sbyte[n];
        var s8b = new sbyte[n];

        Array.Fill(s16, short.MinValue);
        Array.Fill(u16a, ushort.MaxValue);
        Array.Fill(u16b, ushort.MaxValue);
        Array.Fill(s8a, sbyte.MinValue);
        Array.Fill(s8b, sbyte.MinValue);

        long expectedMixed = (long)n * short.MinValue * ushort.MaxValue;
        Assert.Equal(expectedMixed, Net10SimdKernels.DotInt16UInt16Scalar(s16, u16a));
        Assert.Equal(expectedMixed, Net10SimdKernels.DotInt16UInt16AvxVnniInt16(s16, u16a));
        Assert.Equal(expectedMixed, Net10SimdKernels.DotInt16UInt16Vector256(s16, u16a));
        Assert.Equal(expectedMixed, Net10SimdKernels.DotInt16UInt16(s16, u16a));

        ulong expectedU16 = (ulong)n * ushort.MaxValue * ushort.MaxValue;
        Assert.Equal(expectedU16, Net10SimdKernels.DotUInt16Scalar(u16a, u16b));
        Assert.Equal(expectedU16, Net10SimdKernels.DotUInt16AvxVnniInt16(u16a, u16b));
        Assert.Equal(expectedU16, Net10SimdKernels.DotUInt16Vector256(u16a, u16b));
        Assert.Equal(expectedU16, Net10SimdKernels.DotUInt16Sve(u16a, u16b));
        Assert.Equal(expectedU16, Net10SimdKernels.DotUInt16(u16a, u16b));

        long expectedI8 = (long)n * sbyte.MinValue * sbyte.MinValue;
        Assert.Equal(expectedI8, Net10SimdKernels.DotInt8Scalar(s8a, s8b));
        Assert.Equal(expectedI8, Net10SimdKernels.DotInt8AvxVnniInt8(s8a, s8b));
        Assert.Equal(expectedI8, Net10SimdKernels.DotInt8AvxVnni(s8a, s8b));
        Assert.Equal(expectedI8, Net10SimdKernels.DotInt8Vector256(s8a, s8b));
        Assert.Equal(expectedI8, Net10SimdKernels.DotInt8Sve(s8a, s8b));
        Assert.Equal(expectedI8, Net10SimdKernels.DotInt8(s8a, s8b));
    }

    [Fact]
    public void CsCheck_IntegerDotProducts_CrossIsaExactParity()
    {
        var shortGen = Gen.OneOf(Gen.Short, Gen.OneOf<short>(short.MinValue, -1, 0, 1, short.MaxValue));
        var ushortGen = Gen.OneOf(Gen.UShort, Gen.OneOf<ushort>(0, 1, 16383, 16384, 32767, 32768, 49152, ushort.MaxValue));
        var sbyteGen = Gen.OneOf(Gen.SByte, Gen.OneOf<sbyte>(sbyte.MinValue, -1, 0, 1, sbyte.MaxValue));

        LengthGen().SelectMany(len =>
            Gen.Select(shortGen.Array[len], shortGen.Array[len]))
            .Sample(t =>
            {
                var (a, b) = t;
                long expected = Net10SimdKernels.DotInt16Scalar(a, b);
                return Net10SimdKernels.DotInt16(a, b) == expected
                    && Net10SimdKernels.DotInt16Vector256(a, b) == expected
                    && Net10SimdKernels.DotInt16Vector128(a, b) == expected
                    && Net10SimdKernels.DotInt16AvxVnni(a, b) == expected
                    && Net10SimdKernels.DotInt16Sve(a, b) == expected
                    && Net10SimdKernels.DotInt16Sve2(a, b) == expected;
            }, iter: 120, seed: "000000000051");

        LengthGen().SelectMany(len =>
            Gen.Select(shortGen.Array[len], ushortGen.Array[len]))
            .Sample(t =>
            {
                var (a, b) = t;
                long expected = Net10SimdKernels.DotInt16UInt16Scalar(a, b);
                return Net10SimdKernels.DotInt16UInt16(a, b) == expected
                    && Net10SimdKernels.DotInt16UInt16AvxVnniInt16(a, b) == expected
                    && Net10SimdKernels.DotInt16UInt16Vector256(a, b) == expected;
            }, iter: 120, seed: "000000000052");

        LengthGen().SelectMany(len =>
            Gen.Select(ushortGen.Array[len], ushortGen.Array[len]))
            .Sample(t =>
            {
                var (a, b) = t;
                ulong expected = Net10SimdKernels.DotUInt16Scalar(a, b);
                return Net10SimdKernels.DotUInt16(a, b) == expected
                    && Net10SimdKernels.DotUInt16AvxVnniInt16(a, b) == expected
                    && Net10SimdKernels.DotUInt16Vector256(a, b) == expected
                    && Net10SimdKernels.DotUInt16Sve(a, b) == expected;
            }, iter: 120, seed: "000000000053");

        LengthGen().SelectMany(len =>
            Gen.Select(sbyteGen.Array[len], sbyteGen.Array[len]))
            .Sample(t =>
            {
                var (a, b) = t;
                long expected = Net10SimdKernels.DotInt8Scalar(a, b);
                return Net10SimdKernels.DotInt8(a, b) == expected
                    && Net10SimdKernels.DotInt8AvxVnniInt8(a, b) == expected
                    && Net10SimdKernels.DotInt8AvxVnni(a, b) == expected
                    && Net10SimdKernels.DotInt8Vector256(a, b) == expected
                    && Net10SimdKernels.DotInt8Sve(a, b) == expected;
            }, iter: 120, seed: "000000000054");
    }

    [Fact]
    public void CsCheck_SaturatingQuantize_CrossIsaExactParity()
    {
        LengthGen().SelectMany(len =>
            Gen.Select(AdversarialFloatGen().Array[len], Gen.OneOf<float>(0.5f, 1.0f, 1.25f, -1.0f, 0.0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity), Gen.OneOf<float>(0.0f, 128.0f, -0.5f, float.NaN, float.PositiveInfinity)))
            .Sample(t =>
            {
                var (src, invScale, zp) = t;
                var expI8 = new sbyte[src.Length];
                var actI8 = new sbyte[src.Length];
                var vec512I8 = new sbyte[src.Length];
                var vecI8 = new sbyte[src.Length];
                var avxI8 = new sbyte[src.Length];
                var sveI8 = new sbyte[src.Length];

                Net10SimdKernels.QuantizeFp32ToInt8SaturatingScalar(src, invScale, expI8);
                Net10SimdKernels.QuantizeFp32ToInt8Saturating(src, invScale, actI8);
                Net10SimdKernels.QuantizeFp32ToInt8SaturatingVector512(src, invScale, vec512I8);
                Net10SimdKernels.QuantizeFp32ToInt8SaturatingVector256(src, invScale, vecI8);
                Net10SimdKernels.QuantizeFp32ToInt8SaturatingAvx10v2(src, invScale, avxI8);
                Net10SimdKernels.QuantizeFp32ToInt8SaturatingSve(src, invScale, sveI8);

                if (!expI8.AsSpan().SequenceEqual(actI8)
                    || !expI8.AsSpan().SequenceEqual(vec512I8)
                    || !expI8.AsSpan().SequenceEqual(vecI8)
                    || !expI8.AsSpan().SequenceEqual(avxI8)
                    || !expI8.AsSpan().SequenceEqual(sveI8))
                {
                    return false;
                }

                var expU8 = new byte[src.Length];
                var actU8 = new byte[src.Length];
                var vec512U8 = new byte[src.Length];
                var vecU8 = new byte[src.Length];
                var avxU8 = new byte[src.Length];
                var sveU8 = new byte[src.Length];

                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingScalar(src, invScale, zp, expU8);
                Net10SimdKernels.QuantizeFp32ToUInt8Saturating(src, invScale, zp, actU8);
                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingVector512(src, invScale, zp, vec512U8);
                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingVector256(src, invScale, zp, vecU8);
                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingAvx10v2(src, invScale, zp, avxU8);
                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingSve(src, invScale, zp, sveU8);

                return expU8.AsSpan().SequenceEqual(actU8)
                    && expU8.AsSpan().SequenceEqual(vec512U8)
                    && expU8.AsSpan().SequenceEqual(vecU8)
                    && expU8.AsSpan().SequenceEqual(avxU8)
                    && expU8.AsSpan().SequenceEqual(sveU8);
            }, iter: 120, seed: "000000000055");
    }

    [Fact]
    public void SaturatingQuantize_DeterministicEdgesAndPrimeLengths_BitExactParity()
    {
        float[] edgeValues =
        [
            float.NaN, BitConverter.UInt32BitsToSingle(0xFFC01234u), float.PositiveInfinity, float.NegativeInfinity,
            -0.0f, +0.0f, -128.5f, -128.0f, -127.5f, -1.5f, -0.5f, 0.5f, 1.5f, 126.5f, 127.0f, 127.5f,
            254.5f, 255.0f, 255.5f, -1e30f, 1e30f, -0.49999997f, 0.49999997f, -2.5f, 2.5f, 3.5f, -3.5f,
            float.Epsilon, -float.Epsilon, 127.4f, 127.6f, -128.4f
        ];

        foreach (int len in new[] { 0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 129, 2053 })
        {
            var src = new float[len];
            for (int i = 0; i < len; i++)
                src[i] = edgeValues[i % edgeValues.Length];

            foreach (float invScale in new[] { 1.0f, 0.5f, -1.0f, 0.0f, float.NaN })
            {
                var expI8 = new sbyte[len];
                var v512I8 = new sbyte[len];
                var v256I8 = new sbyte[len];
                var autoI8 = new sbyte[len];

                Net10SimdKernels.QuantizeFp32ToInt8SaturatingScalar(src, invScale, expI8);
                Net10SimdKernels.QuantizeFp32ToInt8SaturatingVector512(src, invScale, v512I8);
                Net10SimdKernels.QuantizeFp32ToInt8SaturatingVector256(src, invScale, v256I8);
                Net10SimdKernels.QuantizeFp32ToInt8Saturating(src, invScale, autoI8);

                Assert.Equal(expI8, v512I8);
                Assert.Equal(expI8, v256I8);
                Assert.Equal(expI8, autoI8);

                var expU8 = new byte[len];
                var v512U8 = new byte[len];
                var v256U8 = new byte[len];
                var autoU8 = new byte[len];

                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingScalar(src, invScale, 128.0f, expU8);
                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingVector512(src, invScale, 128.0f, v512U8);
                Net10SimdKernels.QuantizeFp32ToUInt8SaturatingVector256(src, invScale, 128.0f, v256U8);
                Net10SimdKernels.QuantizeFp32ToUInt8Saturating(src, invScale, 128.0f, autoU8);

                Assert.Equal(expU8, v512U8);
                Assert.Equal(expU8, v256U8);
                Assert.Equal(expU8, autoU8);
            }
        }
    }

    [Fact]
    public void ClampFp32_SignedZerosAndNaN_MatchAcrossAllTiers()
    {
        float[] src = [-5.0f, -0.0f, +0.0f, float.NaN, BitConverter.UInt32BitsToSingle(0x7FC01234u), float.NegativeInfinity, float.PositiveInfinity, 0.25f, 1.5f];
        var exp = new float[src.Length];
        var vec = new float[src.Length];
        var avx = new float[src.Length];
        var sve = new float[src.Length];
        var disp = new float[src.Length];

        // Case 1: min = +0.0f, max = 1.0f => -0.0f must become +0.0f.
        Net10SimdKernels.ClampFp32Scalar(src, +0.0f, 1.0f, exp);
        Net10SimdKernels.ClampFp32Vector256(src, +0.0f, 1.0f, vec);
        Net10SimdKernels.ClampFp32Avx10v2(src, +0.0f, 1.0f, avx);
        Net10SimdKernels.ClampFp32Sve(src, +0.0f, 1.0f, sve);
        Net10SimdKernels.ClampFp32(src, +0.0f, 1.0f, disp);

        Assert.Equal(BitConverter.SingleToInt32Bits(+0.0f), BitConverter.SingleToInt32Bits(exp[1]));
        AssertFloatArraysMatch(exp, vec, allowCanonicalNaN: false);
        AssertFloatArraysMatch(exp, avx, allowCanonicalNaN: Net10SimdCapabilities.IsAvx10v2Supported);
        AssertFloatArraysMatch(exp, sve, allowCanonicalNaN: Net10SimdCapabilities.IsArmSveSupported);
        AssertFloatArraysMatch(exp, disp, allowCanonicalNaN: Net10SimdCapabilities.IsAvx10v2Supported || Net10SimdCapabilities.IsArmSveSupported);

        // Case 2: min = -1.0f, max = -0.0f => +0.0f must become -0.0f.
        Net10SimdKernels.ClampFp32Scalar(src, -1.0f, -0.0f, exp);
        Net10SimdKernels.ClampFp32Vector256(src, -1.0f, -0.0f, vec);
        Net10SimdKernels.ClampFp32Avx10v2(src, -1.0f, -0.0f, avx);
        Net10SimdKernels.ClampFp32Sve(src, -1.0f, -0.0f, sve);
        Net10SimdKernels.ClampFp32(src, -1.0f, -0.0f, disp);

        Assert.Equal(BitConverter.SingleToInt32Bits(-0.0f), BitConverter.SingleToInt32Bits(exp[2]));
        AssertFloatArraysMatch(exp, vec, allowCanonicalNaN: false);
        AssertFloatArraysMatch(exp, avx, allowCanonicalNaN: Net10SimdCapabilities.IsAvx10v2Supported);
        AssertFloatArraysMatch(exp, sve, allowCanonicalNaN: Net10SimdCapabilities.IsArmSveSupported);
        AssertFloatArraysMatch(exp, disp, allowCanonicalNaN: Net10SimdCapabilities.IsAvx10v2Supported || Net10SimdCapabilities.IsArmSveSupported);

        // CsCheck property sweep across multi-vector lengths and signed-zero / infinite bounds.
        var boundPairs = Gen.OneOf(
            (-0.0f, -0.0f),
            (+0.0f, +0.0f),
            (-0.0f, +0.0f),
            (float.NegativeInfinity, float.PositiveInfinity),
            (-1.0f, +1.0f),
            (+0.0f, 1.0f),
            (-1.0f, -0.0f));
        LengthGen().SelectMany(len => Gen.Select(AdversarialFloatGen().Array[len], boundPairs))
            .Sample(t =>
            {
                var (arr, (lo, hi)) = t;
                var e = new float[arr.Length];
                var d = new float[arr.Length];
                var v = new float[arr.Length];
                var ax = new float[arr.Length];
                var sv = new float[arr.Length];
                Net10SimdKernels.ClampFp32Scalar(arr, lo, hi, e);
                Net10SimdKernels.ClampFp32(arr, lo, hi, d);
                Net10SimdKernels.ClampFp32Vector256(arr, lo, hi, v);
                Net10SimdKernels.ClampFp32Avx10v2(arr, lo, hi, ax);
                Net10SimdKernels.ClampFp32Sve(arr, lo, hi, sv);
                bool canonAvx = Net10SimdCapabilities.IsAvx10v2Supported;
                bool canonSve = Net10SimdCapabilities.IsArmSveSupported;
                for (int i = 0; i < arr.Length; i++)
                {
                    if (float.IsNaN(e[i]))
                    {
                        if (!float.IsNaN(d[i]) || !float.IsNaN(v[i]) || !float.IsNaN(ax[i]) || !float.IsNaN(sv[i])) return false;
                        if (BitConverter.SingleToInt32Bits(v[i]) != BitConverter.SingleToInt32Bits(e[i])) return false;
                        if (!canonAvx && BitConverter.SingleToInt32Bits(ax[i]) != BitConverter.SingleToInt32Bits(e[i])) return false;
                        if (!canonSve && BitConverter.SingleToInt32Bits(sv[i]) != BitConverter.SingleToInt32Bits(e[i])) return false;
                    }
                    else
                    {
                        int eb = BitConverter.SingleToInt32Bits(e[i]);
                        if (BitConverter.SingleToInt32Bits(d[i]) != eb
                            || BitConverter.SingleToInt32Bits(v[i]) != eb
                            || BitConverter.SingleToInt32Bits(ax[i]) != eb
                            || BitConverter.SingleToInt32Bits(sv[i]) != eb) return false;
                    }
                }
                return true;
            }, iter: 120, seed: "000000000057");

        // Invalid bounds must throw.
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.ClampFp32(src, 1.0f, -1.0f, exp));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.ClampFp32(src, float.NaN, 1.0f, exp));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.ClampFp32(src, +0.0f, -0.0f, exp));
    }

    [Fact]
    public void FusedMultiplyAddFp32_SingleRoundingDistinctFromMulAdd()
    {
        // (1 + 2^-23) * (1 + 2^-23) - 1 = 2^-22 + 2^-46 (double-rounding loses the 2^-46 bit when scaled).
        float x = 1.0f + MathF.ScaleB(1.0f, -23);
        float c = -1.0f - MathF.ScaleB(1.0f, -22);
        var a = new float[17];
        var b = new float[17];
        var cs = new float[17];
        Array.Fill(a, x);
        Array.Fill(b, x);
        Array.Fill(cs, c);

        float nonFused = (x * x) + c;
        float expectedFma = MathF.FusedMultiplyAdd(x, x, c);
        Assert.NotEqual(BitConverter.SingleToInt32Bits(nonFused), BitConverter.SingleToInt32Bits(expectedFma));

        var outDisp = new float[17];
        var out512 = new float[17];
        var out256 = new float[17];
        var out128 = new float[17];
        var outSve = new float[17];
        Net10SimdKernels.FusedMultiplyAddFp32(a, b, cs, outDisp);
        Net10SimdKernels.FusedMultiplyAddFp32Vector512(a, b, cs, out512);
        Net10SimdKernels.FusedMultiplyAddFp32Vector256(a, b, cs, out256);
        Net10SimdKernels.FusedMultiplyAddFp32Vector128(a, b, cs, out128);
        Net10SimdKernels.FusedMultiplyAddFp32Sve(a, b, cs, outSve);

        int expBits = BitConverter.SingleToInt32Bits(expectedFma);
        for (int i = 0; i < 17; i++)
        {
            Assert.Equal(expBits, BitConverter.SingleToInt32Bits(outDisp[i]));
            Assert.Equal(expBits, BitConverter.SingleToInt32Bits(out512[i]));
            Assert.Equal(expBits, BitConverter.SingleToInt32Bits(out256[i]));
            Assert.Equal(expBits, BitConverter.SingleToInt32Bits(out128[i]));
            Assert.Equal(expBits, BitConverter.SingleToInt32Bits(outSve[i]));
        }
    }

    [Fact]
    public void CsCheck_DotFp32_Fma_And_WidenSum_CrossIsaParity()
    {
        var finFloat = Gen.Float[-100f, 100f];

        LengthGen().SelectMany(len =>
            Gen.Select(finFloat.Array[len], finFloat.Array[len], finFloat.Array[len]))
            .Sample(t =>
            {
                var (a, b, c) = t;
                double expectedDot = Net10SimdKernels.DotFp32Scalar(a, b);
                double tol = Math.Max(1e-10, Math.Abs(expectedDot) * 1e-11);
                if (Math.Abs(Net10SimdKernels.DotFp32(a, b) - expectedDot) > tol
                    || Math.Abs(Net10SimdKernels.DotFp32Vector512(a, b) - expectedDot) > tol
                    || Math.Abs(Net10SimdKernels.DotFp32Vector256(a, b) - expectedDot) > tol
                    || Math.Abs(Net10SimdKernels.DotFp32Vector128(a, b) - expectedDot) > tol
                    || Math.Abs(Net10SimdKernels.DotFp32Sve(a, b) - expectedDot) > tol)
                {
                    return false;
                }

                var fmaExp = new float[a.Length];
                var fmaDisp = new float[a.Length];
                var fma512 = new float[a.Length];
                var fma256 = new float[a.Length];
                var fma128 = new float[a.Length];
                var fmaSve = new float[a.Length];

                Net10SimdKernels.FusedMultiplyAddFp32Scalar(a, b, c, fmaExp);
                Net10SimdKernels.FusedMultiplyAddFp32(a, b, c, fmaDisp);
                Net10SimdKernels.FusedMultiplyAddFp32Vector512(a, b, c, fma512);
                Net10SimdKernels.FusedMultiplyAddFp32Vector256(a, b, c, fma256);
                Net10SimdKernels.FusedMultiplyAddFp32Vector128(a, b, c, fma128);
                Net10SimdKernels.FusedMultiplyAddFp32Sve(a, b, c, fmaSve);

                for (int i = 0; i < a.Length; i++)
                {
                    int eb = BitConverter.SingleToInt32Bits(fmaExp[i]);
                    if (BitConverter.SingleToInt32Bits(fmaDisp[i]) != eb
                        || BitConverter.SingleToInt32Bits(fma512[i]) != eb
                        || BitConverter.SingleToInt32Bits(fma256[i]) != eb
                        || BitConverter.SingleToInt32Bits(fma128[i]) != eb
                        || BitConverter.SingleToInt32Bits(fmaSve[i]) != eb)
                    {
                        return false;
                    }
                }

                fixed (float* pA = a)
                {
                    double refSum = 0.0;
                    double refSq = 0.0;
                    for (int i = 0; i < a.Length; i++)
                    {
                        refSum += a[i];
                        refSq += (double)a[i] * a[i];
                    }
                    double sumTol = Math.Max(1e-10, Math.Abs(refSum) * 1e-11);
                    double sqTol = Math.Max(1e-10, Math.Abs(refSq) * 1e-11);
                    return Math.Abs(SimdMath.WidenSum(pA, a.Length) - refSum) <= sumTol
                        && Math.Abs(SimdMath.WidenSumSve(pA, a.Length) - refSum) <= sumTol
                        && Math.Abs(SimdMath.WidenSumSquares(pA, a.Length) - refSq) <= sqTol
                        && Math.Abs(SimdMath.WidenSumSquaresSve(pA, a.Length) - refSq) <= sqTol;
                }
            }, iter: 120, seed: "000000000056");
    }

    [Fact]
    public void Net10SimdKernels_RejectsMismatchedLengthsAndShortDestinations()
    {
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.DotInt16(new short[4], new short[5]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.DotInt16UInt16(new short[4], new ushort[3]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.DotUInt16(new ushort[2], new ushort[3]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.DotInt8(new sbyte[4], new sbyte[1]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.QuantizeFp32ToInt8Saturating(new float[4], 1f, new sbyte[3]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.QuantizeFp32ToUInt8Saturating(new float[4], 1f, 0f, new byte[3]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.ClampFp32(new float[4], 0f, 1f, new float[2]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.DotFp32(new float[4], new float[5]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.FusedMultiplyAddFp32(new float[4], new float[4], new float[3], new float[4]));
        Assert.Throws<ArgumentException>(() => Net10SimdKernels.FusedMultiplyAddFp32(new float[4], new float[4], new float[4], new float[2]));
    }

    [Fact]
    public void OzakiSchemeII_SafeBitsTable_ModuliCoprime_And_AutoPromotionGuard()
    {
        // Matches §5.2 verified safe-bit table values.
        Assert.InRange(OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(14, 4096), 48.05, 48.15);
        Assert.InRange(OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(14, 32768), 46.55, 46.65);
        Assert.InRange(OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(16, 4096), 55.54, 55.64);
        Assert.InRange(OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(16, 32768), 54.04, 54.14);
        Assert.InRange(OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(18, 4096), 62.95, 63.05);
        Assert.InRange(OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(18, 32768), 61.45, 61.55);

        // Guard auto-promotes s=14 / s=15 whenever worst-case safe bits < 53.0.
        Assert.Equal(14, OzakiFp64GemmKernel.SelectSafeModulusCount(14, 4));
        Assert.Equal(15, OzakiFp64GemmKernel.SelectSafeModulusCount(14, 5));
        // Find exact s=15 stay/promote crossover: log2(P_15) - 1 - log2(k) >= 106.
        int kCross = (int)Math.Floor(Math.Pow(2.0, OzakiFp64GemmKernel.GetLog2ModulusProduct(15) - 107.0));
        Assert.Equal(15, OzakiFp64GemmKernel.SelectSafeModulusCount(15, kCross));
        Assert.Equal(16, OzakiFp64GemmKernel.SelectSafeModulusCount(15, kCross + 1));
        Assert.Equal(16, OzakiFp64GemmKernel.SelectSafeModulusCount(14, 1024));
        Assert.Equal(16, OzakiFp64GemmKernel.SelectSafeModulusCount(14, 32768));
        Assert.Equal(16, OzakiFp64GemmKernel.SelectSafeModulusCount(15, 1024));
        Assert.Equal(16, OzakiFp64GemmKernel.SelectSafeModulusCount(16, 32768));
        Assert.Equal(18, OzakiFp64GemmKernel.SelectSafeModulusCount(16, 32768, minRequiredSafeBits: 60.0));

        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.ValidateResidentParameters(13, 64, 64));
        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.ValidateResidentParameters(16, 0, 64));
        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.ValidateResidentParameters(16, 64, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.ValidateResidentParameters(16, 64, 32769));
        OzakiFp64GemmKernel.ValidateResidentParameters(14, 64, 32768);

        // Verify all 18 moduli are pairwise coprime and CRT inverses / double-double products are exact.
        var p18 = OzakiFp64GemmKernel.GetCachedParams(18);
        BigInteger totalMod = BigInteger.One;
        for (int i = 0; i < 18; i++)
        {
            Assert.InRange(p18.Moduli[i], 2, 256);
            totalMod *= p18.Moduli[i];
            for (int j = i + 1; j < 18; j++)
            {
                Assert.Equal(BigInteger.One, BigInteger.GreatestCommonDivisor(p18.Moduli[i], p18.Moduli[j]));
            }
        }

        for (int s = OzakiFp64GemmKernel.MinModulusCount; s <= OzakiFp64GemmKernel.MaxModulusCount; s++)
        {
            var ps = OzakiFp64GemmKernel.GetCachedParams(s);
            BigInteger prod = BigInteger.One;
            for (int i = 0; i < s; i++) prod *= ps.Moduli[i];
            for (int i = 0; i < s; i++)
            {
                BigInteger ms = prod / ps.Moduli[i];
                Assert.Equal(BigInteger.One, ((ms % ps.Moduli[i]) * ps.QInv[i]) % ps.Moduli[i]);
            }
            // Double-double (PHi + PLo) approximates prod to better than 1e-30 relative error.
            BigInteger approx = (BigInteger)ps.PHi + (BigInteger)ps.PLo;
            BigInteger diff = BigInteger.Abs(prod - approx);
            double relErr = (double)diff / (double)prod;
            Assert.True(relErr < 1e-30, $"s={s} double-double P relErr={relErr:E3}");
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(13, 16));
        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.ComputeWorstCaseSafeBits(16, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => OzakiFp64GemmKernel.SelectSafeModulusCount(19, 16));
    }

    private static void AssertFloatArraysMatch(float[] expected, float[] actual, bool allowCanonicalNaN)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsNaN(expected[i]))
            {
                Assert.True(float.IsNaN(actual[i]));
                if (!allowCanonicalNaN)
                {
                    Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
                }
            }
            else
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
            }
        }
    }
}
