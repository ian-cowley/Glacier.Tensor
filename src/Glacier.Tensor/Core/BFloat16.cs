using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Tensor.Core;

/// <summary>
/// IEEE/Google Brain 16-bit floating-point type (1 sign, 8 exponent, 7 mantissa bits).
/// Blittable unmanaged struct with round-to-nearest-even FP32 conversion.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 2)]
public readonly struct BFloat16 : IEquatable<BFloat16>, IComparable<BFloat16>
{
    private readonly ushort _bits;

    public ushort RawBits => _bits;

    public static BFloat16 Zero => new(0);
    public static BFloat16 One => new(0x3F80);
    public static BFloat16 NaN => new(0x7FC0);
    public static BFloat16 PositiveInfinity => new(0x7F80);
    public static BFloat16 NegativeInfinity => new(0xFF80);

    private BFloat16(ushort bits)
    {
        _bits = bits;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static BFloat16 FromBits(ushort bits) => new(bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static BFloat16 FromSingle(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        // NaN: exponent all 1s and non-zero mantissa
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
        {
            return new BFloat16((ushort)((bits >> 16) | 0x0040u));
        }

        // Round-to-nearest-even
        uint roundingBias = 0x00007FFFu + ((bits >> 16) & 1u);
        return new BFloat16((ushort)((bits + roundingBias) >> 16));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float ToSingle() => BitConverter.UInt32BitsToSingle((uint)_bits << 16);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsNaN(BFloat16 value) => (value._bits & 0x7FFFu) > 0x7F80u;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsInfinity(BFloat16 value) => (value._bits & 0x7FFFu) == 0x7F80u;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsFinite(BFloat16 value) => (value._bits & 0x7F80u) != 0x7F80u;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static explicit operator BFloat16(float value) => FromSingle(value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator float(BFloat16 value) => value.ToSingle();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static explicit operator BFloat16(double value) => FromSingle((float)value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static explicit operator double(BFloat16 value) => value.ToSingle();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static explicit operator BFloat16(Half value) => FromSingle((float)value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static explicit operator Half(BFloat16 value) => (Half)value.ToSingle();

    public static BFloat16 operator +(BFloat16 a, BFloat16 b) => FromSingle(a.ToSingle() + b.ToSingle());
    public static BFloat16 operator -(BFloat16 a, BFloat16 b) => FromSingle(a.ToSingle() - b.ToSingle());
    public static BFloat16 operator *(BFloat16 a, BFloat16 b) => FromSingle(a.ToSingle() * b.ToSingle());
    public static BFloat16 operator /(BFloat16 a, BFloat16 b) => FromSingle(a.ToSingle() / b.ToSingle());
    public static BFloat16 operator -(BFloat16 a) => new((ushort)(a._bits ^ 0x8000u));

    public static bool operator ==(BFloat16 left, BFloat16 right) => left.ToSingle() == right.ToSingle();
    public static bool operator !=(BFloat16 left, BFloat16 right) => !(left == right);
    public static bool operator <(BFloat16 left, BFloat16 right) => left.ToSingle() < right.ToSingle();
    public static bool operator >(BFloat16 left, BFloat16 right) => left.ToSingle() > right.ToSingle();
    public static bool operator <=(BFloat16 left, BFloat16 right) => left.ToSingle() <= right.ToSingle();
    public static bool operator >=(BFloat16 left, BFloat16 right) => left.ToSingle() >= right.ToSingle();

    public bool Equals(BFloat16 other) => _bits == other._bits || (ToSingle() == other.ToSingle());
    public override bool Equals(object? obj) => obj is BFloat16 other && Equals(other);
    public override int GetHashCode() => ToSingle().GetHashCode();
    public int CompareTo(BFloat16 other) => ToSingle().CompareTo(other.ToSingle());
    public override string ToString() => ToSingle().ToString();
}
