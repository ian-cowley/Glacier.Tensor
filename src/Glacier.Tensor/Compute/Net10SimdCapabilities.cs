using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Tensor.Compute;

#pragma warning disable SYSLIB5003, SYSLIB5004

/// <summary>
/// Native AOT-safe runtime hardware capability detection for .NET 10 SIMD ISAs
/// across Armv9 (SVE/SVE2/AdvSimd) and x86-64 (AVX2, AVX-512F, AVX-VNNI, AVX-VNNI-INT8/INT16, AVX10.1/10.2).
/// </summary>
public static class Net10SimdCapabilities
{
    /// <summary>Gets whether ARM64 AdvSimd (NEON) is supported.</summary>
    public static bool IsArmAdvSimdSupported => AdvSimd.IsSupported;

    /// <summary>Gets whether ARM64 AdvSimd64 instructions (e.g. TBL/TRN) are supported.</summary>
    public static bool IsArmAdvSimd64Supported => AdvSimd.Arm64.IsSupported;

    /// <summary>Gets whether Armv9 SVE scalable vector instructions are supported.</summary>
    public static bool IsArmSveSupported => Sve.IsSupported;

    /// <summary>Gets whether Armv9 SVE2 instructions are supported.</summary>
    public static bool IsArmSve2Supported => Sve2.IsSupported;

    /// <summary>Gets whether x86 AVX2 instructions are supported.</summary>
    public static bool IsAvx2Supported => Avx2.IsSupported;

    /// <summary>Gets whether x86 AVX-512F instructions are supported.</summary>
    public static bool IsAvx512FSupported => Avx512F.IsSupported;

    /// <summary>Gets whether x86 AVX-VNNI instructions (VPDPWSSD / VPDPBUSD) are supported.</summary>
    public static bool IsAvxVnniSupported => AvxVnni.IsSupported;

    /// <summary>Gets whether x86 AVX-VNNI-INT8 (256-bit VPDPBSSD/BSUD/BUUD) is supported.</summary>
    public static bool IsAvxVnniInt8Supported => AvxVnniInt8.IsSupported;

    /// <summary>Gets whether x86 AVX-VNNI-INT8 512-bit extensions are supported.</summary>
    public static bool IsAvxVnniInt8V512Supported => AvxVnniInt8.V512.IsSupported;

    /// <summary>Gets whether x86 AVX-VNNI-INT16 (256-bit VPDPWSUD/WUSD/WUUD) is supported.</summary>
    public static bool IsAvxVnniInt16Supported => AvxVnniInt16.IsSupported;

    /// <summary>Gets whether x86 AVX-VNNI-INT16 512-bit extensions are supported.</summary>
    public static bool IsAvxVnniInt16V512Supported => AvxVnniInt16.V512.IsSupported;

    /// <summary>Gets whether x86 AVX10.1 (256-bit) is supported.</summary>
    public static bool IsAvx10v1Supported => Avx10v1.IsSupported;

    /// <summary>Gets whether x86 AVX10.1 (512-bit) is supported.</summary>
    public static bool IsAvx10v1V512Supported => Avx10v1.V512.IsSupported;

    /// <summary>Gets whether x86 AVX10.2 (256-bit VMINMAX / saturating FP-to-INT8) is supported.</summary>
    public static bool IsAvx10v2Supported => Avx10v2.IsSupported;

    /// <summary>Gets whether x86 AVX10.2 (512-bit) is supported.</summary>
    public static bool IsAvx10v2V512Supported => Avx10v2.V512.IsSupported;

    /// <summary>
    /// Returns the runtime number of 32-bit lanes in an Arm SVE scalable vector register,
    /// or <c>0</c> when SVE is not supported on the current processor.
    /// </summary>
    public static int GetSve32BitLaneCount()
    {
        if (!Sve.IsSupported)
        {
            return 0;
        }

        return (int)Sve.Count32BitElements(SveMaskPattern.All);
    }

    /// <summary>
    /// Returns a concise summary of all active hardware SIMD ISA extensions detected on the current CPU.
    /// </summary>
    public static string GetActiveIsaSummary()
    {
        var list = new System.Collections.Generic.List<string>(10);

        if (Avx10v2.V512.IsSupported) list.Add("AVX10.2-512");
        else if (Avx10v2.IsSupported) list.Add("AVX10.2-256");

        if (Avx10v1.V512.IsSupported) list.Add("AVX10.1-512");
        else if (Avx10v1.IsSupported) list.Add("AVX10.1-256");

        if (AvxVnniInt16.V512.IsSupported) list.Add("AVX-VNNI-INT16-512");
        else if (AvxVnniInt16.IsSupported) list.Add("AVX-VNNI-INT16");

        if (AvxVnniInt8.V512.IsSupported) list.Add("AVX-VNNI-INT8-512");
        else if (AvxVnniInt8.IsSupported) list.Add("AVX-VNNI-INT8");

        if (AvxVnni.IsSupported) list.Add("AVX-VNNI");
        if (Avx512F.IsSupported) list.Add("AVX-512F");
        if (Avx2.IsSupported) list.Add("AVX2");

        if (Sve2.IsSupported) list.Add($"SVE2({GetSve32BitLaneCount()}x32)");
        else if (Sve.IsSupported) list.Add($"SVE({GetSve32BitLaneCount()}x32)");

        if (AdvSimd.Arm64.IsSupported) list.Add("AdvSimd64");
        else if (AdvSimd.IsSupported) list.Add("AdvSimd");

        if (list.Count == 0)
        {
            list.Add(Vector128.IsHardwareAccelerated ? "Vector128" : "Scalar");
        }

        return string.Join("+", list);
    }
}

#pragma warning restore SYSLIB5003, SYSLIB5004
