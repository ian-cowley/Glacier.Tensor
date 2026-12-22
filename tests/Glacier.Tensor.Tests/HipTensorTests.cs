// <copyright file="HipTensorTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Tests;

using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Xunit;

/// <summary>
/// Multi-architecture Code Object V5 bundle validation and live AMD ROCm/HIP hardware parity tests
/// for RDNA3/3.5/4 WMMA, CDNA MFMA, conflict-free padded-LDS FP32 GEMM, and dual-entry FlashAttention.
/// </summary>
public sealed class HipTensorTests
{
    private static readonly string[] RequiredOffloadArches =
    [
        "gfx1100",
        "gfx1150",
        "gfx1200",
        "gfx1201",
        "gfx90a",
        "gfx942",
        "gfx950"
    ];

    [Fact]
    public void EmbeddedHsacoBundle_ContainsAllSevenArchitectures_AsCodeObjectV5()
    {
        var asm = typeof(GpuAccelerator).Assembly;
        string? resName = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith("glacier_tensor_kernels.hsaco", StringComparison.OrdinalIgnoreCase));
        Assert.NotNull(resName);

        using Stream? stream = asm.GetManifestResourceStream(resName!);
        Assert.NotNull(stream);
        byte[] hsaco = new byte[stream!.Length];
        stream.ReadExactly(hsaco);

        HsacoBundleInfo info = HsacoBundle.Inspect(hsaco);
        Assert.True(info.IsBundled);
        Assert.True(info.HasCodeObjectV5);
        Assert.False(info.ContainsCodeObjectV6);

        foreach (string arch in RequiredOffloadArches)
        {
            HsacoValidationResult res = HsacoBundle.ValidateCov5(hsaco, arch);
            Assert.True(res.IsValid, $"{arch}: {res.DiagnosticMessage}");
            Assert.True(res.IsWindowsCompatible, $"{arch} must be Code Object V5 Windows-compatible: {res.DiagnosticMessage}");
            Assert.True(res.SupportsTargetArch, $"{arch} slice missing: {res.DiagnosticMessage}");
            Assert.Equal(HsacoCodeObjectVersion.CodeObjectV5, res.CodeObjectVersion);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void HipGemm_FastAlignedAndOddNonSymmetric_AllTransposesAndPrecisions_MatchCpuReference()
    {
        if (!HipDriver.IsAvailable() || !HipGemmKernel.IsSupported)
            return;

        // Test both fastAligned / fastNN double-buffered vectorized interior tiles (192x256x128)
        // and odd prime/non-symmetric boundary fallback tiles (129x131x67) across all 4 transpose modes.
        (int M, int N, int K)[] shapes = [(192, 256, 128), (129, 131, 67), (17, 29, 41)];

        foreach (var (m, n, k) in shapes)
        {
            float scale = 1.0f / MathF.Sqrt(k);
            for (int ta = 0; ta <= 1; ta++)
            {
                for (int tb = 0; tb <= 1; tb++)
                {
                    bool tA = ta != 0;
                    bool tB = tb != 0;
                    int[] shA = tA ? [k, m] : [m, k];
                    int[] shB = tB ? [n, k] : [k, n];

                    using var aF = TensorFloatExtensions.RandomUniform(shA, -scale, scale, seed: 700 + m + ta * 2 + tb);
                    using var bF = TensorFloatExtensions.RandomUniform(shB, -scale, scale, seed: 800 + n + ta * 2 + tb);
                    using var refF = new Tensor<float>(m, n);
                    GemmKernels.MatMul(aF, bF, refF, tA, tB);

                    // 1. FP32 host & resident
                    using var actF = new Tensor<float>(m, n);
                    Assert.True(HipGemmKernel.Execute(aF, bF, actF, tA, tB));
                    AssertParity(refF.AsSpan(), actF.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.9999, $"FP32 {m}x{n}x{k} ({tA},{tB})");

                    if (!tA && !tB && HipGemmKernel.Engine is { } eng)
                    {
                        using var dA = DeviceResidentTensor<float>.FromHost(aF, eng);
                        using var dB = DeviceResidentTensor<float>.FromHost(bF, eng);
                        using var dC = dA.MatMul(dB);
                        using var hC = dC.ToHost();
                        AssertParity(refF.AsSpan(), hC.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.9999, $"FP32 Resident {m}x{n}x{k}");
                    }

                    // 2. FP16 -> FP32 and FP16 -> FP16
                    using var aH = aF.ToHalf();
                    using var bH = bF.ToHalf();
                    using var aHf = new Tensor<float>(aH.Shape);
                    using var bHf = new Tensor<float>(bH.Shape);
                    GemmKernels.ConvertToFloat32(aH.AsSpan(), aHf.AsSpan());
                    GemmKernels.ConvertToFloat32(bH.AsSpan(), bHf.AsSpan());
                    using var refH = new Tensor<float>(m, n);
                    GemmKernels.MatMul(aHf, bHf, refH, tA, tB);

                    using var actHf = new Tensor<float>(m, n);
                    Assert.True(HipGemmKernel.Execute(aH, bH, actHf, tA, tB));
                    AssertParity(refH.AsSpan(), actHf.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.9999, $"FP16->FP32 {m}x{n}x{k} ({tA},{tB})");

                    using var actHh = new Tensor<Half>(m, n);
                    Assert.True(HipGemmKernel.Execute(aH, bH, actHh, tA, tB));
                    using var actHhF = new Tensor<float>(m, n);
                    GemmKernels.ConvertToFloat32(actHh.AsSpan(), actHhF.AsSpan());
                    using var refHhHalf = refH.ToHalf();
                    using var refHhF = new Tensor<float>(m, n);
                    GemmKernels.ConvertToFloat32(refHhHalf.AsSpan(), refHhF.AsSpan());
                    AssertParity(refHhF.AsSpan(), actHhF.AsSpan(), maxRelTol: 5e-3, minCosSim: 0.9999, $"FP16->FP16 {m}x{n}x{k} ({tA},{tB})", maxAbsTol: 5e-3);

                    // 3. BF16 -> FP32 and BF16 -> BF16
                    using var aB = aF.ToBFloat16();
                    using var bB = bF.ToBFloat16();
                    using var aBf = new Tensor<float>(aB.Shape);
                    using var bBf = new Tensor<float>(bB.Shape);
                    GemmKernels.ConvertToFloat32(aB.AsSpan(), aBf.AsSpan());
                    GemmKernels.ConvertToFloat32(bB.AsSpan(), bBf.AsSpan());
                    using var refB = new Tensor<float>(m, n);
                    GemmKernels.MatMul(aBf, bBf, refB, tA, tB);

                    using var actBf = new Tensor<float>(m, n);
                    Assert.True(HipGemmKernel.Execute(aB, bB, actBf, tA, tB));
                    AssertParity(refB.AsSpan(), actBf.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.9999, $"BF16->FP32 {m}x{n}x{k} ({tA},{tB})");

                    using var actBb = new Tensor<BFloat16>(m, n);
                    Assert.True(HipGemmKernel.Execute(aB, bB, actBb, tA, tB));
                    using var actBbF = new Tensor<float>(m, n);
                    GemmKernels.ConvertToFloat32(actBb.AsSpan(), actBbF.AsSpan());
                    using var refBbBf = refB.ToBFloat16();
                    using var refBbF = new Tensor<float>(m, n);
                    GemmKernels.ConvertToFloat32(refBbBf.AsSpan(), refBbF.AsSpan());
                    AssertParity(refBbF.AsSpan(), actBbF.AsSpan(), maxRelTol: 2e-2, minCosSim: 0.9999, $"BF16->BF16 {m}x{n}x{k} ({tA},{tB})", maxAbsTol: 2e-2);
                }
            }
        }

        // Verify thread-safe concurrent workspace reuse under Parallel.For
        using var pa = TensorFloatExtensions.RandomUniform([128, 128], -0.2f, 0.2f, seed: 901).ToHalf();
        using var pb = TensorFloatExtensions.RandomUniform([128, 128], -0.2f, 0.2f, seed: 902).ToHalf();
        using var pExpected = new Tensor<float>(128, 128);
        Assert.True(HipGemmKernel.Execute(pa, pb, pExpected, transposeA: false, transposeB: false));

        Parallel.For(0, 8, _ =>
        {
            using var pOut = new Tensor<float>(128, 128);
            Assert.True(HipGemmKernel.Execute(pa, pb, pOut, transposeA: false, transposeB: false));
            AssertParity(pExpected.AsSpan(), pOut.AsSpan(), maxRelTol: 1e-5, minCosSim: 0.999999, "Concurrent HipGemmKernel.Execute");
        });
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void HipFlashAttention_AllHeadDimRegimesGqaMasksAndLogSumExp_MatchCpuReference()
    {
        if (!HipDriver.IsAvailable() || !HipGemmKernel.IsSupported)
            return;

        // Regime 1: D <= 64 (flash_attention_fwd_f32_d64 dual-Q-row 64 rows/block, GQA + causal + rank-4 mask with -Inf + L_out)
        VerifyFlashAttentionCase(batch: 2, headsQ: 4, headsKv: 2, seqQ: 73, seqK: 81, dk: 64, dv: 64, isCausal: true, maskShape: [2, 1, 73, 81], injectNegInfMask: true, seed: 1200);
        // Regime 1b: Odd unaligned D <= 64 (dk=19, dv=23 + rank-3 broadcast mask)
        VerifyFlashAttentionCase(batch: 2, headsQ: 2, headsKv: 1, seqQ: 67, seqK: 53, dk: 19, dv: 23, isCausal: false, maskShape: [2, 1, 53], injectNegInfMask: true, seed: 1300);
        // Regime 2: 64 < D <= 128 (flash_attention_fwd_f32 Path B, asymmetric dk=80, dv=96 + rank-2 mask)
        VerifyFlashAttentionCase(batch: 1, headsQ: 2, headsKv: 2, seqQ: 37, seqK: 41, dk: 80, dv: 96, isCausal: false, maskShape: [37, 41], injectNegInfMask: true, seed: 1400);
        // Regime 3: 128 < D <= 256 (flash_attention_fwd_f32 Path C, asymmetric dk=192, dv=256 + GQA + causal)
        VerifyFlashAttentionCase(batch: 1, headsQ: 2, headsKv: 1, seqQ: 33, seqK: 35, dk: 192, dv: 256, isCausal: true, maskShape: null, injectNegInfMask: false, seed: 1500);
    }

    private static void VerifyFlashAttentionCase(
        int batch,
        int headsQ,
        int headsKv,
        int seqQ,
        int seqK,
        int dk,
        int dv,
        bool isCausal,
        int[]? maskShape,
        bool injectNegInfMask,
        int seed)
    {
        using var q = TensorFloatExtensions.RandomUniform([batch, headsQ, seqQ, dk], -0.5f, 0.5f, seed: seed + 1);
        using var k = TensorFloatExtensions.RandomUniform([batch, headsKv, seqK, dk], -0.5f, 0.5f, seed: seed + 2);
        using var v = TensorFloatExtensions.RandomUniform([batch, headsKv, seqK, dv], -0.5f, 0.5f, seed: seed + 3);
        using var mask = maskShape != null ? TensorFloatExtensions.RandomUniform(maskShape, -0.3f, 0.3f, seed: seed + 4) : null;
        if (mask != null && injectNegInfMask)
        {
            Span<float> ms = mask.AsSpan();
            for (int i = 0; i < ms.Length; i += 17)
            {
                if ((i % seqK) != 0) ms[i] = float.NegativeInfinity;
            }
        }

        using var refO = new Tensor<float>(batch, headsQ, seqQ, dv);
        using var refL = new Tensor<float>(batch, headsQ, seqQ);
        FlashAttentionKernels.Forward(q, k, v, refO, mask, isCausal, logSumExpOut: refL, target: GpuTarget.Cpu);

        // Host HIP path (also verifies logSumExpOut)
        using var hipO = new Tensor<float>(batch, headsQ, seqQ, dv);
        using var hipL = new Tensor<float>(batch, headsQ, seqQ);
        FlashAttentionKernels.Forward(q, k, v, hipO, mask, isCausal, logSumExpOut: hipL, target: GpuTarget.Amd);

        string tag = $"FA [{batch},{headsQ}->{headsKv},{seqQ}x{seqK},{dk}->{dv}]";
        AssertParity(refO.AsSpan(), hipO.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.99999, $"{tag} Host O", maxAbsTol: 1e-4);
        AssertParity(refL.AsSpan(), hipL.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.99999, $"{tag} Host L", maxAbsTol: 1e-4);

        // Device-resident HIP path
        using var dQ = DeviceResidentTensor<float>.AllocateHip(q.Shape.AsSpan());
        using var dK = DeviceResidentTensor<float>.AllocateHip(k.Shape.AsSpan());
        using var dV = DeviceResidentTensor<float>.AllocateHip(v.Shape.AsSpan());
        using var dM = mask != null ? DeviceResidentTensor<float>.AllocateHip(mask.Shape.AsSpan()) : null;
        dQ.CopyFrom(q);
        dK.CopyFrom(k);
        dV.CopyFrom(v);
        dM?.CopyFrom(mask!);

        using var dO = dQ.ScaledDotProductAttention(dK, dV, dM, isCausal);
        using var resO = dO.ToHost();
        AssertParity(refO.AsSpan(), resO.AsSpan(), maxRelTol: 1e-3, minCosSim: 0.99999, $"{tag} Resident O", maxAbsTol: 1e-4);
    }

    private static void AssertParity(
        ReadOnlySpan<float> expected,
        ReadOnlySpan<float> actual,
        double maxRelTol,
        double minCosSim,
        string label,
        double? maxAbsTol = null)
    {
        Assert.Equal(expected.Length, actual.Length);
        double maxAbs = 0.0;
        double maxRel = 0.0;
        double dot = 0.0;
        double nr = 0.0;
        double na = 0.0;

        for (int i = 0; i < expected.Length; i++)
        {
            float r = expected[i];
            float a = actual[i];
            Assert.False(float.IsNaN(a), $"{label}: NaN at index {i}");
            if (float.IsInfinity(r))
            {
                Assert.Equal(r, a);
                continue;
            }
            Assert.False(float.IsInfinity(a), $"{label}: unexpected Infinity at index {i}");

            double diff = Math.Abs((double)r - a);
            double rel = diff / Math.Max(Math.Abs((double)r), 1e-3);
            if (diff > maxAbs) maxAbs = diff;
            if (rel > maxRel) maxRel = rel;
            dot += (double)r * a;
            nr += (double)r * r;
            na += (double)a * a;
        }

        double cosSim = (nr > 0.0 && na > 0.0) ? (dot / (Math.Sqrt(nr) * Math.Sqrt(na))) : 1.0;
        if (maxAbsTol.HasValue)
        {
            Assert.True(maxAbs <= maxAbsTol.Value, $"{label}: maxAbsErr {maxAbs:E3} > {maxAbsTol.Value:E3}");
        }
        else
        {
            Assert.True(maxRel <= maxRelTol, $"{label}: maxRelErr {maxRel:E3} > {maxRelTol:E3} (maxAbs={maxAbs:E3})");
        }
        Assert.True(cosSim >= minCosSim, $"{label}: cosSim {cosSim:F6} < {minCosSim:F6}");
    }
}
