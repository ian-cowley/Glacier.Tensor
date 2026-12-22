// <copyright file="MetalTensorTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Tests;

using System;
using System.Diagnostics;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Xunit;
using Xunit.Abstractions;

public class MetalTensorTests(ITestOutputHelper output)
{
    [Fact]
    public void MetalBackend_NonAppleHosts_ReturnSafeDefaultsAndFallbackToCpu()
    {
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            return;

        Assert.False(GpuAccelerator.HasMetal);
        Assert.Throws<PlatformNotSupportedException>(() => DeviceResidentTensor<float>.AllocateMetal(4, 4));

        var rng = new Random(42);
        using var a = RandomTensor(rng, 32, 24);
        using var b = RandomTensor(rng, 24, 16);
        using var cCpu = new Tensor<float>(32, 16);
        using var cMetal = new Tensor<float>(32, 16);

        GpuAccelerator.AcceleratedMatMul(a, b, cCpu, GpuTarget.Cpu);
        GpuAccelerator.AcceleratedMatMul(a, b, cMetal, GpuTarget.Metal);

        AssertParity("non_apple_fallback_matmul", cCpu.AsSpan(), cMetal.AsSpan(), maxAbsTol: 1e-6f, minCosSim: 1.0);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_Fp32Gemm_AllTransposeModes_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return;
        Assert.True(GpuAccelerator.HasMetal, "MetalGemmKernel failed to initialize on Apple Silicon.");

        var rng = new Random(2026);
        output.WriteLine($"Metal device: {MetalGemmKernel.DeviceName}");

        // Non-tile-multiple shapes testing NN, NT, TN, TT
        (int m, int k, int n, bool tA, bool tB, string label)[] cases =
        [
            (77, 53, 91, false, false, "NN_77x53x91"),
            (77, 53, 91, false, true,  "NT_77x53x91"),
            (77, 53, 91, true,  false, "TN_77x53x91"),
            (77, 53, 91, true,  true,  "TT_77x53x91"),
            (256, 192, 256, false, false, "NN_256x192x256")
        ];

        foreach (var (m, k, n, tA, tB, label) in cases)
        {
            using var a = tA ? RandomTensor(rng, k, m, 0.5f) : RandomTensor(rng, m, k, 0.5f);
            using var b = tB ? RandomTensor(rng, n, k, 0.5f) : RandomTensor(rng, k, n, 0.5f);
            using var cCpu = new Tensor<float>(m, n);
            using var cGpu = new Tensor<float>(m, n);

            GemmKernels.MatMul(a, b, cCpu, tA, tB);
            var sw = Stopwatch.StartNew();
            GpuAccelerator.AcceleratedMatMul(a, b, cGpu, tA, tB, GpuTarget.Metal);
            sw.Stop();

            AssertParity($"fp32_{label}", cCpu.AsSpan(), cGpu.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);
        }

        // Also verify GpuTarget.Auto routes cleanly on M6
        using var autoA = RandomTensor(rng, 256, 192, 0.5f);
        using var autoB = RandomTensor(rng, 192, 256, 0.5f);
        using var autoCpu = new Tensor<float>(256, 256);
        using var autoOut = new Tensor<float>(256, 256);
        GemmKernels.MatMul(autoA, autoB, autoCpu, false, false);
        GpuAccelerator.AcceleratedMatMul(autoA, autoB, autoOut, GpuTarget.Auto);
        AssertParity("fp32_Auto_256x192x256", autoCpu.AsSpan(), autoOut.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_MixedPrecisionGemm_Fp16AndBf16_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return;
        Assert.True(GpuAccelerator.HasMetal, "MetalGemmKernel failed to initialize on Apple Silicon.");

        var rng = new Random(777);
        const int m = 96, k = 80, n = 64;

        using var aF32 = RandomTensor(rng, m, k, 0.5f);
        using var bF32 = RandomTensor(rng, k, n, 0.5f);
        using var btF32 = RandomTensor(rng, n, k, 0.5f);

        // FP16 -> FP16 and FP16 -> FP32 (NN and NT)
        using var aH = ToHalfTensor(aF32);
        using var bH = ToHalfTensor(bF32);
        using var btH = ToHalfTensor(btF32);

        using (var cCpuH = new Tensor<Half>(m, n))
        using (var cGpuH = new Tensor<Half>(m, n))
        {
            GemmKernels.MatMul(aH, bH, cCpuH, false, false);
            GpuAccelerator.AcceleratedMatMul(aH, bH, cGpuH, false, false, GpuTarget.Metal);
            AssertParity("fp16_f16_NN", ToFloatArray(cCpuH), ToFloatArray(cGpuH), maxAbsTol: 5e-3f, minCosSim: 0.9995);
        }

        using (var cCpuF = new Tensor<float>(m, n))
        using (var cGpuF = new Tensor<float>(m, n))
        {
            GemmKernels.MatMul(aH, btH, cCpuF, false, true);
            GpuAccelerator.AcceleratedMatMul(aH, btH, cGpuF, false, true, GpuTarget.Metal);
            AssertParity("fp16_f32_NT", cCpuF.AsSpan(), cGpuF.AsSpan(), maxAbsTol: 5e-3f, minCosSim: 0.9995);
        }

        // BF16 -> BF16 and BF16 -> FP32 (NN and NT)
        using var aB = ToBf16Tensor(aF32);
        using var bB = ToBf16Tensor(bF32);
        using var btB = ToBf16Tensor(btF32);

        using (var cCpuB = new Tensor<BFloat16>(m, n))
        using (var cGpuB = new Tensor<BFloat16>(m, n))
        {
            GemmKernels.MatMul(aB, bB, cCpuB, false, false);
            GpuAccelerator.AcceleratedMatMul(aB, bB, cGpuB, false, false, GpuTarget.Metal);
            AssertParity("bf16_bf16_NN", ToFloatArray(cCpuB), ToFloatArray(cGpuB), maxAbsTol: 5e-2f, minCosSim: 0.9995);
        }

        using (var cCpuF = new Tensor<float>(m, n))
        using (var cGpuF = new Tensor<float>(m, n))
        {
            GemmKernels.MatMul(aB, btB, cCpuF, false, true);
            GpuAccelerator.AcceleratedMatMul(aB, btB, cGpuF, false, true, GpuTarget.Metal);
            AssertParity("bf16_f32_NT", cCpuF.AsSpan(), cGpuF.AsSpan(), maxAbsTol: 5e-2f, minCosSim: 0.9995);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_DeviceResidentTensor_AllocateMatMulAndMixedPrecision_WorkEndToEnd()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return;
        Assert.True(GpuAccelerator.HasMetal, "MetalGemmKernel failed to initialize on Apple Silicon.");

        var rng = new Random(9001);
        const int m = 64, k = 48, n = 80;

        using var aHost = RandomTensor(rng, m, k, 0.5f);
        using var bHost = RandomTensor(rng, k, n, 0.5f);
        using var cRef = new Tensor<float>(m, n);
        GemmKernels.MatMul(aHost, bHost, cRef, false, false);

        // Allocate() auto-selects Metal on macOS
        using var devAuto = DeviceResidentTensor<float>.Allocate(m, n);
        Assert.Equal(GpuBackendKind.Metal, devAuto.BackendKind);
        Assert.Equal(GpuDeviceType.AppleSiliconMetal, devAuto.DeviceType);

        // Explicit AllocateMetal + FromHost + MatMul + CopyTo + ToHost
        using var dA = DeviceResidentTensor<float>.AllocateMetal(m, k);
        using var dB = DeviceResidentTensor<float>.AllocateMetal(k, n);
        dA.CopyFrom(aHost);
        dB.CopyFrom(bHost);

        using var dC = dA.MatMul(dB);
        Assert.Equal(GpuBackendKind.Metal, dC.BackendKind);
        dC.CopyTo(devAuto);

        using var cOut = devAuto.ToHost();
        AssertParity("resident_fp32_matmul", cRef.AsSpan(), cOut.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // Resident Half -> Half & Half -> float
        using var aH = ToHalfTensor(aHost);
        using var bH = ToHalfTensor(bHost);
        using var cRefH = new Tensor<Half>(m, n);
        using var cRefHF = new Tensor<float>(m, n);
        GemmKernels.MatMul(aH, bH, cRefH, false, false);
        GemmKernels.MatMul(aH, bH, cRefHF, false, false);

        using var dAH = DeviceResidentTensor<Half>.AllocateMetal(m, k);
        using var dBH = DeviceResidentTensor<Half>.AllocateMetal(k, n);
        dAH.CopyFrom(aH);
        dBH.CopyFrom(bH);
        using var dCH = dAH.MatMul(dBH);
        using var dCHF = dAH.MatMulToFloat32(dBH);
        using var outCH = dCH.ToHost();
        using var outCHF = dCHF.ToHost();
        AssertParity("resident_fp16_f16", ToFloatArray(cRefH), ToFloatArray(outCH), maxAbsTol: 5e-3f, minCosSim: 0.9995);
        AssertParity("resident_fp16_f32", cRefHF.AsSpan(), outCHF.AsSpan(), maxAbsTol: 5e-3f, minCosSim: 0.9995);

        // Resident BF16 -> BF16 & BF16 -> float
        using var aB = ToBf16Tensor(aHost);
        using var bB = ToBf16Tensor(bHost);
        using var cRefB = new Tensor<BFloat16>(m, n);
        using var cRefBF = new Tensor<float>(m, n);
        GemmKernels.MatMul(aB, bB, cRefB, false, false);
        GemmKernels.MatMul(aB, bB, cRefBF, false, false);

        using var dAB = DeviceResidentTensor<BFloat16>.AllocateMetal(m, k);
        using var dBB = DeviceResidentTensor<BFloat16>.AllocateMetal(k, n);
        dAB.CopyFrom(aB);
        dBB.CopyFrom(bB);
        using var dCB = dAB.MatMul(dBB);
        using var dCBF = dAB.MatMulToFloat32(dBB);
        using var outCB = dCB.ToHost();
        using var outCBF = dCBF.ToHost();
        AssertParity("resident_bf16_bf16", ToFloatArray(cRefB), ToFloatArray(outCB), maxAbsTol: 5e-2f, minCosSim: 0.9995);
        AssertParity("resident_bf16_f32", cRefBF.AsSpan(), outCBF.AsSpan(), maxAbsTol: 5e-2f, minCosSim: 0.9995);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_FlashAttention_HostAndResident_GqaCausalMaskAndLse_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return;
        Assert.True(GpuAccelerator.HasMetal, "MetalGemmKernel failed to initialize on Apple Silicon.");

        var rng = new Random(2027);
        const int batch = 2, headsQ = 4, headsKv = 2, seqQ = 37, seqK = 45, headDimK = 64, headDimV = 64;

        using var q = RandomTensor(rng, new[] { batch, headsQ, seqQ, headDimK }, 0.5f);
        using var k = RandomTensor(rng, new[] { batch, headsKv, seqK, headDimK }, 0.5f);
        using var v = RandomTensor(rng, new[] { batch, headsKv, seqK, headDimV }, 0.5f);
        using var mask = RandomTensor(rng, new[] { batch, 1, seqQ, seqK }, 0.25f);

        using var oCpu = new Tensor<float>(batch, headsQ, seqQ, headDimV);
        using var lCpu = new Tensor<float>(batch, headsQ, seqQ);
        using var oGpu = new Tensor<float>(batch, headsQ, seqQ, headDimV);
        using var lGpu = new Tensor<float>(batch, headsQ, seqQ);

        // 1. Host path: GQA + causal + 4D mask + logSumExp
        FlashAttentionKernels.Forward(q, k, v, oCpu, mask, isCausal: true, scale: null, logSumExpOut: lCpu, target: GpuTarget.Cpu);
        var sw = Stopwatch.StartNew();
        FlashAttentionKernels.Forward(q, k, v, oGpu, mask, isCausal: true, scale: null, logSumExpOut: lGpu, target: GpuTarget.Metal);
        sw.Stop();

        AssertParity("flash_attn_host_out", oCpu.AsSpan(), oGpu.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999, sw.Elapsed.TotalMilliseconds);
        AssertParity("flash_attn_host_lse", lCpu.AsSpan(), lGpu.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 2. Resident path: GQA + causal + 4D mask (no host roundtrip)
        using var dQ = DeviceResidentTensor<float>.AllocateMetal(batch, headsQ, seqQ, headDimK);
        using var dK = DeviceResidentTensor<float>.AllocateMetal(batch, headsKv, seqK, headDimK);
        using var dV = DeviceResidentTensor<float>.AllocateMetal(batch, headsKv, seqK, headDimV);
        using var dM = DeviceResidentTensor<float>.AllocateMetal(batch, 1, seqQ, seqK);
        dQ.CopyFrom(q);
        dK.CopyFrom(k);
        dV.CopyFrom(v);
        dM.CopyFrom(mask);

        using var dO = dQ.ScaledDotProductAttention(dK, dV, dM, isCausal: true);
        using var oRes = dO.ToHost();
        AssertParity("flash_attn_resident_out", oCpu.AsSpan(), oRes.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 3. Unmasked non-causal path (exercises dummy buffer binding)
        using var oCpuNm = new Tensor<float>(batch, headsQ, seqQ, headDimV);
        using var oGpuNm = new Tensor<float>(batch, headsQ, seqQ, headDimV);
        FlashAttentionKernels.Forward(q, k, v, oCpuNm, attnMask: null, isCausal: false, scale: null, logSumExpOut: null, target: GpuTarget.Cpu);
        FlashAttentionKernels.Forward(q, k, v, oGpuNm, attnMask: null, isCausal: false, scale: null, logSumExpOut: null, target: GpuTarget.Metal);
        AssertParity("flash_attn_unmasked", oCpuNm.AsSpan(), oGpuNm.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public unsafe void MetalHardware_ZeroCopyPageAlignedExternalAndAliasedFallback_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return;
        Assert.True(GpuAccelerator.HasMetal, "MetalGemmKernel failed to initialize on Apple Silicon.");

        var rng = new Random(31415);

        // 1. Odd-sized >= 16 KiB host tensors (127x255 = 129,540 B) get 16 KiB page alignment & zero-copy binding
        using var aOdd = RandomTensor(rng, 127, 63, 0.5f); // 32,004 B >= 16 KiB
        using var bOdd = RandomTensor(rng, 63, 255, 0.5f); // 64,260 B >= 16 KiB
        using var cOdd = new Tensor<float>(127, 255);      // 129,540 B >= 16 KiB
        using var cOddRef = new Tensor<float>(127, 255);

        Assert.Equal((nuint)(127 * 63 * sizeof(float)), aOdd.MemoryBlock.ByteLength);
        Assert.Equal(0UL, (ulong)aOdd.DataPointer & 16383UL);
        Assert.Equal(0UL, (ulong)aOdd.MemoryBlock.AllocatedByteLength & 16383UL);
        Assert.True(MetalGemmKernel.IsZeroCopyEligibleForTesting(aOdd));
        Assert.True(MetalGemmKernel.IsZeroCopyEligibleForTesting(bOdd));
        Assert.True(MetalGemmKernel.IsZeroCopyEligibleForTesting(cOdd));

        GemmKernels.MatMul(aOdd, bOdd, cOddRef, false, false);
        GpuAccelerator.AcceleratedMatMul(aOdd, bOdd, cOdd, false, false, GpuTarget.Metal);
        AssertParity("zerocopy_odd_127x255x63_cold", cOddRef.AsSpan(), cOdd.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // Mutate host tensor in-place on CPU and re-run to verify UMA cache-coherency with cached MTLBuffer lease
        aOdd.AsSpan()[0] += 0.25f;
        GemmKernels.MatMul(aOdd, bOdd, cOddRef, false, false);
        GpuAccelerator.AcceleratedMatMul(aOdd, bOdd, cOdd, false, false, GpuTarget.Metal);
        AssertParity("zerocopy_odd_127x255x63_warm_mutated", cOddRef.AsSpan(), cOdd.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);

        // 2. Unaligned external pointer (< 16 KiB aligned) cleanly falls back to RentScratch + CopyTo
        const int extDim = 96;
        int extElems = extDim * extDim;
        byte* rawUnaligned = (byte*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(extElems * sizeof(float) + 64), 16384);
        try
        {
            float* pUnaligned = (float*)(rawUnaligned + 64); // 64B aligned, NOT 16 KiB aligned
            for (int i = 0; i < extElems; i++) pUnaligned[i] = (float)(rng.NextDouble() - 0.5);
            using var extBlock = new NativeMemoryBlock<float>(pUnaligned, extElems, ownsMemory: false);
            var extShape = new Shape8([extDim, extDim]);
            var strides = Strides8.ComputeContiguous(extShape);
            using var aExt = new Tensor<float>(extBlock, extShape, strides, 0);
            Assert.False(MetalGemmKernel.IsZeroCopyEligibleForTesting(aExt));

            using var bExt = RandomTensor(rng, extDim, extDim, 0.5f);
            using var cExtGpu = new Tensor<float>(extDim, extDim);
            using var cExtCpu = new Tensor<float>(extDim, extDim);
            GemmKernels.MatMul(aExt, bExt, cExtCpu, false, false);
            GpuAccelerator.AcceleratedMatMul(aExt, bExt, cExtGpu, false, false, GpuTarget.Metal);
            AssertParity("unaligned_external_fallback", cExtCpu.AsSpan(), cExtGpu.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
        }
        finally
        {
            System.Runtime.InteropServices.NativeMemory.AlignedFree(rawUnaligned);
        }

        // 3. Page-aligned external pointer (ownsMemory: false, 16 KiB aligned ptr & length) uses temporary zero-copy MTLBuffer cleanly
        const int alignedDim = 64; // 64*64*4 = 16,384 B (exact 16 KiB page!)
        int alignedElems = alignedDim * alignedDim;
        float* pPageAligned = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(16384, 16384);
        try
        {
            for (int i = 0; i < alignedElems; i++) pPageAligned[i] = (float)(rng.NextDouble() - 0.5);
            using var pageExtBlock = new NativeMemoryBlock<float>(pPageAligned, alignedElems, ownsMemory: false);
            var alignedShape = new Shape8([alignedDim, alignedDim]);
            var strides = Strides8.ComputeContiguous(alignedShape);
            using var aPageExt = new Tensor<float>(pageExtBlock, alignedShape, strides, 0);
            Assert.True(MetalGemmKernel.IsZeroCopyEligibleForTesting(aPageExt));

            using var bPageExt = RandomTensor(rng, alignedDim, alignedDim, 0.5f);
            using var cPageGpu = new Tensor<float>(alignedDim, alignedDim);
            using var cPageCpu = new Tensor<float>(alignedDim, alignedDim);
            GemmKernels.MatMul(aPageExt, bPageExt, cPageCpu, false, false);
            GpuAccelerator.AcceleratedMatMul(aPageExt, bPageExt, cPageGpu, false, false, GpuTarget.Metal);
            AssertParity("page_aligned_external_zerocopy", cPageCpu.AsSpan(), cPageGpu.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
        }
        finally
        {
            System.Runtime.InteropServices.NativeMemory.AlignedFree(pPageAligned);
        }

        // 4. Destination aliasing input (c == a) safely stages output without mid-kernel clobbering
        using var aAlias = RandomTensor(rng, 128, 128, 0.5f);
        using var aAliasCopy = aAlias.Clone();
        using var bAlias = RandomTensor(rng, 128, 128, 0.5f);
        using var cAliasRef = new Tensor<float>(128, 128);
        GemmKernels.MatMul(aAliasCopy, bAlias, cAliasRef, false, false);
        Assert.True(MetalGemmKernel.Execute(aAlias, bAlias, aAlias, false, false));
        AssertParity("aliased_output_safety", cAliasRef.AsSpan(), aAlias.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_Odd127x255x63AndSimdgroupTier_AllPrecisionsAndTransposeModes_MatchCpuReference()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return;
        Assert.True(GpuAccelerator.HasMetal, "MetalGemmKernel failed to initialize on Apple Silicon.");

        var rng = new Random(20261222);
        output.WriteLine($"HasMetal4TensorOps: {MetalGemmKernel.HasMetal4TensorOps}");

        (int m, int n, int k)[] shapes = [(127, 255, 63), (192, 192, 128)];
        (bool tA, bool tB, string mode)[] modes =
        [
            (false, false, "NN"),
            (false, true,  "NT"),
            (true,  false, "TN"),
            (true,  true,  "TT")
        ];

        foreach (var (m, n, k) in shapes)
        {
            foreach (var (tA, tB, mode) in modes)
            {
                using var aF = tA ? RandomTensor(rng, k, m, 0.5f) : RandomTensor(rng, m, k, 0.5f);
                using var bF = tB ? RandomTensor(rng, n, k, 0.5f) : RandomTensor(rng, k, n, 0.5f);

                // FP32: default tier + explicit Tier-1 simdgroup_matrix
                using (var cCpu = new Tensor<float>(m, n))
                using (var cDef = new Tensor<float>(m, n))
                using (var cSg = new Tensor<float>(m, n))
                {
                    GemmKernels.MatMul(aF, bF, cCpu, tA, tB);
                    Assert.True(MetalGemmKernel.Execute(aF, bF, cDef, tA, tB));
                    Assert.True(MetalGemmKernel.ExecuteSimdgroupMatrixOnlyForTesting(aF, bF, cSg, tA, tB));
                    AssertParity($"fp32_def_{m}x{n}x{k}_{mode}", cCpu.AsSpan(), cDef.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
                    AssertParity($"fp32_sg_{m}x{n}x{k}_{mode}", cCpu.AsSpan(), cSg.AsSpan(), maxAbsTol: 1e-4f, minCosSim: 0.9999);
                }

                // FP16 -> FP16 and FP16 -> FP32: default tier + explicit Tier-1 simdgroup_matrix
                using var aH = ToHalfTensor(aF);
                using var bH = ToHalfTensor(bF);
                using (var cCpuH = new Tensor<Half>(m, n))
                using (var cDefH = new Tensor<Half>(m, n))
                using (var cSgH = new Tensor<Half>(m, n))
                {
                    GemmKernels.MatMul(aH, bH, cCpuH, tA, tB);
                    Assert.True(MetalGemmKernel.Execute(aH, bH, cDefH, tA, tB));
                    Assert.True(MetalGemmKernel.ExecuteSimdgroupMatrixOnlyForTesting(aH, bH, cSgH, tA, tB));
                    AssertParity($"fp16_f16_def_{m}x{n}x{k}_{mode}", ToFloatArray(cCpuH), ToFloatArray(cDefH), maxAbsTol: 5e-3f, minCosSim: 0.9995);
                    AssertParity($"fp16_f16_sg_{m}x{n}x{k}_{mode}", ToFloatArray(cCpuH), ToFloatArray(cSgH), maxAbsTol: 5e-3f, minCosSim: 0.9995);
                }
                using (var cCpuHF = new Tensor<float>(m, n))
                using (var cDefHF = new Tensor<float>(m, n))
                using (var cSgHF = new Tensor<float>(m, n))
                {
                    GemmKernels.MatMul(aH, bH, cCpuHF, tA, tB);
                    Assert.True(MetalGemmKernel.Execute(aH, bH, cDefHF, tA, tB));
                    Assert.True(MetalGemmKernel.ExecuteSimdgroupMatrixOnlyForTesting(aH, bH, cSgHF, tA, tB));
                    AssertParity($"fp16_f32_def_{m}x{n}x{k}_{mode}", cCpuHF.AsSpan(), cDefHF.AsSpan(), maxAbsTol: 5e-3f, minCosSim: 0.9995);
                    AssertParity($"fp16_f32_sg_{m}x{n}x{k}_{mode}", cCpuHF.AsSpan(), cSgHF.AsSpan(), maxAbsTol: 5e-3f, minCosSim: 0.9995);
                }

                // BF16 -> BF16 and BF16 -> FP32: default tier + explicit Tier-1 simdgroup_matrix
                using var aB = ToBf16Tensor(aF);
                using var bB = ToBf16Tensor(bF);
                using (var cCpuB = new Tensor<BFloat16>(m, n))
                using (var cDefB = new Tensor<BFloat16>(m, n))
                using (var cSgB = new Tensor<BFloat16>(m, n))
                {
                    GemmKernels.MatMul(aB, bB, cCpuB, tA, tB);
                    Assert.True(MetalGemmKernel.Execute(aB, bB, cDefB, tA, tB));
                    Assert.True(MetalGemmKernel.ExecuteSimdgroupMatrixOnlyForTesting(aB, bB, cSgB, tA, tB));
                    AssertParity($"bf16_bf16_def_{m}x{n}x{k}_{mode}", ToFloatArray(cCpuB), ToFloatArray(cDefB), maxAbsTol: 5e-2f, minCosSim: 0.9995);
                    AssertParity($"bf16_bf16_sg_{m}x{n}x{k}_{mode}", ToFloatArray(cCpuB), ToFloatArray(cSgB), maxAbsTol: 5e-2f, minCosSim: 0.9995);
                }
                using (var cCpuBF = new Tensor<float>(m, n))
                using (var cDefBF = new Tensor<float>(m, n))
                using (var cSgBF = new Tensor<float>(m, n))
                {
                    GemmKernels.MatMul(aB, bB, cCpuBF, tA, tB);
                    Assert.True(MetalGemmKernel.Execute(aB, bB, cDefBF, tA, tB));
                    Assert.True(MetalGemmKernel.ExecuteSimdgroupMatrixOnlyForTesting(aB, bB, cSgBF, tA, tB));
                    AssertParity($"bf16_f32_def_{m}x{n}x{k}_{mode}", cCpuBF.AsSpan(), cDefBF.AsSpan(), maxAbsTol: 5e-2f, minCosSim: 0.9995);
                    AssertParity($"bf16_f32_sg_{m}x{n}x{k}_{mode}", cCpuBF.AsSpan(), cSgBF.AsSpan(), maxAbsTol: 5e-2f, minCosSim: 0.9995);
                }
            }
        }
    }

    private void AssertParity(string name, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float maxAbsTol, double minCosSim, double elapsedMs = -1)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxAbs = 0f;
        int worst = 0;
        double dot = 0, ne = 0, na = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            Assert.False(float.IsNaN(a) || float.IsInfinity(a), $"{name}: non-finite at [{i}] ({a})");
            float abs = MathF.Abs(a - e);
            if (abs > maxAbs)
            {
                maxAbs = abs;
                worst = i;
            }
            dot += (double)e * a;
            ne += (double)e * e;
            na += (double)a * a;
        }
        double denom = Math.Sqrt(ne) * Math.Sqrt(na);
        double cosSim = denom > 0 ? dot / denom : 1.0;
        string t = elapsedMs >= 0 ? $", time={elapsedMs:F3} ms" : "";
        output.WriteLine($"[PARITY] {name}: maxAbsErr={maxAbs:E3} (at [{worst}]: exp={expected[worst]:E4}, act={actual[worst]:E4}), cosSim={cosSim:F6}{t}");
        Assert.True(maxAbs <= maxAbsTol, $"{name}: maxAbsErr {maxAbs:E3} exceeded {maxAbsTol:E3}");
        Assert.True(cosSim >= minCosSim, $"{name}: cosSim {cosSim:F6} fell below {minCosSim:F6}");
    }

    private static Tensor<float> RandomTensor(Random rng, int r, int c, float scale = 1.0f)
        => RandomTensor(rng, [r, c], scale);

    private static Tensor<float> RandomTensor(Random rng, int[] shape, float scale = 1.0f)
    {
        var t = new Tensor<float>(shape);
        var span = t.AsSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return t;
    }

    private static Tensor<Half> ToHalfTensor(Tensor<float> src)
    {
        var dst = new Tensor<Half>(src.Shape);
        var s = src.AsSpan();
        var d = dst.AsSpan();
        for (int i = 0; i < s.Length; i++) d[i] = (Half)s[i];
        return dst;
    }

    private static Tensor<BFloat16> ToBf16Tensor(Tensor<float> src)
    {
        var dst = new Tensor<BFloat16>(src.Shape);
        var s = src.AsSpan();
        var d = dst.AsSpan();
        for (int i = 0; i < s.Length; i++) d[i] = (BFloat16)s[i];
        return dst;
    }

    private static float[] ToFloatArray(Tensor<Half> src)
    {
        var s = src.AsSpan();
        var d = new float[s.Length];
        for (int i = 0; i < s.Length; i++) d[i] = (float)s[i];
        return d;
    }

    private static float[] ToFloatArray(Tensor<BFloat16> src)
    {
        var s = src.AsSpan();
        var d = new float[s.Length];
        for (int i = 0; i < s.Length; i++) d[i] = (float)s[i];
        return d;
    }
}
