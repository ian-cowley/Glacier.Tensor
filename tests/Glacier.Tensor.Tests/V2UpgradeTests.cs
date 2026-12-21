// <copyright file="V2UpgradeTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Xunit;

namespace Glacier.Tensor.Tests;

/// <summary>
/// Verification suite for Glacier.Tensor v2.0.0 capabilities:
/// unified multi-backend DeviceResidentTensor residency, native FP16/BF16 GEMM,
/// fused FlashAttention-style tiled scaled dot-product attention, gradient checkpointing,
/// and scratch workspace / tape slab reuse.
/// </summary>
public unsafe class V2UpgradeTests
{
    #region CPU & CI-Safe Tests

    [Fact]
    public void CheckpointScope_SequentialWithBatchNorm1DAndLayerNorm_MatchesFullTapeAndSingleStatUpdate()
    {
        using var bnFull = new BatchNorm1D(8, eps: 1e-4f, momentum: 0.2f);
        using var bnCkpt = new BatchNorm1D(8, eps: 1e-4f, momentum: 0.2f);
        using var seqFull = new Sequential(
            new Linear(6, 8, seed: 101),
            new GELU(),
            bnFull,
            new LayerNorm(8),
            new Linear(8, 4, seed: 102));
        using var seqCkpt = new Sequential(
            new Linear(6, 8, seed: 101),
            new GELU(),
            bnCkpt,
            new LayerNorm(8),
            new Linear(8, 4, seed: 102));

        using var xFull = TensorFloatExtensions.RandomUniform([4, 6], -1.2f, 1.2f, seed: 202);
        using var xCkpt = xFull.Clone();

        var wOut = FiniteDiffHelper.DeterministicWeights(4 * 4, seed: 303);
        using var wOutT = Tensor<float>.FromArray(wOut, 4, 4);

        using (var tapeFull = new AutogradTape())
        {
            tapeFull.Watch(xFull);
            seqFull.ZeroGrad();
            using var yFull = seqFull.Forward(xFull);
            using var weightedFull = TensorOps.Multiply(yFull, wOutT);
            tapeFull.Backward(weightedFull);
        }

        using (var tapeCkpt = new AutogradTape())
        {
            tapeCkpt.Watch(xCkpt);
            seqCkpt.ZeroGrad();
            using var yCkpt = CheckpointScope.Run(seqCkpt, xCkpt);
            using var weightedCkpt = TensorOps.Multiply(yCkpt, wOutT);
            tapeCkpt.Backward(weightedCkpt);
        }

        Assert.False(CheckpointScope.IsRecomputing);
        AssertTensorClose(xFull.Grad!, xCkpt.Grad!, 1e-4f, "checkpoint input grad");

        var paramsFull = seqFull.Parameters.ToArray();
        var paramsCkpt = seqCkpt.Parameters.ToArray();
        Assert.Equal(paramsFull.Length, paramsCkpt.Length);
        for (int i = 0; i < paramsFull.Length; i++)
        {
            AssertTensorClose(paramsFull[i].Grad!, paramsCkpt[i].Grad!, 1e-4f, $"checkpoint param[{i}] grad");
        }

        Assert.Equal(1L, bnFull.NumBatchesTracked);
        Assert.Equal(1L, bnCkpt.NumBatchesTracked);
        AssertTensorClose(bnFull.RunningMean!, bnCkpt.RunningMean!, 1e-6f, "BatchNorm1D RunningMean");
        AssertTensorClose(bnFull.RunningVar!, bnCkpt.RunningVar!, 1e-6f, "BatchNorm1D RunningVar");
    }

    [Fact]
    public void CheckpointScope_BatchNorm2D_RecomputePreservesRunningStatsAndGradients()
    {
        using var bnFull = new BatchNorm2D(numFeatures: 3, eps: 1e-4f, momentum: 0.25f);
        using var bnCkpt = new BatchNorm2D(numFeatures: 3, eps: 1e-4f, momentum: 0.25f);
        bnFull.Weight!.AsSpan().CopyTo(bnCkpt.Weight!.AsSpan());
        bnFull.Bias!.AsSpan().CopyTo(bnCkpt.Bias!.AsSpan());

        using var xFull = TensorFloatExtensions.RandomUniform([2, 3, 4, 4], -1.0f, 1.5f, seed: 404);
        using var xCkpt = xFull.Clone();
        var wOut = FiniteDiffHelper.DeterministicWeights(2 * 3 * 4 * 4, seed: 405);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 3, 4, 4);

        using (var tapeFull = new AutogradTape())
        {
            tapeFull.Watch(xFull);
            bnFull.ZeroGrad();
            using var yFull = bnFull.Forward(xFull);
            using var weightedFull = TensorOps.Multiply(yFull, wOutT);
            tapeFull.Backward(weightedFull);
        }

        using (var tapeCkpt = new AutogradTape())
        {
            tapeCkpt.Watch(xCkpt);
            bnCkpt.ZeroGrad();
            using var yCkpt = CheckpointScope.Run(bnCkpt, xCkpt);
            using var weightedCkpt = TensorOps.Multiply(yCkpt, wOutT);
            tapeCkpt.Backward(weightedCkpt);
        }

        AssertTensorClose(xFull.Grad!, xCkpt.Grad!, 1e-4f, "bn2d input grad");
        AssertTensorClose(bnFull.Weight!.Grad!, bnCkpt.Weight!.Grad!, 1e-4f, "bn2d weight grad");
        AssertTensorClose(bnFull.Bias!.Grad!, bnCkpt.Bias!.Grad!, 1e-4f, "bn2d bias grad");
        Assert.Equal(1L, bnFull.NumBatchesTracked);
        Assert.Equal(1L, bnCkpt.NumBatchesTracked);
        AssertTensorClose(bnFull.RunningMean!, bnCkpt.RunningMean!, 1e-6f, "bn2d RunningMean");
        AssertTensorClose(bnFull.RunningVar!, bnCkpt.RunningVar!, 1e-6f, "bn2d RunningVar");
    }

    [Fact]
    public void CheckpointScope_Dropout_RecomputeUsesDeterministicMask()
    {
        const float dropProb = 0.4f;
        float invKeep = 1.0f / (1.0f - dropProb);

        using var x = TensorFloatExtensions.RandomUniform([8, 16], 0.25f, 1.5f, seed: 505);
        using var y = new Tensor<float>(x.Shape);

        var transientToDispose = new List<Tensor<float>>();
        try
        {
            using (var tape = new AutogradTape())
            {
                tape.Watch(x);
                using var ckptOut = CheckpointScope.Run(inp =>
                {
                    var dropped = TensorOps.Dropout(inp, dropProb, training: true);
                    transientToDispose.Add(dropped);
                    return TensorOps.Multiply(dropped, dropped);
                }, x);
                ckptOut.AsSpan().CopyTo(y.AsSpan());
                tape.Backward(ckptOut);
            }
        }
        finally
        {
            foreach (var t in transientToDispose) t.Dispose();
        }

        var xSpan = x.AsSpan();
        var ySpan = y.AsSpan();
        var gSpan = x.Grad!.AsSpan();
        int keptCount = 0;
        int droppedCount = 0;

        for (int i = 0; i < xSpan.Length; i++)
        {
            if (ySpan[i] == 0.0f)
            {
                droppedCount++;
                Assert.Equal(0.0f, gSpan[i], 5);
            }
            else
            {
                keptCount++;
                float expectedY = xSpan[i] * invKeep * xSpan[i] * invKeep;
                float expectedGrad = 2.0f * xSpan[i] * invKeep * invKeep;
                Assert.True(MathF.Abs(ySpan[i] - expectedY) < 1e-4f);
                Assert.True(MathF.Abs(gSpan[i] - expectedGrad) < 1e-4f,
                    $"Mismatch at {i}: got {gSpan[i]}, expected {expectedGrad}");
            }
        }

        Assert.True(keptCount > 0 && droppedCount > 0, "Expected non-trivial dropout mask.");
    }

    [Fact]
    public void CheckpointScope_MultiInputAndMultiHeadAttention_MatchesFullTape()
    {
        using var mhaFull = new MultiHeadAttention(embedDim: 8, numHeads: 2, bias: true, isCausal: false, seed: 601);
        using var mhaCkpt = new MultiHeadAttention(embedDim: 8, numHeads: 2, bias: true, isCausal: false, seed: 601);

        using var qFull = TensorFloatExtensions.RandomUniform([2, 4, 8], -0.7f, 0.7f, seed: 602);
        using var kvFull = TensorFloatExtensions.RandomUniform([2, 5, 8], -0.7f, 0.7f, seed: 603);
        using var qCkpt = qFull.Clone();
        using var kvCkpt = kvFull.Clone();

        var wOut = FiniteDiffHelper.DeterministicWeights(2 * 4 * 8, seed: 604);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 4, 8);

        using (var tapeFull = new AutogradTape())
        {
            tapeFull.Watch(qFull);
            tapeFull.Watch(kvFull);
            mhaFull.ZeroGrad();
            using var yFull = mhaFull.Forward(qFull, kvFull, kvFull, isCausal: true);
            using var weightedFull = TensorOps.Multiply(yFull, wOutT);
            tapeFull.Backward(weightedFull);
        }

        using (var tapeCkpt = new AutogradTape())
        {
            tapeCkpt.Watch(qCkpt);
            tapeCkpt.Watch(kvCkpt);
            mhaCkpt.ZeroGrad();
            using var yCkpt = CheckpointScope.Run(
                (qIn, kvIn) => mhaCkpt.Forward(qIn, kvIn, kvIn, isCausal: true),
                qCkpt,
                kvCkpt);
            using var weightedCkpt = TensorOps.Multiply(yCkpt, wOutT);
            tapeCkpt.Backward(weightedCkpt);
        }

        AssertTensorClose(qFull.Grad!, qCkpt.Grad!, 1e-4f, "MHA checkpoint q grad");
        AssertTensorClose(kvFull.Grad!, kvCkpt.Grad!, 1e-4f, "MHA checkpoint kv grad");
        AssertTensorClose(mhaFull.WQuery.Grad!, mhaCkpt.WQuery.Grad!, 1e-4f, "MHA WQuery grad");
        AssertTensorClose(mhaFull.WOut.Grad!, mhaCkpt.WOut.Grad!, 1e-4f, "MHA WOut grad");
    }

    [Theory]
    [InlineData(2, false, false)]
    [InlineData(3, true, false)]
    [InlineData(4, false, false)]
    [InlineData(4, true, true)]
    public void FlashAttentionKernels_CpuOnlineSoftmax_MatchesNaiveReference(int rank, bool isCausal, bool useMask)
    {
        int[] qShape = rank switch
        {
            2 => [9, 13],
            3 => [2, 7, 11],
            _ => [2, 4, 73, 19]
        };
        int[] kShape = rank switch
        {
            2 => [11, 13],
            3 => [2, 10, 11],
            _ => [2, 2, 81, 19] // GQA: 4 Q heads, 2 KV heads, non-aligned seq/headDim
        };
        int[] vShape = rank switch
        {
            2 => [11, 15],
            3 => [2, 10, 15],
            _ => [2, 2, 81, 23]
        };
        int[] oShape = rank switch
        {
            2 => [9, 15],
            3 => [2, 7, 15],
            _ => [2, 4, 73, 23]
        };

        using var q = TensorFloatExtensions.RandomUniform(qShape, -1.0f, 1.0f, seed: 701 + rank);
        using var k = TensorFloatExtensions.RandomUniform(kShape, -1.0f, 1.0f, seed: 711 + rank);
        using var v = TensorFloatExtensions.RandomUniform(vShape, -1.0f, 1.0f, seed: 721 + rank);

        Tensor<float>? mask = null;
        if (useMask)
        {
            mask = TensorFloatExtensions.RandomUniform([oShape[0], 1, qShape[^2], kShape[^2]], -0.5f, 0.5f, seed: 731);
        }

        try
        {
            using var output = new Tensor<float>(oShape);
            int lseBatch = rank >= 3 ? qShape[0] : 1;
            int lseHeads = rank == 4 ? qShape[1] : 1;
            using var lse = new Tensor<float>(lseBatch, lseHeads, qShape[^2]);

            FlashAttentionKernels.Forward(q, k, v, output, mask, isCausal, scale: null, logSumExpOut: lse, target: GpuTarget.Cpu);

            using var expected = NaiveAttentionReference(q, k, v, mask, isCausal);
            AssertTensorClose(expected, output, 1e-4f, $"FlashAttention CPU rank={rank} causal={isCausal} mask={useMask}");
        }
        finally
        {
            mask?.Dispose();
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void FlashAttention_AutogradGqaRecomputeBackward_MatchesFiniteDifferences(bool isCausal, bool useMask)
    {
        using var q = TensorFloatExtensions.RandomUniform([2, 4, 5, 6], -0.8f, 0.8f, seed: 801);
        using var k = TensorFloatExtensions.RandomUniform([2, 2, 6, 6], -0.8f, 0.8f, seed: 802);
        using var v = TensorFloatExtensions.RandomUniform([2, 2, 6, 5], -0.8f, 0.8f, seed: 803);
        using var mask = useMask ? TensorFloatExtensions.RandomUniform([2, 1, 5, 6], -0.4f, 0.4f, seed: 804) : null;

        var wOut = FiniteDiffHelper.DeterministicWeights(2 * 4 * 5 * 5, seed: 805);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 4, 5, 5);

        using (var tape = new AutogradTape())
        {
            tape.Watch(q);
            tape.Watch(k);
            tape.Watch(v);
            using var y = TensorOps.ScaledDotProductAttention(q, k, v, mask, isCausal: isCausal);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = TensorOps.ScaledDotProductAttention(q, k, v, mask, isCausal: isCausal);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(q, Eval, eps: 1e-3f, absTol: 5e-3f, label: "flash_gqa_q");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(k, Eval, eps: 1e-3f, absTol: 5e-3f, label: "flash_gqa_k");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(v, Eval, eps: 1e-3f, absTol: 5e-3f, label: "flash_gqa_v");
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void MixedPrecision_HalfAndBFloat16_CpuGemmAndAmpMatMul_MatchReferenceAndAutograd(bool transposeA, bool transposeB)
    {
        const int m = 19, k = 23, n = 17;
        using var aF32 = TensorFloatExtensions.RandomUniform(transposeA ? [k, m] : [m, k], -1.0f, 1.0f, seed: 901);
        using var bF32 = TensorFloatExtensions.RandomUniform(transposeB ? [n, k] : [k, n], -1.0f, 1.0f, seed: 902);
        using var refOut = NaiveMatMulReference(aF32, bF32, transposeA, transposeB);

        // FP16 (Half)
        using var aHalf = aF32.ToHalf();
        using var bHalf = bF32.ToHalf();
        using var outHalf = new Tensor<Half>(m, n);
        using var outHalfF32 = new Tensor<float>(m, n);
        GemmKernels.MatMul(aHalf, bHalf, outHalf, transposeA, transposeB);
        GpuAccelerator.AcceleratedMatMul(aHalf, bHalf, outHalfF32, transposeA, transposeB, GpuTarget.Cpu);

        using var halfToF32 = new Tensor<float>(m, n);
        GemmKernels.ConvertToFloat32(outHalf.AsSpan(), halfToF32.AsSpan());
        AssertTensorClose(refOut, halfToF32, 3e-2f, "CPU Half->Half GEMM");
        AssertTensorClose(refOut, outHalfF32, 3e-2f, "CPU Half->Float32 GEMM");

        // BFloat16
        using var aBf = aF32.ToBFloat16();
        using var bBf = bF32.ToBFloat16();
        using var outBf = new Tensor<BFloat16>(m, n);
        using var outBfF32 = new Tensor<float>(m, n);
        GemmKernels.MatMul(aBf, bBf, outBf, transposeA, transposeB);
        GpuAccelerator.AcceleratedMatMul(aBf, bBf, outBfF32, transposeA, transposeB, GpuTarget.Cpu);

        using var bfToF32 = new Tensor<float>(m, n);
        GemmKernels.ConvertToFloat32(outBf.AsSpan(), bfToF32.AsSpan());
        AssertTensorClose(refOut, bfToF32, 8e-2f, "CPU BFloat16->BFloat16 GEMM");
        AssertTensorClose(refOut, outBfF32, 8e-2f, "CPU BFloat16->Float32 GEMM");

        // TensorOps convenience MatMul when non-transposed
        if (!transposeA && !transposeB)
        {
            using var opsHalf = TensorOps.MatMul(aHalf, bHalf, GpuTarget.Cpu);
            using var opsBf = TensorOps.MatMul(aBf, bBf, GpuTarget.Cpu);
            Assert.Equal(new Shape8([m, n]), opsHalf.Shape);
            Assert.Equal(new Shape8([m, n]), opsBf.Shape);
        }
    }

    [Theory]
    [InlineData(AmpDType.Float16)]
    [InlineData(AmpDType.BFloat16)]
    public void AmpContext_MatMul_ProducesFiniteAutogradGradients(AmpDType dtype)
    {
        using var a = TensorFloatExtensions.RandomUniform([8, 12], -0.8f, 0.8f, seed: 910);
        using var b = TensorFloatExtensions.RandomUniform([12, 6], -0.8f, 0.8f, seed: 911);

        using (var tape = new AutogradTape())
        {
            tape.Watch(a);
            tape.Watch(b);
            using var amp = new AmpContext(dtype);
            using var c = AmpContext.MatMul(a, b);
            using var loss = TensorOps.Sum(c);
            tape.Backward(loss);
        }

        Assert.NotNull(a.Grad);
        Assert.NotNull(b.Grad);
        AssertAllFinite(a.Grad!, "AmpContext a.Grad");
        AssertAllFinite(b.Grad!, "AmpContext b.Grad");
    }

    [Fact]
    public void AutogradScratchWorkspace_And_TapeReset_ReuseArenaSlabsCleanly()
    {
        var ws = AutogradScratchWorkspace.GetOrCreate(seqLen: 32, hiddenDim: 64, ffnDim: 128, nHeadsQ: 4, nHeadsKv: 2, headDim: 16);
        Assert.True(ws.AttentionScratchA != null);
        Assert.True(ws.AttentionScratchB != null);

        nint attnA = (nint)ws.AttentionScratchA;
        nint attnB = (nint)ws.AttentionScratchB;

        using (var t1 = ws.RentScratchTensor(new Shape8([4, 8]), clear: true))
        {
            Assert.Equal(32, t1.ElementCount);
            Assert.All(t1.AsSpan().ToArray(), v => Assert.Equal(0.0f, v));
            t1.Fill(3.5f);
        }

        ws.ResetScratchTensors();
        using (var t2 = ws.RentScratchTensor(new Shape8([4, 8]), clear: true))
        {
            Assert.All(t2.AsSpan().ToArray(), v => Assert.Equal(0.0f, v));
        }

        var wsSame = AutogradScratchWorkspace.GetOrCreate(seqLen: 16, hiddenDim: 32, ffnDim: 64, nHeadsQ: 4, nHeadsKv: 2, headDim: 16);
        Assert.Same(ws, wsSame);
        Assert.Equal(attnA, (nint)wsSame.AttentionScratchA);
        Assert.Equal(attnB, (nint)wsSame.AttentionScratchB);

        // Verify AutogradTape.Reset() preserves exact mathematical gradients across iterations
        using var layer = new Linear(8, 4, seed: 920);
        using var x = TensorFloatExtensions.RandomUniform([3, 8], -1.0f, 1.0f, seed: 921);
        using var tape = new AutogradTape();

        Tensor<float>? firstGrad = null;
        try
        {
            for (int iter = 0; iter < 5; iter++)
            {
                tape.Reset();
                layer.ZeroGrad();
                using var y = layer.Forward(x);
                using var sq = TensorOps.Multiply(y, y);
                using var loss = TensorOps.Sum(sq);
                tape.Backward(loss);

                if (iter == 0)
                {
                    firstGrad = layer.Weight.Grad!.Clone();
                }
                else
                {
                    AssertTensorClose(firstGrad!, layer.Weight.Grad!, 1e-6f, $"Tape.Reset iter={iter}");
                }
            }
        }
        finally
        {
            firstGrad?.Dispose();
        }
    }

    [Fact]
    public void DeviceResidentTensor_CapabilityProbesAndUnavailableGuards_BehaveCleanly()
    {
        _ = GpuAccelerator.HasNvidiaGpu;
        _ = GpuAccelerator.HasAmdGpu;
        _ = GpuAccelerator.HasD3D12;
        _ = GpuAccelerator.HasVulkan;
        _ = GpuAccelerator.HasHip;

        Assert.Throws<ArgumentNullException>(() => DeviceResidentTensor<float>.Allocate((IGpuEngine)null!, 2, 2));

        if (!HipDriver.IsAvailable())
        {
            Assert.Throws<PlatformNotSupportedException>(() => DeviceResidentTensor<float>.AllocateHip(2, 2));
        }

        if (!VulkanContext.IsSupported)
        {
            Assert.Throws<PlatformNotSupportedException>(() => DeviceResidentTensor<float>.AllocateVulkan(2, 2));
        }
    }

    #endregion

    #region Hardware GPU Tests (Skipped on GPU-less CI via --filter "Hardware!=Gpu")

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void DeviceResidentTensor_AllAvailableBackends_RoundtripSliceMatMulAndScratchPool()
    {
        var backendsTested = new List<GpuBackendKind>();

        if (GpuEngineFactory.TryCreateNvidiaEngine() is { } cudaEngine)
        {
            using (cudaEngine)
            {
                VerifyResidentBackend(cudaEngine, GpuBackendKind.Cuda, verifyCrossCopyFromCuda: null);
                backendsTested.Add(GpuBackendKind.Cuda);
            }
        }

        if (HipDriver.IsAvailable())
        {
            using var hipEngine = new AmdRdnaEngine();
            hipEngine.Initialize();
            VerifyResidentBackend(hipEngine, GpuBackendKind.Hip, verifyCrossCopyFromCuda: GpuEngineFactory.HasNvidiaGpu);
            backendsTested.Add(GpuBackendKind.Hip);
        }

        if (GpuEngineFactory.TryCreateVulkanEngine() is { } vkEngine)
        {
            using (vkEngine)
            {
                VerifyResidentBackend(vkEngine, GpuBackendKind.Vulkan, verifyCrossCopyFromCuda: GpuEngineFactory.HasNvidiaGpu);
                backendsTested.Add(GpuBackendKind.Vulkan);
            }
        }

        if (MetalDriver.IsAvailable() && GpuEngineFactory.TryCreateMetalEngine() is { } metalEngine)
        {
            using (metalEngine)
            {
                VerifyResidentBackend(metalEngine, GpuBackendKind.Metal, verifyCrossCopyFromCuda: GpuEngineFactory.HasNvidiaGpu);
                backendsTested.Add(GpuBackendKind.Metal);
            }
        }

        if (OperatingSystem.IsWindows() && D3D12GemmKernel.IsSupported && GpuEngineFactory.TryCreateD3D12Engine() is { } d3dEngine)
        {
            using (d3dEngine)
            {
                VerifyResidentBackend(d3dEngine, GpuBackendKind.D3D12, verifyCrossCopyFromCuda: GpuEngineFactory.HasNvidiaGpu);
                backendsTested.Add(GpuBackendKind.D3D12);
            }
        }

        if (GpuAccelerator.IsGpuAvailable)
        {
            Assert.NotEmpty(backendsTested);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void MixedPrecision_NativeGpuGemm_HalfAndBFloat16_CudaAndHip()
    {
        const int m = 37, k = 41, n = 29;
        using var aF32 = TensorFloatExtensions.RandomUniform([m, k], -1.0f, 1.0f, seed: 1001);
        using var bF32 = TensorFloatExtensions.RandomUniform([k, n], -1.0f, 1.0f, seed: 1002);
        using var refOut = NaiveMatMulReference(aF32, bF32, transposeA: false, transposeB: false);
        using var aHalf = aF32.ToHalf();
        using var bHalf = bF32.ToHalf();
        using var aBf = aF32.ToBFloat16();
        using var bBf = bF32.ToBFloat16();

        if (GpuAccelerator.HasNvidiaGpu)
        {
            using var devAH = DeviceResidentTensor<Half>.AllocateCuda(m, k);
            using var devBH = DeviceResidentTensor<Half>.AllocateCuda(k, n);
            devAH.CopyFrom(aHalf);
            devBH.CopyFrom(bHalf);
            using var devCH = devAH.MatMul(devBH);
            using var devCF32FromH = devAH.MatMulToFloat32(devBH);

            using var hostCH = devCH.ToHost();
            using var hostCHf32 = new Tensor<float>(m, n);
            GemmKernels.ConvertToFloat32(hostCH.AsSpan(), hostCHf32.AsSpan());
            using var hostCF32 = devCF32FromH.ToHost();
            AssertTensorClose(refOut, hostCHf32, 3e-2f, "CUDA Resident Half->Half GEMM");
            AssertTensorClose(refOut, hostCF32, 3e-2f, "CUDA Resident Half->Float32 GEMM");

            using var devABf = DeviceResidentTensor<BFloat16>.AllocateCuda(m, k);
            using var devBBf = DeviceResidentTensor<BFloat16>.AllocateCuda(k, n);
            devABf.CopyFrom(aBf);
            devBBf.CopyFrom(bBf);
            using var devCBf = devABf.MatMul(devBBf);
            using var devCF32FromBf = devABf.MatMulToFloat32(devBBf);

            using var hostCBf = devCBf.ToHost();
            using var hostCBff32 = new Tensor<float>(m, n);
            GemmKernels.ConvertToFloat32(hostCBf.AsSpan(), hostCBff32.AsSpan());
            using var hostBfF32 = devCF32FromBf.ToHost();
            AssertTensorClose(refOut, hostCBff32, 1e-1f, "CUDA Resident BF16->BF16 GEMM");
            AssertTensorClose(refOut, hostBfF32, 1e-1f, "CUDA Resident BF16->Float32 GEMM");
        }

        if (HipDriver.IsAvailable())
        {
            using var devAH = DeviceResidentTensor<Half>.AllocateHip(m, k);
            using var devBH = DeviceResidentTensor<Half>.AllocateHip(k, n);
            devAH.CopyFrom(aHalf);
            devBH.CopyFrom(bHalf);
            using var devCH = devAH.MatMul(devBH);
            using var devCF32FromH = devAH.MatMulToFloat32(devBH);

            using var hostCH = devCH.ToHost();
            using var hostCHf32 = new Tensor<float>(m, n);
            GemmKernels.ConvertToFloat32(hostCH.AsSpan(), hostCHf32.AsSpan());
            using var hostCF32 = devCF32FromH.ToHost();
            AssertTensorClose(refOut, hostCHf32, 3e-2f, "HIP Resident Half->Half GEMM");
            AssertTensorClose(refOut, hostCF32, 3e-2f, "HIP Resident Half->Float32 GEMM");

            using var devABf = DeviceResidentTensor<BFloat16>.AllocateHip(m, k);
            using var devBBf = DeviceResidentTensor<BFloat16>.AllocateHip(k, n);
            devABf.CopyFrom(aBf);
            devBBf.CopyFrom(bBf);
            using var devCBf = devABf.MatMul(devBBf);
            using var devCF32FromBf = devABf.MatMulToFloat32(devBBf);

            using var hostCBf = devCBf.ToHost();
            using var hostCBff32 = new Tensor<float>(m, n);
            GemmKernels.ConvertToFloat32(hostCBf.AsSpan(), hostCBff32.AsSpan());
            using var hostBfF32 = devCF32FromBf.ToHost();
            AssertTensorClose(refOut, hostCBff32, 1e-1f, "HIP Resident BF16->BF16 GEMM");
            AssertTensorClose(refOut, hostBfF32, 1e-1f, "HIP Resident BF16->Float32 GEMM");
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void FlashAttention_GpuResident_CudaAndHip_MatchesCpuReference()
    {
        using var q = TensorFloatExtensions.RandomUniform([2, 4, 37, 64], -0.8f, 0.8f, seed: 1101);
        using var k = TensorFloatExtensions.RandomUniform([2, 2, 41, 64], -0.8f, 0.8f, seed: 1102);
        using var v = TensorFloatExtensions.RandomUniform([2, 2, 41, 64], -0.8f, 0.8f, seed: 1103);
        using var mask = TensorFloatExtensions.RandomUniform([2, 1, 37, 41], -0.4f, 0.4f, seed: 1104);
        using var expected = NaiveAttentionReference(q, k, v, mask, isCausal: true);

        if (GpuAccelerator.HasNvidiaGpu)
        {
            using var devQ = DeviceResidentTensor<float>.AllocateCuda(q.Shape.AsSpan());
            using var devK = DeviceResidentTensor<float>.AllocateCuda(k.Shape.AsSpan());
            using var devV = DeviceResidentTensor<float>.AllocateCuda(v.Shape.AsSpan());
            using var devM = DeviceResidentTensor<float>.AllocateCuda(mask.Shape.AsSpan());
            devQ.CopyFrom(q);
            devK.CopyFrom(k);
            devV.CopyFrom(v);
            devM.CopyFrom(mask);

            using var devO = devQ.ScaledDotProductAttention(devK, devV, devM, isCausal: true);
            using var hostO = devO.ToHost();
            AssertTensorClose(expected, hostO, 2e-4f, "CUDA Resident FlashAttention GQA+Causal+Mask");
        }

        if (HipDriver.IsAvailable())
        {
            using var devQ = DeviceResidentTensor<float>.AllocateHip(q.Shape.AsSpan());
            using var devK = DeviceResidentTensor<float>.AllocateHip(k.Shape.AsSpan());
            using var devV = DeviceResidentTensor<float>.AllocateHip(v.Shape.AsSpan());
            using var devM = DeviceResidentTensor<float>.AllocateHip(mask.Shape.AsSpan());
            devQ.CopyFrom(q);
            devK.CopyFrom(k);
            devV.CopyFrom(v);
            devM.CopyFrom(mask);

            using var devO = devQ.ScaledDotProductAttention(devK, devV, devM, isCausal: true);
            using var hostO = devO.ToHost();
            AssertTensorClose(expected, hostO, 2e-4f, "HIP Resident FlashAttention GQA+Causal+Mask");
        }
    }

    #endregion

    #region Helpers

    private static void VerifyResidentBackend(IGpuEngine engine, GpuBackendKind expectedKind, bool? verifyCrossCopyFromCuda)
    {
        const int m = 17, k = 19, n = 23;
        using var aHost = TensorFloatExtensions.RandomUniform([m, k], -1.0f, 1.0f, seed: 1201);
        using var bHost = TensorFloatExtensions.RandomUniform([k, n], -1.0f, 1.0f, seed: 1202);
        using var refC = NaiveMatMulReference(aHost, bHost, transposeA: false, transposeB: false);

        using var devA = DeviceResidentTensor<float>.FromHost(aHost, engine);
        using var devB = DeviceResidentTensor<float>.FromHost(bHost, engine);
        Assert.Equal(expectedKind, devA.BackendKind);
        Assert.Equal(expectedKind, devB.BackendKind);

        using var devC = devA.MatMul(devB);
        devC.Synchronize();
        Assert.Equal(expectedKind, devC.BackendKind);

        using var hostC = devC.ToHost();
        AssertTensorClose(refC, hostC, 2e-4f, $"{expectedKind} Resident MatMul {m}x{k}x{n}");

        // Contiguous + strided slice roundtrip without full-buffer copies
        using var sliced = devA.Slice(1, 4, 7);
        using var sliceHost = sliced.ToHost();
        using var expectedSlice = aHost.Slice(1, 4, 7).Contiguous();
        AssertTensorClose(expectedSlice, sliceHost, 1e-6f, $"{expectedKind} Strided Slice DownloadTo");

        // Same-backend resident CopyTo
        using var copyDest = DeviceResidentTensor<float>.Allocate(engine, m, n);
        devC.CopyTo(copyDest);
        using var copyHost = copyDest.ToHost();
        AssertTensorClose(refC, copyHost, 2e-4f, $"{expectedKind} Same-Backend CopyTo");

        // Cross-backend CopyTo via GpuBuffer staging
        if (verifyCrossCopyFromCuda == true && expectedKind != GpuBackendKind.Cuda)
        {
            using var cudaCopy = DeviceResidentTensor<float>.AllocateCuda(m, n);
            devC.CopyTo(cudaCopy);
            using var cudaHost = cudaCopy.ToHost();
            AssertTensorClose(refC, cudaHost, 2e-4f, $"{expectedKind} -> Cuda Cross-Backend CopyTo");
        }

        // AutogradScratchWorkspace GpuBufferPool<T> lifecycle
        var ws = AutogradScratchWorkspace.GetOrCreate(8, 16, 32, 2, 2, 8);
        var pool1 = ws.GetOrCreateGpuPool<float>(engine);
        var pool2 = ws.GetOrCreateGpuPool<float>(engine);
        Assert.Same(pool1, pool2);
        var rented = pool1.Rent(64);
        Assert.Equal(expectedKind, rented.BackendKind);
        pool1.Return(rented);
    }

    private static Tensor<float> NaiveMatMulReference(Tensor<float> a, Tensor<float> b, bool transposeA, bool transposeB)
    {
        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int n = transposeB ? b.Shape[0] : b.Shape[1];

        var aSpan = a.AsSpan();
        var bSpan = b.AsSpan();
        var c = new Tensor<float>(m, n);
        var cSpan = c.AsSpan();
        int lda = a.Shape[1];
        int ldb = b.Shape[1];

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double acc = 0.0;
                for (int p = 0; p < k; p++)
                {
                    float va = transposeA ? aSpan[p * lda + i] : aSpan[i * lda + p];
                    float vb = transposeB ? bSpan[j * ldb + p] : bSpan[p * ldb + j];
                    acc += (double)va * vb;
                }
                cSpan[i * n + j] = (float)acc;
            }
        }
        return c;
    }

    private static Tensor<float> NaiveAttentionReference(Tensor<float> q, Tensor<float> k, Tensor<float> v, Tensor<float>? mask, bool isCausal)
    {
        int rank = q.Rank;
        int batch = rank >= 3 ? q.Shape[0] : 1;
        int headsQ = rank == 4 ? q.Shape[1] : 1;
        int headsKv = rank == 4 ? k.Shape[1] : 1;
        int seqQ = q.Shape[rank - 2];
        int seqK = k.Shape[rank - 2];
        int headDimK = q.Shape[rank - 1];
        int headDimV = v.Shape[rank - 1];
        int headRatio = headsQ / headsKv;
        double scale = 1.0 / Math.Sqrt(Math.Max(1, headDimK));

        var outDims = new int[rank];
        q.Shape.CopyTo(outDims);
        outDims[rank - 1] = headDimV;
        var output = new Tensor<float>(outDims);

        var qS = q.AsSpan();
        var kS = k.AsSpan();
        var vS = v.AsSpan();
        var oS = output.AsSpan();
        var mS = mask != null ? mask.AsSpan() : ReadOnlySpan<float>.Empty;

        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < headsQ; h++)
            {
                int hKv = h / headRatio;
                int qHeadOff = ((b * headsQ + h) * seqQ) * headDimK;
                int kHeadOff = ((b * headsKv + hKv) * seqK) * headDimK;
                int vHeadOff = ((b * headsKv + hKv) * seqK) * headDimV;
                int oHeadOff = ((b * headsQ + h) * seqQ) * headDimV;

                for (int r = 0; r < seqQ; r++)
                {
                    var scores = new double[seqK];
                    double rowMax = double.NegativeInfinity;
                    int causalLimit = isCausal ? Math.Min(seqK, r + 1) : seqK;

                    for (int c = 0; c < seqK; c++)
                    {
                        if (isCausal && c >= causalLimit)
                        {
                            scores[c] = double.NegativeInfinity;
                            continue;
                        }

                        double dot = 0.0;
                        int qRowOff = qHeadOff + r * headDimK;
                        int kRowOff = kHeadOff + c * headDimK;
                        for (int d = 0; d < headDimK; d++)
                        {
                            dot += (double)qS[qRowOff + d] * kS[kRowOff + d];
                        }
                        double s = dot * scale;
                        if (mask != null)
                        {
                            int bOff = mask.Rank == 4 && mask.Shape[0] > 1 ? b : 0;
                            int hOff = mask.Rank == 4 && mask.Shape[1] > 1 ? h : 0;
                            int mIdx = mask.Rank switch
                            {
                                2 => r * seqK + c,
                                3 => (bOff * seqQ + r) * seqK + c,
                                _ => (((bOff * mask.Shape[1] + hOff) * seqQ) + r) * seqK + c
                            };
                            s += mS[mIdx];
                        }
                        scores[c] = s;
                        if (s > rowMax) rowMax = s;
                    }

                    double rowSum = 0.0;
                    for (int c = 0; c < seqK; c++)
                    {
                        double w = double.IsNegativeInfinity(scores[c]) ? 0.0 : Math.Exp(scores[c] - rowMax);
                        scores[c] = w;
                        rowSum += w;
                    }

                    int oRowOff = oHeadOff + r * headDimV;
                    if (rowSum <= 0.0)
                    {
                        for (int d = 0; d < headDimV; d++) oS[oRowOff + d] = 0.0f;
                    }
                    else
                    {
                        double invSum = 1.0 / rowSum;
                        for (int d = 0; d < headDimV; d++)
                        {
                            double acc = 0.0;
                            for (int c = 0; c < seqK; c++)
                            {
                                acc += scores[c] * vS[vHeadOff + c * headDimV + d];
                            }
                            oS[oRowOff + d] = (float)(acc * invSum);
                        }
                    }
                }
            }
        }

        return output;
    }

    private static void AssertTensorClose(Tensor<float> expected, Tensor<float> actual, float tol, string label)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        using var expC = (expected.IsContiguous && expected.ElementOffset == 0) ? null : expected.Contiguous();
        using var actC = (actual.IsContiguous && actual.ElementOffset == 0) ? null : actual.Contiguous();
        var eSpan = (expC ?? expected).AsSpan();
        var aSpan = (actC ?? actual).AsSpan();
        float maxDiff = 0.0f;
        int worstIdx = -1;
        for (int i = 0; i < eSpan.Length; i++)
        {
            Assert.False(float.IsNaN(aSpan[i]) || float.IsInfinity(aSpan[i]), $"{label}: non-finite value at {i}: {aSpan[i]}");
            float diff = MathF.Abs(eSpan[i] - aSpan[i]);
            if (diff > maxDiff)
            {
                maxDiff = diff;
                worstIdx = i;
            }
        }
        if (maxDiff > tol)
        {
            Assert.Fail($"{label}: maxDiff={maxDiff:G6} > tol={tol:G6} at index {worstIdx} (exp={eSpan[worstIdx]}, act={aSpan[worstIdx]})");
        }
    }

    private static void AssertAllFinite(Tensor<float> tensor, string label)
    {
        var span = tensor.AsSpan();
        for (int i = 0; i < span.Length; i++)
        {
            Assert.False(float.IsNaN(span[i]) || float.IsInfinity(span[i]), $"{label}[{i}] is not finite: {span[i]}");
        }
    }

    #endregion
}
