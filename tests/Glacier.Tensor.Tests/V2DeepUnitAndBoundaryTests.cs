using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Tensor.Tests;

public unsafe sealed class V2DeepUnitAndBoundaryTests
{
    [Fact]
    public void HalfAndBFloat16_PrecisionRounding_SpecialValues_And_SteAutograd_WorkCorrectly()
    {
        // 1. BFloat16 IEEE/Google Brain 16-bit special values & round-to-nearest-even
        Assert.True(BFloat16.IsNaN(BFloat16.NaN));
        Assert.True(BFloat16.IsInfinity(BFloat16.PositiveInfinity));
        Assert.True(BFloat16.IsInfinity(BFloat16.NegativeInfinity));
        Assert.False(BFloat16.IsFinite(BFloat16.PositiveInfinity));
        Assert.True(BFloat16.IsFinite(BFloat16.One));
        Assert.Equal(1.0f, BFloat16.One.ToSingle());
        Assert.Equal(-1.0f, (-BFloat16.One).ToSingle());

        // Tie-to-even test:
        // 0x3F808000 is halfway between 0x3F80 (even) and 0x3F81 (odd) -> rounds to 0x3F80
        // 0x3F818000 is halfway between 0x3F81 (odd) and 0x3F82 (even) -> rounds to 0x3F82
        float tieEvenLow = BitConverter.UInt32BitsToSingle(0x3F808000u);
        float tieOddLow = BitConverter.UInt32BitsToSingle(0x3F818000u);
        Assert.Equal((ushort)0x3F80, BFloat16.FromSingle(tieEvenLow).RawBits);
        Assert.Equal((ushort)0x3F82, BFloat16.FromSingle(tieOddLow).RawBits);

        // NaN preservation through FromSingle
        Assert.True(BFloat16.IsNaN(BFloat16.FromSingle(float.NaN)));

        // Arithmetic operators
        var a = BFloat16.FromSingle(1.5f);
        var b = BFloat16.FromSingle(2.5f);
        Assert.Equal(4.0f, (a + b).ToSingle());
        Assert.Equal(-1.0f, (a - b).ToSingle());
        Assert.Equal(3.75f, (a * b).ToSingle());
        Assert.Equal(0.6f, (a / b).ToSingle(), 2);

        // 2. Half & BFloat16 tensor round-trip + QuantizePrecision straight-through autograd
        using var x = Tensor<float>.FromArray([0.125f, -1.5f, 3.25f, 0.0f], 2, 2);
        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            using var qHalf = x.QuantizePrecision(AmpDType.Float16);
            using var qBf16 = x.QuantizePrecision(AmpDType.BFloat16);
            using var sum = TensorOps.Add(qHalf, qBf16);
            using var loss = TensorOps.Sum(sum);
            tape.Backward(loss);
        }
        Assert.NotNull(x.Grad);
        Assert.All(x.Grad!.AsSpan().ToArray(), g => Assert.Equal(2.0f, g, 5));

        // 3. Half / BFloat16 GEMM accuracy & GradScaler overflow step-skipping
        using var mA = TensorFloatExtensions.RandomUniform([16, 20], -0.8f, 0.8f, seed: 31);
        using var mB = TensorFloatExtensions.RandomUniform([20, 12], -0.8f, 0.8f, seed: 32);
        using var cRef = new Tensor<float>(16, 12);
        GemmKernels.MatMul(mA, mB, cRef);

        using var aHalf = mA.ToHalf();
        using var bHalf = mB.ToHalf();
        using var cHalfF32 = new Tensor<float>(16, 12);
        GemmKernels.MatMul(aHalf, bHalf, cHalfF32);
        AssertTensorClose(cRef, cHalfF32, 3e-2f, "Half->Float32 GEMM");

        using var aBf = mA.ToBFloat16();
        using var bBf = mB.ToBFloat16();
        using var cBfF32 = new Tensor<float>(16, 12);
        GemmKernels.MatMul(aBf, bBf, cBfF32);
        AssertTensorClose(cRef, cBfF32, 8e-2f, "BFloat16->Float32 GEMM");

        // GradScaler backs off and skips optimizer step when gradient overflows to Infinity
        using var lin = new Linear(4, 2, seed: 44);
        using var opt = new SGD(lin.Parameters, lr: 0.1f);
        var scaler = new GradScaler(initScale: 1024.0f, growthFactor: 2.0f, backoffFactor: 0.5f, growthInterval: 2);
        float w0Before = lin.Weight.AsSpan()[0];

        using (var tape = new AutogradTape())
        {
            lin.ZeroGrad();
            using var inp = TensorFloatExtensions.Ones(2, 4);
            using var outT = lin.Forward(inp);
            using var loss = TensorOps.Sum(outT);
            using var scaled = scaler.Scale(loss);
            tape.Backward(scaled);
        }
        // Inject overflow gradient into parameter, then unscale + step
        lin.Weight.Grad!.AsSpan()[0] = float.PositiveInfinity;
        Assert.False(scaler.Unscale(lin));
        bool ok = scaler.Step(opt);
        Assert.False(ok);
        Assert.True(scaler.FoundInf);
        scaler.Update();
        Assert.Equal(512.0f, scaler.ScaleFactor);
        Assert.Equal(w0Before, lin.Weight.AsSpan()[0]);
    }

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, true)]
    public void FlashAttentionKernels_Gqa_NonContiguousViews_And_SeqKZero_MatchNaiveReference(
        bool isCausal, bool useMask, bool nonContiguousViews)
    {
        // GQA: 6 Q heads, 2 KV heads, non-tile-aligned seqQ=35, seqK=71, headDimK=21, headDimV=17
        const int batch = 2;
        const int headsQ = 6;
        const int headsKv = 2;
        const int seqQ = 35;
        const int seqK = 71;
        const int headDimK = 21;
        const int headDimV = 17;

        using var qFull = TensorFloatExtensions.RandomUniform(
            nonContiguousViews ? [batch, headsQ, seqQ + 4, headDimK] : [batch, headsQ, seqQ, headDimK],
            -0.9f, 0.9f, seed: 501);
        using var kFull = TensorFloatExtensions.RandomUniform(
            nonContiguousViews ? [batch, headsKv, seqK + 3, headDimK] : [batch, headsKv, seqK, headDimK],
            -0.9f, 0.9f, seed: 502);
        using var vFull = TensorFloatExtensions.RandomUniform(
            nonContiguousViews ? [batch, headsKv, seqK + 3, headDimV] : [batch, headsKv, seqK, headDimV],
            -0.9f, 0.9f, seed: 503);

        using var q = nonContiguousViews ? qFull.Slice(2, 2, seqQ) : qFull.Contiguous();
        using var k = nonContiguousViews ? kFull.Slice(2, 1, seqK) : kFull.Contiguous();
        using var v = nonContiguousViews ? vFull.Slice(2, 1, seqK) : vFull.Contiguous();
        using var mask = useMask ? TensorFloatExtensions.RandomUniform([batch, 1, seqQ, seqK], -0.4f, 0.4f, seed: 504) : null;

        using var output = new Tensor<float>(batch, headsQ, seqQ, headDimV);
        using var lse = new Tensor<float>(batch, headsQ, seqQ);
        FlashAttentionKernels.Forward(q, k, v, output, mask, isCausal, scale: 0.25f, logSumExpOut: lse, target: GpuTarget.Cpu);

        using var expected = NaiveAttentionReference(q, k, v, mask, isCausal, scale: 0.25f);
        AssertTensorClose(expected, output, 1e-4f, $"FlashAttention causal={isCausal} mask={useMask} nonContig={nonContiguousViews}");

        // Boundary case: seqK == 0 zeroes output and fills LSE with -Infinity
        using var qEmptyK = TensorFloatExtensions.RandomUniform([1, 2, 4, 8], -1f, 1f, seed: 505);
        using var kZero = new Tensor<float>(1, 2, 0, 8);
        using var vZero = new Tensor<float>(1, 2, 0, 8);
        using var oZero = TensorFloatExtensions.Ones(1, 2, 4, 8);
        using var lseZero = new Tensor<float>(1, 2, 4);
        FlashAttentionKernels.Forward(qEmptyK, kZero, vZero, oZero, logSumExpOut: lseZero, target: GpuTarget.Cpu);
        Assert.All(oZero.AsSpan().ToArray(), val => Assert.Equal(0.0f, val));
        Assert.All(lseZero.AsSpan().ToArray(), val => Assert.True(float.IsNegativeInfinity(val)));
    }

    [Fact]
    public void CheckpointScope_MultiInputVariadic_NoTapeFallback_And_GradParity_MatchStandardAutograd()
    {
        // 1. Compare 3-input variadic CheckpointScope.Run vs standard AutogradTape
        using var aFull = TensorFloatExtensions.RandomUniform([3, 6], -0.8f, 0.8f, seed: 610);
        using var bFull = TensorFloatExtensions.RandomUniform([3, 6], -0.8f, 0.8f, seed: 611);
        using var cFull = TensorFloatExtensions.RandomUniform([6, 4], -0.8f, 0.8f, seed: 612);
        using var aCkpt = aFull.Clone();
        using var bCkpt = bFull.Clone();
        using var cCkpt = cFull.Clone();

        using var wOut = TensorFloatExtensions.RandomUniform([3, 4], -1f, 1f, seed: 613);

        var transients = new List<Tensor<float>>();
        Tensor<float> BlockFn(IReadOnlyList<Tensor<float>> ins)
        {
            var sum = TensorOps.Add(ins[0], ins[1]);
            var act = TensorOps.GELU(sum);
            transients.Add(sum);
            transients.Add(act);
            return TensorOps.MatMul(act, ins[2]);
        }

        try
        {
            using (var tapeFull = new AutogradTape())
            {
                tapeFull.Watch(aFull);
                tapeFull.Watch(bFull);
                tapeFull.Watch(cFull);
                using var yFull = BlockFn([aFull, bFull, cFull]);
                using var weighted = TensorOps.Multiply(yFull, wOut);
                tapeFull.Backward(weighted);
            }

            using (var tapeCkpt = new AutogradTape())
            {
                tapeCkpt.Watch(aCkpt);
                tapeCkpt.Watch(bCkpt);
                tapeCkpt.Watch(cCkpt);
                using var yCkpt = CheckpointScope.Run(BlockFn, aCkpt, bCkpt, cCkpt);
                using var weighted = TensorOps.Multiply(yCkpt, wOut);
                tapeCkpt.Backward(weighted);
            }
        }
        finally
        {
            foreach (var t in transients) t.Dispose();
        }

        Assert.False(CheckpointScope.IsRecomputing);
        AssertTensorClose(aFull.Grad!, aCkpt.Grad!, 1e-4f, "Checkpoint 3-input grad A");
        AssertTensorClose(bFull.Grad!, bCkpt.Grad!, 1e-4f, "Checkpoint 3-input grad B");
        AssertTensorClose(cFull.Grad!, cCkpt.Grad!, 1e-4f, "Checkpoint 3-input grad C");

        // 2. When no AutogradTape is active, CheckpointScope.Run executes directly without errors
        using var direct = CheckpointScope.Run(inp => TensorOps.SiLU(inp), aFull);
        Assert.Equal(aFull.Shape, direct.Shape);
        Assert.False(CheckpointScope.IsRecomputing);
    }

    [Fact]
    public void ZeroCopy_StridedAndBroadcastViews_ShareNativeMemory_And_ReduceGradientsCorrectly()
    {
        // 1. Explicit zero-stride broadcast view shares exact NativeMemoryBlock pointer (0 B data copy)
        using var row = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 1, 4);
        Tensor<float> broadcastView = new(row.MemoryBlock, new Shape8([3, 4]), Strides8.Create(0L, 1L), elementOffset: 0);
        try
        {
            Assert.False(broadcastView.IsContiguous);
            Assert.Equal((nint)row.DataPointer, (nint)broadcastView.DataPointer);
            Assert.Throws<InvalidOperationException>(() => broadcastView.AsSpan());

            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 4; c++)
                {
                    Assert.Equal(row[0, c], broadcastView[r, c]);
                }
            }

            // Mutating underlying memory reflects in every broadcast row immediately
            row[0, 2] = 99.0f;
            Assert.Equal(99.0f, broadcastView[2, 2]);

            // Materializing Contiguous() creates an independent contiguous buffer
            using var materialized = broadcastView.Contiguous();
            Assert.True(materialized.IsContiguous);
            Assert.NotEqual((nint)row.DataPointer, (nint)materialized.DataPointer);
            Assert.Equal(99.0f, materialized[1, 2]);
        }
        finally
        {
            broadcastView.Dispose();
        }

        // 2. Ref-counting invariant: Slice & Transpose remain valid even after parent handle is disposed
        Tensor<float> transposedSlice;
        nint parentPtr;
        using (var parent = Tensor<float>.FromArray([1f, 2f, 3f, 4f, 5f, 6f], 2, 3))
        {
            parentPtr = (nint)parent.MemoryBlock.Pointer;
            using var slice = parent.Slice(1, 1, 2); // [2, 2] => [[2,3],[5,6]]
            Assert.Equal(parentPtr, (nint)slice.MemoryBlock.Pointer);
            transposedSlice = slice.Transpose();
            Assert.Equal(parentPtr, (nint)transposedSlice.MemoryBlock.Pointer);
        }

        using (transposedSlice)
        {
            Assert.False(transposedSlice.MemoryBlock.IsDisposed);
            Assert.Equal(2.0f, transposedSlice[0, 0]);
            Assert.Equal(5.0f, transposedSlice[0, 1]);
            Assert.Equal(3.0f, transposedSlice[1, 0]);
            Assert.Equal(6.0f, transposedSlice[1, 1]);
            Assert.Throws<InvalidOperationException>(() => transposedSlice.AsSpan());
            using var reshaped = transposedSlice.Reshape(4);
            Assert.Equal([2.0f, 5.0f, 3.0f, 6.0f], reshaped.ToArray());
        }

        // 3. Shape broadcasting & autograd gradient reduction across broadcast dims
        Assert.False(TensorOps.TryBroadcastShapes(new Shape8([2, 3]), new Shape8([2, 4]), out _));
        Assert.Equal(new Shape8([2, 3, 4]), TensorOps.BroadcastShapes(new Shape8([2, 1, 4]), new Shape8([3, 1])));

        using var mat = TensorFloatExtensions.Ones(2, 3, 4);
        using var vec = Tensor<float>.FromArray([2f, 3f, 4f, 5f], 1, 4);
        using (var tape = new AutogradTape())
        {
            tape.Watch(mat);
            tape.Watch(vec);
            using var prod = TensorOps.Multiply(mat, vec);
            using var loss = TensorOps.Sum(prod);
            tape.Backward(loss);
        }
        // Each element of vec contributes to 2*3 = 6 rows of mat=1 -> grad == 6
        Assert.All(vec.Grad!.AsSpan().ToArray(), g => Assert.Equal(6.0f, g, 4));
    }

    [Fact]
    public void GpuBufferAndDeviceSync_InvalidArgumentsAndNullGuards_ThrowCleanly()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => GpuBuffer<float>.AllocateCuda(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => GpuBuffer<float>.AllocateHip(-1));
        Assert.Throws<ArgumentNullException>(() => DeviceSync.Synchronize(null!));
        Assert.False(DeviceSync.TrySynchronize(null, out Exception? err));
        Assert.Null(err);
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuBufferAndDeviceSync_AllAvailableHardwareBackends_TransferSliceAndSync()
    {
        var engines = new List<IGpuEngine>();
        try
        {
            if (GpuEngineFactory.TryCreateNvidiaEngine() is { } cuda) engines.Add(cuda);
            if (HipDriver.IsAvailable())
            {
                var hip = new AmdRdnaEngine();
                hip.Initialize();
                engines.Add(hip);
            }
            if (GpuEngineFactory.TryCreateVulkanEngine() is { } vk) engines.Add(vk);
            if (OperatingSystem.IsWindows() && D3D12GemmKernel.IsSupported && GpuEngineFactory.TryCreateD3D12Engine() is { } d3d) engines.Add(d3d);

            float[] src = Enumerable.Range(0, 128).Select(i => i * 0.5f - 10f).ToArray();
            float[] dst = new float[128];

            foreach (IGpuEngine engine in engines)
            {
                using var buf = GpuBuffer<float>.Allocate(engine, src);
                Assert.False(buf.IsDisposed);
                Assert.Equal(128, buf.ElementCount);

                // Partial offset upload + download + DeviceSync
                float[] patch = [100f, 200f, 300f, 400f];
                buf.CopyFromHost(patch, dstElementOffset: 16);
                DeviceSync.WaitForBuffer(buf);
                DeviceSync.Synchronize(engine);
                Assert.True(DeviceSync.TrySynchronize(engine, out Exception? syncErr));
                Assert.Null(syncErr);

                buf.CopyToHost(dst);
                Assert.Equal(src[0], dst[0]);
                Assert.Equal(100f, dst[16]);
                Assert.Equal(400f, dst[19]);
                Assert.Equal(src[127], dst[127]);

                buf.Dispose();
                Assert.True(buf.IsDisposed);
                Assert.Throws<ObjectDisposedException>(() => buf.CopyToHost(dst));
            }
        }
        finally
        {
            foreach (var e in engines) e.Dispose();
        }
    }

    private static Tensor<float> NaiveAttentionReference(
        Tensor<float> q, Tensor<float> k, Tensor<float> v,
        Tensor<float>? mask, bool isCausal, float scale)
    {
        int batch = q.Shape[0];
        int headsQ = q.Shape[1];
        int headsKv = k.Shape[1];
        int seqQ = q.Shape[2];
        int seqK = k.Shape[3];
        int headDimK = q.Shape[3] == seqQ ? q.Shape[3] : q.Shape[3];
        // Read dimensions carefully from rank-4 layout [B, H, S, D]
        seqQ = q.Shape[2];
        seqK = k.Shape[2];
        headDimK = q.Shape[3];
        int headDimV = v.Shape[3];
        int headRatio = headsQ / headsKv;

        var output = new Tensor<float>(batch, headsQ, seqQ, headDimV);
        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < headsQ; h++)
            {
                int hKv = h / headRatio;
                for (int r = 0; r < seqQ; r++)
                {
                    double[] scores = new double[seqK];
                    double rowMax = double.NegativeInfinity;
                    int causalLimit = isCausal ? Math.Min(seqK, r + 1) : seqK;

                    for (int c = 0; c < seqK; c++)
                    {
                        if (isCausal && c >= causalLimit)
                        {
                            scores[c] = double.NegativeInfinity;
                            continue;
                        }
                        double dot = 0;
                        for (int d = 0; d < headDimK; d++)
                        {
                            dot += (double)q[b, h, r, d] * k[b, hKv, c, d];
                        }
                        double s = dot * scale;
                        if (mask is not null)
                        {
                            int bm = mask.Shape[0] > 1 ? b : 0;
                            int hm = mask.Shape[1] > 1 ? h : 0;
                            s += mask[bm, hm, r, c];
                        }
                        scores[c] = s;
                        if (s > rowMax) rowMax = s;
                    }

                    double rowSum = 0;
                    for (int c = 0; c < seqK; c++)
                    {
                        double w = double.IsNegativeInfinity(scores[c]) ? 0.0 : Math.Exp(scores[c] - rowMax);
                        scores[c] = w;
                        rowSum += w;
                    }

                    for (int d = 0; d < headDimV; d++)
                    {
                        double acc = 0;
                        for (int c = 0; c < seqK; c++) acc += scores[c] * v[b, hKv, c, d];
                        output[b, h, r, d] = (float)(acc / rowSum);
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
        for (int i = 0; i < eSpan.Length; i++)
        {
            float diff = MathF.Abs(eSpan[i] - aSpan[i]);
            Assert.True(diff <= tol, $"{label}: mismatch at {i}: expected {eSpan[i]}, got {aSpan[i]} (diff={diff})");
        }
    }
}
