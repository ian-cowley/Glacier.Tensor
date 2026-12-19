using System;
using System.IO;
using System.Runtime.Intrinsics;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Losses;
using Xunit;

namespace Glacier.Tensor.Tests;

public sealed class RemediationSafetyTests
{
    [Fact]
    public void SimdMath_PropagatesNaN_AcrossScalarAndSimd()
    {
        Assert.True(float.IsNaN(SimdMath.FastExpNonPositiveScalar(float.NaN)));
        Assert.True(float.IsNaN(SimdMath.FastExpScalar(float.NaN)));

        if (Vector256.IsHardwareAccelerated)
        {
            var v = Vector256.Create(float.NaN, -1.0f, 0.0f, -100.0f, float.NaN, 1.0f, -0.5f, float.NaN);
            var r1 = SimdMath.FastExpNonPositiveAvx2(v);
            var r2 = SimdMath.FastExpAvx2(v);
            Assert.True(float.IsNaN(r1[0]) && float.IsNaN(r1[4]) && float.IsNaN(r1[7]));
            Assert.True(float.IsNaN(r2[0]) && float.IsNaN(r2[4]) && float.IsNaN(r2[7]));
            Assert.Equal(0.0f, r1[3]);
            Assert.Equal(0.0f, r2[3]);
        }

        if (Vector512.IsHardwareAccelerated)
        {
            var v = Vector512.Create(float.NaN);
            Assert.True(float.IsNaN(SimdMath.FastExpNonPositiveAvx512(v)[0]));
            Assert.True(float.IsNaN(SimdMath.FastExpAvx512(v)[0]));
        }
    }

    [Fact]
    public void FlashAttention_RejectsIncompatibleMaskBroadcastShape()
    {
        using var q = new Tensor<float>(1, 2, 4, 8);
        using var k = new Tensor<float>(1, 2, 4, 8);
        using var v = new Tensor<float>(1, 2, 4, 8);
        using var o = new Tensor<float>(1, 2, 4, 8);
        using var badMask = new Tensor<float>(4, 3); // 3 != seqK(4) and 3 != 1

        Assert.Throws<ArgumentException>(() => FlashAttentionKernels.Forward(q, k, v, o, attnMask: badMask, target: GpuTarget.Cpu));
    }

    [Fact]
    public void ElementwiseKernels_RejectShapeMismatchesAndNegativeEps()
    {
        using var x = new Tensor<float>(2, 4);
        using var wrongOut = new Tensor<float>(2, 3);
        using var okOut = new Tensor<float>(2, 4);
        using var badGamma = new Tensor<float>(3);

        Assert.Throws<ArgumentException>(() => ElementwiseKernels.LayerNorm(x, null, null, wrongOut));
        Assert.Throws<ArgumentException>(() => ElementwiseKernels.LayerNorm(x, badGamma, null, okOut));
        Assert.Throws<ArgumentOutOfRangeException>(() => ElementwiseKernels.LayerNorm(x, null, null, okOut, eps: -1e-5f));
        Assert.Throws<ArgumentException>(() => ElementwiseKernels.RMSNorm(x, badGamma, okOut));
        Assert.Throws<ArgumentOutOfRangeException>(() => ElementwiseKernels.RMSNorm(x, null, okOut, eps: -1e-5f));
        Assert.Throws<ArgumentException>(() => ElementwiseKernels.SoftmaxBackward(wrongOut, okOut, okOut));
    }

    [Fact]
    public void LossFunctions_RejectShortClassIndexTargets()
    {
        using var logits = new Tensor<float>(4, 3);
        using var shortTargets = new Tensor<float>(2);

        Assert.Throws<ArgumentException>(() => LossFunctions.CrossEntropy(logits, shortTargets));
        Assert.Throws<ArgumentException>(() => LossFunctions.CategoricalCrossEntropyLoss(logits, shortTargets));
        Assert.Throws<ArgumentException>(() => LossFunctions.BrierScoreLoss(logits, shortTargets));
    }

    [Fact]
    public void EmbeddedPtx_UsesCuda12CompatibleVersionHeader()
    {
        Assert.Contains(".version 8.0", OzakiFp64GemmKernel.PtxSource);
        Assert.DoesNotContain(".version 9.5", OzakiFp64GemmKernel.PtxSource);
    }
}
