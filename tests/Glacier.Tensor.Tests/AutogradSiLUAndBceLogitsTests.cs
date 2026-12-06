using System;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Tensor.Tests;

public class AutogradSiLUAndBceLogitsTests
{
    [Fact]
    public void Autograd_SiLU_MatchesFiniteDifferences()
    {
        float[] values = [-3.5f, -1.5f, -0.3f, 0.0f, 0.4f, 1.5f, 4.0f, 7.5f];
        const float eps = 1e-3f;

        using var x = Tensor<float>.FromArray(values, values.Length);
        using var tape = new AutogradTape();
        tape.Watch(x);

        using var y = TensorOps.SiLU(x);
        tape.Backward(y, retainGraph: false);

        Assert.NotNull(x.Grad);

        static float ExactSiLU(float v) => v / (1.0f + MathF.Exp(-v));

        for (int i = 0; i < values.Length; i++)
        {
            float v = values[i];
            float expectedY = ExactSiLU(v);
            Assert.True(MathF.Abs(y[i] - expectedY) < 1e-4f,
                $"SiLU forward mismatch at {i} (x={v}): actual={y[i]:F6}, expected={expectedY:F6}");

            float numericalGrad = (ExactSiLU(v + eps) - ExactSiLU(v - eps)) / (2.0f * eps);
            float analyticalGrad = x.Grad[i];

            Assert.True(MathF.Abs(analyticalGrad - numericalGrad) < 1e-3f,
                $"SiLU grad mismatch at {i} (x={v}): analytical={analyticalGrad:F6}, numerical={numericalGrad:F6}");
        }
    }

    [Fact]
    public void Autograd_BinaryCrossEntropyWithLogits_MatchesFiniteDifferencesAndHandlesExtremeLogits()
    {
        float[] logitsArr = [-3.2f, -0.5f, 0.0f, 0.7f, 2.8f, -50.0f, 50.0f];
        float[] targetsArr = [0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f];
        const float eps = 1e-3f;

        using var logits = Tensor<float>.FromArray(logitsArr, logitsArr.Length);
        using var targets = Tensor<float>.FromArray(targetsArr, targetsArr.Length);
        using var tape = new AutogradTape();
        tape.Watch(logits);

        var (lossVal, lossTensor) = LossFunctions.BinaryCrossEntropyWithLogits(logits, targets);
        using (lossTensor)
        {
            Assert.True(float.IsFinite(lossVal));
            tape.Backward(lossTensor, retainGraph: false);
        }

        Assert.NotNull(logits.Grad);

        static float ExactBceLogitsMean(float[] z, float[] y)
        {
            double sum = 0.0;
            for (int i = 0; i < z.Length; i++)
            {
                double zi = z[i];
                sum += Math.Max(zi, 0.0) - zi * y[i] + Math.Log(1.0 + Math.Exp(-Math.Abs(zi)));
            }
            return (float)(sum / z.Length);
        }

        float expectedLoss = ExactBceLogitsMean(logitsArr, targetsArr);
        Assert.True(MathF.Abs(lossVal - expectedLoss) < 1e-5f);

        for (int i = 0; i < logitsArr.Length; i++)
        {
            float orig = logitsArr[i];
            logitsArr[i] = orig + eps;
            float lp = ExactBceLogitsMean(logitsArr, targetsArr);
            logitsArr[i] = orig - eps;
            float lm = ExactBceLogitsMean(logitsArr, targetsArr);
            logitsArr[i] = orig;

            float numericalGrad = (lp - lm) / (2.0f * eps);
            float analyticalGrad = logits.Grad[i];

            Assert.True(float.IsFinite(analyticalGrad));
            Assert.True(MathF.Abs(analyticalGrad - numericalGrad) < 1e-3f,
                $"BCEWithLogits grad mismatch at {i}: analytical={analyticalGrad:F6}, numerical={numericalGrad:F6}");
        }
    }

    [Fact]
    public void Autograd_Dropout_InvertedScalingAndEvalBypass()
    {
        float[] values = new float[64];
        for (int i = 0; i < values.Length; i++) values[i] = 1.5f;

        using var x = Tensor<float>.FromArray(values, 8, 8);
        using var evalOut = TensorOps.Dropout(x, dropProbability: 0.25f, training: false);
        for (int i = 0; i < values.Length; i++)
        {
            Assert.Equal(1.5f, evalOut.AsSpan()[i]);
        }

        var rng = new Random(123);
        float expectedScale = 1.0f / (1.0f - 0.25f);
        for (int iter = 0; iter < 5; iter++)
        {
            x.Grad?.Fill(0.0f);
            using var tape = new AutogradTape();
            tape.Watch(x);

            using var trainOut = TensorOps.Dropout(x, dropProbability: 0.25f, training: true, rng: rng);
            var outSpan = trainOut.AsSpan();
            int zeros = 0;
            for (int i = 0; i < outSpan.Length; i++)
            {
                if (outSpan[i] == 0.0f)
                {
                    zeros++;
                }
                else
                {
                    Assert.True(MathF.Abs(outSpan[i] - 1.5f * expectedScale) < 1e-5f);
                }
            }
            Assert.InRange(zeros, 4, 36);

            tape.Backward(trainOut, retainGraph: false);
            var gradSpan = x.Grad!.AsSpan();
            for (int i = 0; i < gradSpan.Length; i++)
            {
                float expectedGrad = outSpan[i] == 0.0f ? 0.0f : expectedScale;
                Assert.True(MathF.Abs(gradSpan[i] - expectedGrad) < 1e-5f);
            }
        }
    }

    [Fact]
    public void OptimizerUtilities_ClipGradNorm_And_CosineAnnealing()
    {
        using var p1 = Tensor<float>.FromArray([1.0f, 2.0f], 2);
        using var p2 = Tensor<float>.FromArray([3.0f, 4.0f], 2);
        p1.Grad = Tensor<float>.FromArray([3.0f, 0.0f], 2);
        p2.Grad = Tensor<float>.FromArray([0.0f, 4.0f], 2);

        float origNorm = OptimizerUtilities.ClipGradNorm([p1, p2], maxNorm: 2.5f, eps: 0.0f);
        Assert.True(MathF.Abs(origNorm - 5.0f) < 1e-5f);

        float clippedSq = p1.Grad[0] * p1.Grad[0] + p2.Grad[1] * p2.Grad[1];
        Assert.True(MathF.Abs(MathF.Sqrt(clippedSq) - 2.5f) < 1e-5f);

        Assert.True(MathF.Abs(OptimizerUtilities.CosineAnnealingLr(0.003f, 0, 45) - 0.003f) < 1e-6f);
        Assert.True(MathF.Abs(OptimizerUtilities.CosineAnnealingLr(0.003f, 45, 45) - 0.0f) < 1e-6f);
        Assert.True(MathF.Abs(OptimizerUtilities.CosineAnnealingLr(0.004f, 20, 40, minLr: 0.001f) - 0.0025f) < 1e-6f);
    }
}
