using System;
using Glacier.Tensor.Core;
using Xunit;

namespace Glacier.Tensor.Tests;

internal static class FiniteDiffHelper
{
    public static float WeightedSum(Tensor<float> output, float[] weights)
    {
        using var contig = (output.IsContiguous && output.ElementOffset == 0) ? null : output.Contiguous();
        var span = (contig ?? output).AsSpan();
        Assert.Equal(weights.Length, span.Length);
        double acc = 0.0;
        for (int i = 0; i < span.Length; i++)
        {
            acc += span[i] * weights[i];
        }
        return (float)acc;
    }

    public static float[] DeterministicWeights(int length, int seed = 17)
    {
        var rng = new Random(seed);
        var w = new float[length];
        for (int i = 0; i < length; i++)
        {
            w[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }
        return w;
    }

    public static void AssertGradMatchesFiniteDiff(
        Tensor<float> target,
        Func<float> evalWeightedLoss,
        float eps = 1e-3f,
        float absTol = 5e-3f,
        float relTol = 2e-2f,
        string label = "param")
    {
        Assert.NotNull(target.Grad);
        using var gradContig = (target.Grad!.IsContiguous && target.Grad.ElementOffset == 0) ? null : target.Grad.Contiguous();
        var anaSpan = (gradContig ?? target.Grad).AsSpan();
        var dataSpan = target.AsSpan();
        Assert.Equal(dataSpan.Length, anaSpan.Length);

        for (int i = 0; i < dataSpan.Length; i++)
        {
            float orig = dataSpan[i];

            dataSpan[i] = orig + eps;
            float lPlus = evalWeightedLoss();

            dataSpan[i] = orig - eps;
            float lMinus = evalWeightedLoss();

            dataSpan[i] = orig;

            float numGrad = (lPlus - lMinus) / (2.0f * eps);
            float anaGrad = anaSpan[i];
            float diff = MathF.Abs(anaGrad - numGrad);
            float tol = MathF.Max(absTol, relTol * MathF.Max(MathF.Abs(anaGrad), MathF.Abs(numGrad)));

            Assert.True(diff <= tol,
                $"{label}[{i}] gradient mismatch: analytical={anaGrad:F6}, numerical={numGrad:F6}, diff={diff:F6}, tol={tol:F6}");
        }
    }
}
