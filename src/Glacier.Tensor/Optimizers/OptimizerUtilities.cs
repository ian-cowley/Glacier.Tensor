using System;
using System.Collections.Generic;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Optimizers;

/// <summary>
/// Training utilities for gradient clipping and learning rate scheduling.
/// </summary>
public static class OptimizerUtilities
{
    /// <summary>
    /// Clips the global L2 norm of parameter gradients in-place to <paramref name="maxNorm"/>.
    /// Returns the total L2 norm prior to clipping.
    /// </summary>
    public static float ClipGradNorm(IEnumerable<Tensor<float>> parameters, float maxNorm, float eps = 1e-6f)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        if (maxNorm <= 0.0f || !float.IsFinite(maxNorm))
            throw new ArgumentOutOfRangeException(nameof(maxNorm), "maxNorm must be finite and positive.");

        var paramList = new List<Tensor<float>>();
        double sumSq = 0.0;

        foreach (var p in parameters)
        {
            if (p?.Grad == null) continue;
            paramList.Add(p);

            using var gradContig = p.Grad.IsContiguous ? null : p.Grad.Contiguous();
            var span = (gradContig ?? p.Grad).AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                double g = span[i];
                sumSq += g * g;
            }
        }

        double totalNorm = Math.Sqrt(sumSq);
        if (totalNorm > maxNorm)
        {
            float clipCoef = (float)(maxNorm / (totalNorm + eps));
            foreach (var p in paramList)
            {
                var grad = p.Grad!;
                if (grad.IsContiguous)
                {
                    var span = grad.AsSpan();
                    for (int i = 0; i < span.Length; i++)
                    {
                        span[i] *= clipCoef;
                    }
                }
                else
                {
                    using var gradContig = grad.Contiguous();
                    var span = gradContig.AsSpan();
                    for (int i = 0; i < span.Length; i++)
                    {
                        span[i] *= clipCoef;
                    }
                    Tensor<float>.CopyElements(gradContig, grad);
                }
            }
        }

        return (float)totalNorm;
    }

    /// <summary>
    /// Computes the cosine-annealed learning rate for <paramref name="epoch"/> in <c>[0, totalEpochs]</c>.
    /// </summary>
    public static float CosineAnnealingLr(float initialLr, int epoch, int totalEpochs, float minLr = 0.0f)
    {
        int denom = Math.Max(1, totalEpochs);
        int clampedEpoch = Math.Clamp(epoch, 0, denom);
        float cosine = MathF.Cos(MathF.PI * clampedEpoch / denom);
        return minLr + 0.5f * (initialLr - minLr) * (1.0f + cosine);
    }
}
