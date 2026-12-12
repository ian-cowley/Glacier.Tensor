using System;
using System.Collections.Generic;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

namespace Glacier.Tensor.Autograd;

/// <summary>
/// Dynamic loss scaler for FP16/BF16 mixed-precision training.
/// Scales losses prior to backpropagation, unscales gradients before optimizer updates,
/// skips steps on Inf/NaN overflow, and dynamically adjusts the loss scale factor.
/// </summary>
public sealed class GradScaler
{
    private float _scale;
    private int _growthTracker;
    private bool _unscaledThisStep;

    public float ScaleFactor => _scale;
    public float GrowthFactor { get; }
    public float BackoffFactor { get; }
    public int GrowthInterval { get; }
    public bool Enabled { get; }
    public bool FoundInf { get; private set; }
    public int GrowthTracker => _growthTracker;

    public GradScaler(
        float initScale = 65536.0f,
        float growthFactor = 2.0f,
        float backoffFactor = 0.5f,
        int growthInterval = 2000,
        bool enabled = true)
    {
        if (initScale <= 0f || !float.IsFinite(initScale))
            throw new ArgumentOutOfRangeException(nameof(initScale), "Initial scale must be positive and finite.");
        if (growthFactor <= 1.0f || !float.IsFinite(growthFactor))
            throw new ArgumentOutOfRangeException(nameof(growthFactor), "Growth factor must be > 1.");
        if (backoffFactor <= 0.0f || backoffFactor >= 1.0f || !float.IsFinite(backoffFactor))
            throw new ArgumentOutOfRangeException(nameof(backoffFactor), "Backoff factor must be in (0, 1).");
        if (growthInterval <= 0)
            throw new ArgumentOutOfRangeException(nameof(growthInterval), "Growth interval must be positive.");

        _scale = initScale;
        GrowthFactor = growthFactor;
        BackoffFactor = backoffFactor;
        GrowthInterval = growthInterval;
        Enabled = enabled;
    }

    public Tensor<float> Scale(Tensor<float> loss)
    {
        ArgumentNullException.ThrowIfNull(loss);
        if (!Enabled)
        {
            return TensorOps.Scale(loss, 1.0f);
        }
        return TensorOps.Scale(loss, _scale);
    }

    public float Scale(float loss) => Enabled ? loss * _scale : loss;

    public bool Unscale(ILayer model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return Unscale(model.Parameters);
    }

    /// <summary>
    /// Unscales parameter gradients in-place by <c>1 / ScaleFactor</c> and detects any Inf/NaN overflow.
    /// Returns <c>true</c> if all gradients are finite; <c>false</c> if overflow was detected.
    /// </summary>
    public bool Unscale(IEnumerable<Tensor<float>> parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        _unscaledThisStep = true;
        FoundInf = false;

        if (!Enabled)
        {
            return true;
        }

        float invScale = 1.0f / _scale;
        foreach (var param in parameters)
        {
            var grad = param.Grad;
            if (grad == null || grad.ElementCount == 0) continue;

            if (grad.IsContiguous)
            {
                var span = grad.AsSpan();
                for (int i = 0; i < span.Length; i++)
                {
                    float g = span[i] * invScale;
                    if (!float.IsFinite(g))
                    {
                        FoundInf = true;
                    }
                    span[i] = g;
                }
            }
            else
            {
                using var contig = grad.Contiguous();
                var span = contig.AsSpan();
                for (int i = 0; i < span.Length; i++)
                {
                    float g = span[i] * invScale;
                    if (!float.IsFinite(g))
                    {
                        FoundInf = true;
                    }
                    span[i] = g;
                }
                Tensor<float>.CopyElements(contig, grad);
            }
        }

        return !FoundInf;
    }

    /// <summary>
    /// Executes <paramref name="optimizer"/>.<see cref="IOptimizer.Step"/> only when no Inf/NaN gradients were detected.
    /// Returns <c>true</c> if the step ran; <c>false</c> if skipped due to overflow.
    /// </summary>
    public bool Step(IOptimizer optimizer, IEnumerable<Tensor<float>>? parameters = null)
    {
        ArgumentNullException.ThrowIfNull(optimizer);

        if (Enabled && !_unscaledThisStep && parameters != null)
        {
            Unscale(parameters);
        }

        if (Enabled && FoundInf)
        {
            return false;
        }

        optimizer.Step();
        return true;
    }

    /// <summary>
    /// Updates the dynamic loss scale factor based on whether overflow occurred during this step.
    /// </summary>
    public void Update()
    {
        if (Enabled)
        {
            if (FoundInf)
            {
                _scale = MathF.Max(1.0f, _scale * BackoffFactor);
                _growthTracker = 0;
            }
            else
            {
                _growthTracker++;
                if (_growthTracker >= GrowthInterval)
                {
                    float next = _scale * GrowthFactor;
                    if (float.IsFinite(next))
                    {
                        _scale = next;
                    }
                    _growthTracker = 0;
                }
            }
        }

        FoundInf = false;
        _unscaledThisStep = false;
    }
}
