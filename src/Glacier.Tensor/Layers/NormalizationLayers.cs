using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers;

internal sealed record BatchNormTapeContext(
    Tensor<float> SavedMean,
    Tensor<float> SavedInvStd,
    bool WasTraining);

internal sealed record GroupNormTapeContext(
    Tensor<float> SavedMean,
    Tensor<float> SavedInvStd,
    int NumGroups);

internal static unsafe class BatchNormCore
{
    internal static Tensor<float> Forward(
        AutogradOp op,
        Tensor<float> input,
        Tensor<float>? weight,
        Tensor<float>? bias,
        Tensor<float>? runningMean,
        Tensor<float>? runningVar,
        float eps,
        float momentum,
        bool training,
        bool trackRunningStats,
        ref long numBatchesTracked)
    {
        int batch = input.Shape[0];
        int channels = input.Shape[1];
        int spatial = checked((int)(input.ElementCount / ((long)batch * channels)));
        int m = batch * spatial;

        var output = new Tensor<float>(input.Shape);
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var inSrc = inContig ?? input;

        var savedMean = new Tensor<float>(channels);
        var savedInvStd = new Tensor<float>(channels);

        float* pIn = inSrc.DataPointer;
        float* pOut = output.DataPointer;
        float* pW = weight != null ? weight.DataPointer : null;
        float* pB = bias != null ? bias.DataPointer : null;
        float* pMean = savedMean.DataPointer;
        float* pInvStd = savedInvStd.DataPointer;

        if (training || !trackRunningStats || runningMean == null || runningVar == null)
        {
            if (m == 0)
                throw new ArgumentException("BatchNorm requires at least one element per channel in training mode.");

            for (int c = 0; c < channels; c++)
            {
                double sum = 0.0;
                for (int n = 0; n < batch; n++)
                {
                    float* ptr = pIn + ((long)n * channels + c) * spatial;
                    for (int s = 0; s < spatial; s++) sum += ptr[s];
                }
                double mean = sum / m;

                double sq = 0.0;
                for (int n = 0; n < batch; n++)
                {
                    float* ptr = pIn + ((long)n * channels + c) * spatial;
                    for (int s = 0; s < spatial; s++)
                    {
                        double d = ptr[s] - mean;
                        sq += d * d;
                    }
                }
                double var = sq / m;
                float invStd = 1.0f / MathF.Sqrt((float)var + eps);
                pMean[c] = (float)mean;
                pInvStd[c] = invStd;

                bool updateStats = training && trackRunningStats && runningMean != null && runningVar != null && !CheckpointScope.IsRecomputing;
                if (updateStats)
                {
                    double unbiasedVar = m > 1 ? (sq / (m - 1)) : var;
                    runningMean!.AsSpan()[c] = (1.0f - momentum) * runningMean.AsSpan()[c] + momentum * (float)mean;
                    runningVar!.AsSpan()[c] = (1.0f - momentum) * runningVar.AsSpan()[c] + momentum * (float)unbiasedVar;
                }
            }

            if (training && trackRunningStats && !CheckpointScope.IsRecomputing)
            {
                numBatchesTracked++;
            }
        }
        else
        {
            var rmSpan = runningMean.AsSpan();
            var rvSpan = runningVar.AsSpan();
            for (int c = 0; c < channels; c++)
            {
                pMean[c] = rmSpan[c];
                pInvStd[c] = 1.0f / MathF.Sqrt(rvSpan[c] + eps);
            }
        }

        for (int n = 0; n < batch; n++)
        {
            for (int c = 0; c < channels; c++)
            {
                float mean = pMean[c];
                float invStd = pInvStd[c];
                float gamma = pW != null ? pW[c] : 1.0f;
                float beta = pB != null ? pB[c] : 0.0f;
                long baseOff = ((long)n * channels + c) * spatial;
                float* src = pIn + baseOff;
                float* dst = pOut + baseOff;

                for (int s = 0; s < spatial; s++)
                {
                    dst[s] = gamma * (src[s] - mean) * invStd + beta;
                }
            }
        }

        bool needsGrad = input.RequiresGrad || (weight?.RequiresGrad == true) || (bias?.RequiresGrad == true);
        output.RequiresGrad = needsGrad;

        if (needsGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.TrackOwned(savedMean);
            tape.TrackOwned(savedInvStd);
            tape.Record(new TapeEntry(op, output, input, weight, eps, bias,
                0, 0, 0, new BatchNormTapeContext(savedMean, savedInvStd, training || !trackRunningStats)));
        }
        else
        {
            savedMean.Dispose();
            savedInvStd.Dispose();
        }

        return output;
    }

    internal static void Backward(
        Tensor<float> dY,
        Tensor<float> input,
        Tensor<float>? weight,
        BatchNormTapeContext ctx,
        Tensor<float>? dInput,
        Tensor<float>? dWeight,
        Tensor<float>? dBias)
    {
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var dySrc = dyContig ?? dY;
        var inSrc = inContig ?? input;

        int batch = inSrc.Shape[0];
        int channels = inSrc.Shape[1];
        int spatial = checked((int)(inSrc.ElementCount / ((long)batch * channels)));
        int m = batch * spatial;

        if (dWeight != null) dWeight.Fill(0.0f);
        if (dBias != null) dBias.Fill(0.0f);
        if (m == 0) return;

        float* pDy = dySrc.DataPointer;
        float* pIn = inSrc.DataPointer;
        float* pW = weight != null ? weight.DataPointer : null;
        float* pMean = ctx.SavedMean.DataPointer;
        float* pInvStd = ctx.SavedInvStd.DataPointer;
        float* pDx = dInput != null ? dInput.DataPointer : null;
        float* pDw = dWeight != null ? dWeight.DataPointer : null;
        float* pDb = dBias != null ? dBias.DataPointer : null;

        for (int c = 0; c < channels; c++)
        {
            float mean = pMean[c];
            float invStd = pInvStd[c];
            float gamma = pW != null ? pW[c] : 1.0f;

            double sumDy = 0.0;
            double sumDyXHat = 0.0;

            for (int n = 0; n < batch; n++)
            {
                long off = ((long)n * channels + c) * spatial;
                float* dyPtr = pDy + off;
                float* inPtr = pIn + off;
                for (int s = 0; s < spatial; s++)
                {
                    float dy = dyPtr[s];
                    float xHat = (inPtr[s] - mean) * invStd;
                    sumDy += dy;
                    sumDyXHat += dy * xHat;
                }
            }

            if (pDb != null) pDb[c] = (float)sumDy;
            if (pDw != null) pDw[c] = (float)sumDyXHat;

            if (pDx != null)
            {
                if (ctx.WasTraining)
                {
                    float scale = gamma * invStd / m;
                    for (int n = 0; n < batch; n++)
                    {
                        long off = ((long)n * channels + c) * spatial;
                        float* dyPtr = pDy + off;
                        float* inPtr = pIn + off;
                        float* dxPtr = pDx + off;
                        for (int s = 0; s < spatial; s++)
                        {
                            float xHat = (inPtr[s] - mean) * invStd;
                            dxPtr[s] = (float)(scale * (m * dyPtr[s] - sumDy - xHat * sumDyXHat));
                        }
                    }
                }
                else
                {
                    float scale = gamma * invStd;
                    for (int n = 0; n < batch; n++)
                    {
                        long off = ((long)n * channels + c) * spatial;
                        float* dyPtr = pDy + off;
                        float* dxPtr = pDx + off;
                        for (int s = 0; s < spatial; s++)
                        {
                            dxPtr[s] = dyPtr[s] * scale;
                        }
                    }
                }
            }
        }
    }
}

/// <summary>
/// 1D Batch Normalization over [N, C] or [N, C, L] tensors with train/eval mode and running statistics.
/// </summary>
public sealed class BatchNorm1D : ILayer
{
    private readonly Tensor<float>? _weight;
    private readonly Tensor<float>? _bias;
    private readonly Tensor<float>? _runningMean;
    private readonly Tensor<float>? _runningVar;
    private readonly List<Tensor<float>> _parameters = new(2);
    private readonly List<Tensor<float>> _gradients = new(2);
    private long _numBatchesTracked;
    private bool _disposed;

    public int NumFeatures { get; }
    public float Eps { get; }
    public float Momentum { get; }
    public bool Affine { get; }
    public bool TrackRunningStats { get; }
    public bool Training { get; set; } = true;
    public long NumBatchesTracked => _numBatchesTracked;

    public Tensor<float>? Weight => _weight;
    public Tensor<float>? Bias => _bias;
    public Tensor<float>? Gamma => _weight;
    public Tensor<float>? Beta => _bias;
    public Tensor<float>? RunningMean => _runningMean;
    public Tensor<float>? RunningVar => _runningVar;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public BatchNorm1D(
        int numFeatures,
        float eps = 1e-5f,
        float momentum = 0.1f,
        bool affine = true,
        bool trackRunningStats = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numFeatures);
        NumFeatures = numFeatures;
        Eps = eps;
        Momentum = momentum;
        Affine = affine;
        TrackRunningStats = trackRunningStats;

        if (affine)
        {
            _weight = TensorFloatExtensions.Ones(numFeatures);
            _bias = Tensor<float>.Zeros(numFeatures);
            _weight.RequiresGrad = true;
            _bias.RequiresGrad = true;
            _weight.Grad = Tensor<float>.Zeros(numFeatures);
            _bias.Grad = Tensor<float>.Zeros(numFeatures);
            _parameters.Add(_weight);
            _parameters.Add(_bias);
            _gradients.Add(_weight.Grad);
            _gradients.Add(_bias.Grad);
        }

        if (trackRunningStats)
        {
            _runningMean = Tensor<float>.Zeros(numFeatures);
            _runningVar = TensorFloatExtensions.Ones(numFeatures);
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank is not (2 or 3))
            throw new ArgumentException($"BatchNorm1D expects 2D [N, C] or 3D [N, C, L] input, got rank {input.Rank}.");
        if (input.Shape[1] != NumFeatures)
            throw new ArgumentException($"BatchNorm1D expected {NumFeatures} features, got {input.Shape[1]}.");

        return BatchNormCore.Forward(
            AutogradOp.BatchNorm1D,
            input,
            _weight,
            _bias,
            _runningMean,
            _runningVar,
            Eps,
            Momentum,
            Training,
            TrackRunningStats,
            ref _numBatchesTracked);
    }

    public void ZeroGrad()
    {
        _weight?.Grad?.Fill(0.0f);
        _bias?.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight?.Dispose();
            _bias?.Dispose();
            _runningMean?.Dispose();
            _runningVar?.Dispose();
        }
    }
}

/// <summary>
/// 2D Batch Normalization over [N, C, H, W] tensors with train/eval mode and running statistics.
/// </summary>
public sealed class BatchNorm2D : ILayer
{
    private readonly Tensor<float>? _weight;
    private readonly Tensor<float>? _bias;
    private readonly Tensor<float>? _runningMean;
    private readonly Tensor<float>? _runningVar;
    private readonly List<Tensor<float>> _parameters = new(2);
    private readonly List<Tensor<float>> _gradients = new(2);
    private long _numBatchesTracked;
    private bool _disposed;

    public int NumFeatures { get; }
    public float Eps { get; }
    public float Momentum { get; }
    public bool Affine { get; }
    public bool TrackRunningStats { get; }
    public bool Training { get; set; } = true;
    public long NumBatchesTracked => _numBatchesTracked;

    public Tensor<float>? Weight => _weight;
    public Tensor<float>? Bias => _bias;
    public Tensor<float>? Gamma => _weight;
    public Tensor<float>? Beta => _bias;
    public Tensor<float>? RunningMean => _runningMean;
    public Tensor<float>? RunningVar => _runningVar;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public BatchNorm2D(
        int numFeatures,
        float eps = 1e-5f,
        float momentum = 0.1f,
        bool affine = true,
        bool trackRunningStats = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numFeatures);
        NumFeatures = numFeatures;
        Eps = eps;
        Momentum = momentum;
        Affine = affine;
        TrackRunningStats = trackRunningStats;

        if (affine)
        {
            _weight = TensorFloatExtensions.Ones(numFeatures);
            _bias = Tensor<float>.Zeros(numFeatures);
            _weight.RequiresGrad = true;
            _bias.RequiresGrad = true;
            _weight.Grad = Tensor<float>.Zeros(numFeatures);
            _bias.Grad = Tensor<float>.Zeros(numFeatures);
            _parameters.Add(_weight);
            _parameters.Add(_bias);
            _gradients.Add(_weight.Grad);
            _gradients.Add(_bias.Grad);
        }

        if (trackRunningStats)
        {
            _runningMean = Tensor<float>.Zeros(numFeatures);
            _runningVar = TensorFloatExtensions.Ones(numFeatures);
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank != 4)
            throw new ArgumentException($"BatchNorm2D expects 4D [N, C, H, W] input, got rank {input.Rank}.");
        if (input.Shape[1] != NumFeatures)
            throw new ArgumentException($"BatchNorm2D expected {NumFeatures} channels, got {input.Shape[1]}.");

        return BatchNormCore.Forward(
            AutogradOp.BatchNorm2D,
            input,
            _weight,
            _bias,
            _runningMean,
            _runningVar,
            Eps,
            Momentum,
            Training,
            TrackRunningStats,
            ref _numBatchesTracked);
    }

    public void ZeroGrad()
    {
        _weight?.Grad?.Fill(0.0f);
        _bias?.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight?.Dispose();
            _bias?.Dispose();
            _runningMean?.Dispose();
            _runningVar?.Dispose();
        }
    }
}

/// <summary>
/// Group Normalization across [N, C, ...] inputs splitting channels into <see cref="NumGroups"/> groups.
/// </summary>
public sealed unsafe class GroupNorm : ILayer
{
    private readonly Tensor<float>? _weight;
    private readonly Tensor<float>? _bias;
    private readonly List<Tensor<float>> _parameters = new(2);
    private readonly List<Tensor<float>> _gradients = new(2);
    private bool _disposed;

    public int NumGroups { get; }
    public int NumChannels { get; }
    public float Eps { get; }
    public bool Affine { get; }

    public Tensor<float>? Weight => _weight;
    public Tensor<float>? Bias => _bias;
    public Tensor<float>? Gamma => _weight;
    public Tensor<float>? Beta => _bias;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public GroupNorm(int numGroups, int numChannels, float eps = 1e-5f, bool affine = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numGroups);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numChannels);
        if (numChannels % numGroups != 0)
            throw new ArgumentException($"numChannels ({numChannels}) must be divisible by numGroups ({numGroups}).");

        NumGroups = numGroups;
        NumChannels = numChannels;
        Eps = eps;
        Affine = affine;

        if (affine)
        {
            _weight = TensorFloatExtensions.Ones(numChannels);
            _bias = Tensor<float>.Zeros(numChannels);
            _weight.RequiresGrad = true;
            _bias.RequiresGrad = true;
            _weight.Grad = Tensor<float>.Zeros(numChannels);
            _bias.Grad = Tensor<float>.Zeros(numChannels);
            _parameters.Add(_weight);
            _parameters.Add(_bias);
            _gradients.Add(_weight.Grad);
            _gradients.Add(_bias.Grad);
        }
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        if (input.Rank < 2)
            throw new ArgumentException($"GroupNorm expects Rank >= 2 [N, C, ...], got rank {input.Rank}.");
        if (input.Shape[1] != NumChannels)
            throw new ArgumentException($"GroupNorm expected {NumChannels} channels, got {input.Shape[1]}.");

        int batch = input.Shape[0];
        int channels = NumChannels;
        int channelsPerGroup = channels / NumGroups;
        int spatial = checked((int)(input.ElementCount / ((long)batch * channels)));
        int groupElems = channelsPerGroup * spatial;

        var output = new Tensor<float>(input.Shape);
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var inSrc = inContig ?? input;

        var savedMean = new Tensor<float>(batch, NumGroups);
        var savedInvStd = new Tensor<float>(batch, NumGroups);

        float* pIn = inSrc.DataPointer;
        float* pOut = output.DataPointer;
        float* pW = _weight != null ? _weight.DataPointer : null;
        float* pB = _bias != null ? _bias.DataPointer : null;
        float* pMean = savedMean.DataPointer;
        float* pInvStd = savedInvStd.DataPointer;

        for (int n = 0; n < batch; n++)
        {
            for (int g = 0; g < NumGroups; g++)
            {
                long groupOff = ((long)n * NumGroups + g) * groupElems;
                float* gIn = pIn + groupOff;
                float* gOut = pOut + groupOff;

                double sum = 0.0;
                for (int i = 0; i < groupElems; i++) sum += gIn[i];
                double mean = sum / groupElems;

                double sq = 0.0;
                for (int i = 0; i < groupElems; i++)
                {
                    double d = gIn[i] - mean;
                    sq += d * d;
                }
                float invStd = 1.0f / MathF.Sqrt((float)(sq / groupElems) + Eps);
                int mgIdx = n * NumGroups + g;
                pMean[mgIdx] = (float)mean;
                pInvStd[mgIdx] = invStd;

                for (int cLocal = 0; cLocal < channelsPerGroup; cLocal++)
                {
                    int c = g * channelsPerGroup + cLocal;
                    float gamma = pW != null ? pW[c] : 1.0f;
                    float beta = pB != null ? pB[c] : 0.0f;
                    float* cIn = gIn + (long)cLocal * spatial;
                    float* cOut = gOut + (long)cLocal * spatial;
                    for (int s = 0; s < spatial; s++)
                    {
                        cOut[s] = gamma * (cIn[s] - (float)mean) * invStd + beta;
                    }
                }
            }
        }

        bool needsGrad = input.RequiresGrad || (_weight?.RequiresGrad == true) || (_bias?.RequiresGrad == true);
        output.RequiresGrad = needsGrad;

        if (needsGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            tape.TrackOwned(savedMean);
            tape.TrackOwned(savedInvStd);
            tape.Record(new TapeEntry(AutogradOp.GroupNorm, output, input, _weight, Eps, _bias,
                NumGroups, 0, 0, new GroupNormTapeContext(savedMean, savedInvStd, NumGroups)));
        }
        else
        {
            savedMean.Dispose();
            savedInvStd.Dispose();
        }

        return output;
    }

    internal static void Backward(
        Tensor<float> dY,
        Tensor<float> input,
        Tensor<float>? weight,
        GroupNormTapeContext ctx,
        Tensor<float>? dInput,
        Tensor<float>? dWeight,
        Tensor<float>? dBias)
    {
        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var dySrc = dyContig ?? dY;
        var inSrc = inContig ?? input;

        int batch = inSrc.Shape[0];
        int channels = inSrc.Shape[1];
        int numGroups = ctx.NumGroups;
        int channelsPerGroup = channels / numGroups;
        int spatial = checked((int)(inSrc.ElementCount / ((long)batch * channels)));
        int groupElems = channelsPerGroup * spatial;

        if (dWeight != null) dWeight.Fill(0.0f);
        if (dBias != null) dBias.Fill(0.0f);
        if (groupElems == 0) return;

        float* pDy = dySrc.DataPointer;
        float* pIn = inSrc.DataPointer;
        float* pW = weight != null ? weight.DataPointer : null;
        float* pMean = ctx.SavedMean.DataPointer;
        float* pInvStd = ctx.SavedInvStd.DataPointer;
        float* pDx = dInput != null ? dInput.DataPointer : null;
        float* pDw = dWeight != null ? dWeight.DataPointer : null;
        float* pDb = dBias != null ? dBias.DataPointer : null;

        for (int n = 0; n < batch; n++)
        {
            for (int g = 0; g < numGroups; g++)
            {
                int mgIdx = n * numGroups + g;
                float mean = pMean[mgIdx];
                float invStd = pInvStd[mgIdx];
                long groupOff = ((long)n * numGroups + g) * groupElems;

                double sumDxHat = 0.0;
                double sumDxHatXHat = 0.0;

                for (int cLocal = 0; cLocal < channelsPerGroup; cLocal++)
                {
                    int c = g * channelsPerGroup + cLocal;
                    float gamma = pW != null ? pW[c] : 1.0f;
                    long cOff = groupOff + (long)cLocal * spatial;
                    float* dyPtr = pDy + cOff;
                    float* inPtr = pIn + cOff;

                    double cSumDy = 0.0;
                    double cSumDyXHat = 0.0;
                    for (int s = 0; s < spatial; s++)
                    {
                        float dy = dyPtr[s];
                        float xHat = (inPtr[s] - mean) * invStd;
                        cSumDy += dy;
                        cSumDyXHat += dy * xHat;
                    }

                    if (pDb != null) pDb[c] += (float)cSumDy;
                    if (pDw != null) pDw[c] += (float)cSumDyXHat;

                    sumDxHat += gamma * cSumDy;
                    sumDxHatXHat += gamma * cSumDyXHat;
                }

                if (pDx != null)
                {
                    float invM = 1.0f / groupElems;
                    for (int cLocal = 0; cLocal < channelsPerGroup; cLocal++)
                    {
                        int c = g * channelsPerGroup + cLocal;
                        float gamma = pW != null ? pW[c] : 1.0f;
                        long cOff = groupOff + (long)cLocal * spatial;
                        float* dyPtr = pDy + cOff;
                        float* inPtr = pIn + cOff;
                        float* dxPtr = pDx + cOff;

                        for (int s = 0; s < spatial; s++)
                        {
                            float xHat = (inPtr[s] - mean) * invStd;
                            float dxHat = dyPtr[s] * gamma;
                            dxPtr[s] = (float)(invStd * (dxHat - invM * sumDxHat - xHat * (invM * sumDxHatXHat)));
                        }
                    }
                }
            }
        }
    }

    public void ZeroGrad()
    {
        _weight?.Grad?.Fill(0.0f);
        _bias?.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight?.Dispose();
            _bias?.Dispose();
        }
    }
}
