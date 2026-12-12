using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers;

internal sealed record EmbeddingTapeContext(Tensor<int> Indices, int? PaddingIdx);

/// <summary>
/// Lookup table embedding layer mapping integer token IDs to dense vectors.
/// </summary>
public sealed class Embedding : ILayer
{
    private readonly Tensor<float> _weight;
    private readonly List<Tensor<float>> _parameters;
    private readonly List<Tensor<float>> _gradients;
    private bool _disposed;

    public int NumEmbeddings { get; }
    public int EmbeddingDim { get; }
    public int? PaddingIdx { get; }

    public Tensor<float> Weight => _weight;
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;
    public IReadOnlyList<Tensor<float>> Gradients => _gradients;

    public Embedding(int numEmbeddings, int embeddingDim, int? paddingIdx = null, int? seed = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numEmbeddings);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(embeddingDim);
        if (paddingIdx.HasValue)
        {
            int p = paddingIdx.Value < 0 ? paddingIdx.Value + numEmbeddings : paddingIdx.Value;
            if ((uint)p >= (uint)numEmbeddings)
                throw new ArgumentOutOfRangeException(nameof(paddingIdx));
            paddingIdx = p;
        }

        NumEmbeddings = numEmbeddings;
        EmbeddingDim = embeddingDim;
        PaddingIdx = paddingIdx;

        _weight = TensorFloatExtensions.RandomNormal([numEmbeddings, embeddingDim], mean: 0f, std: 1.0f, seed: seed);
        if (paddingIdx.HasValue)
        {
            _weight.AsSpan().Slice(paddingIdx.Value * embeddingDim, embeddingDim).Clear();
        }

        _weight.RequiresGrad = true;
        _weight.Grad = Tensor<float>.Zeros(numEmbeddings, embeddingDim);

        _parameters = new List<Tensor<float>>(1) { _weight };
        _gradients = new List<Tensor<float>>(1) { _weight.Grad };
    }

    public Tensor<float> Forward(Tensor<int> indices)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(indices);
        if (indices.Rank + 1 > 8)
            throw new ArgumentException("Output embedding rank exceeds maximum supported rank 8.");

        Span<int> outDims = stackalloc int[indices.Rank + 1];
        indices.Shape.CopyTo(outDims);
        outDims[indices.Rank] = EmbeddingDim;
        var output = new Tensor<float>(new Shape8(outDims));

        using var idxContig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        using var wContig = (_weight.IsContiguous && _weight.ElementOffset == 0) ? null : _weight.Contiguous();
        var idxSrc = idxContig ?? indices;
        var wSrc = wContig ?? _weight;

        var idxSpan = idxSrc.AsSpan();
        var wSpan = wSrc.AsSpan();
        var outSpan = output.AsSpan();

        for (int i = 0; i < idxSpan.Length; i++)
        {
            int tokenId = idxSpan[i];
            if ((uint)tokenId >= (uint)NumEmbeddings)
                throw new ArgumentOutOfRangeException(nameof(indices), $"Embedding index {tokenId} out of bounds [0, {NumEmbeddings}).");

            wSpan.Slice(tokenId * EmbeddingDim, EmbeddingDim)
                 .CopyTo(outSpan.Slice(i * EmbeddingDim, EmbeddingDim));
        }

        output.RequiresGrad = _weight.RequiresGrad;
        if (output.RequiresGrad && AutogradTape.Current is { IsExecutingBackward: false } tape)
        {
            var ownedIdx = idxSrc.Clone();
            tape.TrackOwned(ownedIdx);
            tape.Record(new TapeEntry(AutogradOp.Embedding, output, _weight, null, 0f, null,
                PaddingIdx ?? -1, 0, 0, new EmbeddingTapeContext(ownedIdx, PaddingIdx)));
        }

        return output;
    }

    public Tensor<float> Forward(Tensor<long> indices)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(indices);
        using var idxContig = (indices.IsContiguous && indices.ElementOffset == 0) ? null : indices.Contiguous();
        var src = idxContig ?? indices;
        using var intIdx = new Tensor<int>(src.Shape);
        var srcSpan = src.AsSpan();
        var dstSpan = intIdx.AsSpan();
        for (int i = 0; i < srcSpan.Length; i++) dstSpan[i] = checked((int)srcSpan[i]);
        return Forward(intIdx);
    }

    public Tensor<float> Forward(Tensor<float> input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(input);
        using var inContig = (input.IsContiguous && input.ElementOffset == 0) ? null : input.Contiguous();
        var src = inContig ?? input;
        using var intIdx = new Tensor<int>(src.Shape);
        var srcSpan = src.AsSpan();
        var dstSpan = intIdx.AsSpan();
        for (int i = 0; i < srcSpan.Length; i++) dstSpan[i] = (int)srcSpan[i];
        return Forward(intIdx);
    }

    internal static void Backward(Tensor<float> dY, Tensor<int> indices, int? paddingIdx, Tensor<float> dWeight)
    {
        dWeight.Fill(0.0f);
        if (dY.ElementCount == 0 || indices.ElementCount == 0) return;

        using var dyContig = (dY.IsContiguous && dY.ElementOffset == 0) ? null : dY.Contiguous();
        var dySpan = (dyContig ?? dY).AsSpan();
        var idxSpan = indices.AsSpan();
        var dwSpan = dWeight.AsSpan();
        int embDim = dWeight.Shape[1];

        for (int i = 0; i < idxSpan.Length; i++)
        {
            int tokenId = idxSpan[i];
            if (paddingIdx.HasValue && tokenId == paddingIdx.Value) continue;

            var srcRow = dySpan.Slice(i * embDim, embDim);
            var dstRow = dwSpan.Slice(tokenId * embDim, embDim);
            for (int d = 0; d < embDim; d++)
            {
                dstRow[d] += srcRow[d];
            }
        }
    }

    public void ZeroGrad()
    {
        _weight.Grad?.Fill(0.0f);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _weight.Dispose();
        }
    }
}
