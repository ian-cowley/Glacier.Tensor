using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Layers
{
    internal sealed record AttentionTapeContext(
        Tensor<float> Query,
        Tensor<float> Key,
        Tensor<float> Value,
        Tensor<float> Probs,
        float Scale,
        int Batch,
        int HeadsQ,
        int HeadsKv,
        int SeqQ,
        int SeqK,
        int HeadDimK,
        int HeadDimV);

    /// <summary>
    /// Scaled Dot-Product Attention module supporting 2D, 3D, and 4D (including GQA) tensors,
    /// additive attention masks, and causal masking.
    /// </summary>
    public sealed class ScaledDotProductAttention : ILayer
    {
        private static readonly Tensor<float>[] s_empty = Array.Empty<Tensor<float>>();

        public bool IsCausal { get; }
        public float? Scale { get; }

        public IReadOnlyList<Tensor<float>> Parameters => s_empty;
        public IReadOnlyList<Tensor<float>> Gradients => s_empty;

        public ScaledDotProductAttention(bool isCausal = false, float? scale = null)
        {
            IsCausal = isCausal;
            Scale = scale;
        }

        public Tensor<float> Forward(Tensor<float> input)
        {
            ArgumentNullException.ThrowIfNull(input);
            return Forward(input, input, input);
        }

        public Tensor<float> Forward(
            Tensor<float> query,
            Tensor<float> key,
            Tensor<float> value,
            Tensor<float>? attnMask = null,
            bool? isCausal = null)
            => TensorOps.ScaledDotProductAttention(query, key, value, attnMask, isCausal ?? IsCausal, Scale);

        public void ZeroGrad() { }
        public void Dispose() { }
    }

    /// <summary>
    /// Multi-Head Attention layer with Q/K/V/O linear projections and full Autograd backpropagation.
    /// </summary>
    public sealed class MultiHeadAttention : ILayer
    {
        private readonly Tensor<float> _wQuery;
        private readonly Tensor<float> _wKey;
        private readonly Tensor<float> _wValue;
        private readonly Tensor<float> _wOut;
        private readonly Tensor<float>? _bQuery;
        private readonly Tensor<float>? _bKey;
        private readonly Tensor<float>? _bValue;
        private readonly Tensor<float>? _bOut;
        private readonly List<Tensor<float>> _parameters;
        private readonly List<Tensor<float>> _gradients;
        private bool _disposed;

        public int EmbedDim { get; }
        public int NumHeads { get; }
        public int HeadDim { get; }
        public bool HasBias { get; }
        public bool IsCausal { get; }

        public Tensor<float> WQuery => _wQuery;
        public Tensor<float> WKey => _wKey;
        public Tensor<float> WValue => _wValue;
        public Tensor<float> WOut => _wOut;
        public Tensor<float>? BQuery => _bQuery;
        public Tensor<float>? BKey => _bKey;
        public Tensor<float>? BValue => _bValue;
        public Tensor<float>? BOut => _bOut;

        public IReadOnlyList<Tensor<float>> Parameters => _parameters;
        public IReadOnlyList<Tensor<float>> Gradients => _gradients;

        public MultiHeadAttention(
            int embedDim,
            int numHeads,
            bool bias = true,
            bool isCausal = false,
            int? seed = null)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(embedDim);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numHeads);
            if (embedDim % numHeads != 0)
                throw new ArgumentException($"embedDim ({embedDim}) must be divisible by numHeads ({numHeads}).");

            EmbedDim = embedDim;
            NumHeads = numHeads;
            HeadDim = embedDim / numHeads;
            HasBias = bias;
            IsCausal = isCausal;

            _wQuery = InitParam(embedDim, embedDim, seed);
            _wKey = InitParam(embedDim, embedDim, seed.HasValue ? seed.Value + 1 : null);
            _wValue = InitParam(embedDim, embedDim, seed.HasValue ? seed.Value + 2 : null);
            _wOut = InitParam(embedDim, embedDim, seed.HasValue ? seed.Value + 3 : null);

            _parameters = new List<Tensor<float>>(bias ? 8 : 4) { _wQuery, _wKey, _wValue, _wOut };
            _gradients = new List<Tensor<float>>(bias ? 8 : 4) { _wQuery.Grad!, _wKey.Grad!, _wValue.Grad!, _wOut.Grad! };

            if (bias)
            {
                _bQuery = InitBias(embedDim);
                _bKey = InitBias(embedDim);
                _bValue = InitBias(embedDim);
                _bOut = InitBias(embedDim);
                _parameters.Add(_bQuery);
                _parameters.Add(_bKey);
                _parameters.Add(_bValue);
                _parameters.Add(_bOut);
                _gradients.Add(_bQuery.Grad!);
                _gradients.Add(_bKey.Grad!);
                _gradients.Add(_bValue.Grad!);
                _gradients.Add(_bOut.Grad!);
            }
        }

        private static Tensor<float> InitParam(int rows, int cols, int? seed)
        {
            var w = TensorFloatExtensions.KaimingUniform([rows, cols], rows, seed);
            w.RequiresGrad = true;
            w.Grad = Tensor<float>.Zeros(rows, cols);
            return w;
        }

        private static Tensor<float> InitBias(int size)
        {
            var b = Tensor<float>.Zeros(1, size);
            b.RequiresGrad = true;
            b.Grad = Tensor<float>.Zeros(1, size);
            return b;
        }

        public Tensor<float> Forward(Tensor<float> input)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ArgumentNullException.ThrowIfNull(input);
            return Forward(input, input, input);
        }

        public Tensor<float> Forward(
            Tensor<float> query,
            Tensor<float> key,
            Tensor<float> value,
            Tensor<float>? attnMask = null,
            bool? isCausal = null)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ArgumentNullException.ThrowIfNull(query);
            ArgumentNullException.ThrowIfNull(key);
            ArgumentNullException.ThrowIfNull(value);

            bool was2D = query.Rank == 2;
            if (query.Rank is not (2 or 3) || key.Rank != query.Rank || value.Rank != query.Rank)
                throw new ArgumentException("MultiHeadAttention expects matching 2D [S, E] or 3D [B, S, E] tensors.");

            bool keepTape = AutogradTape.Current is { IsExecutingBackward: false };

            var q3 = was2D ? query.Reshape(1, query.Shape[0], query.Shape[1]) : query;
            var k3 = was2D ? key.Reshape(1, key.Shape[0], key.Shape[1]) : key;
            var v3 = was2D ? value.Reshape(1, value.Shape[0], value.Shape[1]) : value;

            int batch = q3.Shape[0];
            int seqQ = q3.Shape[1];
            int seqK = k3.Shape[1];
            if (q3.Shape[2] != EmbedDim || k3.Shape[2] != EmbedDim || v3.Shape[2] != EmbedDim)
                throw new ArgumentException($"Expected embedding dimension {EmbedDim}.");
            if (v3.Shape[1] != seqK || k3.Shape[0] != batch || v3.Shape[0] != batch)
                throw new ArgumentException("Key/Value batch and sequence dimensions must match.");

            var qProj = Project(q3, _wQuery, _bQuery, keepTape);
            var kProj = Project(k3, _wKey, _bKey, keepTape);
            var vProj = Project(v3, _wValue, _bValue, keepTape);

            var qSplit = qProj.Reshape(batch, seqQ, NumHeads, HeadDim);
            var kSplit = kProj.Reshape(batch, seqK, NumHeads, HeadDim);
            var vSplit = vProj.Reshape(batch, seqK, NumHeads, HeadDim);

            var qHeads = qSplit.Transpose(1, 2);
            var kHeads = kSplit.Transpose(1, 2);
            var vHeads = vSplit.Transpose(1, 2);

            var attn = TensorOps.ScaledDotProductAttention(qHeads, kHeads, vHeads, attnMask, isCausal ?? IsCausal);
            var attnTransposed = attn.Transpose(1, 2);
            var attnMerged = attnTransposed.Reshape(batch, seqQ, EmbedDim);
            var out3 = Project(attnMerged, _wOut, _bOut, keepTape);

            Tensor<float> result = was2D ? out3.Reshape(seqQ, EmbedDim) : out3;

            if (!keepTape)
            {
                if (was2D)
                {
                    out3.Dispose();
                    q3.Dispose();
                    k3.Dispose();
                    v3.Dispose();
                }
                attnMerged.Dispose();
                attnTransposed.Dispose();
                attn.Dispose();
                qHeads.Dispose();
                kHeads.Dispose();
                vHeads.Dispose();
                qSplit.Dispose();
                kSplit.Dispose();
                vSplit.Dispose();
                qProj.Dispose();
                kProj.Dispose();
                vProj.Dispose();
            }

            return result;
        }

        private static Tensor<float> Project(Tensor<float> x, Tensor<float> w, Tensor<float>? b, bool keepTape)
        {
            var mm = TensorOps.MatMul(x, w);
            if (b == null) return mm;
            var res = TensorOps.Add(mm, b);
            if (!keepTape) mm.Dispose();
            return res;
        }

        public void ZeroGrad()
        {
            foreach (var p in _parameters) p.Grad?.Fill(0.0f);
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                _disposed = true;
                foreach (var p in _parameters) p.Dispose();
            }
        }
    }
}

namespace Glacier.Tensor.Core
{
    using Glacier.Tensor.Layers;

    public static unsafe partial class TensorOps
    {
        public static Tensor<float> ScaledDotProductAttention(
            Tensor<float> query,
            Tensor<float> key,
            Tensor<float> value,
            Tensor<float>? attnMask = null,
            bool isCausal = false,
            float? scale = null)
        {
            ArgumentNullException.ThrowIfNull(query);
            ArgumentNullException.ThrowIfNull(key);
            ArgumentNullException.ThrowIfNull(value);

            if (query.Rank is < 2 or > 4 || key.Rank != query.Rank || value.Rank != query.Rank)
                throw new ArgumentException("ScaledDotProductAttention expects matching 2D, 3D, or 4D tensors.");

            bool is2D = query.Rank == 2;
            bool is3D = query.Rank == 3;

            int batch = is2D ? 1 : query.Shape[0];
            int headsQ = (is2D || is3D) ? 1 : query.Shape[1];
            int headsKv = (is2D || is3D) ? 1 : key.Shape[1];
            int seqQ = query.Shape[query.Rank - 2];
            int seqK = key.Shape[key.Rank - 2];
            int headDimK = query.Shape[query.Rank - 1];
            int headDimV = value.Shape[value.Rank - 1];

            if (key.Shape[key.Rank - 1] != headDimK || value.Shape[value.Rank - 2] != seqK)
                throw new ArgumentException("Query/Key/Value inner dimensions do not match.");
            if (!is2D && (key.Shape[0] != batch || value.Shape[0] != batch))
                throw new ArgumentException("Batch size mismatch across Query/Key/Value.");
            if (!is2D && !is3D && (value.Shape[1] != headsKv || headsQ % headsKv != 0))
                throw new ArgumentException("Head count mismatch across Query/Key/Value.");

            float scaleVal = scale ?? (1.0f / MathF.Sqrt(Math.Max(1, headDimK)));

            Span<int> outDims = stackalloc int[query.Rank];
            query.Shape.CopyTo(outDims);
            outDims[query.Rank - 1] = headDimV;
            var output = new Tensor<float>(new Shape8(outDims));

            bool recordTape = (query.RequiresGrad || key.RequiresGrad || value.RequiresGrad)
                              && AutogradTape.Current is { IsExecutingBackward: false };

            var probs = new Tensor<float>(batch, headsQ, seqQ, seqK);

            using var qContig = (query.IsContiguous && query.ElementOffset == 0) ? null : query.Contiguous();
            using var kContig = (key.IsContiguous && key.ElementOffset == 0) ? null : key.Contiguous();
            using var vContig = (value.IsContiguous && value.ElementOffset == 0) ? null : value.Contiguous();
            using var mContig = (attnMask == null || (attnMask.IsContiguous && attnMask.ElementOffset == 0)) ? null : attnMask.Contiguous();

            var qSrc = qContig ?? query;
            var kSrc = kContig ?? key;
            var vSrc = vContig ?? value;
            var mSrc = mContig ?? attnMask;

            float* pQ = qSrc.DataPointer;
            float* pK = kSrc.DataPointer;
            float* pV = vSrc.DataPointer;
            float* pOut = output.DataPointer;
            float* pProbs = probs.DataPointer;

            using var scoresMat = new Tensor<float>(seqQ, seqK);
            float* pScores = scoresMat.DataPointer;
            int headsPerKv = headsQ / headsKv;

            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < headsQ; h++)
                {
                    int hKv = h / headsPerKv;
                    float* qPtr = pQ + ((long)b * headsQ + h) * seqQ * headDimK;
                    float* kPtr = pK + ((long)b * headsKv + hKv) * seqK * headDimK;
                    float* vPtr = pV + ((long)b * headsKv + hKv) * seqK * headDimV;
                    float* probPtr = pProbs + ((long)b * headsQ + h) * seqQ * seqK;
                    float* outPtr = pOut + ((long)b * headsQ + h) * seqQ * headDimV;

                    using var qMat = WrapPtr2D(qPtr, seqQ, headDimK);
                    using var kMat = WrapPtr2D(kPtr, seqK, headDimK);
                    using var vMat = WrapPtr2D(vPtr, seqK, headDimV);
                    using var pMat = WrapPtr2D(probPtr, seqQ, seqK);
                    using var oMat = WrapPtr2D(outPtr, seqQ, headDimV);

                    GpuAccelerator.AcceleratedMatMul(qMat, kMat, scoresMat, transposeA: false, transposeB: true, GpuTarget.Auto);

                    for (int q = 0; q < seqQ; q++)
                    {
                        float* sRow = pScores + (long)q * seqK;
                        float* pRow = probPtr + (long)q * seqK;
                        float maxVal = float.NegativeInfinity;

                        for (int k = 0; k < seqK; k++)
                        {
                            float s = sRow[k] * scaleVal;
                            if (mSrc != null) s += ReadBroadcastMask(mSrc, b, h, q, k);
                            if (isCausal && k > q) s = float.NegativeInfinity;
                            sRow[k] = s;
                            if (s > maxVal) maxVal = s;
                        }

                        double sumExp = 0.0;
                        if (float.IsNegativeInfinity(maxVal))
                        {
                            new Span<float>(pRow, seqK).Clear();
                            continue;
                        }

                        for (int k = 0; k < seqK; k++)
                        {
                            float e = float.IsNegativeInfinity(sRow[k]) ? 0.0f : MathF.Exp(sRow[k] - maxVal);
                            pRow[k] = e;
                            sumExp += e;
                        }

                        float invSum = sumExp > 0.0 ? (float)(1.0 / sumExp) : 0.0f;
                        for (int k = 0; k < seqK; k++) pRow[k] *= invSum;
                    }

                    GpuAccelerator.AcceleratedMatMul(pMat, vMat, oMat, transposeA: false, transposeB: false, GpuTarget.Auto);
                }
            }

            output.RequiresGrad = query.RequiresGrad || key.RequiresGrad || value.RequiresGrad;
            if (recordTape)
            {
                var tape = AutogradTape.Current!;
                tape.TrackOwned(probs);
                tape.Record(new TapeEntry(AutogradOp.ScaledDotProductAttention, output, query, key, scaleVal, value,
                    0, 0, 0, new AttentionTapeContext(query, key, value, probs, scaleVal, batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV)));
            }
            else
            {
                probs.Dispose();
            }

            return output;
        }

        internal static void ComputeScaledDotProductAttentionBackward(
            Tensor<float> dO,
            AttentionTapeContext ctx,
            Tensor<float>? dQ,
            Tensor<float>? dK,
            Tensor<float>? dV)
        {
            if (dQ != null) dQ.Fill(0.0f);
            if (dK != null) dK.Fill(0.0f);
            if (dV != null) dV.Fill(0.0f);

            using var doContig = (dO.IsContiguous && dO.ElementOffset == 0) ? null : dO.Contiguous();
            using var qContig = (ctx.Query.IsContiguous && ctx.Query.ElementOffset == 0) ? null : ctx.Query.Contiguous();
            using var kContig = (ctx.Key.IsContiguous && ctx.Key.ElementOffset == 0) ? null : ctx.Key.Contiguous();
            using var vContig = (ctx.Value.IsContiguous && ctx.Value.ElementOffset == 0) ? null : ctx.Value.Contiguous();

            var doSrc = doContig ?? dO;
            var qSrc = qContig ?? ctx.Query;
            var kSrc = kContig ?? ctx.Key;
            var vSrc = vContig ?? ctx.Value;

            int batch = ctx.Batch;
            int headsQ = ctx.HeadsQ;
            int headsKv = ctx.HeadsKv;
            int headsPerKv = headsQ / headsKv;
            int seqQ = ctx.SeqQ;
            int seqK = ctx.SeqK;
            int dKDim = ctx.HeadDimK;
            int dVDim = ctx.HeadDimV;
            float scale = ctx.Scale;

            float* pDo = doSrc.DataPointer;
            float* pQ = qSrc.DataPointer;
            float* pK = kSrc.DataPointer;
            float* pV = vSrc.DataPointer;
            float* pProbs = ctx.Probs.DataPointer;
            float* pDq = dQ != null ? dQ.DataPointer : null;
            float* pDk = dK != null ? dK.DataPointer : null;
            float* pDv = dV != null ? dV.DataPointer : null;

            using var dPMat = new Tensor<float>(seqQ, seqK);
            using var dScoresMat = new Tensor<float>(seqQ, seqK);
            using var tmpDv = dV != null ? new Tensor<float>(seqK, dVDim) : null;
            using var tmpDk = dK != null ? new Tensor<float>(seqK, dKDim) : null;

            float* pDp = dPMat.DataPointer;
            float* pDs = dScoresMat.DataPointer;

            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < headsQ; h++)
                {
                    int hKv = h / headsPerKv;
                    float* doPtr = pDo + ((long)b * headsQ + h) * seqQ * dVDim;
                    float* qPtr = pQ + ((long)b * headsQ + h) * seqQ * dKDim;
                    float* kPtr = pK + ((long)b * headsKv + hKv) * seqK * dKDim;
                    float* vPtr = pV + ((long)b * headsKv + hKv) * seqK * dVDim;
                    float* probPtr = pProbs + ((long)b * headsQ + h) * seqQ * seqK;

                    using var doMat = WrapPtr2D(doPtr, seqQ, dVDim);
                    using var qMat = WrapPtr2D(qPtr, seqQ, dKDim);
                    using var kMat = WrapPtr2D(kPtr, seqK, dKDim);
                    using var vMat = WrapPtr2D(vPtr, seqK, dVDim);
                    using var pMat = WrapPtr2D(probPtr, seqQ, seqK);

                    if (pDv != null && tmpDv != null)
                    {
                        GpuAccelerator.AcceleratedMatMul(pMat, doMat, tmpDv, transposeA: true, transposeB: false, GpuTarget.Auto);
                        float* dvDst = pDv + ((long)b * headsKv + hKv) * seqK * dVDim;
                        var span = tmpDv.AsSpan();
                        for (int i = 0; i < span.Length; i++) dvDst[i] += span[i];
                    }

                    if (pDq != null || pDk != null)
                    {
                        GpuAccelerator.AcceleratedMatMul(doMat, vMat, dPMat, transposeA: false, transposeB: true, GpuTarget.Auto);

                        for (int q = 0; q < seqQ; q++)
                        {
                            float* pRow = probPtr + (long)q * seqK;
                            float* dpRow = pDp + (long)q * seqK;
                            float* dsRow = pDs + (long)q * seqK;

                            double dot = 0.0;
                            for (int k = 0; k < seqK; k++) dot += pRow[k] * dpRow[k];
                            float dotF = (float)dot;
                            for (int k = 0; k < seqK; k++) dsRow[k] = pRow[k] * (dpRow[k] - dotF) * scale;
                        }

                        if (pDq != null)
                        {
                            float* dqDst = pDq + ((long)b * headsQ + h) * seqQ * dKDim;
                            using var dqMat = WrapPtr2D(dqDst, seqQ, dKDim);
                            GpuAccelerator.AcceleratedMatMul(dScoresMat, kMat, dqMat, transposeA: false, transposeB: false, GpuTarget.Auto);
                        }

                        if (pDk != null && tmpDk != null)
                        {
                            GpuAccelerator.AcceleratedMatMul(dScoresMat, qMat, tmpDk, transposeA: true, transposeB: false, GpuTarget.Auto);
                            float* dkDst = pDk + ((long)b * headsKv + hKv) * seqK * dKDim;
                            var span = tmpDk.AsSpan();
                            for (int i = 0; i < span.Length; i++) dkDst[i] += span[i];
                        }
                    }
                }
            }
        }

        private static float ReadBroadcastMask(Tensor<float> mask, int b, int h, int q, int k)
        {
            int rank = mask.Rank;
            if (rank == 2)
            {
                int qIdx = mask.Shape[0] == 1 ? 0 : q;
                int kIdx = mask.Shape[1] == 1 ? 0 : k;
                return mask[qIdx, kIdx];
            }
            if (rank == 3)
            {
                int bIdx = mask.Shape[0] == 1 ? 0 : b;
                int qIdx = mask.Shape[1] == 1 ? 0 : q;
                int kIdx = mask.Shape[2] == 1 ? 0 : k;
                return mask[bIdx, qIdx, kIdx];
            }
            if (rank == 4)
            {
                int bIdx = mask.Shape[0] == 1 ? 0 : b;
                int hIdx = mask.Shape[1] == 1 ? 0 : h;
                int qIdx = mask.Shape[2] == 1 ? 0 : q;
                int kIdx = mask.Shape[3] == 1 ? 0 : k;
                return mask[bIdx, hIdx, qIdx, kIdx];
            }
            throw new ArgumentException($"Unsupported attention mask rank {rank}; expected 2, 3, or 4.");
        }

        private static Tensor<float> WrapPtr2D(float* ptr, int rows, int cols)
        {
            var shape = new Shape8([rows, cols]);
            var mem = new NativeMemoryBlock<float>(ptr, (long)rows * cols, ownsMemory: false);
            return new Tensor<float>(mem, shape, Strides8.ComputeContiguous(shape), 0, addRef: false);
        }
    }
}
