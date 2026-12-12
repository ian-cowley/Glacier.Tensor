using System;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Xunit;

namespace Glacier.Tensor.Tests;

public class SequenceAndAttentionLayersTests
{
    [Fact]
    public void Embedding_ForwardAndBackward_WithPaddingIdx()
    {
        using var emb = new Embedding(numEmbeddings: 6, embeddingDim: 4, paddingIdx: 0, seed: 10);
        // Padding row must start as zeros
        for (int d = 0; d < 4; d++) Assert.Equal(0.0f, emb.Weight[0, d]);

        using var indices = Tensor<int>.FromArray([0, 2, 5, 2], 2, 2);
        var wOut = FiniteDiffHelper.DeterministicWeights(16, seed: 11);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 2, 4);

        using (var tape = new AutogradTape())
        {
            emb.ZeroGrad();
            using var y = emb.Forward(indices);
            Assert.Equal(new Shape8([2, 2, 4]), y.Shape);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        // Row 0 is paddingIdx -> must receive zero gradient
        for (int d = 0; d < 4; d++)
        {
            Assert.Equal(0.0f, emb.Weight.Grad![0, d]);
        }

        // Row 2 appears twice (at flat indices 1 and 3); row 5 appears once (at flat index 2)
        for (int d = 0; d < 4; d++)
        {
            float expectedRow2 = wOut[1 * 4 + d] + wOut[3 * 4 + d];
            float expectedRow5 = wOut[2 * 4 + d];
            Assert.Equal(expectedRow2, emb.Weight.Grad![2, d], 5);
            Assert.Equal(expectedRow5, emb.Weight.Grad![5, d], 5);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ScaledDotProductAttention_MatchesFiniteDifferences(bool isCausal, bool useMask)
    {
        using var q = TensorFloatExtensions.RandomUniform([2, 2, 3, 4], -1f, 1f, seed: 21);
        using var k = TensorFloatExtensions.RandomUniform([2, 2, 3, 4], -1f, 1f, seed: 22);
        using var v = TensorFloatExtensions.RandomUniform([2, 2, 3, 4], -1f, 1f, seed: 23);
        using var mask = useMask ? Tensor<float>.FromArray([0f, 0f, -1e9f, 0f, 0f, 0f, 0f, -1e9f, 0f], 1, 1, 3, 3) : null;

        var wOut = FiniteDiffHelper.DeterministicWeights((int)q.ElementCount, seed: 24);
        using var wOutT = Tensor<float>.FromArray(wOut, q.Shape.ToArray());

        using (var tape = new AutogradTape())
        {
            tape.Watch(q);
            tape.Watch(k);
            tape.Watch(v);
            using var y = TensorOps.ScaledDotProductAttention(q, k, v, mask, isCausal);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = TensorOps.ScaledDotProductAttention(q, k, v, mask, isCausal);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(q, Eval, eps: 1e-3f, absTol: 5e-3f, label: "sdpa_q");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(k, Eval, eps: 1e-3f, absTol: 5e-3f, label: "sdpa_k");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(v, Eval, eps: 1e-3f, absTol: 5e-3f, label: "sdpa_v");
    }

    [Fact]
    public void MultiHeadAttention_SelfAndCrossAttention_MatchFiniteDifferences()
    {
        using var mha = new MultiHeadAttention(embedDim: 6, numHeads: 2, bias: true, isCausal: true, seed: 31);
        using var q = TensorFloatExtensions.RandomUniform([2, 3, 6], -0.8f, 0.8f, seed: 32);
        using var kv = TensorFloatExtensions.RandomUniform([2, 4, 6], -0.8f, 0.8f, seed: 33);

        var wOut = FiniteDiffHelper.DeterministicWeights(2 * 3 * 6, seed: 34);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 3, 6);

        using (var tape = new AutogradTape())
        {
            tape.Watch(q);
            tape.Watch(kv);
            mha.ZeroGrad();
            using var y = mha.Forward(q, kv, kv, isCausal: false);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float EvalCross()
        {
            using var y = mha.Forward(q, kv, kv, isCausal: false);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(q, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_q");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(kv, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_kv");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(mha.WQuery, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_wq");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(mha.WKey, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_wk");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(mha.WValue, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_wv");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(mha.WOut, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_wo");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(mha.BQuery!, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_bq");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(mha.BOut!, EvalCross, eps: 1e-3f, absTol: 6e-3f, label: "mha_bo");
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void LSTM_BPTT_MatchesFiniteDifferences(int numLayers, bool batchFirst)
    {
        int batch = 2, seq = 3, inDim = 3, hidDim = 2;
        using var lstm = new LSTM(inDim, hidDim, numLayers: numLayers, bias: true, batchFirst: batchFirst, seed: 41);
        var xShape = batchFirst ? new[] { batch, seq, inDim } : new[] { seq, batch, inDim };
        var outShape = batchFirst ? new[] { batch, seq, hidDim } : new[] { seq, batch, hidDim };

        using var x = TensorFloatExtensions.RandomUniform(xShape, -1f, 1f, seed: 42);
        using var h0 = TensorFloatExtensions.RandomUniform([numLayers, batch, hidDim], -0.5f, 0.5f, seed: 43);
        using var c0 = TensorFloatExtensions.RandomUniform([numLayers, batch, hidDim], -0.5f, 0.5f, seed: 44);

        var wOut = FiniteDiffHelper.DeterministicWeights(batch * seq * hidDim, seed: 45);
        var wHn = FiniteDiffHelper.DeterministicWeights(numLayers * batch * hidDim, seed: 46);
        var wCn = FiniteDiffHelper.DeterministicWeights(numLayers * batch * hidDim, seed: 47);

        using var wOutT = Tensor<float>.FromArray(wOut, outShape);
        using var wHnT = Tensor<float>.FromArray(wHn, numLayers, batch, hidDim);
        using var wCnT = Tensor<float>.FromArray(wCn, numLayers, batch, hidDim);

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            tape.Watch(h0);
            tape.Watch(c0);
            lstm.ZeroGrad();
            var (y, hn, cn) = lstm.Forward(x, (h0, c0));
            using var _y = y;
            using var _hn = hn;
            using var _cn = cn;

            using var wy = TensorOps.Multiply(y, wOutT);
            using var wh = TensorOps.Multiply(hn, wHnT);
            using var wc = TensorOps.Multiply(cn, wCnT);
            using var sumY = TensorOps.Sum(wy);
            using var sumH = TensorOps.Sum(wh);
            using var sumC = TensorOps.Sum(wc);
            using var s1 = TensorOps.Add(sumY, sumH);
            using var s2 = TensorOps.Add(s1, sumC);
            tape.Backward(s2);
        }

        float Eval()
        {
            var (y, hn, cn) = lstm.Forward(x, (h0, c0));
            using var _y = y;
            using var _hn = hn;
            using var _cn = cn;
            return FiniteDiffHelper.WeightedSum(y, wOut)
                 + FiniteDiffHelper.WeightedSum(hn, wHn)
                 + FiniteDiffHelper.WeightedSum(cn, wCn);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, eps: 1e-3f, absTol: 5e-3f, label: "lstm_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(h0, Eval, eps: 1e-3f, absTol: 5e-3f, label: "lstm_h0");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(c0, Eval, eps: 1e-3f, absTol: 5e-3f, label: "lstm_c0");
        for (int l = 0; l < numLayers; l++)
        {
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(lstm.WeightIh[l], Eval, eps: 1e-3f, absTol: 5e-3f, label: $"lstm_wih_l{l}");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(lstm.WeightHh[l], Eval, eps: 1e-3f, absTol: 5e-3f, label: $"lstm_whh_l{l}");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(lstm.BiasIh[l]!, Eval, eps: 1e-3f, absTol: 5e-3f, label: $"lstm_bih_l{l}");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(lstm.BiasHh[l]!, Eval, eps: 1e-3f, absTol: 5e-3f, label: $"lstm_bhh_l{l}");
        }
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void GRU_BPTT_MatchesFiniteDifferences(int numLayers, bool batchFirst)
    {
        int batch = 2, seq = 3, inDim = 3, hidDim = 2;
        using var gru = new GRU(inDim, hidDim, numLayers: numLayers, bias: true, batchFirst: batchFirst, seed: 51);
        var xShape = batchFirst ? new[] { batch, seq, inDim } : new[] { seq, batch, inDim };
        var outShape = batchFirst ? new[] { batch, seq, hidDim } : new[] { seq, batch, hidDim };

        using var x = TensorFloatExtensions.RandomUniform(xShape, -1f, 1f, seed: 52);
        using var h0 = TensorFloatExtensions.RandomUniform([numLayers, batch, hidDim], -0.5f, 0.5f, seed: 53);

        var wOut = FiniteDiffHelper.DeterministicWeights(batch * seq * hidDim, seed: 54);
        var wHn = FiniteDiffHelper.DeterministicWeights(numLayers * batch * hidDim, seed: 55);

        using var wOutT = Tensor<float>.FromArray(wOut, outShape);
        using var wHnT = Tensor<float>.FromArray(wHn, numLayers, batch, hidDim);

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            tape.Watch(h0);
            gru.ZeroGrad();
            var (y, hn) = gru.Forward(x, h0);
            using var _y = y;
            using var _hn = hn;

            using var wy = TensorOps.Multiply(y, wOutT);
            using var wh = TensorOps.Multiply(hn, wHnT);
            using var sumY = TensorOps.Sum(wy);
            using var sumH = TensorOps.Sum(wh);
            using var total = TensorOps.Add(sumY, sumH);
            tape.Backward(total);
        }

        float Eval()
        {
            var (y, hn) = gru.Forward(x, h0);
            using var _y = y;
            using var _hn = hn;
            return FiniteDiffHelper.WeightedSum(y, wOut)
                 + FiniteDiffHelper.WeightedSum(hn, wHn);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, eps: 1e-3f, absTol: 5e-3f, label: "gru_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(h0, Eval, eps: 1e-3f, absTol: 5e-3f, label: "gru_h0");
        for (int l = 0; l < numLayers; l++)
        {
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(gru.WeightIh[l], Eval, eps: 1e-3f, absTol: 5e-3f, label: $"gru_wih_l{l}");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(gru.WeightHh[l], Eval, eps: 1e-3f, absTol: 5e-3f, label: $"gru_whh_l{l}");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(gru.BiasIh[l]!, Eval, eps: 1e-3f, absTol: 5e-3f, label: $"gru_bih_l{l}");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(gru.BiasHh[l]!, Eval, eps: 1e-3f, absTol: 5e-3f, label: $"gru_bhh_l{l}");
        }
    }
}
