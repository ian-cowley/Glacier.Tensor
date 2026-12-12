using System;
using System.Collections.Generic;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Tensor.Tests;

public class TensorOpsAndAmpTests
{
    [Fact]
    public void BroadcastShapes_ValidAndInvalid_BehavesLikeNumPy()
    {
        Assert.Equal(new Shape8([2, 3, 4]), TensorOps.BroadcastShapes(new Shape8([2, 1, 4]), new Shape8([3, 4])));
        Assert.Equal(new Shape8([4, 5]), TensorOps.BroadcastShapes(new Shape8([4, 5]), new Shape8([])));
        Assert.Equal(new Shape8([2, 3]), TensorOps.BroadcastShapes(new Shape8([1]), new Shape8([2, 3])));
        Assert.Throws<ArgumentException>(() => TensorOps.BroadcastShapes(new Shape8([2, 3]), new Shape8([2, 4])));
    }

    [Fact]
    public void BroadcastedBinaryOps_AddSubMulDiv_MatchFiniteDifferences()
    {
        float[] aInit = [1.2f, -0.7f, 0.5f, 2.1f, -1.4f, 0.9f];
        float[] bInit = [1.5f, -0.8f, 2.2f];

        foreach (string op in new[] { "add", "sub", "mul", "div" })
        {
            using var a = Tensor<float>.FromArray(aInit, 2, 1, 3);
            using var b = Tensor<float>.FromArray(bInit, 1, 1, 3);
            var w = FiniteDiffHelper.DeterministicWeights(6, seed: 101);
            using var wT = Tensor<float>.FromArray(w, 2, 1, 3);

            using var tape = new AutogradTape();
            tape.Watch(a);
            tape.Watch(b);

            using var y = op switch
            {
                "add" => TensorOps.Add(a, b),
                "sub" => TensorOps.Sub(a, b),
                "mul" => TensorOps.Mul(a, b),
                _ => TensorOps.Div(a, b)
            };
            using var weighted = TensorOps.Multiply(y, wT);
            tape.Backward(weighted);

            float Eval()
            {
                using var yE = op switch
                {
                    "add" => TensorOps.Add(a, b),
                    "sub" => TensorOps.Sub(a, b),
                    "mul" => TensorOps.Mul(a, b),
                    _ => TensorOps.Div(a, b)
                };
                return FiniteDiffHelper.WeightedSum(yE, w);
            }

            FiniteDiffHelper.AssertGradMatchesFiniteDiff(a, Eval, label: $"{op}_a");
            FiniteDiffHelper.AssertGradMatchesFiniteDiff(b, Eval, label: $"{op}_b");
        }
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(-1, false)]
    public void Reductions_SumMeanMaxVar_MatchFiniteDifferences(int? axis, bool keepDim)
    {
        float[] xInit = [0.4f, -1.2f, 2.3f, 0.9f, 1.5f, -0.3f, 0.7f, -1.8f, 2.1f, 0.2f, -0.6f, 1.1f];
        foreach (string kind in new[] { "sum", "mean", "max", "var_unbiased", "var_biased" })
        {
            using var x = Tensor<float>.FromArray(xInit, 2, 2, 3);
            using var tape = new AutogradTape();
            tape.Watch(x);

            using var y = kind switch
            {
                "sum" => TensorOps.Sum(x, axis, keepDim),
                "mean" => TensorOps.Mean(x, axis, keepDim),
                "max" => TensorOps.Max(x, axis, keepDim),
                "var_unbiased" => TensorOps.Var(x, axis, keepDim, unbiased: true),
                _ => TensorOps.Var(x, axis, keepDim, unbiased: false)
            };

            var w = FiniteDiffHelper.DeterministicWeights((int)y.ElementCount, seed: 202);
            using var wT = Tensor<float>.FromArray(w, y.Shape.ToArray());
            using var weighted = TensorOps.Multiply(y, wT);
            tape.Backward(weighted);

            float Eval()
            {
                using var yE = kind switch
                {
                    "sum" => TensorOps.Sum(x, axis, keepDim),
                    "mean" => TensorOps.Mean(x, axis, keepDim),
                    "max" => TensorOps.Max(x, axis, keepDim),
                    "var_unbiased" => TensorOps.Var(x, axis, keepDim, unbiased: true),
                    _ => TensorOps.Var(x, axis, keepDim, unbiased: false)
                };
                return FiniteDiffHelper.WeightedSum(yE, w);
            }

            FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, eps: 1e-3f, absTol: 8e-3f, label: $"{kind}_ax{axis}_kd{keepDim}");
        }
    }

    [Fact]
    public void ArgMax_GlobalAndAxis_ReturnsExpectedIndices()
    {
        using var x = Tensor<float>.FromArray([1f, 5f, 2f, 9f, 3f, 4f], 2, 3);

        using var flat = TensorOps.ArgMax(x);
        Assert.Equal(0, flat.Rank);
        Assert.Equal(3, flat.AsSpan()[0]);

        using var ax1 = TensorOps.ArgMax(x, axis: 1, keepDim: false);
        Assert.Equal(new Shape8([2]), ax1.Shape);
        Assert.Equal([1, 0], ax1.ToArray());

        using var ax0Keep = TensorOps.ArgMax(x, axis: 0, keepDim: true);
        Assert.Equal(new Shape8([1, 3]), ax0Keep.Shape);
        Assert.Equal([1, 0, 1], ax0Keep.ToArray());
    }

    [Fact]
    public void Concat_And_Stack_MatchFiniteDifferences()
    {
        using var a = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 2, 2);
        using var b = Tensor<float>.FromArray([-1f, 0.5f, 2.5f, -0.5f], 2, 2);
        var wConcat = FiniteDiffHelper.DeterministicWeights(8, seed: 301);
        using var wConcatT = Tensor<float>.FromArray(wConcat, 2, 4);

        using (var tape = new AutogradTape())
        {
            tape.Watch(a);
            tape.Watch(b);
            using var cat = TensorOps.Concat(1, a, b);
            Assert.Equal(new Shape8([2, 4]), cat.Shape);
            using var weighted = TensorOps.Multiply(cat, wConcatT);
            tape.Backward(weighted);
        }

        float EvalConcat()
        {
            using var cat = TensorOps.Concat(1, a, b);
            return FiniteDiffHelper.WeightedSum(cat, wConcat);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(a, EvalConcat, label: "concat_a");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(b, EvalConcat, label: "concat_b");

        a.Grad?.Fill(0f);
        b.Grad?.Fill(0f);
        var wStack = FiniteDiffHelper.DeterministicWeights(8, seed: 302);
        using var wStackT = Tensor<float>.FromArray(wStack, 2, 2, 2);

        using (var tape = new AutogradTape())
        {
            tape.Watch(a);
            tape.Watch(b);
            using var stk = TensorOps.Stack(1, a, b);
            Assert.Equal(new Shape8([2, 2, 2]), stk.Shape);
            using var weighted = TensorOps.Multiply(stk, wStackT);
            tape.Backward(weighted);
        }

        float EvalStack()
        {
            using var stk = TensorOps.Stack(1, a, b);
            return FiniteDiffHelper.WeightedSum(stk, wStack);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(a, EvalStack, label: "stack_a");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(b, EvalStack, label: "stack_b");
    }

    [Fact]
    public void Gather_And_Scatter_MatchFiniteDifferences()
    {
        using var x = Tensor<float>.FromArray([0.5f, -1.2f, 2.1f, 0.3f, 1.7f, -0.8f], 2, 3);
        using var idx = Tensor<int>.FromArray([2, 0, 2, 1], 2, 2);
        var wG = FiniteDiffHelper.DeterministicWeights(4, seed: 401);
        using var wGT = Tensor<float>.FromArray(wG, 2, 2);

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            using var g = TensorOps.Gather(x, 1, idx);
            using var weighted = TensorOps.Multiply(g, wGT);
            tape.Backward(weighted);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, () =>
        {
            using var g = TensorOps.Gather(x, 1, idx);
            return FiniteDiffHelper.WeightedSum(g, wG);
        }, label: "gather_x");

        // Scatter overwrite (distinct indices) & ScatterAdd (duplicate indices allowed)
        using var baseT = Tensor<float>.FromArray([1f, 2f, 3f, 4f, 5f, 6f], 2, 3);
        using var src = Tensor<float>.FromArray([0.7f, -0.4f, 1.3f, 0.9f], 2, 2);
        using var idxDistinct = Tensor<int>.FromArray([0, 2, 1, 2], 2, 2);
        var wS = FiniteDiffHelper.DeterministicWeights(6, seed: 402);
        using var wST = Tensor<float>.FromArray(wS, 2, 3);

        using (var tape = new AutogradTape())
        {
            tape.Watch(baseT);
            tape.Watch(src);
            using var sc = TensorOps.Scatter(baseT, 1, idxDistinct, src, reduceAdd: false);
            using var weighted = TensorOps.Multiply(sc, wST);
            tape.Backward(weighted);
        }

        float EvalScatter()
        {
            using var sc = TensorOps.Scatter(baseT, 1, idxDistinct, src, reduceAdd: false);
            return FiniteDiffHelper.WeightedSum(sc, wS);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(baseT, EvalScatter, label: "scatter_base");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(src, EvalScatter, label: "scatter_src");

        baseT.Grad?.Fill(0f);
        src.Grad?.Fill(0f);
        using (var tape = new AutogradTape())
        {
            tape.Watch(baseT);
            tape.Watch(src);
            using var scAdd = TensorOps.ScatterAdd(baseT, 1, idx, src);
            using var weighted = TensorOps.Multiply(scAdd, wST);
            tape.Backward(weighted);
        }

        float EvalScatterAdd()
        {
            using var scAdd = TensorOps.ScatterAdd(baseT, 1, idx, src);
            return FiniteDiffHelper.WeightedSum(scAdd, wS);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(baseT, EvalScatterAdd, label: "scatterAdd_base");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(src, EvalScatterAdd, label: "scatterAdd_src");
    }

    [Theory]
    [InlineData("ij,jk->ik", new[] { 2, 3 }, new[] { 3, 2 })]
    [InlineData("bij,bjk->bik", new[] { 2, 2, 3 }, new[] { 2, 3, 2 })]
    [InlineData("i,j->ij", new[] { 3 }, new[] { 4 })]
    [InlineData("ij,ij->", new[] { 2, 3 }, new[] { 2, 3 })]
    public void Einsum_TwoOperands_MatchesFiniteDifferences(string eq, int[] shapeA, int[] shapeB)
    {
        using var a = TensorFloatExtensions.RandomUniform(shapeA, -1f, 1f, seed: 501);
        using var b = TensorFloatExtensions.RandomUniform(shapeB, -1f, 1f, seed: 502);

        using var probe = TensorOps.Einsum(eq, a, b);
        var w = FiniteDiffHelper.DeterministicWeights((int)probe.ElementCount, seed: 503);
        using var wT = Tensor<float>.FromArray(w, probe.Shape.ToArray());

        using var tape = new AutogradTape();
        tape.Watch(a);
        tape.Watch(b);
        using var y = TensorOps.Einsum(eq, a, b);
        using var weighted = TensorOps.Multiply(y, wT);
        tape.Backward(weighted);

        float Eval()
        {
            using var yE = TensorOps.Einsum(eq, a, b);
            return FiniteDiffHelper.WeightedSum(yE, w);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(a, Eval, label: $"einsum({eq})_a");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(b, Eval, label: $"einsum({eq})_b");
    }

    [Fact]
    public void Einsum_TraceDiagAndMultiOperand_MatchesFiniteDifferences()
    {
        using var m = TensorFloatExtensions.RandomUniform([3, 3], -1f, 1f, seed: 510);
        using (var tape = new AutogradTape())
        {
            tape.Watch(m);
            using var tr = TensorOps.Einsum("ii->", m);
            tape.Backward(tr);
        }
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(m, () =>
        {
            using var tr = TensorOps.Einsum("ii->", m);
            return tr.AsSpan()[0];
        }, label: "einsum_trace");

        using var a = TensorFloatExtensions.RandomUniform([2, 3], -1f, 1f, seed: 511);
        using var b = TensorFloatExtensions.RandomUniform([3, 2], -1f, 1f, seed: 512);
        using var c = TensorFloatExtensions.RandomUniform([2, 2], -1f, 1f, seed: 513);
        var w = FiniteDiffHelper.DeterministicWeights(4, seed: 514);
        using var wT = Tensor<float>.FromArray(w, 2, 2);

        using (var tape = new AutogradTape())
        {
            tape.Watch(a);
            tape.Watch(b);
            tape.Watch(c);
            using var y = TensorOps.Einsum("ab,bc,cd->ad", a, b, c);
            using var weighted = TensorOps.Multiply(y, wT);
            tape.Backward(weighted);
        }

        float EvalChain()
        {
            using var y = TensorOps.Einsum("ab,bc,cd->ad", a, b, c);
            return FiniteDiffHelper.WeightedSum(y, w);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(a, EvalChain, label: "einsum_chain_a");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(b, EvalChain, label: "einsum_chain_b");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(c, EvalChain, label: "einsum_chain_c");
    }

    [Fact]
    public void MixedPrecision_HalfBFloat16AmpContext_And_GradScaler_WorkCorrectly()
    {
        using var fp32 = Tensor<float>.FromArray([1.5f, -2.25f, 0.125f, 100.0f], 2, 2);
        using var fp16 = fp32.ToHalf();
        using var bf16 = fp32.ToBFloat16();
        using var back16 = fp16.ToFloat32();
        using var backBf = bf16.ToFloat32();

        Assert.Equal(1.5f, back16.AsSpan()[0], 3);
        Assert.Equal(-2.25f, backBf.AsSpan()[1], 2);
        Assert.True(BFloat16.IsNaN(BFloat16.NaN));
        Assert.True(BFloat16.IsInfinity(BFloat16.PositiveInfinity));

        using var lin = new Linear(3, 2, seed: 7);
        using var x = TensorFloatExtensions.RandomUniform([2, 3], -1f, 1f, seed: 8);
        using var opt = new SGD(lin.Parameters, lr: 0.1f, momentum: 0f);
        var scaler = new GradScaler(initScale: 128.0f, growthFactor: 2.0f, backoffFactor: 0.5f, growthInterval: 2);

        // 1. Normal AMP step (should unscale and step)
        float wBefore = lin.Weight.AsSpan()[0];
        using (var amp = new AmpContext(AmpDType.BFloat16))
        using (var tape = new AutogradTape())
        {
            using var xAmp = AmpContext.Autocast(x);
            using var y = lin.Forward(xAmp);
            using var loss = TensorOps.Mean(y);
            using var scaledLoss = scaler.Scale(loss);
            tape.Backward(scaledLoss);
        }

        Assert.True(scaler.Unscale(lin));
        Assert.False(scaler.FoundInf);
        Assert.True(scaler.Step(opt));
        scaler.Update();
        Assert.NotEqual(wBefore, lin.Weight.AsSpan()[0]);

        // 2. Overflow step (Inf grad -> must skip optimizer.Step() and halve ScaleFactor)
        lin.ZeroGrad();
        lin.Weight.Grad!.AsSpan()[0] = float.PositiveInfinity;
        float wLocked = lin.Weight.AsSpan()[0];

        Assert.False(scaler.Unscale(lin));
        Assert.True(scaler.FoundInf);
        Assert.False(scaler.Step(opt));
        Assert.Equal(wLocked, lin.Weight.AsSpan()[0]);
        scaler.Update();
        Assert.Equal(64.0f, scaler.ScaleFactor);
    }
}
