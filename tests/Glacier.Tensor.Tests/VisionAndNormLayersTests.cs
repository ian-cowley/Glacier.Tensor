using System;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Xunit;

namespace Glacier.Tensor.Tests;

public class VisionAndNormLayersTests
{
    [Fact]
    public void Conv1D_MatchesFiniteDifferences()
    {
        using var conv = new Conv1D(inChannels: 4, outChannels: 2, kernelSize: 3, stride: 2, padding: 1, dilation: 1, groups: 2, bias: true, seed: 11);
        using var x = TensorFloatExtensions.RandomUniform([2, 4, 7], -1f, 1f, seed: 12);

        using var probe = conv.Forward(x);
        Assert.Equal(new Shape8([2, 2, 4]), probe.Shape);
        var wOut = FiniteDiffHelper.DeterministicWeights((int)probe.ElementCount, seed: 13);
        using var wOutT = Tensor<float>.FromArray(wOut, probe.Shape.ToArray());

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            conv.ZeroGrad();
            using var y = conv.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = conv.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, label: "conv1d_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(conv.Weight, Eval, label: "conv1d_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(conv.Bias!, Eval, label: "conv1d_b");
    }

    [Fact]
    public void Conv2D_MatchesFiniteDifferences()
    {
        using var conv = new Conv2D(inChannels: 4, outChannels: 6, kernelSize: (3, 2), stride: (1, 2), padding: (1, 0), dilation: (1, 1), groups: 2, bias: true, seed: 21);
        using var x = TensorFloatExtensions.RandomUniform([2, 4, 5, 5], -1f, 1f, seed: 22);

        using var probe = conv.Forward(x);
        Assert.Equal(new Shape8([2, 6, 5, 2]), probe.Shape);
        var wOut = FiniteDiffHelper.DeterministicWeights((int)probe.ElementCount, seed: 23);
        using var wOutT = Tensor<float>.FromArray(wOut, probe.Shape.ToArray());

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            conv.ZeroGrad();
            using var y = conv.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = conv.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, label: "conv2d_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(conv.Weight, Eval, label: "conv2d_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(conv.Bias!, Eval, label: "conv2d_b");
    }

    [Fact]
    public void DepthwiseConv2D_MatchesFiniteDifferences()
    {
        using var dw = new DepthwiseConv2D(inChannels: 3, kernelSize: 3, depthMultiplier: 2, stride: 1, padding: 1, dilation: 1, bias: true, seed: 31);
        using var x = TensorFloatExtensions.RandomUniform([2, 3, 4, 4], -1f, 1f, seed: 32);

        using var probe = dw.Forward(x);
        Assert.Equal(new Shape8([2, 6, 4, 4]), probe.Shape);
        var wOut = FiniteDiffHelper.DeterministicWeights((int)probe.ElementCount, seed: 33);
        using var wOutT = Tensor<float>.FromArray(wOut, probe.Shape.ToArray());

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            dw.ZeroGrad();
            using var y = dw.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = dw.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, label: "dwconv2d_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(dw.Weight, Eval, label: "dwconv2d_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(dw.Bias!, Eval, label: "dwconv2d_b");
    }

    [Fact]
    public void ConvTranspose2D_MatchesFiniteDifferences()
    {
        using var ct = new ConvTranspose2D(inChannels: 3, outChannels: 2, kernelSize: 3, stride: 2, padding: 1, outputPadding: 1, dilation: 1, groups: 1, bias: true, seed: 41);
        using var x = TensorFloatExtensions.RandomUniform([2, 3, 3, 3], -1f, 1f, seed: 42);

        using var probe = ct.Forward(x);
        Assert.Equal(new Shape8([2, 2, 6, 6]), probe.Shape);
        var wOut = FiniteDiffHelper.DeterministicWeights((int)probe.ElementCount, seed: 43);
        using var wOutT = Tensor<float>.FromArray(wOut, probe.Shape.ToArray());

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            ct.ZeroGrad();
            using var y = ct.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = ct.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, label: "convT2d_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(ct.Weight, Eval, label: "convT2d_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(ct.Bias!, Eval, label: "convT2d_b");
    }

    [Fact]
    public void MaxPool2D_And_AvgPool2D_MatchFiniteDifferences()
    {
        // Use distinct values so MaxPool2D has unique maxima near eps perturbations
        using var x = Tensor<float>.FromArray(
            [1.1f, 2.3f, 0.5f, 3.7f,
             4.2f, 0.9f, 5.1f, 2.8f,
             1.6f, 6.4f, 3.3f, 0.2f,
             2.5f, 1.9f, 4.8f, 7.0f], 1, 1, 4, 4);

        using var mp = new MaxPool2D(kernelSize: 2, stride: 2, padding: 0);
        using var probeMp = mp.Forward(x);
        Assert.Equal(new Shape8([1, 1, 2, 2]), probeMp.Shape);
        Assert.Equal([4.2f, 5.1f, 6.4f, 7.0f], probeMp.ToArray());

        var wPool = FiniteDiffHelper.DeterministicWeights(4, seed: 51);
        using var wPoolT = Tensor<float>.FromArray(wPool, 1, 1, 2, 2);

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            using var y = mp.Forward(x);
            using var weighted = TensorOps.Multiply(y, wPoolT);
            tape.Backward(weighted);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, () =>
        {
            using var y = mp.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wPool);
        }, label: "maxpool2d_x");

        foreach (bool includePad in new[] { true, false })
        {
            x.Grad?.Fill(0f);
            using var ap = new AvgPool2D(kernelSize: 2, stride: 2, padding: 1, countIncludePad: includePad);
            using var probeAp = ap.Forward(x);
            var wAp = FiniteDiffHelper.DeterministicWeights((int)probeAp.ElementCount, seed: 52);
            using var wApT = Tensor<float>.FromArray(wAp, probeAp.Shape.ToArray());

            using (var tape = new AutogradTape())
            {
                tape.Watch(x);
                using var y = ap.Forward(x);
                using var weighted = TensorOps.Multiply(y, wApT);
                tape.Backward(weighted);
            }

            FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, () =>
            {
                using var y = ap.Forward(x);
                return FiniteDiffHelper.WeightedSum(y, wAp);
            }, label: $"avgpool2d_pad{includePad}_x");
        }
    }

    [Fact]
    public void BatchNorm1D_TrainAndEval_MatchFiniteDifferences()
    {
        using var bn = new BatchNorm1D(numFeatures: 3, eps: 1e-4f, momentum: 0.2f);
        bn.Weight!.AsSpan()[0] = 1.2f;
        bn.Weight.AsSpan()[1] = 0.8f;
        bn.Bias!.AsSpan()[2] = -0.3f;

        using var x = TensorFloatExtensions.RandomUniform([3, 3, 4], -1.5f, 1.5f, seed: 61);
        var wOut = FiniteDiffHelper.DeterministicWeights(36, seed: 62);
        using var wOutT = Tensor<float>.FromArray(wOut, 3, 3, 4);

        // Train mode backward
        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            bn.ZeroGrad();
            using var y = bn.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        // Running stats must have moved from 0 / 1
        Assert.NotEqual(0.0f, bn.RunningMean!.AsSpan()[0]);
        Assert.NotEqual(1.0f, bn.RunningVar!.AsSpan()[0]);
        Assert.Equal(1L, bn.NumBatchesTracked);

        // Freeze running stats tracking during finite-diff evaluation of train mode
        using var bnCheck = new BatchNorm1D(numFeatures: 3, eps: 1e-4f, momentum: 0.2f, affine: true, trackRunningStats: false);
        bnCheck.Weight!.AsSpan()[0] = 1.2f;
        bnCheck.Weight.AsSpan()[1] = 0.8f;
        bnCheck.Bias!.AsSpan()[2] = -0.3f;

        using (var tape = new AutogradTape())
        {
            x.Grad?.Fill(0f);
            tape.Watch(x);
            bnCheck.ZeroGrad();
            using var y = bnCheck.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float EvalTrain()
        {
            using var y = bnCheck.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, EvalTrain, eps: 1e-3f, absTol: 1e-2f, label: "bn1d_train_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bnCheck.Weight, EvalTrain, label: "bn1d_train_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bnCheck.Bias, EvalTrain, label: "bn1d_train_b");

        // Eval mode backward
        bn.Training = false;
        x.Grad?.Fill(0f);
        bn.ZeroGrad();
        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            using var y = bn.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float EvalEval()
        {
            using var y = bn.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, EvalEval, label: "bn1d_eval_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bn.Weight, EvalEval, label: "bn1d_eval_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bn.Bias, EvalEval, label: "bn1d_eval_b");
    }

    [Fact]
    public void BatchNorm2D_TrainAndEval_MatchFiniteDifferences()
    {
        using var bn = new BatchNorm2D(numFeatures: 2, eps: 1e-4f, momentum: 0.1f);
        bn.Weight!.AsSpan()[0] = 1.4f;
        bn.Bias!.AsSpan()[1] = 0.5f;

        using var x = TensorFloatExtensions.RandomUniform([2, 2, 3, 3], -1.5f, 1.5f, seed: 71);
        var wOut = FiniteDiffHelper.DeterministicWeights(36, seed: 72);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 2, 3, 3);

        // Run one warmup pass so running stats update, then test eval mode
        using (var warmup = bn.Forward(x)) { }
        Assert.Equal(1L, bn.NumBatchesTracked);

        using var bnTrain = new BatchNorm2D(numFeatures: 2, eps: 1e-4f, trackRunningStats: false);
        bnTrain.Weight!.AsSpan()[0] = 1.4f;
        bnTrain.Bias!.AsSpan()[1] = 0.5f;

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            bnTrain.ZeroGrad();
            using var y = bnTrain.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float EvalTrain()
        {
            using var y = bnTrain.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, EvalTrain, eps: 1e-3f, absTol: 1e-2f, label: "bn2d_train_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bnTrain.Weight, EvalTrain, label: "bn2d_train_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bnTrain.Bias, EvalTrain, label: "bn2d_train_b");

        bn.Training = false;
        x.Grad?.Fill(0f);
        bn.ZeroGrad();
        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            using var y = bn.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float EvalMode()
        {
            using var y = bn.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, EvalMode, label: "bn2d_eval_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bn.Weight, EvalMode, label: "bn2d_eval_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(bn.Bias, EvalMode, label: "bn2d_eval_b");
    }

    [Fact]
    public void GroupNorm_MatchesFiniteDifferences()
    {
        using var gn = new GroupNorm(numGroups: 2, numChannels: 4, eps: 1e-4f);
        gn.Weight!.AsSpan()[0] = 1.3f;
        gn.Weight.AsSpan()[2] = 0.7f;
        gn.Bias!.AsSpan()[1] = -0.4f;

        using var x = TensorFloatExtensions.RandomUniform([2, 4, 3, 2], -1.5f, 1.5f, seed: 81);
        var wOut = FiniteDiffHelper.DeterministicWeights(48, seed: 82);
        using var wOutT = Tensor<float>.FromArray(wOut, 2, 4, 3, 2);

        using (var tape = new AutogradTape())
        {
            tape.Watch(x);
            gn.ZeroGrad();
            using var y = gn.Forward(x);
            using var weighted = TensorOps.Multiply(y, wOutT);
            tape.Backward(weighted);
        }

        float Eval()
        {
            using var y = gn.Forward(x);
            return FiniteDiffHelper.WeightedSum(y, wOut);
        }

        FiniteDiffHelper.AssertGradMatchesFiniteDiff(x, Eval, eps: 1e-3f, absTol: 1e-2f, label: "groupnorm_x");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(gn.Weight, Eval, label: "groupnorm_w");
        FiniteDiffHelper.AssertGradMatchesFiniteDiff(gn.Bias, Eval, label: "groupnorm_b");
    }
}
