using System;
using System.Collections.Generic;
using BenchmarkDotNet.Attributes;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Serialization;

namespace Glacier.Tensor.Benchmarks;

[MemoryDiagnoser]
public class DeepLearningBenchmarks : IDisposable
{
    private Conv2D? _conv2d;
    private Tensor<float>? _convIn;

    private BatchNorm2D? _bn2d;
    private Tensor<float>? _bnIn;

    private MultiHeadAttention? _mha;
    private Tensor<float>? _mhaIn;

    private LSTM? _lstm;
    private Tensor<float>? _lstmIn;

    private StateDict? _stateDict;
    private byte[]? _safeTensorsBytes;

    [GlobalSetup]
    public void Setup()
    {
        _conv2d = new Conv2D(inChannels: 32, outChannels: 64, kernelSize: 3, stride: 1, padding: 1, seed: 1);
        _convIn = TensorFloatExtensions.RandomUniform([4, 32, 32, 32], -1f, 1f, seed: 2);

        _bn2d = new BatchNorm2D(numFeatures: 64);
        _bnIn = TensorFloatExtensions.RandomUniform([4, 64, 32, 32], -1f, 1f, seed: 3);

        _mha = new MultiHeadAttention(embedDim: 128, numHeads: 4, seed: 4);
        _mhaIn = TensorFloatExtensions.RandomUniform([4, 32, 128], -1f, 1f, seed: 5);

        _lstm = new LSTM(inputSize: 64, hiddenSize: 128, numLayers: 1, batchFirst: true, seed: 6);
        _lstmIn = TensorFloatExtensions.RandomUniform([4, 24, 64], -1f, 1f, seed: 7);

        _stateDict = StateDict.FromLayer(_mha);
        _safeTensorsBytes = SafeTensorsSerializer.ToBytes(_stateDict);
    }

    [Benchmark(Description = "Conv2D Fwd+Bwd [4,32,32,32]->64")]
    public float Conv2D_ForwardBackward()
    {
        _conv2d!.ZeroGrad();
        _convIn!.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(_convIn);
        using var y = _conv2d.Forward(_convIn);
        tape.Backward(y);
        return y.AsSpan()[0];
    }

    [Benchmark(Description = "BatchNorm2D Fwd+Bwd [4,64,32,32]")]
    public float BatchNorm2D_ForwardBackward()
    {
        _bn2d!.ZeroGrad();
        _bnIn!.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(_bnIn);
        using var y = _bn2d.Forward(_bnIn);
        tape.Backward(y);
        return y.AsSpan()[0];
    }

    [Benchmark(Description = "MultiHeadAttention Fwd+Bwd [4,32,128] 4h")]
    public float MultiHeadAttention_ForwardBackward()
    {
        _mha!.ZeroGrad();
        _mhaIn!.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(_mhaIn);
        using var y = _mha.Forward(_mhaIn);
        tape.Backward(y);
        return y.AsSpan()[0];
    }

    [Benchmark(Description = "LSTM Fwd+Bwd [4,24,64]->128")]
    public float LSTM_ForwardBackward()
    {
        _lstm!.ZeroGrad();
        _lstmIn!.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(_lstmIn);
        using var y = _lstm.Forward(_lstmIn);
        tape.Backward(y);
        return y.AsSpan()[0];
    }

    [Benchmark(Description = "SafeTensorsSerializer RoundTrip (MHA)")]
    public int SafeTensors_RoundTrip()
    {
        byte[] bytes = SafeTensorsSerializer.ToBytes(_stateDict!);
        var loaded = SafeTensorsSerializer.FromBytes(bytes);
        var baseline = SafeTensorsSerializer.FromBytes(_safeTensorsBytes!);
        return loaded.Count + baseline.Count;
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _conv2d?.Dispose();
        _convIn?.Dispose();
        _bn2d?.Dispose();
        _bnIn?.Dispose();
        _mha?.Dispose();
        _mhaIn?.Dispose();
        _lstm?.Dispose();
        _lstmIn?.Dispose();
        _safeTensorsBytes = null;
    }

    public void Dispose() => Cleanup();
}
