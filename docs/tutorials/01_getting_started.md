# Getting Started with Glacier.Tensor

This guide shows how to install `Glacier.Tensor`, train a small convolutional network with `AutogradTape`, and export both `.safetensors` weights and an `.onnx` graph in pure C#.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- Windows, Linux, or macOS (x64 or ARM64); optional CUDA, AMD ROCm/HIP, Direct3D 12, or Vulkan driver for GPU acceleration

## Step 1: Add the Package

Create a new console project and install `Glacier.Tensor`:

```bash
dotnet new console -n TensorQuickStart
cd TensorQuickStart
dotnet add package Glacier.Tensor
```

## Step 2: Run Your First Training Loop & Export

Replace `Program.cs` with the following snippet:

```csharp
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;
using Glacier.Tensor.Serialization;

using var x = TensorFloatExtensions.RandomUniform([4, 3, 16, 16], -1f, 1f, seed: 1);
using var targets = TensorFloatExtensions.Ones(4, 8, 8, 8);

using var net = new Sequential(
    new Conv2D(3, 8, kernelSize: 3, stride: 1, padding: 1, seed: 42),
    new BatchNorm2D(8),
    new MaxPool2D(kernelSize: 2)
);
using var optimizer = new AdamW(net.Parameters, lr: 0.01f);

for (int epoch = 0; epoch < 10; epoch++)
{
    optimizer.ZeroGrad();
    using var tape = new AutogradTape();
    foreach (var p in net.Parameters) tape.Watch(p);

    using var pred = net.Forward(x);
    var (lossValue, lossTensor) = LossFunctions.MSELoss(pred, targets);
    using var _loss = lossTensor;

    tape.Backward(lossTensor);
    optimizer.Step();
    Console.WriteLine($"Epoch {epoch + 1}: MSE = {lossValue:F6}");
}

StateDict.FromLayer(net).SaveSafeTensors("vision_ckpt.safetensors");
OnnxGraphExporter.Export(net, [1, 3, 16, 16], "vision_net.onnx");
```

Run it with `dotnet run -c Release`. Every `Tensor<T>` wraps a reference-counted 64-byte aligned `NativeMemoryBlock<T>`, so `using` blocks release unmanaged memory deterministically without waiting for garbage collection.

## Step 3: Run the Repository Demo & Tests

If you cloned the repository, you can run the included multi-experiment sample and test suite directly:

```bash
dotnet run -c Release --project samples/Glacier.Tensor.Demo/Glacier.Tensor.Demo.csproj
dotnet test Glacier.Tensor.slnx -c Release
```

## Next Steps

- Continue to [Tutorial 02: Glacier.Tensor v2.0 Deep Dive](02_v2_deep_dive.md) for zero-copy strided/broadcast views, `Half`/`BFloat16`, `FlashAttentionKernels`, `CheckpointScope`, and `GpuBuffer<T>`/`DeviceSync`.
- Read the [User Manual](../manual.md) for broadcasting rules, `AmpContext` mixed precision (`Half`/`BFloat16`), `CheckpointScope`, fused FlashAttention, `MultiHeadAttention`, `LSTM`/`GRU`, and multi-backend `DeviceResidentTensor<T>`.
- Review [Architecture](../architecture.md) to inspect unmanaged reference counting, slab reuse, and the `[ThreadStatic]` autograd tape stack.
- Check [Benchmarks](../benchmarks.md) for CPU SIMD, CUDA, AMD HIP, Vulkan, D3D12, FP16/BF16, FlashAttention, and Ozaki-II FP64 GEMM numbers.
