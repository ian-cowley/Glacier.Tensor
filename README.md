![Glacier.Tensor Banner](assets/banner.jpg)

# Glacier.Tensor

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Tensor.svg)](https://www.nuget.org/packages/Glacier.Tensor/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Tensor` is a pure C# N-dimensional strided tensor, reverse-mode autograd, and deep-learning engine for `.NET 10+`.

It delivers 64-byte-aligned unmanaged tensors, `AutogradTape` backpropagation, vision and sequence layers, mixed precision, `.safetensors` and `.onnx` export, cache-blocked CPU SIMD GEMM, and GPU compute across CUDA, Direct3D 12, and Vulkan with zero Python or C++ runtime dependencies.

## Install

```bash
dotnet add package Glacier.Tensor
```

## Quick Start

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
    var (_, lossTensor) = LossFunctions.MSELoss(pred, targets);
    using var _loss = lossTensor;

    tape.Backward(lossTensor);
    optimizer.Step();
}

StateDict.FromLayer(net).SaveSafeTensors("vision_ckpt.safetensors");
OnnxGraphExporter.Export(net, [1, 3, 16, 16], "vision_net.onnx");
```

## What You Can Do

| Capability | Description | Key Types |
| :--- | :--- | :--- |
| **Strided Tensors, Broadcasting & Ops** | Up to 8D unmanaged buffers, NumPy broadcasting (`BroadcastShapes`, `Add`/`Sub`/`Mul`/`Div`), reductions (`Sum`, `Mean`, `Max`, `ArgMax`, `Var`), `Concat`, `Stack`, `Gather`, `Scatter`, and `Einsum` | `Tensor<T>`, `NativeMemoryBlock<T>`, `Shape8`, `Strides8`, `TensorOps` |
| **Reverse-Mode Autograd & AMP** | Scoped `[ThreadStatic]` tape stack, `BFloat16` and `Half` casts, `AmpContext`, and `GradScaler` overflow step skipping | `AutogradTape`, `TapeEntry`, `BFloat16`, `AmpContext`, `GradScaler` |
| **Vision, Signal & Norm Layers** | `Conv1D`, `Conv2D` (`im2col` + GEMM), `DepthwiseConv2D`, `ConvTranspose2D`, `MaxPool2D`, `AvgPool2D`, `BatchNorm1D`, `BatchNorm2D` (train/eval + running stats), `GroupNorm`, and `LayerNorm` | `Conv1D`, `Conv2D`, `DepthwiseConv2D`, `ConvTranspose2D`, `MaxPool2D`, `AvgPool2D`, `BatchNorm1D`, `BatchNorm2D`, `GroupNorm` |
| **Sequence & Attention Layers** | `Embedding` (with `paddingIdx`), `ScaledDotProductAttention` (2D/3D/4D/GQA + masks), `MultiHeadAttention`, `LSTM`, and `GRU` with multi-layer BPTT | `Embedding`, `ScaledDotProductAttention`, `MultiHeadAttention`, `LSTM`, `GRU` |
| **Serialization (Native AOT)** | Pure C# `.safetensors` checkpoint reader/writer and direct binary ONNX IR v8 / Opset 18 protobuf exporter | `StateDict`, `SafeTensorsSerializer`, `OnnxGraphExporter` |
| **CPU & GPU Matrix Kernels** | AVX-512 / AVX2 / AdvSimd blocked FP32 & FP64 GEMM plus CUDA, cuBLAS, Tensor Core WMMA, Ozaki-II INT8-CRT FP64 (`2.04 TFLOPS` on RTX 4060), Direct3D 12, and Vulkan compute | `GemmKernels`, `DoubleGemmKernels`, `GpuAccelerator`, `Fp64GemmMode`, `DeviceResidentTensor<T>`, `GpuTarget` |
| **Losses, Optimizers & Interop** | MSE, BCE, `BinaryCrossEntropyWithLogits`, CrossEntropy, `FusedCrossEntropyLoss`, `AdamW`, `SGD`, `Glacier.Polaris` frames, and `Glacier.Compute` ring AllReduce | `LossFunctions`, `FusedCrossEntropyLoss`, `AdamW`, `SGD`, `PolarisExtensions`, `GlacierDistributedTensorExtensions` |

## Platform & Compatibility

- Targets `.NET 10` (`<IsAotCompatible>true</IsAotCompatible>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`).
- CPU kernels run on x64 (`AVX-512`, `AVX2`, scalar fallback) and ARM64 (`AdvSimd`).
- GPU GEMM supports NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), NVIDIA Tensor Cores (`sm_75+`), Direct3D 12 Compute (Windows), and Vulkan 1.3.

## Benchmarks

Measured on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, Windows 11) with NVIDIA GeForce RTX 4060 Laptop GPU:

| Benchmark | Backend | Latency | Throughput / Alloc |
| :--- | :--- | ---: | ---: |
| **GEMM `1024 x 1024` FP32** | CPU (`GemmKernels.MatMul`) | `3.75 ms` | **572.98 GFLOPS** |
| **GEMM `2048 x 2048` FP32** | CPU (`GemmKernels.MatMul`) | `21.46 ms` | **800.70 GFLOPS** |
| **GEMM `2048 x 2048` FP32** | RTX 4060 Resident (`DeviceResidentTensor`) | `1.839 ms` | **9.34 TFLOPS** |
| **GEMM `2048 x 2048` FP32** | Vulkan 1.3 Resident (`VulkanGemmKernel`) | `3.440 ms` | **4.99 TFLOPS** |
| **GEMM `2048 x 2048` FP32** | D3D12 Resident (`D3D12GemmKernel`) | `4.300 ms` | **3.99 TFLOPS** |
| **GEMM `4096 x 4096` FP64** | RTX 4060 Ozaki-II INT8-CRT Resident | `67.47 ms` | **2.04 TFLOPS (`9.4x` vs DGEMM)** |
| **`Conv2D` Fwd+Bwd `[4,32,32,32]->64`** | CPU (`DeepLearningBenchmarks`, ShortRun) | `7.233 ms` | `22.93 KB` alloc |
| **`BatchNorm2D` Fwd+Bwd `[4,64,32,32]`** | CPU (`DeepLearningBenchmarks`, ShortRun) | `1.250 ms` | `18.84 KB` alloc |
| **`MultiHeadAttention` Fwd+Bwd `[4,32,128]`** | CPU (`DeepLearningBenchmarks`, ShortRun) | `2.598 ms` | `112.63 KB` alloc |
| **`LSTM` Fwd+Bwd `[4,24,64]->128`** | CPU (`DeepLearningBenchmarks`, ShortRun) | `2.857 ms` | `130.74 KB` alloc |
| **`SafeTensorsSerializer` Round-Trip (`MHA`)** | CPU (`DeepLearningBenchmarks`, ShortRun) | `0.267 ms` | `1,260 KB` alloc |

### ONNX Export Conformance (`onnx.checker` + `onnxruntime 1.32.0`)

Verified with `tests/Glacier.Tensor.Tests/Fixtures/check_onnx_export.py` against `onnx 1.23.2` and `onnxruntime 1.32.0`:

| Model | Verified Layers | Max Abs Diff | Max Rel Diff | Status |
| :--- | :--- | ---: | ---: | :---: |
| **`mlp_linear_gelu`** | `Sequential`, `Linear`, `GELU` | `5.960e-08` | `4.449e-06` | **PASS** |
| **`cnn_conv_bn_relu_pool`** | `Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D` | `7.153e-07` | `6.610e-06` | **PASS** |
| **`mha`** / **`mha_causal`** | `MultiHeadAttention` (standard & causal) | `2.384e-07` | `6.556e-06` | **PASS** |
| **`lstm`** | `LSTM` | `5.960e-08` | `2.254e-07` | **PASS** |
| **`gru_layernorm`** | `GRU`, `LayerNorm` | `3.576e-07` | `1.335e-06` | **PASS** |

> [!NOTE]
> `Conv1D`, `DepthwiseConv2D`, `ConvTranspose2D`, `AvgPool2D`, `BatchNorm1D`, `GroupNorm`, `Embedding`, `LoraLinear`, `SiLU`, and `Sigmoid` ONNX export paths are experimental — not yet validated against `onnxruntime`.

See [docs/benchmarks.md](docs/benchmarks.md) for full BenchmarkDotNet results, ONNX conformance details, copied vs. resident GPU numbers, and Qwen 2.5 7B LoRA step latencies.

## Documentation

- [User Manual](docs/manual.md) — tensors, broadcasting, reductions, layers, mixed precision, serialization, GPU execution, and diagnostics
- [Architecture](docs/architecture.md) — unmanaged reference counting, thread-static tape stack, layer kernels, serialization, and GPU dispatch
- [Benchmarks](docs/benchmarks.md) — hardware/OS/.NET spec and measured CPU/GPU/DL results
- [Changelog](CHANGELOG.md) — release history

## License & Credits

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
