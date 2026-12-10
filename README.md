![Glacier.Tensor Banner](assets/banner.jpg)

# Glacier.Tensor

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Tensor.svg)](https://www.nuget.org/packages/Glacier.Tensor/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Tensor` is an N-dimensional strided tensor, reverse-mode autograd, and neural-network kernel library written in pure C# for .NET 10+.

It provides unmanaged 64-byte-aligned tensors with zero-copy slicing and transposition, an autograd tape with nested scope isolation, cache-blocked CPU SIMD GEMM, GPU matrix multiplication across CUDA, Direct3D 12, and Vulkan, plus built-in layers, losses, LoRA adapters, and optimizers with no Python or C++ runtime dependencies.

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

using var x = TensorFloatExtensions.RandomUniform([32, 8], -1f, 1f, seed: 1);
using var targets = Tensor<float>.Zeros(32, 3);
for (int i = 0; i < 32; i++) targets[i, i % 3] = 1.0f;

using var l1 = new Linear(inFeatures: 8, outFeatures: 16, seed: 42);
using var l2 = new Linear(inFeatures: 16, outFeatures: 3, seed: 43);
var parameters = new[] { l1.Weight, l1.Bias, l2.Weight, l2.Bias };
using var optimizer = new AdamW(parameters, lr: 0.05f);

for (int epoch = 0; epoch < 25; epoch++)
{
    optimizer.ZeroGrad();

    using var tape = new AutogradTape();
    foreach (var p in parameters) tape.Watch(p);

    using var h1 = l1.Forward(x);
    using var act = TensorOps.GELU(h1);
    using var logits = l2.Forward(act);
    var (_, lossTensor) = LossFunctions.CrossEntropy(logits, targets);
    using var _loss = lossTensor;

    tape.Backward(lossTensor);
    optimizer.Step();
}
```

## What You Can Do

| Capability | Description | Key Types |
| :--- | :--- | :--- |
| **Strided Tensors & Views** | Up to 8D unmanaged buffers (`Shape8`, `Strides8`) with reference-counted slices, reshapes, transposes, and `SiLU`/`Dropout` ops | `Tensor<T>`, `NativeMemoryBlock<T>`, `Shape8`, `Strides8`, `TensorOps` |
| **Reverse-Mode Autograd** | Scoped `[ThreadStatic]` tape stack supporting nested inner tapes, owned mask tracking, and reusable scratch workspaces | `AutogradTape`, `TapeEntry`, `AutogradOp`, `AutogradScratchWorkspace` |
| **Layers, LoRA & Optimizers** | Prebuilt dense, normalization, and low-rank adapter layers with AdamW, SGD, gradient clipping, and cosine annealing | `Linear`, `LoraLinear`, `LayerNorm`, `Sequential`, `AdamW`, `SGD`, `OptimizerUtilities` |
| **Losses & Fused Cross-Entropy** | Mean squared error, BCE, `BinaryCrossEntropyWithLogits`, cross-entropy, categorical cross-entropy, Brier/ECE, and tiled LM-head cross-entropy | `LossFunctions`, `FusedCrossEntropyLoss` |
| **CPU & GPU Matrix Kernels** | AVX-512 / AVX2 / AdvSimd blocked FP32 & FP64 GEMM plus CUDA, cuBLAS, Tensor Core WMMA, Ozaki-II INT8-CRT FP64 emulation (`2.04 TFLOPS` on RTX 4060), Direct3D 12, and Vulkan compute | `GemmKernels`, `DoubleGemmKernels`, `GpuAccelerator`, `Fp64GemmMode`, `DeviceResidentTensor<T>`, `GpuTarget` |
| **Ecosystem Interop** | Zero-copy/direct conversion with `Glacier.Polaris` data frames and `Glacier.Compute` ring AllReduce | `PolarisExtensions`, `GlacierDistributedTensorExtensions` |

## Platform & Compatibility

- Targets `.NET 10` (`<IsAotCompatible>true</IsAotCompatible>`, `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`).
- CPU kernels execute on x64 (`AVX-512`, `AVX2`, scalar fallback) and ARM64 (`AdvSimd`).
- GPU GEMM supports NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`), NVIDIA Tensor Cores (`sm_75+`), Direct3D 12 Compute (Windows), and Vulkan 1.3 (`GpuTarget` routes `Auto`, `Cpu`, `Nvidia`, `NvidiaTensorCore`, `Direct3D12`, `Vulkan`, `Amd`, or `DualGpu`).

## Benchmarks

Measured with `dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release` on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, Windows 11) with NVIDIA GeForce RTX 4060 Laptop GPU:

| Benchmark | Backend | Latency | Throughput |
| :--- | :--- | ---: | ---: |
| **GEMM `1024 x 1024` FP32** | CPU (`GemmKernels.MatMul`) | `3.75 ms` | **572.98 GFLOPS** |
| **GEMM `2048 x 2048` FP32** | CPU (`GemmKernels.MatMul`) | `21.46 ms` | **800.70 GFLOPS** |
| **GEMM `2048 x 2048` FP32** | RTX 4060 Resident (`DeviceResidentTensor`) | `1.839 ms` | **9.34 TFLOPS** |
| **GEMM `2048 x 2048` FP32** | Vulkan 1.3 Resident (`VulkanGemmKernel`) | `3.440 ms` | **4.99 TFLOPS** |
| **GEMM `2048 x 2048` FP32** | D3D12 Resident (`D3D12GemmKernel`) | `4.300 ms` | **3.99 TFLOPS** |
| **GEMM `4096 x 4096` FP64** | CPU AVX-512 (`DoubleGemmKernels.MatMul`) | `677.28 ms` | **202.9 GFLOPS** |
| **GEMM `4096 x 4096` FP64** | RTX 4060 Native `cublasDgemm` Resident | `637.54 ms` | **215.6 GFLOPS** |
| **GEMM `4096 x 4096` FP64** | RTX 4060 Ozaki-II INT8-CRT Resident (`DeviceResidentTensor<double>.MatMul`) | `67.47 ms` | **2.04 TFLOPS (`9.4x` vs DGEMM, `frobRel=2.14e-15`)** |
| **Autograd MLP `64x128->256->16`** | CPU (`Linear`+`LayerNorm`+`GELU`+`CrossEntropy`+`AdamW`) | `0.534 ms/step` | `7,041 B/step` alloc |
| **`SiLU` Fwd+Bwd `1024x1024`** | CPU (`TensorOps.SiLU` + `AutogradTape`) | `1.994 ms` | `525.8M elems/s` |
| **`BinaryCrossEntropyWithLogits` `1024x1024`** | CPU (`LossFunctions.BinaryCrossEntropyWithLogits`) | `21.845 ms` | `48.0M elems/s` |

See [docs/benchmarks.md](docs/benchmarks.md) for copied vs. resident CUDA/D3D12/Vulkan numbers and Qwen 2.5 7B LoRA step latencies.

## Documentation

- [User Manual](docs/manual.md) — tensors, views, autograd, layers, losses, GPU execution, Polaris interop, and diagnostics
- [Architecture](docs/architecture.md) — unmanaged reference counting, thread-static tape stack, SIMD GEMM tiling, and GPU dispatch
- [Benchmarks](docs/benchmarks.md) — complete hardware/OS/.NET spec and measured CPU/CUDA/D3D12/Vulkan results
- [Changelog](CHANGELOG.md) — release history

## License & Credits

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
