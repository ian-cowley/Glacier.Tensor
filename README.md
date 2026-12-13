![Glacier.Tensor Banner](assets/banner.jpg)

# Glacier.Tensor

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Tensor.svg)](https://www.nuget.org/packages/Glacier.Tensor/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Tensor` is a pure C# N-dimensional strided tensor, reverse-mode autograd, and deep-learning engine for `.NET 10+`.

It stores data in 64-byte-aligned unmanaged `NativeMemoryBlock<T>` slabs with atomic reference counting, pairs a `[ThreadStatic]` `AutogradTape` with vision and sequence layers (`Conv2D`, `BatchNorm2D`, `MultiHeadAttention`, `LSTM`, `GRU`), exports `.safetensors` and ONNX IR v8 protobuf graphs under Native AOT, and dispatches GEMM across CPU SIMD (`AVX-512`/`AVX2`/`AdvSimd`), CUDA (`cuBLAS`, Tensor Core WMMA, Ozaki-II INT8-CRT FP64), Direct3D 12, and Vulkan 1.3.

![Glacier.Tensor Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Tensor
```

```csharp
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;
using Glacier.Tensor.Serialization;

using var x = TensorFloatExtensions.RandomUniform([4, 3, 16, 16], -1f, 1f, seed: 1);
using var targets = TensorFloatExtensions.Ones(4, 8, 8, 8);
using var net = new Sequential(new Conv2D(3, 8, 3, 1, 1, seed: 42), new BatchNorm2D(8), new MaxPool2D(2));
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

## Highlights

Measured on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, Windows 11) with NVIDIA GeForce RTX 4060 Laptop GPU:

| Capability / Benchmark | Scope / Backend | Measured Result | Key Types |
| :--- | :--- | ---: | :--- |
| **GEMM `2048 x 2048` FP32** | CPU (`GemmKernels.MatMul`) | **800.70 GFLOPS** (`21.46 ms`) | `GemmKernels`, `DoubleGemmKernels` |
| **GEMM `2048 x 2048` FP32** | RTX 4060 CUDA / Vulkan / D3D12 Resident | **9.34** / **4.99** / **3.99 TFLOPS** | `DeviceResidentTensor<T>`, `GpuAccelerator` |
| **GEMM `4096 x 4096` FP64** | RTX 4060 Ozaki-II INT8-CRT Resident | **2.04 TFLOPS** (`9.4x` vs DGEMM) | `Fp64GemmMode`, `OzakiFp64GemmKernel` |
| **DL Layers Fwd+Bwd (`ShortRun`)** | `Conv2D` / `BatchNorm2D` / `MHA` / `LSTM` | `7.23` / `1.25` / `2.60` / `2.86 ms` | `Conv2D`, `MultiHeadAttention`, `LSTM`, `GRU` |
| **Autograd, AMP & Serialization** | `.safetensors` + ONNX v8 / Opset 18 (`onnxruntime` PASS) | `0.267 ms` MHA round-trip | `AutogradTape`, `AmpContext`, `OnnxGraphExporter` |

See [docs/benchmarks.md](docs/benchmarks.md) for full BenchmarkDotNet runs, ONNX conformance diffs (`<= 7.15e-7`), and Qwen 2.5 7B LoRA step latencies.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — package install, training loop, and `.safetensors` / `.onnx` export
- [User Manual](docs/manual.md) — broadcasting, reductions, layers, mixed precision, serialization, and GPU residency
- [Architecture](docs/architecture.md) — unmanaged reference counting, `[ThreadStatic]` tape stack, and GPU dispatch
- [Benchmarks](docs/benchmarks.md) — CPU/GPU GEMM sweeps, DL layer timings, and ONNX conformance table
- [Demo Sample](samples/Glacier.Tensor.Demo/Program.cs) & [Changelog](CHANGELOG.md) — runnable sample and release notes

## Part of the Glacier Ecosystem

`Glacier.Tensor` shares zero-copy tabular and GPU primitives across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu)** | Bare-metal CUDA, Direct3D 12, Vulkan, and AMD HIP device execution backends |
| **[Glacier.Compute](https://github.com/ian-cowley/Glacier.Compute)** | SSA graph compiler, shader emitters (PTX, SPIR-V, MSL, HIP), and Ring AllReduce collectives |
| **[Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris)** | Zero-copy columnar DataFrame bridge (`PolarisExtensions`) for tabular feature ingestion |
| **[Glacier.Tune](https://github.com/ian-cowley/Glacier.Tune)** | Pure C# GGUF LoRA fine-tuning, DPO alignment, and adapter merging |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
