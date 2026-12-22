![Glacier.Tensor Banner](assets/banner.jpg)

# Glacier.Tensor

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Tensor.svg)](https://www.nuget.org/packages/Glacier.Tensor/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Tensor` is a pure C# N-dimensional strided tensor, reverse-mode autograd, and deep-learning engine for `.NET 10+` (`v2.1.0`, powered by `Glacier.Gpu v2.1.0`).

It stores data in 64-byte-aligned (`16 KiB` page-aligned on macOS/iOS for zero-copy Metal UMA binding) unmanaged `NativeMemoryBlock<T>` slabs with atomic reference counting, pairs a `[ThreadStatic]` `AutogradTape` (supporting `CheckpointScope` gradient checkpointing and `Reset()` slab reuse) with vision and sequence layers (`Conv2D`, `BatchNorm2D`, `MultiHeadAttention`, `LSTM`, `GRU`), runs fused FlashAttention-style tiled attention and native `Half`/`BFloat16` GPU GEMM, exports `.safetensors` and ONNX IR v8 protobuf graphs under Native AOT (`IsAotCompatible` + trim/AOT analyzers), and dispatches unified `DeviceResidentTensor<T>` compute across CPU SIMD (`AVX-512`/`AVX2`/`AdvSimd.Arm64`), NVIDIA CUDA (`cuBLAS`, Tensor Core `sm_75`/`sm_80` PTX, Ozaki-II INT8-CRT FP64), AMD ROCm/HIP (7-arch COv5 `.hsaco` RDNA3/3.5/4 WMMA & CDNA MFMA), Apple Silicon Metal 4 (`MTLGPUFamilyApple11` `mpp::tensor_ops::matmul2d` Neural Accelerators + `simdgroup_matrix` zero-copy UMA), Direct3D 12, and Vulkan 1.3.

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

Measured in Release on **AMD Ryzen AI 9 HX 370 + RTX 4060 Laptop (`sm_89`) + Radeon 890M (`gfx1150`)** (Windows 11 & EVO-X1 Fedora 45 ROCm 7.2) and **Apple M6 (`Apple11` Metal 4, 12C ARM64, 32 GiB UMA)** (macOS 27.3):

| Capability / Benchmark | Scope / Backend | Measured Result | Key Types |
| :--- | :--- | ---: | :--- |
| **CPU Cache-Blocked GEMM FP32** | HX 370 AVX-512 (`2048³` / `1024³`) · **M6 ARM64 NEON (`1024³`)** | **758.5** / **621.5** · **566.1 GFLOPS** | `GemmKernels`, `DoubleGemmKernels` |
| **GPU Resident GEMM `1024³` FP32** | CUDA / Vulkan / **890M HIP** (Linux·Win) / **M6 Metal 4** / D3D12 | **7.88** / **3.85** / **3.61·2.71** / **3.55** / **1.59 TFLOPS** | `DeviceResidentTensor<T>`, `GpuAccelerator` |
| **GPU Resident GEMM `2048³` FP32** | CUDA / Vulkan / **M6 Metal 4** / **890M HIP** (Win·Linux) / D3D12 | **9.34** / **4.99** / **4.77** / **4.04·3.54** / **3.99 TFLOPS** | `MetalGemmKernel`, `HipGemmKernel` |
| **Native FP16 / BF16 GPU GEMM** | **M6 Metal 4** (`2048³` · `4096³` FP16) · **890M HIP WMMA** (`2048³`) · CUDA (`1024³`) | **16.87/16.77** (**19.34** `4K`) · **9.36/9.50** · **5.15/4.67 TFLOPS** | `DeviceResidentTensorHalfExtensions`, `DeviceResidentTensorBFloat16Extensions` |
| **Fused FlashAttention** | **890M HIP** (Linux·Win) / CUDA / CPU `[2,8,512,64]` · **M6 Metal 4** `[1,8,512,64]` | **0.51·0.78** / **3.11** / **3.66 ms** · **0.90 ms (596 GFLOPS)** | `FlashAttentionKernels`, `DeviceResidentTensorAttentionExtensions` |
| **GEMM `4096 x 4096` FP64** | RTX 4060 Ozaki-II INT8-CRT Resident | **1.98 TFLOPS** (`9.2x` vs DGEMM) | `Fp64GemmMode`, `OzakiFp64GemmKernel` |
| **Gradient Checkpointing + Autograd** | `CheckpointScope` + `AutogradTape.Reset()` (50 steps) | **0.580 ms/step** (`100%` grad parity) | `CheckpointScope`, `AutogradScratchWorkspace` |
| **DL Layers & Serialization** | `Conv2D` / `BatchNorm2D` / `MHA` / `LSTM` / ONNX (`onnxruntime` PASS) | `0.267 ms` MHA `.safetensors` | `AutogradTape`, `AmpContext`, `OnnxGraphExporter` |

See [docs/benchmarks.md](docs/benchmarks.md) for full BenchmarkDotNet runs, ONNX conformance diffs (`<= 7.15e-7`), multi-backend GPU tables, and Qwen 2.5 7B LoRA step latencies.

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
| **[Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu)** | Bare-metal CUDA, Direct3D 12, Vulkan, AMD HIP, and Apple Metal 4 device execution backends |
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
