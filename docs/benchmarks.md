# Glacier.Tensor Benchmarks

All measurements below come from physical hardware execution using the `Glacier.Tensor.Benchmarks` harness.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6, `sm_89`)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64)

## Reproduce Locally

```bash
# Full console benchmark suite (CPU GEMM, Autograd MLP, LoRA layers, CUDA, D3D12, Vulkan)
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release

# BenchmarkDotNet GEMM suite
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --bdn
```

---

## 1. CPU Cache-Blocked GEMM (`GemmKernels.MatMul`)

Uses an `8x32` 4x-unrolled AVX-512 microkernel (`16` ZMM accumulators), per-split B-panel packing across `128`-wide blocks to avoid redundant copies across `M` blocks, and skips reading `C` on the first `K` tile.

| Matrix Size | Average Latency | Throughput |
| :--- | ---: | ---: |
| `256 x 256` FP32 | `0.18 ms` | **184.53 GFLOPS** |
| `512 x 512` FP32 | `0.68 ms` | **396.69 GFLOPS** |
| `1024 x 1024` FP32 | `3.74 ms` | **574.23 GFLOPS** |
| `2048 x 2048` FP32 | `24.02 ms` | **715.15 GFLOPS** |

## 2. Autograd Training & CPU LoRA Projection Steps

Thread-static slab pooling in `AutogradScratchArena`, allocation-free backward dispatch helpers, rank-`R` pre-scaling in `LoraLinear`, and multi-threaded SIMD `MSELoss` forward/backward passes reduce per-step overhead on CPU training workloads.

| Workload | Scope | Avg Step Latency | Notes |
| :--- | :--- | ---: | :--- |
| **Autograd MLP Step** | Batch `64`, `128 -> 256 (LayerNorm+GELU) -> 16`, `CrossEntropy` + `AdamW` (50 steps) | **0.679 ms** | Backward managed alloc: `7,054 B/step` |
| **Qwen 2.5 7B `q_proj` LoRA Step** | `seq=512`, `3584 -> 3584`, `r=16`, `MSELoss` + `AdamW` | **16.04 ms** | `31,913 tok/s` |
| **Qwen 2.5 7B `gate_proj` LoRA Step** | `seq=512`, `3584 -> 18944`, `r=16`, `MSELoss` + `AdamW` | **109.53 ms** | `4,675 tok/s` |

## 3. GPU GEMM: Copied vs Device-Resident (NVIDIA RTX 4060 Laptop)

Resident CUDA calls route through `CublasDriver.TrySgemm` when cuBLAS is present (falling back to embedded PTX otherwise). Vulkan 1.3 keeps storage operands in pure `DEVICE_LOCAL` VRAM on discrete GPUs paired with persistently mapped `HOST_CACHED` staging buffers and a single fenced submission per dispatch.

| Matrix Size | Backend & Mode | Latency | Throughput | Resident vs Copied |
| :--- | :--- | ---: | ---: | :---: |
| `1024 x 1024` | NVIDIA CUDA Copied (`ExecuteNvidiaGemm`) | `1.405 ms` | `1,528.4 GFLOPS` | — |
| `1024 x 1024` | NVIDIA CUDA Resident (`DeviceResidentTensor`) | `0.280 ms` | **7,664.0 GFLOPS (`7.66 TFLOPS`)** | `5.01x` |
| `2048 x 2048` | NVIDIA CUDA Copied (`ExecuteNvidiaGemm`) | `5.905 ms` | `2,909.2 GFLOPS` | — |
| `2048 x 2048` | NVIDIA CUDA Resident (`DeviceResidentTensor`) | `1.850 ms` | **9,284.4 GFLOPS (`9.28 TFLOPS`)** | `3.19x` |
| `1024 x 1024` | Direct3D 12 Copied (`D3D12GemmKernel.Execute`) | `1.991 ms` | `1,078.7 GFLOPS` | — |
| `1024 x 1024` | Direct3D 12 Resident (`ExecuteResident`) | `0.587 ms` | **3,657.3 GFLOPS (`3.66 TFLOPS`)** | `3.39x` |
| `2048 x 2048` | Direct3D 12 Copied (`D3D12GemmKernel.Execute`) | `9.281 ms` | `1,851.0 GFLOPS` | — |
| `2048 x 2048` | Direct3D 12 Resident (`ExecuteResident`) | `3.626 ms` | **4,737.9 GFLOPS (`4.74 TFLOPS`)** | `2.56x` |
| `1024 x 1024` | Vulkan 1.3 Copied (`VulkanGemmKernel.Execute`) | `1.950 ms` | `1,101.1 GFLOPS` | — |
| `1024 x 1024` | Vulkan 1.3 Resident (`ExecuteResident`) | `0.497 ms` | **4,323.3 GFLOPS (`4.32 TFLOPS`)** | `3.93x` |
| `2048 x 2048` | Vulkan 1.3 Copied (`VulkanGemmKernel.Execute`) | `8.993 ms` | `1,910.3 GFLOPS` | — |
| `2048 x 2048` | Vulkan 1.3 Resident (`ExecuteResident`) | `3.462 ms` | **4,962.7 GFLOPS (`4.96 TFLOPS`)** | `2.60x` |
