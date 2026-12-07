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
| `256 x 256` FP32 | `0.16 ms` | **209.57 GFLOPS** |
| `512 x 512` FP32 | `0.64 ms` | **416.64 GFLOPS** |
| `1024 x 1024` FP32 | `3.75 ms` | **572.98 GFLOPS** |
| `2048 x 2048` FP32 | `21.46 ms` | **800.70 GFLOPS** |

## 2. Autograd Training, Activation/Loss Kernels & CPU LoRA Steps

Thread-static slab pooling in `AutogradScratchArena`, allocation-free backward dispatch helpers, rank-`R` pre-scaling in `LoraLinear`, and multi-threaded SIMD elementwise kernels reduce per-step overhead on CPU training workloads.

| Workload | Scope | Avg Latency / Step | Notes |
| :--- | :--- | ---: | :--- |
| **Autograd MLP Step** | Batch `64`, `128 -> 256 (LayerNorm+GELU) -> 16`, `CrossEntropy` + `AdamW` (50 steps) | **0.534 ms** | Backward managed alloc: `7,041 B/step` |
| **`SiLU` Fwd + Bwd** | `[1024, 1024]` (`1,048,576` elems), `AutogradTape` (20 iters) | **1.994 ms** | `525,764,083 elems/s`, `20,884 B/iter` |
| **`Dropout` (`p=0.25`) Fwd + Bwd** | `[1024, 1024]` (`1,048,576` elems), `TrackOwned` mask (20 iters) | **9.212 ms** | `113,825,020 elems/s`, `18,815 B/iter` (`25.07%` dropped) |
| **`BinaryCrossEntropyWithLogits` Fwd + Bwd** | `[1024, 1024]` (`1,048,576` elems), log-sum-exp stable (20 iters) | **21.845 ms** | `48,000,315 elems/s`, `16,136 B/iter` |
| **`OptimizerUtilities` Step** | `ClipGradNorm` + `CosineAnnealingLr`, 4 tensors (`1,048,576` params, 50 steps) | **2.744 ms** | `382,153,608 params/s`, `120 B/step` |
| **Qwen 2.5 7B `q_proj` LoRA Step** | `seq=512`, `3584 -> 3584`, `r=16`, `MSELoss` + `AdamW` | **15.01 ms** | `34,101 tok/s` |
| **Qwen 2.5 7B `gate_proj` LoRA Step** | `seq=512`, `3584 -> 18944`, `r=16`, `MSELoss` + `AdamW` | **86.33 ms** | `5,931 tok/s` |

## 3. GPU GEMM: Copied vs Device-Resident (NVIDIA RTX 4060 Laptop)

Resident CUDA calls route through `CublasDriver.TrySgemm` when cuBLAS is present (falling back to embedded PTX otherwise). Vulkan 1.3 keeps storage operands in pure `DEVICE_LOCAL` VRAM on discrete GPUs paired with persistently mapped `HOST_CACHED` staging buffers and a single fenced submission per dispatch.

| Matrix Size | Backend & Mode | Latency | Throughput | Resident vs Copied |
| :--- | :--- | ---: | ---: | :---: |
| `1024 x 1024` | NVIDIA CUDA Copied (`ExecuteNvidiaGemm`) | `1.336 ms` | `1,607.2 GFLOPS` | — |
| `1024 x 1024` | NVIDIA CUDA Resident (`DeviceResidentTensor`) | `0.279 ms` | **7,686.5 GFLOPS (`7.69 TFLOPS`)** | `4.78x` |
| `2048 x 2048` | NVIDIA CUDA Copied (`ExecuteNvidiaGemm`) | `5.879 ms` | `2,922.4 GFLOPS` | — |
| `2048 x 2048` | NVIDIA CUDA Resident (`DeviceResidentTensor`) | `1.839 ms` | **9,341.5 GFLOPS (`9.34 TFLOPS`)** | `3.20x` |
| `1024 x 1024` | Direct3D 12 Copied (`D3D12GemmKernel.Execute`) | `1.894 ms` | `1,134.1 GFLOPS` | — |
| `1024 x 1024` | Direct3D 12 Resident (`ExecuteResident`) | `0.543 ms` | **3,954.4 GFLOPS (`3.95 TFLOPS`)** | `3.49x` |
| `2048 x 2048` | Direct3D 12 Copied (`D3D12GemmKernel.Execute`) | `9.943 ms` | `1,727.8 GFLOPS` | — |
| `2048 x 2048` | Direct3D 12 Resident (`ExecuteResident`) | `4.300 ms` | **3,994.9 GFLOPS (`3.99 TFLOPS`)** | `2.31x` |
| `1024 x 1024` | Vulkan 1.3 Copied (`VulkanGemmKernel.Execute`) | `2.079 ms` | `1,032.8 GFLOPS` | — |
| `1024 x 1024` | Vulkan 1.3 Resident (`ExecuteResident`) | `0.529 ms` | **4,058.7 GFLOPS (`4.06 TFLOPS`)** | `3.93x` |
| `2048 x 2048` | Vulkan 1.3 Copied (`VulkanGemmKernel.Execute`) | `8.983 ms` | `1,912.5 GFLOPS` | — |
| `2048 x 2048` | Vulkan 1.3 Resident (`ExecuteResident`) | `3.440 ms` | **4,994.7 GFLOPS (`4.99 TFLOPS`)** | `2.61x` |
