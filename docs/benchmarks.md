# Glacier.Tensor Benchmarks

All measurements below come from physical hardware execution using the `Glacier.Tensor.Benchmarks` harness.

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (RDNA 3.5 `gfx1150`, ROCm/HIP COv5 + Vulkan 1.3 + D3D12)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` / `.NET 10.0.16` (Release x64)

## Reproduce Locally

```bash
# Full console benchmark suite (CPU GEMM, Autograd MLP, LoRA layers, CUDA, FP64 Ozaki-II, D3D12, Vulkan, v2.0.0 suite)
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release

# v2.0.0 multi-backend resident, FP16/BF16 GEMM, FlashAttention & CheckpointScope suite only
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --v2

# IEEE FP64 Ozaki-II INT8-CRT vs native cublasDgemm vs CPU AVX-512 only
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --fp64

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

## 4. IEEE FP64 (`double`) GEMM: CPU AVX-512 vs. Native `cublasDgemm` vs. Ozaki-II INT8-CRT

Consumer and laptop GPUs heavily throttle native FP64 (RTX 4060 Laptop delivers ~`215 GFLOPS`), whereas `OzakiFp64GemmKernel` decomposes row/column L2-scaled `double` matrices across `S = 16` pairwise-coprime INT8 moduli (`<= 256`), executes strided batched INT8 Tensor Core GEMMs via `cublasGemmStridedBatchedEx`, and reconstructs 106-bit Double-Double products via CRT before rounding once back to `double` ([`arXiv:2609.37693`](https://arxiv.org/abs/2609.37693) INT8 scheme).

| Matrix Size | CPU AVX-512 (`DoubleGemmKernels`) | Native `cublasDgemm` Resident (Copied) | Ozaki-II INT8-CRT Resident (Copied) | Speedup vs. Native / CPU (Resident) | Frobenius Rel. Error |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `512 x 512` | `1.96 ms` (`137.3 GF`) | `1.94 ms` (`138.7 GF` / `2.60 ms`) | **`1.18 ms` (`227.2 GF` / `1.81 ms`)** | `1.6x` / `1.7x` | `7.57E-16` |
| `1024 x 1024` | `11.22 ms` (`191.4 GF`) | `10.34 ms` (`207.8 GF` / `12.61 ms`) | **`3.47 ms` (`619.2 GF` / `5.54 ms`)** | `3.0x` / `3.2x` | `1.07E-15` |
| `2048 x 2048` | `71.88 ms` (`239.0 GF`) | `82.41 ms` (`208.5 GF` / `90.08 ms`) | **`14.64 ms` (`1,173.3 GF` / `22.54 ms`)** | `5.6x` / `4.9x` | `1.51E-15` |
| `4096 x 4096` | `677.28 ms` (`202.9 GF`) | `637.54 ms` (`215.6 GF` / `679.56 ms`) | **`67.47 ms` (`2,037.2 GF` / `150.76 ms`)** | **`9.4x` / `10.0x`** | `2.14E-15` |

---

## 5. Deep Learning Layers & SafeTensors Serialization (`v1.4.0`)

Measured with BenchmarkDotNet v0.15.8 (`ShortRun`, `IterationCount=3`, `WarmupCount=3`) via `$env:NuGetAudit='false'; dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --job short --filter *DeepLearningBenchmarks*` on AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, X64 RyuJIT x86-64-v4, Windows 11):

| Method | Mean Latency | StdDev | Managed Alloc / Op |
| :--- | ---: | ---: | ---: |
| **`Conv2D` Fwd+Bwd `[4, 32, 32, 32] -> 64`** | **7,232.6 us (`7.233 ms`)** | `736.21 us` | `22.93 KB` |
| **`BatchNorm2D` Fwd+Bwd `[4, 64, 32, 32]`** | **1,249.9 us (`1.250 ms`)** | `22.73 us` | `18.84 KB` |
| **`MultiHeadAttention` Fwd+Bwd `[4, 32, 128]` (4 heads)** | **2,598.1 us (`2.598 ms`)** | `136.73 us` | `112.63 KB` |
| **`LSTM` Fwd+Bwd `[4, 24, 64] -> 128`** | **2,857.1 us (`2.857 ms`)** | `415.64 us` | `130.74 KB` |
| **`SafeTensorsSerializer` Round-Trip (`MHA` `StateDict`)** | **266.7 us (`0.267 ms`)** | `9.78 us` | `1,260 KB` |

---

## 6. ONNX Export Conformance (`onnx` 1.23.2 / `onnxruntime` 1.32.0)

`OnnxExportConformanceTests` exports models to `tests/Glacier.Tensor.Tests/Fixtures/export/`, and `check_onnx_export.py` validates each graph against `onnx.checker.check_model(model, full_check=True)` and `onnxruntime.InferenceSession` (`CPUExecutionProvider`):

| Exported Model | Layers Exercised | `onnx.checker` | Max Abs Diff | Max Rel Diff | Status |
| :--- | :--- | :---: | ---: | ---: | :---: |
| **`mlp_linear_gelu`** | `Sequential`, `Linear`, `GELU` | `OK` | `5.960e-08` | `4.449e-06` | **PASS** |
| **`cnn_conv_bn_relu_pool`** | `Conv2D`, `BatchNorm2D` (eval), `ReLU`, `MaxPool2D` | `OK` | `7.153e-07` | `6.610e-06` | **PASS** |
| **`mha`** | `MultiHeadAttention` | `OK` | `1.192e-07` | `6.556e-06` | **PASS** |
| **`mha_causal`** | `MultiHeadAttention` (`isCausal: true`) | `OK` | `2.384e-07` | `1.894e-06` | **PASS** |
| **`lstm`** | `LSTM` (batch-first) | `OK` | `5.960e-08` | `2.254e-07` | **PASS** |
| **`gru_layernorm`** | `GRU` (batch-first), `LayerNorm` | `OK` | `3.576e-07` | `1.335e-06` | **PASS** |

- **Verified ONNX round-trip layers:** `Sequential`, `Linear`, `GELU`, `Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D`, `MultiHeadAttention`, `LSTM`, `GRU`, and `LayerNorm`.
- **Experimental ONNX export paths (not yet validated against `onnxruntime`):** `Conv1D`, `DepthwiseConv2D`, `ConvTranspose2D`, `AvgPool2D`, `BatchNorm1D`, `GroupNorm`, `Embedding`, `LoraLinear`, `SiLU`, and `Sigmoid`.

---

## 7. Glacier.Tensor v2.0.0 Multi-Backend, Mixed-Precision, FlashAttention & Checkpoint Benchmarks

Measured via `--v2` in Release x64 on the same dual-GPU host (NVIDIA GeForce RTX 4060 Laptop GPU `sm_89` + AMD Radeon 890M `gfx1150` + Ryzen AI 9 HX 370 CPU):

### 7.1 Multi-Backend Resident `Float32` GEMM (`1024 x 1024`, `DeviceResidentTensor<float>`)

| Backend | Hardware Device | Average Latency | Throughput |
| :--- | :--- | ---: | ---: |
| **CUDA** | NVIDIA GeForce RTX 4060 Laptop GPU | `0.272 ms` | **7,883.6 GFLOPS (`7.88 TFLOPS`)** |
| **Vulkan 1.3** | NVIDIA GeForce RTX 4060 Laptop GPU | `0.557 ms` | **3,853.6 GFLOPS (`3.85 TFLOPS`)** |
| **Direct3D 12** | AMD Radeon 890M Graphics | `1.349 ms` | **1,592.0 GFLOPS (`1.59 TFLOPS`)** |
| **AMD ROCm/HIP (`gfx1150`)** | AMD Radeon 890M Graphics | `1.819 ms` | **1,180.7 GFLOPS (`1.18 TFLOPS`)** |

### 7.2 Native Mixed-Precision Resident GEMM (`1024 x 1024`)

| Backend & Precision | Kernel Path | Average Latency | Throughput |
| :--- | :--- | ---: | ---: |
| **CUDA `Half` (`FP16 -> FP16`)** | Embedded `sm_75` Tensor Core / tiled PTX | `0.417 ms` | **5,153.4 GFLOPS (`5.15 TFLOPS`)** |
| **CUDA `BFloat16` (`BF16 -> BF16`)** | Embedded `sm_80` Tensor Core / tiled PTX | `0.460 ms` | **4,667.8 GFLOPS (`4.67 TFLOPS`)** |
| **AMD HIP `Half` (`FP16 -> FP16`)** | Embedded COv5 `.hsaco` (`gemm_fp16_f16`) | `1.737 ms` | **1,236.3 GFLOPS (`1.24 TFLOPS`)** |
| **AMD HIP `BFloat16` (`BF16 -> BF16`)** | Embedded COv5 `.hsaco` (`gemm_bf16_bf16`) | `1.678 ms` | **1,280.1 GFLOPS (`1.28 TFLOPS`)** |

### 7.3 Fused FlashAttention-Style Scaled Dot-Product Attention & Gradient Checkpointing

| Workload | Scope / Target | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| **FlashAttention Forward (`[2, 8, 512, 64]`, causal)** | CUDA Resident (`DeviceResidentTensor`) | **3.110 ms** | Online softmax PTX (`O(B*H*S)` state) |
| **FlashAttention Forward (`[2, 8, 512, 64]`, causal)** | CPU SIMD Tiled (`FlashAttentionKernels`) | **3.66 ms** | Zero `O(seqQ * seqK)` matrix allocation |
| **FlashAttention Forward (`[2, 8, 512, 64]`, causal)** | AMD HIP Resident (`gfx1150` `.hsaco`) | **8.997 ms** | Multi-arch Wave32/Wave64 kernel |
| **`CheckpointScope` + `AutogradTape.Reset()` (50 steps)** | MLP `64x128 -> 256 -> 16` + `AdamW` | **0.580 ms/step** | `26,601 B/step` recomputed backward alloc; `O(1)` retained activations |
