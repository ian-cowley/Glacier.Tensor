# Glacier.Tensor Benchmarks

All measurements below come from physical hardware execution using the `Glacier.Tensor.Benchmarks` harness.

## Test Environments

- **Windows 11 Dual-GPU Workstation (`local`):** AMD Ryzen AI 9 HX 370 (12C/24T, Zen 5, AVX-512, 31 GB RAM, Windows 11 `10.0.26300.0`), NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6, `sm_89` CUDA + Vulkan 1.3 + D3D12), AMD Radeon 890M Graphics (16 CUs / 8 WGPs, RDNA 3.5 `gfx1150`, ROCm/HIP COv5 `amdhip64_7.dll` + Vulkan 1.3 + D3D12), `.NET 10.0.15` / `10.0.16` (Release x64)
- **EVO-X1 Linux Workstation (`fedora200`):** AMD Ryzen AI 9 HX 370 (12C/24T, Zen 5, AVX-512, 48 GB LPDDR5X, Fedora 45 Linux), AMD Radeon 890M Graphics (`gfx1150`, ROCm 7.2 `libamdhip64.so` + Mesa RADV Vulkan), `.NET 10.0.15` / `10.0.16` (Release x64)
- **Apple Silicon M6 Mac Mini (`m6`):** Apple M6 (12 CPU cores: 2 Super + 4 Performance + 6 Efficiency, `AdvSimd.Arm64`; 12 GPU cores, `MTLGPUFamilyApple11` Metal 4; 32 GiB UMA, `24.96 GiB` `recommendedMaxWorkingSetSize`), `macOS 27.3.0`, `.NET 10.0.16` (Release `Arm64`)

## Reproduce Locally

```bash
# Full console benchmark suite (CPU GEMM, Autograd MLP, LoRA layers, CUDA, FP64 Ozaki-II, D3D12, Vulkan, v2.1.0 suite)
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release

# v2.1.0 multi-backend resident, FP16/BF16 GEMM, FlashAttention & CheckpointScope suite only
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --v2

# IEEE FP64 Ozaki-II INT8-CRT vs native cublasDgemm vs CPU AVX-512 only
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --fp64

# BenchmarkDotNet GEMM suite
dotnet run --project benchmarks/Glacier.Tensor.Benchmarks/Glacier.Tensor.Benchmarks.csproj -c Release -- --bdn
```

---

## 1. CPU Cache-Blocked GEMM (`GemmKernels.MatMul`)

Uses an `8x32` 4x-unrolled AVX-512 microkernel (`16` ZMM accumulators) on x86-64 and an `8x12` (`24`-accumulator) `AdvSimd.Arm64` NEON microkernel on Apple Silicon, with per-split B-panel packing across `128`-wide blocks to avoid redundant copies across `M` blocks and zero-init `C` writes on the first `K` tile.

| Host & ISA | Matrix Size | Average Latency | Throughput |
| :--- | :--- | ---: | ---: |
| **Ryzen AI 9 HX 370** *(AVX-512, Win11)* | `256 x 256` FP32 | `0.16 ms` | **209.57 GFLOPS** |
| **Ryzen AI 9 HX 370** *(AVX-512, Win11)* | `512 x 512` FP32 | `0.64 ms` | **416.64 GFLOPS** |
| **Ryzen AI 9 HX 370** *(AVX-512, Win11)* | `1024 x 1024` FP32 | `3.75 ms` (`3.46 ms` fleet) | **572.98 GFLOPS** (**621.5 GFLOPS** fleet) |
| **Ryzen AI 9 HX 370** *(AVX-512, Win11)* | `2048 x 2048` FP32 | `21.46 ms` | **800.70 GFLOPS** |
| **Apple M6** *(`AdvSimd.Arm64` 12C, macOS 27.3)* | `1024 x 1024` FP32 | `3.79 ms` | **566.1 GFLOPS** |
| **EVO-X1 HX 370** *(AVX-512, Fedora 45)* | `1024 x 1024` FP32 | `4.36 ms` | **492.2 GFLOPS** |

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

## 7. Glacier.Tensor v2.1.0 Multi-Backend, Mixed-Precision, FlashAttention & Checkpoint Benchmarks

Measured in Release across **NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`)**, **AMD Radeon 890M (`gfx1150`)** on both EVO-X1 Fedora 45 (ROCm 7.2 `libamdhip64.so`) and Windows 11 (`amdhip64_7.dll`, 7-architecture Code Object V5 `.hsaco` across `gfx1100`/`gfx1150`/`gfx1200`/`gfx1201`/`gfx90a`/`gfx942`/`gfx950`), and **Apple M6 Metal 4 (`MTLGPUFamilyApple11`)** on macOS 27.3 (16 KiB page-aligned zero-copy `newBufferWithBytesNoCopy:` UMA + `mpp::tensor_ops::matmul2d` Neural Accelerators and `64x64` `simdgroup_matrix`):

### 7.1 Multi-Backend `Float32` GEMM (`1024³` & `2048³`)

| Backend | Hardware Device & Host | `1024 x 1024` Latency / Throughput | `2048 x 2048` Latency / Throughput |
| :--- | :--- | ---: | ---: |
| **CUDA** | NVIDIA RTX 4060 Laptop (`sm_89`, Win11 Resident) | `0.272 ms` · **7.88 TFLOPS** (`7,883.6 GF`) | `1.839 ms` · **9.34 TFLOPS** (`9,341.5 GF`) |
| **Vulkan 1.3** | NVIDIA RTX 4060 Laptop (Win11 Resident) | `0.557 ms` · **3.85 TFLOPS** (`3,853.6 GF`) | `3.440 ms` · **4.99 TFLOPS** (`4,994.7 GF`) |
| **Apple Metal 4 (`Apple11`)** | Apple M6 (12 GPU cores, macOS 27.3 Zero-Copy UMA) | `0.605 ms` · **3.55 TFLOPS** (`3,549.0 GF`) | `3.599 ms` · **4.77 TFLOPS** (`4,773.7 GF`) |
| **AMD ROCm/HIP (`gfx1150`)** | AMD Radeon 890M (EVO-X1 Linux ROCm 7.2 Resident) | `0.595 ms` · **3.61 TFLOPS** | `4.855 ms` · **3.54 TFLOPS** |
| **AMD ROCm/HIP (`gfx1150`)** | AMD Radeon 890M (Windows 11 `amdhip64_7.dll` Resident) | `0.791 ms` · **2.71 TFLOPS** | `4.256 ms` · **4.04 TFLOPS** |
| **Direct3D 12** | AMD Radeon 890M (`--v2` Win11 Resident) | `1.349 ms` · **1.59 TFLOPS** (`1,592.0 GF`) | — |

*On Apple M6, 16 KiB page-aligned `NativeMemoryBlock<float>` buffers bind directly via cached zero-copy `MTLResourceStorageModeShared` leases, so host `AcceleratedMatMul` (`3.55 / 4.77 TFLOPS`) and `DeviceResidentTensor` (`3.54 / 4.76 TFLOPS`) match within `0.2%`.*

### 7.2 Native Mixed-Precision (`Half` / `BFloat16`) GPU GEMM

| Backend & Precision | Kernel Path & Host | `1024 x 1024` | `2048 x 2048` | `4096 x 4096` |
| :--- | :--- | ---: | ---: | ---: |
| **Apple Metal 4 `Half` (`FP16 -> FP16`)** | `matmul2d` Neural Accel (`Apple11`, M6 Resident / Host) | `0.245 ms` · **8.75 TFLOPS** (`8.64 TF` host) | `1.019 ms` · **16.87 TFLOPS** (`16.63 TF` host) | `7.108 ms` · **19.34 TFLOPS** (`19.04 TF` res) |
| **Apple Metal 4 `BFloat16` (`BF16 -> BF16`)** | `matmul2d` Neural Accel (`Apple11`, M6 Resident / Host) | `0.244 ms` · **8.81 TFLOPS** (`8.69 TF` host) | `1.025 ms` · **16.77 TFLOPS** (`16.64 TF` host) | — |
| **AMD HIP `Half` (`FP16 -> FP16`)** | COv5 `128x128x32` RDNA 3.5 WMMA (890M Linux / Win11) | `0.258 / 0.303 ms` · **8.32 / 7.09 TFLOPS** | `1.836 / 1.870 ms` · **9.36 / 9.18 TFLOPS** | — |
| **AMD HIP `BFloat16` (`BF16 -> BF16`)** | COv5 `128x128x32` RDNA 3.5 WMMA (890M Linux / Win11) | `0.263 / 0.273 ms` · **8.17 / 7.87 TFLOPS** | `1.829 / 1.808 ms` · **9.40 / 9.50 TFLOPS** | — |
| **CUDA `Half` (`FP16 -> FP16`)** | Embedded `sm_75` Tensor Core PTX (RTX 4060 Win11) | `0.417 ms` · **5.15 TFLOPS** (`5,153.4 GF`) | — | — |
| **CUDA `BFloat16` (`BF16 -> BF16`)** | Embedded `sm_80` Tensor Core PTX (RTX 4060 Win11) | `0.460 ms` · **4.67 TFLOPS** (`4,667.8 GF`) | — | — |

### 7.3 Fused FlashAttention-Style Scaled Dot-Product Attention & Gradient Checkpointing

| Workload | Scope / Target | Measured Result | Notes |
| :--- | :--- | ---: | :--- |
| **FlashAttention Forward (`[2, 8, 512, 64]`, causal)** | AMD HIP Resident (`gfx1150`, EVO-X1 Linux / Win11) | **0.507 ms / 0.783 ms** | Dual-row `SUBWARP=4` COv5 `.hsaco`, 1-`expf`/lane online softmax |
| **FlashAttention Forward (`[1, 8, 512, 64]`, non-causal)** | Apple M6 Metal 4 (`Apple11` Zero-Copy 16 KiB UMA) | **0.902 ms (`595.5 GFLOPS`)** | `0.909 ms` (`590.4 GFLOPS`) `DeviceResidentTensor` |
| **FlashAttention Forward (`[2, 8, 512, 64]`, causal)** | CUDA Resident (`RTX 4060 Laptop`, `DeviceResidentTensor`) | **3.110 ms** | Online softmax PTX (`O(B*H*S)` state) |
| **FlashAttention Forward (`[2, 8, 512, 64]`, causal)** | CPU SIMD Tiled (`HX 370 AVX-512`, `FlashAttentionKernels`) | **3.66 ms** | Zero `O(seqQ * seqK)` matrix allocation |
| **`CheckpointScope` + `AutogradTape.Reset()` (50 steps)** | MLP `64x128 -> 256 -> 16` + `AdamW` (`HX 370`) | **0.580 ms/step** | `26,601 B/step` recomputed backward alloc; `O(1)` retained activations |
