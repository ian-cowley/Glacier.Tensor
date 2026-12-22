# Glacier.Tensor v2.0.0 Upgrade Plan

**Branch:** `feat/v2-major-upgrade` (off `main`)  
**Target Version:** `2.0.0` (upgrading from `1.4.1`)  
**Core Dependency Upgrade:** `Glacier.Gpu` `1.5.0` -> `2.0.0`  
**Compatibility Contract:** 100% backward compatible with all `v1.4.1` public APIs (`Tensor<T>`, `DeviceResidentTensor<T>`, `AutogradTape`, `Sequential`, `Linear`, `AdamW`, `ScaledDotProductAttention`, `MultiHeadAttention`, `SafeTensorsSerializer`, `OnnxGraphExporter`, etc.), `.NET 10+`, `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, and zero `System.Reflection` in `src/`.

---

## 1. Current State Audit (`v1.4.1`)

Auditing `src/Glacier.Tensor/`, `tests/Glacier.Tensor.Tests/`, `benchmarks/Glacier.Tensor.Benchmarks/`, `Directory.Packages.props`, and `.github/workflows/publish-nuget.yml` identified the following gaps relative to `Glacier.Gpu v2.0.0`:

1. **Package & Analyzer Configuration (`Directory.Packages.props`, `Glacier.Tensor.csproj`):**
   - `Directory.Packages.props` pins `Glacier.Gpu` at `1.5.0`.
   - `Glacier.Tensor.csproj` sets `<IsAotCompatible>true</IsAotCompatible>`, but does not explicitly enable `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`.
2. **CUDA/D3D12-Only Residency in `DeviceResidentTensor<T>` (`Core/DeviceResidentTensor.cs`):**
   - `DeviceResidentTensor<T>.Allocate` only probes CUDA and Windows D3D12; AMD ROCm/HIP (`AmdRdnaEngine` / `HipDriver`) and Vulkan (`VulkanEngine`) are not supported.
   - `DeviceResidentTensor<T>.DownloadTo` (`L241-244`) throws `NotSupportedException` for any sliced or strided view when `DeviceType != GpuDeviceType.NvidiaDiscrete`, even though `Glacier.Gpu v2.0.0` `GpuBuffer<T>.CopyToHost(Span<T>, int srcElementOffset, IntPtr stream)` now supports offset slice downloads across CUDA, HIP, Vulkan, D3D12, and Metal.
   - `DeviceResidentTensor<float>.MatMul` (`L423-446`) allocates `destination` via `Allocate(m, n)` (which picks CUDA on dual-GPU hosts even if `a` and `b` reside on D3D12/HIP/Vulkan) and only implements CUDA and D3D12 resident GEMM kernels (no AMD HIP COv5 resident GEMM, no Vulkan resident `VkBuffer` GEMM).
3. **Missing Native `Float16` / `BFloat16` GPU GEMM Paths (`Compute/`, `Autograd/AmpContext.cs`):**
   - `GpuAccelerator` only exposes `AcceleratedMatMul` for `Tensor<float>` and `Tensor<double>`, plus a single `ExecuteNvidiaTensorCoreGemm(Tensor<Half>, Tensor<Half>, Tensor<float>)` overload.
   - There are no GPU `MatMul` paths returning `Tensor<Half>` or `Tensor<BFloat16>`, no `BFloat16` Tensor Core / HIP GEMM kernels, no `DeviceResidentTensor<Half>.MatMul` or `DeviceResidentTensor<BFloat16>.MatMul` extensions, and `AmpContext.MatMul` falls back to FP32 `TensorOps.MatMul` after quantizing operands.
4. **Full `[seqQ, seqK]` Allocation in Attention (`Layers/AttentionLayers.cs`):**
   - `TensorOps.ScaledDotProductAttention` (`L311-387`) materializes a full `[batch, headsQ, seqQ, seqK]` `probs` buffer (`O(B * H * S^2)` memory) and executes three separate per-head operations (`Q * K^T`, scalar `MathF.Exp` softmax, `P * V`).
   - No fused FlashAttention-style tiled online-softmax kernel exists on CPU SIMD, NVIDIA CUDA PTX, or AMD HIP HSACO.
5. **Autograd Memory & Scratch Allocation (`Autograd/`):**
   - Long transformer/deep chains retain all intermediate activations on `AutogradTape` without gradient checkpointing (`CheckpointScope`).
   - `AutogradScratchWorkspace` exposes fixed `float*` pointers (`FfnScratch*`, `HiddenScratch*`, `QDimScratch*`, `KvDimScratch*`) without pooled `Tensor<float>` zero-alloc reuse, attention/checkpoint scratch buffers, or `GpuBufferPool<T>` integration for device-resident workspaces.

---

## 2. Target Architecture & Implementation Plan (`v2.0.0`)

### 2.1 Package & AOT Hardening
- **`Directory.Packages.props`:** Update `<PackageVersion Include="Glacier.Gpu" Version="2.0.0" />`.
- **`src/Glacier.Tensor/Glacier.Tensor.csproj`:**
  - Bump `<Version>2.0.0</Version>`, update `<PackageReleaseNotes>` and `<Description>`.
  - Add `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`.
  - Embed the new multi-architecture AMD COv5 `.hsaco` resource (`Kernels\glacier_tensor_kernels.hsaco`) compiled with `hipcc --genco -O3 -mcode-object-version=5` across RDNA (`gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`) and CDNA (`gfx90a`, `gfx942`, `gfx950`) targets, matching `Glacier.Gpu v2.0.0` `HsacoBundle`.
- **`.github/workflows/publish-nuget.yml`:** Confirm CI workflow builds and runs `--filter "Hardware!=Gpu"` on `ubuntu-latest` without GPU drivers.

### 2.2 Multi-Backend `DeviceResidentTensor<T>` via `Glacier.Gpu 2.0.0`
- **`Core/DeviceResidentTensor.cs`:**
  - Expose `public GpuBackendKind BackendKind => _buffer.BackendKind;`.
  - Add polymorphic engine & backend allocators (preserving all `v1.4.1` overloads):
    - `Allocate(IGpuEngine engine, params ReadOnlySpan<int> shape)` (uses `GpuBuffer<T>.Allocate(engine, elemCount)`)
    - `AllocateHip(params ReadOnlySpan<int> shape)` & `AllocateHip(AmdRdnaEngine engine, params ReadOnlySpan<int> shape)`
    - `AllocateVulkan(params ReadOnlySpan<int> shape)` & `AllocateVulkan(VulkanEngine engine, params ReadOnlySpan<int> shape)`
    - `AllocateD3D12(D3D12ComputeEngine engine, params ReadOnlySpan<int> shape)` (Windows-guarded)
    - `FromHost(Tensor<T> hostTensor, IGpuEngine engine, IntPtr stream = default)`
    - `Upload(ReadOnlySpan<T> hostData, IGpuEngine engine, params ReadOnlySpan<int> shape)`
  - Add `CopyFrom(Tensor<T> source, IntPtr stream = default)`, `CopyFrom(ReadOnlySpan<T> hostData, IntPtr stream = default)`, `CopyTo(DeviceResidentTensor<T> destination, IntPtr stream = default)` (using `GpuBuffer<T>.CopyFromDevice` with slice offset support), and `Synchronize(IntPtr stream = default)` (using `DeviceSync.WaitForBuffer`).
  - Update default `Allocate(params ReadOnlySpan<int> shape)` fallback order: CUDA -> Windows D3D12 -> AMD ROCm/HIP (`AmdRdnaEngine`) -> Vulkan (`VulkanEngine`).
  - **Fix `DownloadTo` for all backends:** Remove the `DeviceType != GpuDeviceType.NvidiaDiscrete` throw. Use `_buffer.CopyToHost(dstSpan, checked((int)_elementOffset), stream)` for contiguous slices and `_buffer.CopyToHost(dstSpan.Slice(...), checked((int)srcElemOffset), stream)` per inner-contiguous run for strided views across CUDA, HIP, Vulkan, D3D12, Metal, and HostMapped.
  - **Fix `MatMul` destination backend matching & multi-backend dispatch:**
    - When `destination` is `null`, allocate on the **same backend** as operand `a` (e.g., HIP if `a.BackendKind == Hip`, Vulkan if `a.BackendKind == Vulkan`, D3D12 if `D3D12`, CUDA if `Cuda`) so dual-GPU hosts never hit cross-backend mismatches.
    - Dispatch `DeviceResidentTensor<float>.MatMul` by `BackendKind`:
      - `Cuda` -> `GpuAccelerator.ExecuteNvidiaGemm(a, b, destination, stream)`
      - `Hip` -> `HipGemmKernel.ExecuteResident(a, b, destination, stream)` (new COv5 tiled `gemm_fp32` kernel)
      - `Vulkan` -> `VulkanGemmKernel.ExecuteResident(a, b, destination)` (new zero-staging `VkBuffer` + offset descriptor binding path on `VulkanContext`)
      - `D3D12` -> `D3D12GemmKernel.ExecuteResident(a, b, destination)`
- **New `Compute/HipGemmKernel.cs` & `Kernels/glacier_tensor_kernels.hip` -> `glacier_tensor_kernels.hsaco`:**
  - Shared-memory tiled FP32, FP16 (`__half`), and BF16 (`uint16_t` bit conversion) GEMM kernels (`gemm_fp32`, `gemm_fp16_f16`, `gemm_fp16_f32`, `gemm_bf16_bf16`, `gemm_bf16_f32`), plus Wave32/Wave64-safe `flash_attention_fwd_f32`.
  - Loaded safely via `AmdRdnaEngine.LoadModuleForCurrentArch(...)` (`HsacoBundle` COv5 target slice extraction) and synchronized via `DeviceSync.SynchronizeHip`.
  - Wire `HipGemmKernel` into `GpuAccelerator.ExecuteAmdGemmTransposed` as an explicit HIP path alongside Windows D3D12 and Vulkan.
- **Extended `Compute/VulkanGemmKernel.cs`:**
  - Add `ExecuteResident(DeviceResidentTensor<float> a, DeviceResidentTensor<float> b, DeviceResidentTensor<float> c)` binding the `GpuBuffer<float>` underlying `VulkanDeviceBuffer` / `VulkanBufferSlice` handles and byte offsets directly (supporting both `VulkanDeviceBuffer` and `VulkanMegaArena` slices without host staging).

### 2.3 Native `Float16` / `BFloat16` GPU `MatMul` / GEMM Paths
- **NVIDIA CUDA PTX (`Compute/TensorCoreGemmKernel.cs` / `Compute/MixedPrecisionGemmKernel.cs`):**
  - Keep existing `sm_75` WMMA `tensor_core_gemm_fp32` and `tensor_core_gemm_fp16` (`Half * Half -> float`).
  - Add compiled PTX kernels for:
    - `gemm_fp16_to_fp16` (`Half * Half -> Half`, `sm_75+` WMMA with FP32 accumulation + `__float2half_rn` epilogue)
    - `gemm_bf16_to_fp32` & `gemm_bf16_to_bf16` (`sm_80+` `wmma.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32` for Ampere/Ada RTX 4060, plus `sm_75` PTX fallback converting BF16 inputs via `(uint32)x << 16` into FP32/FP16 for pre-Ampere GPUs).
- **AMD HIP COv5 (`Compute/HipGemmKernel.cs`):**
  - Native `gemm_fp16_f16`, `gemm_fp16_f32`, `gemm_bf16_bf16`, `gemm_bf16_f32` dispatched on `AmdRdnaEngine` (`gfx1150` Radeon 890M & CDNA/RDNA family).
- **CPU SIMD Fallback (`Compute/GemmKernels.MixedPrecision.cs`):**
  - Cache-blocked panel-packed FP16 (`Half`) and BF16 (`BFloat16`) -> FP32 accumulation microkernels for `GpuTarget.Cpu` and GPU-less CI environments.
- **Public API Surface (`Compute/GpuAccelerator.MixedPrecision.cs`, `Core/DeviceResidentTensor.MixedPrecision.cs`, `Core/TensorOps.cs`, `Autograd/AmpContext.cs`):**
  - `GpuAccelerator.AcceleratedMatMul(Tensor<Half>, Tensor<Half>, Tensor<Half>, ...)` & `(Tensor<Half>, Tensor<Half>, Tensor<float>, ...)`
  - `GpuAccelerator.AcceleratedMatMul(Tensor<BFloat16>, Tensor<BFloat16>, Tensor<BFloat16>, ...)` & `(Tensor<BFloat16>, Tensor<BFloat16>, Tensor<float>, ...)`
  - `TensorOps.MatMul(Tensor<Half>, Tensor<Half>, GpuTarget)` and `TensorOps.MatMul(Tensor<BFloat16>, Tensor<BFloat16>, GpuTarget)`
  - `DeviceResidentTensorHalfExtensions.MatMul(...)` & `MatMulToFloat32(...)`
  - `DeviceResidentTensorBFloat16Extensions.MatMul(...)` & `MatMulToFloat32(...)`
  - Wire `AmpContext.MatMul(a, b)` to execute native `Half` / `BFloat16` GEMM when `AmpContext.Current` is enabled, while preserving autograd tape links when `RequiresGrad` is set.

### 2.4 Fused Tiled Scaled Dot-Product Attention (FlashAttention-Style)
- **Algorithm:** Tile `Q` (`Br`) and `K, V` (`Bc`) with online softmax rescaling (`m_i`, `l_i`, `O_i`), eliminating `[batch, headsQ, seqQ, seqK]` `probs` allocation during inference (`O(1)` attention matrix memory). For autograd training (`recordTape == true`), store only compact `[batch, headsQ, seqQ]` `logsumexp` (`L`) and recompute attention tiles in `ComputeScaledDotProductAttentionBackward` (reducing autograd attention memory from `O(B * H * S^2)` to `O(B * H * S)`).
- **Backends (`Compute/FlashAttentionKernels.cs`):**
  - **CPU SIMD:** Cache-blocked tiled online-softmax kernel (`Br = 32`, `Bc = 64`) using `Vector512<float>` / `Vector256<float>` / `Vector128<float>` FMAs for `Q * K^T`, online `Exp` rescaling, and `P * V` accumulation across 2D, 3D, 4D, and GQA (`headsQ % headsKv == 0`), causal masking, and optional additive `attnMask`.
  - **NVIDIA CUDA PTX (`flash_attention_fwd_f32`):** Shared-memory tiled online-softmax PTX kernel supporting both host `Tensor<float>` (via `CudaExecutionContext`) and resident `DeviceResidentTensor<float>`.
  - **AMD HIP HSACO (`flash_attention_fwd_f32`):** Shared-memory Wave32/Wave64-safe online-softmax kernel compiled into `glacier_tensor_kernels.hsaco` for `DeviceResidentTensor<float>` and `Tensor<float>` on Radeon 890M.
- **Public APIs:**
  - Upgrade `TensorOps.ScaledDotProductAttention(...)` to execute the fused tiled kernel seamlessly (preserving exact 2D/3D/4D/GQA signatures and autograd gradients).
  - Add `GpuAccelerator.ExecuteFlashAttention(Tensor<float> q, Tensor<float> k, Tensor<float> v, Tensor<float> output, Tensor<float>? attnMask = null, bool isCausal = false, float? scale = null, GpuTarget target = GpuTarget.Auto)` and `DeviceResidentTensorAttentionExtensions.ScaledDotProductAttention(...)` for zero-copy resident `[B, H, S, D]` / `[H, S, D]` / `[S, D]` attention.

### 2.5 Gradient Checkpointing (`CheckpointScope`) & `AutogradScratchWorkspace` Improvements
- **Gradient Checkpointing (`Autograd/CheckpointScope.cs`):**
  - Add `AutogradOp.Checkpoint` to `TapeEntry.cs` and `CheckpointRecord` context handling in `AutogradTape.Backward`.
  - Implement `CheckpointScope` (`IDisposable` thread-local recomputation marker `CheckpointScope.IsRecomputing` + static Native-AOT-safe `Run` helpers):
    - `CheckpointScope.Run(Func<Tensor<float>, Tensor<float>> fn, Tensor<float> input)`
    - `CheckpointScope.Run(Func<Tensor<float>, Tensor<float>, Tensor<float>> fn, Tensor<float> input0, Tensor<float> input1)`
    - `CheckpointScope.Run(Func<IReadOnlyList<Tensor<float>>, Tensor<float>> fn, params Tensor<float>[] inputs)`
    - `CheckpointScope.Run(ILayer layer, Tensor<float> input)`
  - During forward inside an active `AutogradTape`: temporarily suppresses recording to the outer tape via an isolated disposable `AutogradTape` (or no-tape guard) so intermediate activations are immediately disposed, and records a single `AutogradOp.Checkpoint` entry referencing the segment inputs and delegate.
  - During `AutogradTape.Backward`: re-runs `fn` inside a fresh local `AutogradTape` with `CheckpointScope.IsRecomputing = true` (guarding stateful layers such as `BatchNorm` against double-updating running statistics), seeds the recomputed output gradient from `passGrads`, executes reverse traversal on the local tape, and merges input gradients back into the outer `passGrads` (and parameter `.Grad` buffers).
- **Zero-Alloc `AutogradScratchWorkspace` & `AutogradTape` Improvements (`Autograd/AutogradScratchWorkspace.cs`, `Autograd/AutogradTape.cs`):**
  - Add `AttentionScratchA` / `AttentionScratchB` (sized `[seqLen, headDim]` / `[seqLen * nHeadsQ]`) to `AutogradScratchWorkspace`.
  - Add zero-alloc `RentScratchTensor(in Shape8 shape, bool clear = false)` / `ReturnScratchTensor(Tensor<float> tensor)` wrapper pooling on `AutogradScratchWorkspace` and `AutogradScratchArena` so repeated training steps reuse `Tensor<float>` + `NativeMemoryBlock<float>` instances without per-step GC pressure.
  - Add `AutogradScratchWorkspace.GetOrCreateGpuPool<T>(IGpuEngine engine)` backed by `Glacier.Gpu v2.0.0` `GpuBufferPool<T>` for device-resident scratch buffers.
  - Verify `AutogradTape.Reset()` retains `_scratchArena` slabs across training steps (eliminating slab re-acquisition churn in steady-state loops).

---

## 3. Verification & Honest Hardware Test Plan (`V2UpgradeTests.cs`)

1. **CI-Safe Non-GPU Unit & Autograd Tests (always run under `--filter "Hardware!=Gpu"`):**
   - `CheckpointScope` gradient parity vs full `AutogradTape` across `Sequential` (`Linear`, `LayerNorm`, `GELU`, `BatchNorm2D`, `MultiHeadAttention`), intermediate disposal verification, and multi-input checkpointing.
   - Fused FlashAttention CPU tiled online-softmax parity vs naive FP64/FP32 reference across 2D, 3D, 4D, GQA, causal mask, additive mask, non-square `seqQ != seqK`, and finite-difference backward gradient checks.
   - `Half` and `BFloat16` `GemmKernels` / `GpuAccelerator.AcceleratedMatMul(..., GpuTarget.Cpu)` / `AmpContext.MatMul` numerical accuracy and autograd backward flow.
   - `AutogradScratchWorkspace` pooling, `GpuBufferPool<T>` mock/CPU checks, and `AutogradTape.Reset()` steady-state allocation bounds.
   - Driver-absence safety checks verifying `DeviceResidentTensor<T>.AllocateHip` / `AllocateVulkan` / `AllocateD3D12` / `GpuAccelerator` capability probes never crash on GPU-less CI VMs (`VkResult -9`, missing `nvcuda`/`amdhip64`).
2. **Physical Multi-GPU Hardware Tests (`[Trait("Hardware", "Gpu")]` in `V2UpgradeTests.cs`):**
   - **RTX 4060 CUDA, Radeon 890M HIP (`AmdRdnaEngine`), Vulkan (`VulkanEngine` across all GPU adapters), and Windows D3D12 (`D3D12ComputeEngine`):**
     - `DeviceResidentTensor<float>` `Allocate`, `Upload`, `FromHost`, `Slice`, `View`, sliced & strided `DownloadTo`, `CopyTo`, `MatMul`, and `Synchronize` parity against CPU reference.
   - **Native `Half` / `BFloat16` GPU GEMM:**
     - `Tensor<Half>`, `Tensor<BFloat16>`, `DeviceResidentTensor<Half>`, `DeviceResidentTensor<BFloat16>` on CUDA (`sm_80`/`sm_75`) and AMD HIP (`glacier_tensor_kernels.hsaco`).
   - **Fused FlashAttention GPU Execution:**
     - Resident and host `flash_attention_fwd_f32` on CUDA and AMD HIP (2D/3D/4D/GQA + causal) compared against CPU reference.
3. **Native AOT & Security Verification:**
   - `dotnet publish samples/Glacier.Tensor.Demo/Glacier.Tensor.Demo.csproj -c Release -r win-x64 -p:PublishAot=true` (`0` trim/AOT warnings) + execute `Glacier.Tensor.Demo.exe`.
   - `python ..\scripts\security_check.py .` (`0` findings).
   - Release benchmarks (`Glacier.Tensor.Benchmarks`) covering CPU/CUDA/HIP/Vulkan/D3D12 resident GEMM, FP16/BF16 GEMM, FlashAttention, and `CheckpointScope` memory savings.

## Verification Status (Implemented on `feat/v2-major-upgrade`)

- **Build & Analyzers:** `Glacier.Tensor.slnx` builds with `0` warnings and `0` errors under `.NET 10`, `<IsAotCompatible>true</IsAotCompatible>`, `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, `<EnableAotAnalyzer>true</EnableAotAnalyzer>`, and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
- **Tests:** Full suite `373 passed, 0 failed, 0 skipped` (exercising RTX 4060 CUDA, AMD Radeon 890M ROCm/HIP COv5 `gfx1150`, Vulkan 1.3, D3D12, native FP16/BF16 GEMM, fused FlashAttention, `CheckpointScope`, and `AutogradTape.Reset()`). CI GPU-less filter `--filter "Hardware!=Gpu"`: `307 passed, 0 failed, 0 skipped`.
- **Native AOT Demo:** Published `samples/Glacier.Tensor.Demo` with `-p:PublishAot=true` (`0` warnings from `Glacier.*` assemblies; external `SharpGen.Runtime` IL2104 bypassed via `WarningsNotAsErrors=IL2104`) and executed `Glacier.Tensor.Demo.exe` (`exit 0`).
- **Release Benchmarks (`--v2`):**
  - `1024x1024` Resident FP32 GEMM: CUDA `0.272 ms` (`7,883.6 GFLOPS`), Vulkan `0.557 ms` (`3,853.6 GFLOPS`), D3D12 `1.349 ms` (`1,592.0 GFLOPS`), AMD HIP `1.819 ms` (`1,180.7 GFLOPS`).
  - `1024x1024` Native FP16 / BF16 Resident GEMM: CUDA `0.417 ms` (`5,153.4 GF`) / `0.460 ms` (`4,667.8 GF`); AMD HIP `1.737 ms` (`1,236.3 GF`) / `1.678 ms` (`1,280.1 GF`).
  - Fused FlashAttention (`[2, 8, 512, 64]`, causal): CUDA `3.110 ms`, CPU SIMD `3.66 ms`, AMD HIP `8.997 ms`.
  - `CheckpointScope` + `AutogradTape.Reset()` (50 steps MLP): `0.580 ms/step`.
