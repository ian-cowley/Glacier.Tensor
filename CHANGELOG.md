# Changelog

## v2.0.0

- **Unified Multi-Backend `DeviceResidentTensor<T>` (`Glacier.Gpu v2.0.0`):** Upgraded `Glacier.Gpu` dependency to `2.0.0` (`GpuBuffer<T>`, `DeviceSync`, `PinnedHostBuffer<T>`, `GpuBufferPool<T>`). `DeviceResidentTensor<T>` now supports allocation, contiguous/strided slice download, same-backend/cross-backend `CopyTo`, and `MatMul` uniformly across NVIDIA CUDA, AMD ROCm/HIP (`AmdRdnaEngine` + `AllocateHip`), Vulkan 1.3 (`VulkanEngine` + `AllocateVulkan`), and Direct3D 12 (`D3D12ComputeEngine` with external `ID3D12Device` pipeline resolution in `D3D12GemmKernel`), plus polymorphic `Allocate(IGpuEngine, ...)` and `BackendKind`.
- **Native `Float16` (`Half`) and `BFloat16` GEMM Paths:** Embedded precompiled CUDA `sm_75`/`sm_80` PTX (`CudaTensorV2Module`) and multi-arch AMD ROCm/HIP Code Object V5 `.hsaco` kernels (`HipGemmKernel` targeting `gfx90a`/`gfx942`/`gfx950`/`gfx1100`/`gfx1150`/`gfx1200`/`gfx1201`), paired with SIMD CPU `GemmKernels.MatMul` overloads, `GpuAccelerator.AcceleratedMatMul` / `TensorOps.MatMul`, `AmpContext.MatMul` precision dispatch, and `DeviceResidentTensorHalfExtensions` / `DeviceResidentTensorBFloat16Extensions`.
- **Fused FlashAttention-Style Tiled Scaled Dot-Product Attention (`FlashAttentionKernels`):** Implemented online-softmax tiled attention across CPU SIMD, CUDA PTX, and AMD HIP `.hsaco` without materializing the `O(seqQ * seqK)` score matrix. Wired `TensorOps.ScaledDotProductAttention` autograd backward to `O(B * H * seqQ)` log-sum-exp tile recomputation and added `DeviceResidentTensorAttentionExtensions.ScaledDotProductAttention` and `GpuAccelerator.ExecuteFlashAttention`.
- **Gradient Checkpointing & Autograd Memory Reuse:** Added `CheckpointScope` (`Run` overloads for `ILayer` and single/multi-input delegates) with `AutogradTape.SuppressRecordingScope`, deterministic `Dropout` RNG preservation, and `!CheckpointScope.IsRecomputing` guards in `BatchNorm1D`/`BatchNorm2D` so running statistics update once per step. Added `AttentionScratchA`/`B`, `RentScratchTensor`, `ResetScratchTensors`, and `GetOrCreateGpuPool<T>` to `AutogradScratchWorkspace`, plus reusable slab preservation in `AutogradTape.Reset()`.
- **Native AOT Analyzer Hardening & Multi-Backend Verification:** Enabled `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>` in `Glacier.Tensor.csproj` (zero reflection in `src/`), verified `PublishAot=true` execution of `Glacier.Tensor.Demo`, and added `V2UpgradeTests` (373 total passing tests locally across CUDA/HIP/Vulkan/D3D12/CPU; 307 passing under CI filter `Hardware!=Gpu`).

## v1.4.1

- **Activation Layers & ONNX Export Conformance (`Glacier.Tensor.Layers`, `Glacier.Tensor.Serialization`):** Added `ReLU`, `GELU`, `SiLU`, and `Sigmoid` `ILayer` wrappers and wired them into `OnnxGraphExporter` (with Opset-18 tanh-GELU subgraph emission and causal `MultiHeadAttention` mask emission).
- **Verified `onnxruntime` Round-Trip Conformance:** Validated `mlp_linear_gelu`, `cnn_conv_bn_relu_pool`, `mha`, `mha_causal`, `lstm`, and `gru_layernorm` with `onnx.checker.check_model` and `onnxruntime 1.32.0` (`MaxAbsDiff <= 7.153e-7`).

## v1.4.0

- **Vision, Audio & Signal Layers (`Glacier.Tensor.Layers`):** Added `Conv1D`, `Conv2D` (`im2col` + GEMM via `ConvKernels`), `DepthwiseConv2D`, `ConvTranspose2D`, `MaxPool2D`, `AvgPool2D`, `BatchNorm1D`, `BatchNorm2D` (train/eval modes with running statistics), and `GroupNorm` with full `AutogradTape` forward and backward passes.
- **Sequence & Attention Layers:** Added `Embedding` (with `paddingIdx` support), `ScaledDotProductAttention` (2D/3D/4D/GQA, additive and causal masks), `MultiHeadAttention`, `LSTM`, and `GRU` (multi-layer BPTT) with finite-difference verified autograd gradients.
- **General Tensor Ops & Mixed Precision:** Added NumPy/PyTorch `BroadcastShapes` and broadcasted `Add`/`Sub`/`Subtract`/`Mul`/`Multiply`/`Div`/`Divide`, axis reductions (`Sum`, `Mean`, `Max`, `ArgMax`, `Var` with `axis` and `keepDim`), `Concat`, `Stack`, `Gather`, `Scatter`/`ScatterAdd`, and `Einsum`. Added `BFloat16`, `Half`/`BFloat16` cast helpers (`ToHalf`, `ToBFloat16`, `ToFloat32`), `AmpContext`, and `GradScaler` (dynamic loss scaling and Inf/NaN overflow step skipping).
- **Serialization (`Glacier.Tensor.Serialization`):** Added `StateDict`, pure C# Native AOT `SafeTensorsSerializer` (`.safetensors` reader and writer), and pure C# Native AOT `OnnxGraphExporter` (binary ONNX IR v8 / Opset 18 protobuf exporter).

## v1.3.0

- **IEEE FP64 GPU GEMM via Ozaki Scheme II INT8-CRT (`OzakiFp64GemmKernel`, `arXiv:2609.37693`):** Added `GpuAccelerator.AcceleratedMatMul(Tensor<double>, ...)`, `ExecuteNvidiaDoubleGemm`, `ExecuteNvidiaDoubleGemmResident`, `DeviceResidentTensorDoubleExtensions.MatMul`, `Fp64GemmMode`, and `CublasDriver.TryDgemm` / `TryGemmInt8StridedBatched`. Decomposes L2-scaled `double` inputs across `16` pairwise-coprime INT8 moduli (`~124.2` bits) via embedded `sm_75+` PTX (`max_abs`-normalized shifts, direct/shared-tiled transposed slicers, 106-bit Double-Double CRT reconstruction), reaching `2.04 TFLOPS` (`9.4x` vs native `cublasDgemm`, `frobRel = 2.14e-15`) at `4096 x 4096` on an RTX 4060 Laptop with automatic `(M, N)` tiling and `K`-chunking.
- **Cache-Blocked CPU FP64 GEMM (`DoubleGemmKernels`):** Added multi-threaded AVX-512/AVX2/AdvSimd FMA `double` GEMM (`239.0 GFLOPS` at `2048 x 2048`, `202.9 GFLOPS` at `4096 x 4096` on Ryzen AI 9 HX 370) plus `OzakiFp64GemmTests` and `GpuBenchmarks.RunOzakiFp64Benchmark`.

## v1.2.0

- **Activations, Regularization & Autograd Ownership:** Added `TensorOps.SiLU` (forward and backward SIMD kernels via `SiLUBackward`) and inverted `TensorOps.Dropout` with `AutogradTape.TrackOwned` mask lifetime management.
- **Numerically Stable Binary Loss:** Added `LossFunctions.BinaryCrossEntropyWithLogits` with log-sum-exp stability and backward gradient support (`ComputeBinaryCrossEntropyWithLogitsGradient`).
- **Optimizer Utilities:** Added `OptimizerUtilities.ClipGradNorm` (global L2 gradient norm clipping across contiguous and non-contiguous gradients) and `OptimizerUtilities.CosineAnnealingLr`.

## v1.1.4

- Aligned `Glacier.Gpu` (`1.3.0`) and `Glacier.Polaris` (`1.2.7`) package dependencies.

## v1.1.0

- **Expanded Reverse-Mode Autograd & View Differentiation:** Added reverse-mode backpropagation through `Softmax` (arbitrary inner/outer axes), `LayerNorm` (`dInput`, `dGamma`, `dBeta`), strided tensor views (`Slice`, `Transpose`, `Reshape`, `Contiguous`), and all five `LossFunctions` (`MSELoss`, `BinaryCrossEntropy`, `CrossEntropy`, `CategoricalCrossEntropyLoss`, `BrierScoreLoss`).
- **Nested `[ThreadStatic]` Autograd Tape Stack:** Scoped `AutogradTape.Current` management so nested inner tapes restore outer tapes cleanly upon disposal.
- **Lock-Free CAS Reference Counting & Finalizer Safety (`NativeMemoryBlock<T>`):** Atomic compare-exchange reference counting prevents `AddRef`/`Dispose` races, plus automatic intermediate activation disposal in `LoraLinear` and `Sequential` during inference.
- **Multi-Architecture CUDA Context Binding & Native AOT Hardening:** Added thread-safe worker context binding in `CudaExecutionContext` and `DeviceResidentTensor<T>`, Turing+ PTX headers (`sm_75+`), isolated Windows Direct3D 12 initialization, `<IsAotCompatible>true</IsAotCompatible>`, and NuGet OIDC publishing.

## v1.0.8

- **Unmanaged Memory Bounds Validation (`NativeMemoryBlock<T>`):** Added strict bounds checking in `AsSpan(offset, length)` against negative indices and overflow.
- **Thread-Isolated Direct3D 12 Diagnostics:** Added `D3D12KernelDiagnostics` (`D3D12ExecutionStage`, `GetDeviceRemovedReason`) backed by `[ThreadStatic]` error state.
- **Ambient Logging:** Integrated `GlacierDiagnostics` / `IGlacierLogger`.

## v1.0.7

- **`CudaExecutionContext` Pool:** Replaced the global initialization lock with a lock-free reusable CUDA context pool.
- **SIMD Tape Gradient Accumulation:** Added `Vector256<float>` FMA gradient accumulation into unmanaged parameter buffers.
