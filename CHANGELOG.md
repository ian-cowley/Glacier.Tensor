# Changelog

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
