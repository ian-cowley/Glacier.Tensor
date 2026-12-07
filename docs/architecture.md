# Glacier.Tensor Architecture

## 1. Memory Model (`Tensor<T>` & `NativeMemoryBlock<T>`)

```text
Tensor<T> (Shape8 dims, Strides8 strides, long ElementOffset, bool RequiresGrad)
  └── NativeMemoryBlock<T> (64-byte aligned unmanaged block, CAS refcount)
```

`NativeMemoryBlock<T>` manages raw unmanaged memory allocations (`NativeMemory.AlignedAlloc(..., 64)` or non-owning external wrappers) guarded by atomic `Interlocked.CompareExchange` reference counting (`AddRef()` / `Dispose()`) and finalizer safety. View operations (`Slice`, `Transpose`, `Reshape`) create a new `Tensor<T>` with adjusted `Shape8`, `Strides8`, and `ElementOffset`, incrementing the reference count on the shared `NativeMemoryBlock<T>` instead of copying data. `AsSpan(offset, length)` validates signed offsets and capacities to prevent integer overflow.

---

## 2. Reverse-Mode Autograd Engine

- **Scoped Tape Stack:** `AutogradTape` stores a `[ThreadStatic]` stack of active tapes so nested inner scopes isolate subgraphs and restore outer tapes when disposed. Ephemeral forward intermediates needed only during backward (such as `TensorOps.Dropout` masks) are registered via `AutogradTape.TrackOwned` and disposed with the tape.
- **Backward Traversal:** Each `TapeEntry` records an `AutogradOp` enum tag (covering linear/GEMM, `SiLU`, `GELU`, `Dropout`, normalization, views, and `BinaryCrossEntropyWithLogitsLoss`), input/output tensor references, and integer/scalar metadata. Backward passes walk the tape in reverse topological order and accumulate into `Tensor<T>.Grad` using SIMD FMA kernels (`TensorBackwardKernels.AccumulateScaledSimd`).
- **Elementwise, Loss & Optimizer Paths:** `ElementwiseKernels.SiLU` and `SiLUBackward` run parallel chunked SIMD passes once element counts reach `ParallelActivationThreshold`; `LossFunctions.BinaryCrossEntropyWithLogits` evaluates `max(z, 0) - z*y + log1p(exp(-|z|))` in `double` precision to prevent overflow on extreme logits; `OptimizerUtilities` handles global L2 gradient norm clipping across contiguous and strided gradient tensors plus cosine annealing schedules.
- **Scratch Workspaces:** `AutogradScratchWorkspace` pools thread-local unmanaged scratch slabs for transformer forward/backward intermediate tensors.

---

## 3. Compute & Dispatch Architecture

```text
TensorOps.MatMul / GpuAccelerator.AcceleratedMatMul(a, b, c, target)
  ├── GpuTarget.NvidiaTensorCore -> WMMA PTX Tensor Core kernel (sm_75+)
  ├── GpuTarget.Nvidia           -> FastGemmKernel PTX / CublasDriver SGEMM + CudaExecutionContext pool
  ├── GpuTarget.Direct3D12       -> D3D12GemmKernel (64x64 register-tiled HLSL compute shader)
  ├── GpuTarget.Vulkan           -> VulkanGemmKernel (embedded SPIR-V shader)
  └── GpuTarget.Cpu              -> GemmKernels.MatMul (AVX-512 8x16, AVX2 8x8, AdvSimd 4x4)

GpuAccelerator.AcceleratedMatMul(Tensor<double>, ...) / DeviceResidentTensor<double>.MatMul
  ├── Fp64GemmMode.OzakiInt8     -> OzakiFp64GemmKernel (L2 row/col shifts -> 16 INT8 slices -> cublasGemmStridedBatchedEx INT8 -> Double-Double CRT)
  ├── Fp64GemmMode.NativeFp64    -> CublasDriver.TryDgemm (cublasDgemm_v2)
  └── Fp64GemmMode.CpuSimd       -> DoubleGemmKernels.MatMul (cache-blocked AVX-512/AVX2/AdvSimd FMA)
```

- **`OzakiFp64GemmKernel` (INT8-CRT FP64 Emulation):** Embedded `sm_75+` PTX (`ozaki_compute_shifts`, `ozaki_slice_direct_i8`, `ozaki_slice_transpose_i8`, `ozaki_crt_reconstruct`) scales each row of $A$ and column of $B$ by power-of-2 L2 norms ($b_{\text{eff}} = 58$), decomposes into `16` centered `int8` residues modulo pairwise-coprime bases $\le 256$ ($\approx 124.2$ bits total dynamic range) using compile-time Barrett constants, runs `cublasGemmStridedBatchedEx` (`CUDA_R_8I -> CUDA_R_32I`), and sums CRT terms in 106-bit Double-Double arithmetic before single rounding to `double`. Automatically tiles $(M, N)$ into `2048 x 2048` blocks when `C_mod` exceeds `1,088 MiB` and chunks `K > 32,768` without `int32` overflow. Pooled `ScratchState` lives on `CudaExecutionContext` (`MaxPooledOzakiScratchBytes = 512 MiB` shrink threshold).
- **`CudaExecutionContext` Pool:** Rents thread-safe CUDA streams and reusable device staging buffers (`DevA`, `DevB`, `DevC`, `OzakiScratch`) to avoid per-call allocation and global driver locks.
- **`DeviceResidentTensor<T>`:** Keeps `GpuBuffer<T>` resident on the device across multiple `MatMul` calls, bypassing PCIe or staging copy overhead per operation.
- **`D3D12KernelDiagnostics`:** Captures thread-isolated execution stage (`D3D12ExecutionStage`), `HRESULT`, grid size, and DXGI `GetDeviceRemovedReason()` diagnostics if a display adapter resets.
