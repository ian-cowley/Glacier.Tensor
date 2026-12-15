# Glacier.Tensor Architecture

**DMC:** DMC-GLACIER-TENSOR-040-001

## 1. Memory Model (`Tensor<T>` and `NativeMemoryBlock<T>`)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    T["Tensor&lt;T&gt;\nShape8, Strides8, ElementOffset"] -->|"CAS AddRef / Dispose"| M["NativeMemoryBlock&lt;T&gt;\n64-Byte Aligned Unmanaged Slab"]
    V["View (Slice / Transpose / Reshape)"] -->|"Shares Slab"| M
    M -->|"Allocated via"| N["NativeMemory.AlignedAlloc"]

    style T fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style V fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style M fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style N fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
```

`NativeMemoryBlock<T>` manages 64-byte aligned unmanaged allocations (`NativeMemory.AlignedAlloc(..., 64)`) and non-owning external wrappers. Atomic `Interlocked.CompareExchange` reference counting guards `AddRef()` and `Dispose()`, preventing use-after-free races. View operations (`Slice`, `Transpose`, `Reshape`) create a new `Tensor<T>` with adjusted `Shape8`, `Strides8`, and `ElementOffset` without copying data. `AsSpan(offset, length)` validates signed offsets and capacities to block integer overflow.

---

## 2. Reverse-Mode Autograd Engine

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    Fwd["Forward Ops & Layers\n(Conv, Attention, LSTM/GRU, Reductions)"] -->|"Record TapeEntry"| Tape["AutogradTape\n([ThreadStatic] Stack)"]
    Tape -->|"TrackOwned(IDisposable)"| Res["Ephemeral Masks, Indices & BPTT Caches"]
    Tape -->|"Backward(loss)"| Bwd["Reverse Topological Walk"]
    Bwd -->|"Broadcast Reduce + SIMD FMA"| Grad["Parameter.Grad Buffers"]
    Grad -->|"Unscale & Check Finite"| Scaler["GradScaler -> IOptimizer.Step()"]

    style Fwd fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Bwd fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style Tape fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style Res fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style Grad fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style Scaler fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
```

- **Scoped Tape Stack, Checkpointing & Slab Reuse:** `AutogradTape` stores a `[ThreadStatic]` stack of active tapes and retains pooled unmanaged backward slabs across `AutogradTape.Reset()`. Nested `using var inner = new AutogradTape();` blocks isolate subgraphs (`CheckpointScope` uses `SuppressRecordingScope()` during forward capture to avoid retaining intermediate activations and recomputes deterministically during `Backward`, guarding `BatchNorm1D`/`BatchNorm2D` running-stat updates via `CheckpointScope.IsRecomputing` and sharing deterministic `Dropout` RNG seeds).
- **Backward Traversal & Scratch Workspace:** Each `TapeEntry` stores an `AutogradOp` tag, tensor links, and an optional context object. `AutogradTape.Backward` traverses entries in reverse topological order and accumulates gradients via SIMD FMA kernels (`TensorBackwardKernels.AccumulateScaledSimd`). `AutogradScratchWorkspace` provides `[ThreadStatic]` pre-allocated unmanaged buffers (`AttentionScratchA`/`B`, `RentScratchTensor`) and per-engine `GetOrCreateGpuPool<T>(IGpuEngine)` caching.
- **Mixed Precision (`AmpContext` & `GradScaler`):** `AmpContext` tracks a `[ThreadStatic]` precision scope (`Float16` via `System.Half` or `BFloat16` round-to-nearest-even) and dispatches `AmpContext.MatMul` directly to native FP16/BF16 GEMM kernels. `GradScaler` multiplies losses before `Backward`, unscales gradients by `1 / ScaleFactor`, skips `IOptimizer.Step()` on `Inf`/`NaN` overflow, and adjusts `ScaleFactor` using `GrowthInterval` and `BackoffFactor`.

---

## 3. Deep Learning Layers & General Ops

- **Convolutions & Pooling (`ConvKernels`):** `Conv1D`, `Conv2D`, `DepthwiseConv2D`, and `ConvTranspose2D` lower spatial patches via `Im2Col2D` and `Col2Im2D` and dispatch matrix multiplications through `GpuAccelerator.AcceleratedMatMul`. `MaxPool2D` records winning argmax indices for exact backward scatter, and `AvgPool2D` divides gradients uniformly across valid or padded windows.
- **Normalization (`BatchNorm1D`, `BatchNorm2D`, `GroupNorm`):** `BatchNormCore` computes per-channel moments during training, updates `RunningMean` and `RunningVar` with unbiased variance, and switches to running statistics in evaluation mode (`Training = false`). `GroupNorm` normalizes across `(C / NumGroups, spatial...)` per sample.
- **Sequence & Attention (`Embedding`, `ScaledDotProductAttention`, `MultiHeadAttention`, `LSTM`, `GRU`):** `Embedding` scatters gradients into `Weight.Grad` and skips `PaddingIdx`. `ScaledDotProductAttention` executes fused online-softmax tiling (`FlashAttentionKernels` on CPU SIMD, CUDA PTX, and AMD HIP `.hsaco`) across 2D, 3D, 4D, and GQA shapes with additive and causal masks, storing only `O(B * H * seqQ)` log-sum-exp statistics for tile recomputation during autograd backward. `LSTM` (`[i, f, g, o]`) and `GRU` (`[r, z, n]`) flatten input projections into one batched GEMM and run multi-layer BPTT across `Output`, `Hn`, and `Cn`.
- **Broadcasting, Reductions & Structural Ops (`TensorOps`):** `ElementwiseKernels` runs contiguous SIMD kernels when shapes match and right-aligned stride-0 loops when shapes broadcast. `TensorOps` provides differentiable `Sum`, `Mean`, `Max`, `Var`, `Concat`, `Stack`, `Gather`, `Scatter`, `ScatterAdd`, and `Einsum`, plus non-differentiable `ArgMax`.

---

## 4. Compute, Serialization & Interop

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    MatMul["TensorOps.MatMul / GpuAccelerator"] -->|"NvidiaTensorCore"| WMMA["WMMA PTX (sm_75 / sm_80)"]
    MatMul -->|"Nvidia / OzakiInt8"| CUDA["cuBLAS / Embedded PTX"]
    MatMul -->|"Amd (HIP COv5)"| HIP["AmdRdnaEngine (.hsaco)"]
    MatMul -->|"Direct3D12"| D3D["D3D12 HLSL Compute"]
    MatMul -->|"Vulkan"| VK["Vulkan 1.3 SPIR-V"]
    MatMul -->|"Cpu"| CPU["AVX-512 / AVX2 / AdvSimd GEMM"]

    Resident["DeviceResidentTensor&lt;T&gt;\n(GpuBuffer&lt;T&gt; v2.0.0)"] -->|"MatMul / FP16 / BF16 / FlashAttn"| MatMul

    Model["ILayer / Sequential"] -->|"StateDict.FromLayer"| ST["SafeTensorsSerializer\n(.safetensors Utf8JsonWriter)"]
    Model -->|"OnnxGraphExporter.Export"| ONNX["Binary Protobuf Graph\n(IR v8 / Opset 18 .onnx)"]

    style MatMul fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style WMMA fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style CUDA fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style D3D fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style VK fill:#1e2028,stroke:#8b5cf6,stroke-width:2px,color:#e5e7eb
    style CPU fill:#181a20,stroke:#06b6d4,stroke-width:2px,color:#e5e7eb
    style ST fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
    style ONNX fill:#131419,stroke:#0891b2,stroke-width:2px,color:#e5e7eb
```

- **`OzakiFp64GemmKernel` (INT8-CRT FP64 Emulation):** Embedded `sm_75+` PTX decomposes row/column L2-scaled `double` inputs across `16` pairwise-coprime `int8` moduli (`<= 256`), executes `cublasGemmStridedBatchedEx`, and reconstructs 106-bit Double-Double products via CRT ([`arXiv:2609.37693`](https://arxiv.org/abs/2609.37693)).
- **Native AOT Serialization (`Glacier.Tensor.Serialization`):** `SafeTensorsSerializer` reads and writes 8-byte aligned `.safetensors` files using `Utf8JsonWriter` and `JsonDocument` with zero reflection. `OnnxGraphExporter` emits valid ONNX IR v8 / Opset 18 binary protobuf files directly via `ProtoWriter` without external protobuf packages.
