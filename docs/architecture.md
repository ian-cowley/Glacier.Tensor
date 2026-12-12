# Glacier.Tensor Architecture

**DMC:** DMC-GLACIER-TENSOR-040-001

## 1. Memory Model (`Tensor<T>` and `NativeMemoryBlock<T>`)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    T["Tensor&lt;T&gt;\nShape8, Strides8, ElementOffset"] -->|"CAS AddRef / Dispose"| M["NativeMemoryBlock&lt;T&gt;\n64-Byte Aligned Unmanaged Slab"]
    V["View (Slice / Transpose / Reshape)"] -->|"Shares Slab"| M
    M -->|"Allocated via"| N["NativeMemory.AlignedAlloc"]

    style T fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style V fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style M fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style N fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

`NativeMemoryBlock<T>` manages 64-byte aligned unmanaged allocations (`NativeMemory.AlignedAlloc(..., 64)`) and non-owning external wrappers. Atomic `Interlocked.CompareExchange` reference counting guards `AddRef()` and `Dispose()`, preventing use-after-free races. View operations (`Slice`, `Transpose`, `Reshape`) create a new `Tensor<T>` with adjusted `Shape8`, `Strides8`, and `ElementOffset` without copying data. `AsSpan(offset, length)` validates signed offsets and capacities to block integer overflow.

---

## 2. Reverse-Mode Autograd Engine

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    Fwd["Forward Ops & Layers\n(Conv, Attention, LSTM/GRU, Reductions)"] -->|"Record TapeEntry"| Tape["AutogradTape\n([ThreadStatic] Stack)"]
    Tape -->|"TrackOwned(IDisposable)"| Res["Ephemeral Masks, Indices & BPTT Caches"]
    Tape -->|"Backward(loss)"| Bwd["Reverse Topological Walk"]
    Bwd -->|"Broadcast Reduce + SIMD FMA"| Grad["Parameter.Grad Buffers"]
    Grad -->|"Unscale & Check Finite"| Scaler["GradScaler -> IOptimizer.Step()"]

    style Fwd fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Bwd fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Tape fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Res fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Grad fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Scaler fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

- **Scoped Tape Stack:** `AutogradTape` stores a `[ThreadStatic]` stack of active tapes. Nested `using var inner = new AutogradTape();` blocks isolate subgraphs and restore outer tapes on disposal. Forward intermediates needed only for backward (such as `Dropout` masks, `MaxPool2D` indices, `BatchNorm` statistics, `ScaledDotProductAttention` probabilities, and `LSTM`/`GRU` gate caches) register via `AutogradTape.TrackOwned` and dispose deterministically with the tape.
- **Backward Traversal:** Each `TapeEntry` stores an `AutogradOp` tag, tensor links, and an optional context object. `AutogradTape.Backward` traverses entries in reverse topological order and accumulates gradients via SIMD FMA kernels (`TensorBackwardKernels.AccumulateScaledSimd`). `AccumulateIntoExistingGrad` reduces broadcasted axes back to operand shapes using right-aligned NumPy/PyTorch stride-0 summation.
- **Mixed Precision (`AmpContext` & `GradScaler`):** `AmpContext` tracks a `[ThreadStatic]` precision scope (`Float16` via `System.Half` or `BFloat16` round-to-nearest-even). `GradScaler` multiplies losses before `Backward`, unscales gradients by `1 / ScaleFactor`, skips `IOptimizer.Step()` on `Inf`/`NaN` overflow, and adjusts `ScaleFactor` using `GrowthInterval` and `BackoffFactor`.

---

## 3. Deep Learning Layers & General Ops

- **Convolutions & Pooling (`ConvKernels`):** `Conv1D`, `Conv2D`, `DepthwiseConv2D`, and `ConvTranspose2D` lower spatial patches via `Im2Col2D` and `Col2Im2D` and dispatch matrix multiplications through `GpuAccelerator.AcceleratedMatMul`. `MaxPool2D` records winning argmax indices for exact backward scatter, and `AvgPool2D` divides gradients uniformly across valid or padded windows.
- **Normalization (`BatchNorm1D`, `BatchNorm2D`, `GroupNorm`):** `BatchNormCore` computes per-channel moments during training, updates `RunningMean` and `RunningVar` with unbiased variance, and switches to running statistics in evaluation mode (`Training = false`). `GroupNorm` normalizes across `(C / NumGroups, spatial...)` per sample.
- **Sequence & Attention (`Embedding`, `ScaledDotProductAttention`, `MultiHeadAttention`, `LSTM`, `GRU`):** `Embedding` scatters gradients into `Weight.Grad` and skips `PaddingIdx`. `ScaledDotProductAttention` supports 2D, 3D, 4D, and GQA shapes with additive and causal masks. `LSTM` (`[i, f, g, o]`) and `GRU` (`[r, z, n]`) flatten input projections into one batched GEMM and run multi-layer BPTT across `Output`, `Hn`, and `Cn`.
- **Broadcasting, Reductions & Structural Ops (`TensorOps`):** `ElementwiseKernels` runs contiguous SIMD kernels when shapes match and right-aligned stride-0 loops when shapes broadcast. `TensorOps` provides differentiable `Sum`, `Mean`, `Max`, `Var`, `Concat`, `Stack`, `Gather`, `Scatter`, `ScatterAdd`, and `Einsum`, plus non-differentiable `ArgMax`.

---

## 4. Compute, Serialization & Interop

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    MatMul["TensorOps.MatMul / GpuAccelerator"] -->|"NvidiaTensorCore"| WMMA["WMMA PTX (sm_75+)"]
    MatMul -->|"Nvidia / OzakiInt8"| CUDA["cuBLAS / Embedded PTX"]
    MatMul -->|"Direct3D12"| D3D["D3D12 HLSL Compute"]
    MatMul -->|"Vulkan"| VK["Vulkan 1.3 SPIR-V"]
    MatMul -->|"Cpu"| CPU["AVX-512 / AVX2 / AdvSimd GEMM"]

    Model["ILayer / Sequential"] -->|"StateDict.FromLayer"| ST["SafeTensorsSerializer\n(.safetensors Utf8JsonWriter)"]
    Model -->|"OnnxGraphExporter.Export"| ONNX["Binary Protobuf Graph\n(IR v8 / Opset 18 .onnx)"]

    style MatMul fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style WMMA fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style CUDA fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style D3D fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style VK fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style CPU fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style ST fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style ONNX fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
```

- **`OzakiFp64GemmKernel` (INT8-CRT FP64 Emulation):** Embedded `sm_75+` PTX decomposes row/column L2-scaled `double` inputs across `16` pairwise-coprime `int8` moduli (`<= 256`), executes `cublasGemmStridedBatchedEx`, and reconstructs 106-bit Double-Double products via CRT ([`arXiv:2609.37693`](https://arxiv.org/abs/2609.37693)).
- **Native AOT Serialization (`Glacier.Tensor.Serialization`):** `SafeTensorsSerializer` reads and writes 8-byte aligned `.safetensors` files using `Utf8JsonWriter` and `JsonDocument` with zero reflection. `OnnxGraphExporter` emits valid ONNX IR v8 / Opset 18 binary protobuf files directly via `ProtoWriter` without external protobuf packages.
