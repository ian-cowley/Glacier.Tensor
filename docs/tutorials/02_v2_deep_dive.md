# Tutorial 02: Glacier.Tensor v2.0 Deep Dive

This tutorial covers five `v2.0` systems in `Glacier.Tensor`: zero-copy strided views and `NativeMemoryBlock<T>` reference counting, `Half`/`BFloat16` mixed precision with `AmpContext` and `GradScaler`, `FlashAttentionKernels`, `CheckpointScope`, and device-resident `GpuBuffer<T>` synchronization.

```mermaid
flowchart LR
    Host["Tensor&lt;T&gt; + NativeMemoryBlock&lt;T&gt;"] --> View["Zero-Copy Views (Slice / Transpose / Stride-0)"]
    Host --> Amp["AmpContext + GradScaler (FP16 / BF16)"]
    Host --> Flash["FlashAttentionKernels + CheckpointScope"]
    Host --> Dev["DeviceResidentTensor&lt;T&gt; + GpuBuffer&lt;T&gt;"]
    Dev --> Sync["DeviceSync (CUDA / HIP / Vulkan / D3D12)"]
    style Host fill:#0f1014,stroke:#06b6d4,color:#e2e8f0
    style View fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Amp fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Flash fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Dev fill:#181a20,stroke:#06b6d4,color:#e2e8f0
    style Sync fill:#181a20,stroke:#06b6d4,color:#e2e8f0
```

## 1. Zero-Copy Strided Views and Broadcasts

`Tensor<T>` stores an unmanaged 64-byte aligned `NativeMemoryBlock<T>` alongside value-type `Shape8` and `Strides8` descriptors. `Slice`, `Transpose`, and zero-stride broadcast views call `AddRef()` on the backing slab instead of copying bytes:

```csharp
using Glacier.Tensor.Core;

using var row = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 1, 4);
using var broadcast = new Tensor<float>(row.MemoryBlock, new Shape8([3, 4]), Strides8.Create(0L, 1L));
using var transposed = broadcast.Transpose();
```

Pitfall: non-contiguous views such as `transposed` or `broadcast` throw `InvalidOperationException` if you call `.AsSpan()`. Check `tensor.IsContiguous` first, or call `tensor.Contiguous()` when a flat buffer is required. Also dispose every view (`using var`) because unmanaged memory stays pinned until the last reference drops.

## 2. `Half`, `BFloat16`, `AmpContext`, and `GradScaler`

`BFloat16` keeps the full 8-bit FP32 exponent (`1 sign, 8 exponent, 7 mantissa`) with round-to-nearest-even conversion, while `System.Half` provides higher mantissa precision inside a narrower dynamic range. Wrap forward passes in `AmpContext` and protect backward passes with `GradScaler`:

```csharp
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

using var model = new Linear(16, 4, seed: 7);
using var x = TensorFloatExtensions.RandomUniform([8, 16], -1f, 1f, seed: 8);
using var opt = new AdamW(model.Parameters, lr: 1e-3f);
var scaler = new GradScaler(initScale: 1024.0f, growthInterval: 200);

using (new AmpContext(AmpDType.BFloat16))
using (var tape = new AutogradTape())
{
    model.ZeroGrad();
    using var xCast = AmpContext.Autocast(x);
    using var y = model.Forward(xCast);
    using var loss = TensorOps.Mean(y);
    using var scaled = scaler.Scale(loss);
    tape.Backward(scaled);
}

bool stepped = scaler.Step(opt); // Skips update and sets FoundInf on Inf/NaN gradients
scaler.Update();                 // Backs off ScaleFactor on overflow
```

If `scaler.Step(opt)` returns `false`, do not panic: that is `GradScaler` politely saving your weights from turning into `NaN` soup while `scaler.Update()` halves the scale factor for the next step.

## 3. Fused `FlashAttentionKernels`

`FlashAttentionKernels.Forward` tiles attention blocks (`32 x 64`) with online softmax rescaling, avoiding $O(S^2)$ score allocation across 2D, 3D, and 4D GQA shapes:

```csharp
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;

using var q = TensorFloatExtensions.RandomUniform([2, 4, 32, 16], -1f, 1f, seed: 1);
using var k = TensorFloatExtensions.RandomUniform([2, 2, 48, 16], -1f, 1f, seed: 2);
using var v = TensorFloatExtensions.RandomUniform([2, 2, 48, 16], -1f, 1f, seed: 3);
using var output = new Tensor<float>(2, 4, 32, 16);
using var lse = new Tensor<float>(2, 4, 32);

FlashAttentionKernels.Forward(q, k, v, output, isCausal: true, logSumExpOut: lse);
```

For differentiable training blocks, call `TensorOps.ScaledDotProductAttention(q, k, v, mask, isCausal)`. Backward recomputes tiles from `logSumExpOut` rather than storing the full attention matrix.

## 4. Memory-Bounded `CheckpointScope`

`CheckpointScope.Run` executes a layer or delegate inside `AutogradTape.SuppressRecordingScope()`, stores only the segment inputs, and replays the forward pass during `AutogradTape.Backward`:

```csharp
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;

using var tape = new AutogradTape();
tape.Watch(x);
using var y = CheckpointScope.Run((a, b) => TensorOps.GELU(TensorOps.Add(a, b)), x, x);
using var loss = TensorOps.Sum(y);
tape.Backward(loss);
```

Stateful normalization layers check `CheckpointScope.IsRecomputing` so `BatchNorm1D` and `BatchNorm2D` update `NumBatchesTracked` and running statistics only once per step. `Dropout` draws from the scoped deterministic `Random` seed so recomputation reproduces the exact forward mask instead of rolling new dice during backward.

## 5. `DeviceResidentTensor<T>`, `GpuBuffer<T>`, and `DeviceSync`

Keep multi-step matrix chains in VRAM with `DeviceResidentTensor<T>`, or allocate typed device buffers polymorphically through `GpuBuffer<T>.Allocate(engine, initialData)` and synchronize queues with `DeviceSync`:

```csharp
using Glacier.Gpu.Common;
using Glacier.Gpu.Factory;

if (GpuEngineFactory.TryCreateNvidiaEngine() is { } engine)
{
    using (engine)
    using (var buf = GpuBuffer<float>.Allocate(engine, new float[] { 1f, 2f, 3f, 4f }))
    {
        DeviceSync.WaitForBuffer(buf);
        DeviceSync.Synchronize(engine);
    }
}
```

## Next Steps

- Inspect [V2DeepUnitAndBoundaryTests.cs](../../tests/Glacier.Tensor.Tests/V2DeepUnitAndBoundaryTests.cs) for runnable `BFloat16` tie-to-even, `GradScaler` overflow skip, GQA `FlashAttentionKernels`, `CheckpointScope`, and `GpuBuffer<T>` tests.
- Check [Benchmarks](../benchmarks.md) for CPU SIMD, CUDA, HIP, Vulkan, D3D12, and FlashAttention numbers.
