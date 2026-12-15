# Glacier.Tensor User Manual

## Contents

1. [Installation & Requirements](#1-installation--requirements)
2. [Tensors, Shapes & General Ops (`Glacier.Tensor.Core`)](#2-tensors-shapes--general-ops-glaciertensorcore)
3. [Reverse-Mode Autograd & Mixed Precision (`Glacier.Tensor.Autograd`)](#3-reverse-mode-autograd--mixed-precision-glaciertensorautograd)
4. [Vision, Normalization, Sequence & Attention Layers](#4-vision-normalization-sequence--attention-layers)
5. [Losses & Optimizers](#5-losses--optimizers)
6. [CPU SIMD & GPU Acceleration (`Glacier.Tensor.Compute`)](#6-cpu-simd--gpu-acceleration-glaciertensorcompute)
7. [Serialization: SafeTensors & ONNX (`Glacier.Tensor.Serialization`)](#7-serialization-safetensors--onnx-glaciertensorserialization)
8. [Polaris, Distributed AllReduce & Diagnostics](#8-polaris-distributed-allreduce--diagnostics)
9. [Building & Testing](#9-building--testing)

---

## 1. Installation & Requirements

```bash
dotnet add package Glacier.Tensor
```

- **Target framework:** `.NET 10` (`net10.0`), `<IsAotCompatible>true</IsAotCompatible>`, `<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`.
- **Dependencies:** `Glacier.Gpu`, `Glacier.Compute`, and `Glacier.Polaris`.

---

## 2. Tensors, Shapes & General Ops (`Glacier.Tensor.Core`)

`Tensor<T>` (`where T : unmanaged`) wraps a reference-counted `NativeMemoryBlock<T>` with up to 8 dimensions (`Shape8`, `Strides8`).

```csharp
using Glacier.Tensor.Core;

using var z = Tensor<float>.Zeros(4, 16);
using var fromArr = Tensor<float>.FromSpan([1f, 2f, 3f, 4f], [2, 2]);
using var ones = TensorFloatExtensions.Ones(2, 4);
using var norm = TensorFloatExtensions.RandomNormal([8, 16], mean: 0f, std: 0.02f, seed: 42);

// Zero-copy views share NativeMemoryBlock<T> via atomic AddRef
using var sliced = norm.Slice(dimension: 0, start: 2, length: 4);
using var transposed = sliced.Transpose();
using var reshaped = norm.Reshape(16, 8);
using var contig = transposed.Contiguous();
```

> [!CAUTION]
> Always dispose tensors and views (`using var`) so `NativeMemoryBlock<T>` releases unmanaged slabs deterministically.
> Check `tensor.IsContiguous` before calling `tensor.AsSpan()`.

### Broadcasting, Reductions & Structural Ops (`TensorOps`)

`TensorOps` records differentiable operations onto `AutogradTape.Current` when a tape is active:

- **Broadcasting Arithmetic:** `BroadcastShapes(a, b)`, `TryBroadcastShapes(a, b, out result)`, and broadcasted `Add`, `Sub`/`Subtract`, `Mul`/`Multiply`, `Div`/`Divide`, `Scale`, `MatMul`.
- **Axis Reductions:** `Sum(x, axis, keepDim)`, `Mean(x, axis, keepDim)`, `Max(x, axis, keepDim)`, `Var(x, axis, keepDim, unbiased)`, and `ArgMax(x, axis, keepDim)`.
- **Structural & Indexing Ops:** `Concat(tensors, axis)`, `Stack(tensors, axis)`, `Gather(input, axis, indices)`, `Scatter(input, axis, indices, src, reduceAdd)`, `ScatterAdd(input, axis, indices, src)`, and `Einsum(equation, operands)`.
- **Activations & Regularization:** `ReLU`, `Sigmoid`, `GELU`, `SiLU`, `Dropout(a, dropProbability, training, rng)`, `RMSNorm`, `Softmax(tensor, dim)`.

```csharp
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;

using var a = TensorFloatExtensions.RandomUniform([2, 3, 4], -1f, 1f, seed: 1);
using var b = TensorFloatExtensions.RandomUniform([4], -1f, 1f, seed: 2);

using var tape = new AutogradTape();
tape.Watch(a);
tape.Watch(b);

using var shifted = TensorOps.Add(a, b);            // [2, 3, 4]
using var rowMean = TensorOps.Mean(shifted, axis: -1, keepDim: true);
using var attnScores = TensorOps.Einsum("bqd,bkd->bqk", a, a);
using var loss = TensorOps.Sum(attnScores);
tape.Backward(loss);
```

---

## 3. Reverse-Mode Autograd & Mixed Precision (`Glacier.Tensor.Autograd`)

### `AutogradTape`

`AutogradTape` maintains a `[ThreadStatic]` stack (`AutogradTape.Current`). Inner `using var inner = new AutogradTape();` blocks isolate local graphs and restore the outer tape when disposed.

### `Half`, `BFloat16`, `AmpContext` & `GradScaler`

Use `ToHalf()`, `ToBFloat16()`, and `ToFloat32()` to convert between FP32, FP16 (`System.Half`), and BF16 (`BFloat16`). Wrap forward passes with `AmpContext` and scale losses with `GradScaler` to guard against FP16 underflow or overflow:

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

scaler.Unscale(model);
if (scaler.Step(opt))
{
    // Optimizer stepped cleanly with finite gradients
}
scaler.Update();
```

---

## 4. Vision, Normalization, Sequence & Attention Layers

All layers implement `ILayer` (`Forward`, `ZeroGrad`, `Parameters`, `Gradients`, `Dispose`) and work with `Sequential`.

### Vision & Signal Layers

- **`Conv1D(inChannels, outChannels, kernelSize, stride = 1, padding = 0, dilation = 1, groups = 1, bias = true)`:** Expects `[N, C_in, L]`.
- **`Conv2D(inChannels, outChannels, kernelSize, stride = 1, padding = 0, dilation = 1, groups = 1, bias = true)`:** Expects `[N, C_in, H, W]` (`im2col` + GEMM). Accepts scalar or `(Height, Width)` tuples.
- **`DepthwiseConv2D(inChannels, kernelSize, depthMultiplier = 1, ...)`:** Grouped 2D convolution with `groups == inChannels`.
- **`ConvTranspose2D(inChannels, outChannels, kernelSize, stride = 1, padding = 0, outputPadding = 0, dilation = 1, groups = 1, bias = true)`:** Transposed 2D convolution.
- **`MaxPool2D(kernelSize, stride = null, padding = 0, dilation = 1)`** and **`AvgPool2D(kernelSize, stride = null, padding = 0, countIncludePad = true)`:** Spatial 2D pooling over `[N, C, H, W]`.

### Normalization Layers

- **`BatchNorm1D(numFeatures, eps = 1e-5f, momentum = 0.1f, affine = true, trackRunningStats = true)`:** Normalizes `[N, C]` or `[N, C, L]`. Set `Training = false` for inference using `RunningMean` and `RunningVar`.
- **`BatchNorm2D(numFeatures, ...)`:** Normalizes `[N, C, H, W]`.
- **`GroupNorm(numGroups, numChannels, eps = 1e-5f, affine = true)`:** Splits channels into `numGroups` per sample.
- **`LayerNorm(normalizedShape, eps = 1e-5f)`:** Normalizes across trailing feature dimensions.

### Sequence & Attention Layers

- **`Embedding(numEmbeddings, embeddingDim, paddingIdx = null)`:** Maps `Tensor<int>` or `Tensor<long>` token IDs to `[..., embeddingDim]` vectors.
- **`ScaledDotProductAttention(isCausal = false, scale = null)`:** Computes fused online-softmax attention (`FlashAttentionKernels`) over 2D, 3D, or 4D `(Q, K, V)` tensors with optional additive masks and GQA support, recomputing tiles from `O(B * H * seqQ)` log-sum-exp statistics during backward. Also available on `DeviceResidentTensor<float>` via `.ScaledDotProductAttention(...)`.
- **`CheckpointScope.Run(...)`:** Wraps forward `ILayer` or delegate segments (`CheckpointScope.Run(layer, x)` / `CheckpointScope.Run(fn, inputs)`) to discard intermediate activations during forward and deterministically recompute them during `AutogradTape.Backward`, preserving `BatchNorm` running-stat update counts and `Dropout` masks.
- **`AutogradTape.Reset()` & `AutogradScratchWorkspace`:** Reuses pooled unmanaged slabs across steps (`tape.Reset()`), exposes `AttentionScratchA`/`B`, `RentScratchTensor(...)`, and caches per-engine `GetOrCreateGpuPool<T>(IGpuEngine)` buffers.
- **`MultiHeadAttention(embedDim, numHeads, bias = true, isCausal = false)`:** Projects `Q`, `K`, `V`, and output with full autograd support for self-attention and cross-attention.
- **`LSTM(inputSize, hiddenSize, numLayers = 1, bias = true, batchFirst = true)`:** Multi-layer LSTM (`[i, f, g, o]` gate order) returning `(Output, Hn, Cn)` with full BPTT.
- **`GRU(inputSize, hiddenSize, numLayers = 1, bias = true, batchFirst = true)`:** Multi-layer GRU (`[r, z, n]` gate order) returning `(Output, Hn)` with full BPTT.

```csharp
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

using var cnn = new Sequential(
    new Conv2D(3, 16, kernelSize: 3, padding: 1, seed: 1),
    new BatchNorm2D(16),
    new MaxPool2D(2),
    new DepthwiseConv2D(16, kernelSize: 3, padding: 1, seed: 2),
    new GroupNorm(4, 16)
);
using var img = TensorFloatExtensions.RandomUniform([2, 3, 16, 16], -1f, 1f, seed: 3);
using var features = cnn.Forward(img); // [2, 16, 8, 8]
```

---

## 5. Losses & Optimizers

- **`LossFunctions`:** `MSELoss`, `BinaryCrossEntropy`, `BinaryCrossEntropyWithLogits`, `CrossEntropy`, `CategoricalCrossEntropyLoss`, `BrierScoreLoss`, `ExpectedCalibrationError`.
- **`FusedCrossEntropyLoss`:** Online tiled Log-Sum-Exp cross-entropy (`VocabTileSize = 4096`) for large vocabularies.
- **Optimizers:** `AdamW`, `SGD`, `OptimizerUtilities.ClipGradNorm`, and `OptimizerUtilities.CosineAnnealingLr`.

---

## 6. CPU SIMD & GPU Acceleration (`Glacier.Tensor.Compute`)

Pass a `GpuTarget` (`Auto`, `Cpu`, `Nvidia`, `NvidiaTensorCore`, `Direct3D12`, `Vulkan`, `Amd`, `DualGpu`) to `TensorOps.MatMul` or `GpuAccelerator.AcceleratedMatMul` (supporting `float`, `Half`, `BFloat16`, and `double`). Keep tensors in GPU VRAM across steps using `DeviceResidentTensor<T>` (`Allocate`, `AllocateCuda`, `AllocateHip`, `AllocateVulkan`, `AllocateD3D12`, `CopyTo`, `MatMul`, `DeviceResidentTensorHalfExtensions`, `DeviceResidentTensorBFloat16Extensions`, and `DeviceResidentTensorAttentionExtensions`) backed by unified `Glacier.Gpu v2.0.0` `GpuBuffer<T>`, or run FP64 matrix multiplications with `Fp64GemmMode.Auto` / `Fp64GemmMode.OzakiInt8`.

---

## 7. Serialization: SafeTensors & ONNX (`Glacier.Tensor.Serialization`)

### SafeTensors Checkpointing (`StateDict` & `SafeTensorsSerializer`)

Save and reload full model parameters and running statistics in HuggingFace `.safetensors` format with zero reflection:

```csharp
using Glacier.Tensor.Layers;
using Glacier.Tensor.Serialization;

using var model = new Sequential(new Linear(8, 16, seed: 1), new LayerNorm(16), new Linear(16, 4, seed: 2));
var state = StateDict.FromLayer(model);
state.SetMetadata("model_family", "glacier-mlp");
state.SaveSafeTensors("checkpoint.safetensors");

var reloaded = StateDict.LoadSafeTensors("checkpoint.safetensors");
reloaded.LoadInto(model, strict: true);
```

### ONNX Graph Export (`OnnxGraphExporter`)

Export supported `ILayer` and `Sequential` models directly to binary `.onnx` (IR v8 / Opset 18):

```csharp
using Glacier.Tensor.Layers;
using Glacier.Tensor.Serialization;

using var net = new Sequential(new Conv2D(3, 8, kernelSize: 3, padding: 1), new BatchNorm2D(8), new ReLU(), new MaxPool2D(2));
OnnxGraphExporter.Export(net, [1, 3, 32, 32], "vision_net.onnx", modelName: "vision_net");
```

- **Verified `onnxruntime` round-trip layers:** `Sequential`, `Linear`, `GELU`, `Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D`, `MultiHeadAttention`, `LSTM`, `GRU`, and `LayerNorm` pass `onnx.checker.check_model` and `onnxruntime` (`MaxAbsDiff <= 7.153e-7`).
- **Experimental export paths (not yet validated against `onnxruntime`):** `Conv1D`, `DepthwiseConv2D`, `ConvTranspose2D`, `AvgPool2D`, `BatchNorm1D`, `GroupNorm`, `Embedding`, `LoraLinear`, `SiLU`, and `Sigmoid`.

---

## 8. Polaris, Distributed AllReduce & Diagnostics

- **Polaris Interop (`Glacier.Tensor.Interop.PolarisExtensions`):** Convert between DataFrames and tensors with `df.ToTensor(...)`, `tensor.ToSeries(...)`, and `df.ToTensorView(...)`.
- **Distributed AllReduce (`Glacier.Tensor.Distributed.GlacierDistributedTensorExtensions`):** Run `AllReduceAsync` and `AllReduceClusterAsync` across `Glacier.Compute` ring contexts.
- **Diagnostics (`Glacier.Tensor.Diagnostics.GlacierDiagnostics`):** Configure `ConsoleGlacierLogger`, `DelegateGlacierLogger`, or `NullGlacierLogger`.

---

## 9. Building & Testing

```bash
dotnet build Glacier.Tensor.slnx -c Release
dotnet test tests/Glacier.Tensor.Tests/Glacier.Tensor.Tests.csproj -c Release
```
