using System;
using System.Collections.Generic;
using System.Diagnostics;
using BenchmarkDotNet.Running;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Benchmarks;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;

Console.WriteLine("Glacier.Tensor Benchmarks Runner");
Console.WriteLine("================================");

if (args.Length > 0 && args[0].Equals("--bdn", StringComparison.OrdinalIgnoreCase))
{
    BenchmarkSwitcher.FromAssembly(typeof(GemmBenchmarks).Assembly).Run(args[1..]);
}
else if (args.Length > 0 && (args[0].StartsWith("--job", StringComparison.OrdinalIgnoreCase) || args[0].StartsWith("--filter", StringComparison.OrdinalIgnoreCase)))
{
    BenchmarkSwitcher.FromAssembly(typeof(GemmBenchmarks).Assembly).Run(args);
}
else if (args.Length > 0 && args[0].Equals("--fp64", StringComparison.OrdinalIgnoreCase))
{
    GpuBenchmarks.RunOzakiFp64Benchmark();
}
else if (args.Length > 0 && args[0].Equals("--v2", StringComparison.OrdinalIgnoreCase))
{
    GpuBenchmarks.RunV2Benchmarks();
}
else
{
    Console.WriteLine("Running high-precision GEMM microbenchmarks...\n");

    int[] sizes = { 256, 512, 1024, 2048 };
    foreach (int size in sizes)
    {
        using var a = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 1);
        using var b = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 2);
        using var c = new Tensor<float>(size, size);

        // Warmup
        GemmKernels.MatMul(a, b, c);

        int iters = size >= 2048 ? 3 : (size >= 1024 ? 5 : 20);
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            GemmKernels.MatMul(a, b, c);
        }
        sw.Stop();

        double avgMs = sw.Elapsed.TotalMilliseconds / iters;
        double gflops = (2.0 * size * size * size / (avgMs * 1e6));
        Console.WriteLine($"[CPU GEMM {size} x {size}] Average: {avgMs:F2} ms | Throughput: {gflops:F2} GFLOPS");
    }

    Console.WriteLine("\nRunning AutogradTape + Sequential + AdamW step benchmark...");
    RunAutogradTrainingBenchmark();

    Console.WriteLine("\nRunning SiLU, Dropout, BCEWithLogits, and OptimizerUtilities benchmarks...");
    RunSiLUDropoutBceAndOptimizerBenchmark();

    Console.WriteLine("\nAll CPU GEMM & Autograd microbenchmarks finished.\n");
    LoraBenchmarks.RunQwenComparison();
    GpuBenchmarks.RunGpuComparison();
    GpuBenchmarks.RunOzakiFp64Benchmark();
    GpuBenchmarks.RunD3D12Benchmark();
    GpuBenchmarks.RunVulkanBenchmark();
    GpuBenchmarks.RunV2Benchmarks();
}

static void RunAutogradTrainingBenchmark()
{
    const int batch = 64;
    const int inFeat = 128;
    const int hidden = 256;
    const int classes = 16;

    using var l1 = new Linear(inFeat, hidden, seed: 1);
    using var norm = new LayerNorm(hidden);
    using var l2 = new Linear(hidden, classes, seed: 2);
    var parameters = new List<Tensor<float>> { l1.Weight, l1.Bias, norm.Gamma, norm.Beta, l2.Weight, l2.Bias };
    using var optimizer = new AdamW(parameters, lr: 1e-3f);
    using var x = TensorFloatExtensions.RandomUniform([batch, inFeat], -1f, 1f, seed: 7);
    using var targets = Tensor<float>.Zeros(batch, classes);
    for (int i = 0; i < batch; i++) targets[i, i % classes] = 1.0f;

    // Warmup
    for (int w = 0; w < 5; w++)
    {
        optimizer.ZeroGrad();
        using var tape = new AutogradTape();
        foreach (var p in parameters) tape.Watch(p);
        using var h1 = l1.Forward(x);
        using var n1 = norm.Forward(h1);
        using var act = TensorOps.GELU(n1);
        using var logits = l2.Forward(act);
        var (_, lossT) = LossFunctions.CrossEntropy(logits, targets);
        using var _loss = lossT;
        tape.Backward(lossT);
        optimizer.Step();
    }

    const int steps = 50;
    long totalBackwardAlloc = 0;
    var sw = Stopwatch.StartNew();
    for (int s = 0; s < steps; s++)
    {
        optimizer.ZeroGrad();
        using var tape = new AutogradTape();
        foreach (var p in parameters) tape.Watch(p);
        using var h1 = l1.Forward(x);
        using var n1 = norm.Forward(h1);
        using var act = TensorOps.GELU(n1);
        using var logits = l2.Forward(act);
        var (_, lossT) = LossFunctions.CrossEntropy(logits, targets);
        using var _loss = lossT;
        long beforeBwd = GC.GetAllocatedBytesForCurrentThread();
        tape.Backward(lossT);
        totalBackwardAlloc += GC.GetAllocatedBytesForCurrentThread() - beforeBwd;
        optimizer.Step();
    }
    sw.Stop();
    Console.WriteLine($"[Autograd MLP 64x128->256->16 (50 steps)] Avg Step: {sw.Elapsed.TotalMilliseconds / steps:F3} ms | Backward Managed Alloc: {totalBackwardAlloc} B total ({totalBackwardAlloc / steps} B/step)");
}

static void RunSiLUDropoutBceAndOptimizerBenchmark()
{
    const int rows = 1024;
    const int cols = 1024;
    const int elems = rows * cols;
    const int iters = 20;

    using var x = TensorFloatExtensions.RandomUniform([rows, cols], -4f, 4f, seed: 42);
    using var targets = Tensor<float>.Zeros(rows, cols);
    var tSpan = targets.AsSpan();
    for (int i = 0; i < elems; i++) tSpan[i] = (i & 1) == 0 ? 1.0f : 0.0f;

    // 1. SiLU forward + backward
    for (int w = 0; w < 3; w++)
    {
        x.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(x);
        using var y = TensorOps.SiLU(x);
        tape.Backward(y);
    }

    long siluAllocBefore = GC.GetAllocatedBytesForCurrentThread();
    var sw = Stopwatch.StartNew();
    float siluCheck = 0f;
    for (int i = 0; i < iters; i++)
    {
        x.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(x);
        using var y = TensorOps.SiLU(x);
        siluCheck += y.AsSpan()[0];
        tape.Backward(y);
    }
    sw.Stop();
    long siluAlloc = (GC.GetAllocatedBytesForCurrentThread() - siluAllocBefore) / iters;
    double siluMs = sw.Elapsed.TotalMilliseconds / iters;
    Console.WriteLine($"[SiLU Fwd+Bwd 1024x1024] Avg: {siluMs:F3} ms | Throughput: {elems / (siluMs / 1000.0):N0} elems/s | Alloc: {siluAlloc} B/iter | grad[0]={x.Grad!.AsSpan()[0]:F4} (check={siluCheck:F2})");

    // 2. Dropout forward + backward (p=0.25)
    var rng = new Random(7);
    for (int w = 0; w < 3; w++)
    {
        x.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(x);
        using var y = TensorOps.Dropout(x, dropProbability: 0.25f, training: true, rng: rng);
        tape.Backward(y);
    }

    long dropAllocBefore = GC.GetAllocatedBytesForCurrentThread();
    sw.Restart();
    double dropZeroFrac = 0.0;
    for (int i = 0; i < iters; i++)
    {
        x.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(x);
        using var y = TensorOps.Dropout(x, dropProbability: 0.25f, training: true, rng: rng);
        if (i == 0)
        {
            var ys = y.AsSpan();
            int zeros = 0;
            for (int k = 0; k < ys.Length; k++) if (ys[k] == 0f) zeros++;
            dropZeroFrac = 100.0 * zeros / ys.Length;
        }
        tape.Backward(y);
    }
    sw.Stop();
    long dropAlloc = (GC.GetAllocatedBytesForCurrentThread() - dropAllocBefore) / iters;
    double dropMs = sw.Elapsed.TotalMilliseconds / iters;
    Console.WriteLine($"[Dropout(p=0.25) Fwd+Bwd 1024x1024] Avg: {dropMs:F3} ms | Throughput: {elems / (dropMs / 1000.0):N0} elems/s | Alloc: {dropAlloc} B/iter | dropped={dropZeroFrac:F2}%");

    // 3. BinaryCrossEntropyWithLogits forward + backward
    for (int w = 0; w < 3; w++)
    {
        x.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(x);
        var (_, lt) = LossFunctions.BinaryCrossEntropyWithLogits(x, targets);
        using (lt) tape.Backward(lt);
    }

    long bceAllocBefore = GC.GetAllocatedBytesForCurrentThread();
    sw.Restart();
    float lastLoss = 0f;
    for (int i = 0; i < iters; i++)
    {
        x.Grad?.Fill(0f);
        using var tape = new AutogradTape();
        tape.Watch(x);
        var (lv, lt) = LossFunctions.BinaryCrossEntropyWithLogits(x, targets);
        lastLoss = lv;
        using (lt) tape.Backward(lt);
    }
    sw.Stop();
    long bceAlloc = (GC.GetAllocatedBytesForCurrentThread() - bceAllocBefore) / iters;
    double bceMs = sw.Elapsed.TotalMilliseconds / iters;
    Console.WriteLine($"[BCEWithLogits Fwd+Bwd 1024x1024] Avg: {bceMs:F3} ms | Throughput: {elems / (bceMs / 1000.0):N0} elems/s | Alloc: {bceAlloc} B/iter | loss={lastLoss:F4}");

    // 4. OptimizerUtilities.ClipGradNorm + CosineAnnealingLr (4 tensors = 1,048,576 params)
    using var p1 = TensorFloatExtensions.RandomUniform([512, 512], -1f, 1f, seed: 10);
    using var p2 = TensorFloatExtensions.RandomUniform([512, 512], -1f, 1f, seed: 11);
    using var p3 = TensorFloatExtensions.RandomUniform([512, 512], -1f, 1f, seed: 12);
    using var p4 = TensorFloatExtensions.RandomUniform([512, 512], -1f, 1f, seed: 13);
    p1.Grad = TensorFloatExtensions.RandomUniform([512, 512], -2f, 2f, seed: 20);
    p2.Grad = TensorFloatExtensions.RandomUniform([512, 512], -2f, 2f, seed: 21);
    p3.Grad = TensorFloatExtensions.RandomUniform([512, 512], -2f, 2f, seed: 22);
    p4.Grad = TensorFloatExtensions.RandomUniform([512, 512], -2f, 2f, seed: 23);
    var paramGroup = new[] { p1, p2, p3, p4 };

    for (int w = 0; w < 5; w++)
    {
        _ = OptimizerUtilities.ClipGradNorm(paramGroup, maxNorm: 10000f);
        _ = OptimizerUtilities.CosineAnnealingLr(0.003f, w, 100, minLr: 1e-5f);
    }

    const int optIters = 50;
    long optAllocBefore = GC.GetAllocatedBytesForCurrentThread();
    sw.Restart();
    float normAcc = 0f;
    float lrAcc = 0f;
    for (int i = 0; i < optIters; i++)
    {
        p1.Grad!.AsSpan().Fill(2.0f);
        normAcc += OptimizerUtilities.ClipGradNorm(paramGroup, maxNorm: 10.0f);
        lrAcc += OptimizerUtilities.CosineAnnealingLr(0.003f, i, optIters, minLr: 1e-5f);
    }
    sw.Stop();
    long optAlloc = (GC.GetAllocatedBytesForCurrentThread() - optAllocBefore) / optIters;
    double optMs = sw.Elapsed.TotalMilliseconds / optIters;
    Console.WriteLine($"[OptimizerUtilities Step (1,048,576 params)] Avg: {optMs:F3} ms | Throughput: {elems / (optMs / 1000.0):N0} params/s | Alloc: {optAlloc} B/step | check=({normAcc:F1}, {lrAcc:F4})");
}

