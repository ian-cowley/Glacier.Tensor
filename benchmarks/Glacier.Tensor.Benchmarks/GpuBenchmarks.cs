using System;
using System.Diagnostics;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Gpu.Factory;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;

namespace Glacier.Tensor.Benchmarks;

public static class GpuBenchmarks
{
    public static void RunGpuComparison()
    {
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine("================================================================================");
        Console.WriteLine("  NVIDIA RTX 4060 GPU GEMM: SYNCHRONOUS PCIE COPY vs ZERO-COPY RESIDENT         ");
        Console.WriteLine("================================================================================");
        Console.ResetColor();

        if (!GpuAccelerator.HasNvidiaGpu)
        {
            Console.WriteLine("  [SKIP] NVIDIA GPU not detected or CUDA driver unavailable.");
            return;
        }

        int[] sizes = { 1024, 2048 };
        foreach (int size in sizes)
        {
            Console.WriteLine($"\n--- GEMM Size {size} x {size} ---");

            using var aHost = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 1);
            using var bHost = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 2);
            using var cHost = new Tensor<float>(size, size);

            // 1. Host Copied GEMM (Includes HtoD + Kernel + DtoH each invocation)
            // Warmup
            GpuAccelerator.ExecuteNvidiaGemm(aHost, bHost, cHost);

            int iters = 20;
            var swCopied = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                GpuAccelerator.ExecuteNvidiaGemm(aHost, bHost, cHost);
            }
            swCopied.Stop();
            double avgMsCopied = swCopied.Elapsed.TotalMilliseconds / iters;
            double gflopsCopied = (2.0 * size * size * size / (avgMsCopied * 1e6));

            // 2. Device Resident GEMM (Zero PCIe copies during compute loop via DeviceResidentTensor)
            using var aDev = DeviceResidentTensor<float>.FromHost(aHost);
            using var bDev = DeviceResidentTensor<float>.FromHost(bHost);
            using var cDev = DeviceResidentTensor<float>.Allocate(size, size);

            // Warmup
            aDev.MatMul(bDev, cDev);

            var swDev = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                aDev.MatMul(bDev, cDev);
            }
            swDev.Stop();
            using var cHostResult = cDev.ToHost();

            double avgMsDev = swDev.Elapsed.TotalMilliseconds / iters;
            double gflopsDev = (2.0 * size * size * size / (avgMsDev * 1e6));
            double speedup = avgMsCopied / avgMsDev;

            Console.WriteLine($"  [Copied GEMM]          Latency: {avgMsCopied:F3} ms | Throughput: {gflopsCopied:F1} GFLOPS");
            Console.WriteLine($"  [Device-Resident GEMM] Latency: {avgMsDev:F3} ms | Throughput: {gflopsDev:F1} GFLOPS ({gflopsDev / 1000.0:F2} TFLOPS)");
            Console.WriteLine($"  -> Speedup: {speedup:F2}x lower latency bypassing PCIe HtoD/DtoH overhead");
        }
    }

    public static void RunD3D12Benchmark()
    {
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine("\n================================================================================");
        Console.WriteLine("  DIRECT3D 12 COMPUTE GEMM: 64x64 TILING & PERSISTENT GPU HEAP ACCELERATION    ");
        Console.WriteLine("================================================================================");
        Console.ResetColor();

        if (!D3D12GemmKernel.IsSupported)
        {
            Console.WriteLine("  [SKIP] Direct3D 12 compute is not supported on this platform/adapter.");
            return;
        }

        Console.WriteLine($"  Active D3D12 Hardware Adapter: {D3D12GemmKernel.DeviceName}");

        int[] sizes = { 1024, 2048 };
        foreach (int size in sizes)
        {
            using var a = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 1);
            using var b = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 2);
            using var c = new Tensor<float>(size, size);

            // Warmup
            D3D12GemmKernel.Execute(a, b, c);

            int iters = 10;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                D3D12GemmKernel.Execute(a, b, c);
            }
            sw.Stop();

            double avgMs = sw.Elapsed.TotalMilliseconds / iters;
            double gflops = (2.0 * size * size * size / (avgMs * 1e6));
            Console.WriteLine($"  [D3D12 Copied {size}x{size}]   Latency: {avgMs:F3} ms | Throughput: {gflops:F1} GFLOPS ({gflops / 1000.0:F2} TFLOPS)");

            // Resident D3D12 execution
            D3D12GemmKernel.UploadBuffers(a.AsSpan(), b.AsSpan(), size, size, size);
            D3D12GemmKernel.ExecuteResident(size, size, size);

            var swRes = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                D3D12GemmKernel.ExecuteResident(size, size, size);
            }
            swRes.Stop();

            double avgMsRes = swRes.Elapsed.TotalMilliseconds / iters;
            double gflopsRes = (2.0 * size * size * size / (avgMsRes * 1e6));
            double d3dSpeedup = avgMs / avgMsRes;
            Console.WriteLine($"  [D3D12 Resident {size}x{size}] Latency: {avgMsRes:F3} ms | Throughput: {gflopsRes:F1} GFLOPS ({gflopsRes / 1000.0:F2} TFLOPS)");
            Console.WriteLine($"  -> Speedup: {d3dSpeedup:F2}x lower latency bypassing D3D12 staging copies");
        }
    }

    public static void RunVulkanBenchmark()
    {
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine("\n================================================================================");
        Console.WriteLine("  VULKAN 1.3 COMPUTE GEMM BENCHMARK                                               ");
        Console.WriteLine("================================================================================");
        Console.ResetColor();

        if (!VulkanGemmKernel.IsSupported)
        {
            Console.WriteLine("  [SKIP] Vulkan compute is not supported on this platform/adapter.");
            return;
        }

        Console.WriteLine($"  Active Vulkan Hardware Adapter: {VulkanGemmKernel.DeviceName}");

        int[] sizes = { 1024, 2048 };
        foreach (int size in sizes)
        {
            using var a = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 1);
            using var b = TensorFloatExtensions.RandomUniform([size, size], -1f, 1f, seed: 2);
            using var c = new Tensor<float>(size, size);

            VulkanGemmKernel.Execute(a, b, c);

            int iters = 10;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                VulkanGemmKernel.Execute(a, b, c);
            }
            sw.Stop();

            double avgMs = sw.Elapsed.TotalMilliseconds / iters;
            double gflops = (2.0 * size * size * size / (avgMs * 1e6));
            Console.WriteLine($"  [Vulkan Copied {size}x{size}]   Latency: {avgMs:F3} ms | Throughput: {gflops:F1} GFLOPS ({gflops / 1000.0:F2} TFLOPS)");

            VulkanGemmKernel.UploadBuffers(a.AsSpan(), b.AsSpan(), size, size, size);
            VulkanGemmKernel.ExecuteResident(size, size, size);

            var swRes = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                VulkanGemmKernel.ExecuteResident(size, size, size);
            }
            swRes.Stop();

            double avgMsRes = swRes.Elapsed.TotalMilliseconds / iters;
            double gflopsRes = (2.0 * size * size * size / (avgMsRes * 1e6));
            double vkSpeedup = avgMs / avgMsRes;
            Console.WriteLine($"  [Vulkan Resident {size}x{size}] Latency: {avgMsRes:F3} ms | Throughput: {gflopsRes:F1} GFLOPS ({gflopsRes / 1000.0:F2} TFLOPS)");
            Console.WriteLine($"  -> Speedup: {vkSpeedup:F2}x lower latency bypassing Vulkan staging copies");
        }
    }

    public static void RunOzakiFp64Benchmark()
    {
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine("\n================================================================================");
        Console.WriteLine("  IEEE FP64 GEMM: CPU AVX-512 vs NATIVE cuBLAS DGEMM vs OZAKI-II INT8-CRT       ");
        Console.WriteLine("================================================================================");
        Console.ResetColor();

        bool gpuOk = GpuAccelerator.IsOzakiFp64Supported;
        Console.WriteLine($"  Ozaki-II INT8-CRT Supported: {gpuOk}");

        int[] sizes = { 512, 1024, 2048, 4096 };
        foreach (int size in sizes)
        {
            var rng = new Random(100 + size);
            using var aHost = new Tensor<double>(size, size);
            using var bHost = new Tensor<double>(size, size);
            using var cCpu = new Tensor<double>(size, size);
            using var cCopied = new Tensor<double>(size, size);

            var sa = aHost.AsSpan();
            var sb = bHost.AsSpan();
            for (int i = 0; i < sa.Length; i++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                sa[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
                double u3 = 1.0 - rng.NextDouble();
                double u4 = 1.0 - rng.NextDouble();
                sb[i] = Math.Sqrt(-2.0 * Math.Log(u3)) * Math.Sin(2.0 * Math.PI * u4);
            }

            double flops = 2.0 * size * size * size;

            // 1. CPU AVX-512 cache-blocked DGEMM
            DoubleGemmKernels.MatMul(aHost, bHost, cCpu);
            int cpuReps = size >= 4096 ? 1 : (size >= 2048 ? 3 : 8);
            var swCpu = Stopwatch.StartNew();
            for (int i = 0; i < cpuReps; i++)
            {
                DoubleGemmKernels.MatMul(aHost, bHost, cCpu);
            }
            swCpu.Stop();
            double cpuMs = swCpu.Elapsed.TotalMilliseconds / cpuReps;
            double cpuGflops = flops / (cpuMs * 1e6);

            if (!gpuOk)
            {
                Console.WriteLine($"  N={size,4} | CPU AVX-512: {cpuMs,7:F2} ms ({cpuGflops,6:F1} GFLOPS) | [GPU SKIP]");
                continue;
            }

            using var aDev = DeviceResidentTensor<double>.FromHost(aHost);
            using var bDev = DeviceResidentTensor<double>.FromHost(bHost);
            using var cNativeDev = DeviceResidentTensor<double>.Allocate(size, size);
            using var cOzakiDev = DeviceResidentTensor<double>.Allocate(size, size);

            // 2. Native cuBLAS DGEMM (Resident & Copied)
            aDev.MatMul(bDev, cNativeDev, mode: Fp64GemmMode.NativeFp64);
            int nativeReps = size >= 4096 ? 3 : (size >= 2048 ? 8 : 20);
            var swNative = Stopwatch.StartNew();
            for (int i = 0; i < nativeReps; i++)
            {
                aDev.MatMul(bDev, cNativeDev, mode: Fp64GemmMode.NativeFp64);
            }
            swNative.Stop();
            double nativeMs = swNative.Elapsed.TotalMilliseconds / nativeReps;
            double nativeGflops = flops / (nativeMs * 1e6);

            GpuAccelerator.ExecuteNvidiaDoubleGemm(aHost, bHost, cCopied, mode: Fp64GemmMode.NativeFp64);
            int copyReps = size >= 4096 ? 3 : 8;
            var swNativeCopy = Stopwatch.StartNew();
            for (int i = 0; i < copyReps; i++)
            {
                GpuAccelerator.ExecuteNvidiaDoubleGemm(aHost, bHost, cCopied, mode: Fp64GemmMode.NativeFp64);
            }
            swNativeCopy.Stop();
            double nativeCopyMs = swNativeCopy.Elapsed.TotalMilliseconds / copyReps;

            // 3. Ozaki-II INT8-CRT (Resident & Copied)
            aDev.MatMul(bDev, cOzakiDev, mode: Fp64GemmMode.OzakiInt8);
            int ozReps = size >= 4096 ? 5 : (size >= 2048 ? 15 : 25);
            var swOz = Stopwatch.StartNew();
            for (int i = 0; i < ozReps; i++)
            {
                aDev.MatMul(bDev, cOzakiDev, mode: Fp64GemmMode.OzakiInt8);
            }
            swOz.Stop();
            double ozMs = swOz.Elapsed.TotalMilliseconds / ozReps;
            double ozGflops = flops / (ozMs * 1e6);

            GpuAccelerator.ExecuteNvidiaDoubleGemm(aHost, bHost, cCopied, mode: Fp64GemmMode.OzakiInt8);
            var swOzCopy = Stopwatch.StartNew();
            for (int i = 0; i < copyReps; i++)
            {
                GpuAccelerator.ExecuteNvidiaDoubleGemm(aHost, bHost, cCopied, mode: Fp64GemmMode.OzakiInt8);
            }
            swOzCopy.Stop();
            double ozCopyMs = swOzCopy.Elapsed.TotalMilliseconds / copyReps;

            // Accuracy check vs CPU reference
            using var cOzHost = cOzakiDev.ToHost();
            var soz = cOzHost.AsSpan();
            var scpu = cCpu.AsSpan();
            double diffSq = 0.0, refSq = 0.0;
            for (int i = 0; i < soz.Length; i++)
            {
                double d = soz[i] - scpu[i];
                diffSq += d * d;
                refSq += scpu[i] * scpu[i];
            }
            double frobRel = refSq > 0.0 ? Math.Sqrt(diffSq / refSq) : Math.Sqrt(diffSq);

            Console.WriteLine(
                $"  N={size,4} | CPU: {cpuMs,7:F2} ms ({cpuGflops,6:F1} GF) | " +
                $"Native DGEMM: {nativeMs,6:F2} ms ({nativeGflops,5:F1} GF, Copy {nativeCopyMs,6:F2} ms) | " +
                $"Ozaki INT8: {ozMs,6:F2} ms ({ozGflops,6:F1} GF, {nativeMs / ozMs:F1}x vs DGEMM, {cpuMs / ozMs:F1}x vs CPU, Copy {ozCopyMs,6:F2} ms) | frobRel={frobRel:E2}");
        }
    }

    public static void RunV2Benchmarks()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("\n================================================================================");
        Console.WriteLine("  GLACIER.TENSOR v2.0.0: MULTI-BACKEND RESIDENT, FP16/BF16, FLASHATTENTION, CKPT");
        Console.WriteLine("================================================================================");
        Console.ResetColor();

        const int gemmSize = 1024;
        double gemmFlops = 2.0 * gemmSize * gemmSize * gemmSize;
        using var aHost = TensorFloatExtensions.RandomUniform([gemmSize, gemmSize], -1f, 1f, seed: 41);
        using var bHost = TensorFloatExtensions.RandomUniform([gemmSize, gemmSize], -1f, 1f, seed: 42);
        using var aHalf = aHost.ToHalf();
        using var bHalf = bHost.ToHalf();
        using var aBf = aHost.ToBFloat16();
        using var bBf = bHost.ToBFloat16();

        Console.WriteLine($"\n--- 1. Multi-Backend Resident Float32 GEMM ({gemmSize}x{gemmSize}) ---");
        if (GpuEngineFactory.TryCreateNvidiaEngine() is { } cudaEng)
        {
            using (cudaEng) MeasureResidentFloatGemm("CUDA (RTX 4060)", cudaEng, aHost, bHost, gemmFlops);
        }
        if (HipDriver.IsAvailable())
        {
            using var hipEng = new AmdRdnaEngine();
            hipEng.Initialize();
            MeasureResidentFloatGemm($"AMD HIP ({hipEng.DeviceInfo.DeviceName})", hipEng, aHost, bHost, gemmFlops);
        }
        if (GpuEngineFactory.TryCreateVulkanEngine() is { } vkEng)
        {
            using (vkEng) MeasureResidentFloatGemm($"Vulkan ({vkEng.DeviceInfo.DeviceName})", vkEng, aHost, bHost, gemmFlops);
        }
        if (OperatingSystem.IsWindows() && D3D12GemmKernel.IsSupported && GpuEngineFactory.TryCreateD3D12Engine() is { } d3dEng)
        {
            using (d3dEng) MeasureResidentFloatGemm($"D3D12 ({d3dEng.DeviceInfo.DeviceName})", d3dEng, aHost, bHost, gemmFlops);
        }

        Console.WriteLine($"\n--- 2. Native Mixed-Precision Resident GEMM ({gemmSize}x{gemmSize}) ---");
        if (GpuAccelerator.HasNvidiaGpu)
        {
            MeasureMixedResidentGemm("CUDA FP16 -> FP16", aHalf, bHalf, isCuda: true, isHalf: true, gemmFlops);
            MeasureMixedResidentGemm("CUDA BF16 -> BF16", aBf, bBf, isCuda: true, isHalf: false, gemmFlops);
        }
        if (HipDriver.IsAvailable())
        {
            MeasureMixedResidentGemm("AMD HIP FP16 -> FP16", aHalf, bHalf, isCuda: false, isHalf: true, gemmFlops);
            MeasureMixedResidentGemm("AMD HIP BF16 -> BF16", aBf, bBf, isCuda: false, isHalf: false, gemmFlops);
        }

        Console.WriteLine("\n--- 3. Fused FlashAttention-Style Scaled Dot-Product Attention ([2, 8, 512, 64], causal) ---");
        using var q = TensorFloatExtensions.RandomUniform([2, 8, 512, 64], -0.5f, 0.5f, seed: 51);
        using var k = TensorFloatExtensions.RandomUniform([2, 8, 512, 64], -0.5f, 0.5f, seed: 52);
        using var v = TensorFloatExtensions.RandomUniform([2, 8, 512, 64], -0.5f, 0.5f, seed: 53);
        using var oCpu = new Tensor<float>(2, 8, 512, 64);

        FlashAttentionKernels.Forward(q, k, v, oCpu, isCausal: true, target: GpuTarget.Cpu);
        var swAttn = Stopwatch.StartNew();
        const int attnCpuIters = 5;
        for (int i = 0; i < attnCpuIters; i++)
        {
            FlashAttentionKernels.Forward(q, k, v, oCpu, isCausal: true, target: GpuTarget.Cpu);
        }
        swAttn.Stop();
        Console.WriteLine($"  CPU SIMD Tiled Online-Softmax : {swAttn.Elapsed.TotalMilliseconds / attnCpuIters,7:F2} ms");

        if (GpuAccelerator.HasNvidiaGpu)
        {
            using var dq = DeviceResidentTensor<float>.AllocateCuda(q.Shape.AsSpan());
            using var dk = DeviceResidentTensor<float>.AllocateCuda(k.Shape.AsSpan());
            using var dv = DeviceResidentTensor<float>.AllocateCuda(v.Shape.AsSpan());
            using var dOut = DeviceResidentTensor<float>.AllocateCuda(q.Shape.AsSpan());
            dq.CopyFrom(q);
            dk.CopyFrom(k);
            dv.CopyFrom(v);
            dq.ScaledDotProductAttention(dk, dv, isCausal: true, destination: dOut);
            dOut.Synchronize();

            swAttn.Restart();
            const int gpuIters = 25;
            for (int i = 0; i < gpuIters; i++)
            {
                dq.ScaledDotProductAttention(dk, dv, isCausal: true, destination: dOut);
            }
            dOut.Synchronize();
            swAttn.Stop();
            Console.WriteLine($"  CUDA Resident FlashAttention  : {swAttn.Elapsed.TotalMilliseconds / gpuIters,7:F3} ms");
        }

        if (HipDriver.IsAvailable())
        {
            using var dq = DeviceResidentTensor<float>.AllocateHip(q.Shape.AsSpan());
            using var dk = DeviceResidentTensor<float>.AllocateHip(k.Shape.AsSpan());
            using var dv = DeviceResidentTensor<float>.AllocateHip(v.Shape.AsSpan());
            using var dOut = DeviceResidentTensor<float>.AllocateHip(q.Shape.AsSpan());
            dq.CopyFrom(q);
            dk.CopyFrom(k);
            dv.CopyFrom(v);
            dq.ScaledDotProductAttention(dk, dv, isCausal: true, destination: dOut);
            dOut.Synchronize();

            swAttn.Restart();
            const int gpuIters = 25;
            for (int i = 0; i < gpuIters; i++)
            {
                dq.ScaledDotProductAttention(dk, dv, isCausal: true, destination: dOut);
            }
            dOut.Synchronize();
            swAttn.Stop();
            Console.WriteLine($"  AMD HIP Resident FlashAttn    : {swAttn.Elapsed.TotalMilliseconds / gpuIters,7:F3} ms");
        }

        Console.WriteLine("\n--- 4. AutogradTape.Reset() & CheckpointScope Step Benchmark (64x128->256->16, 50 steps) ---");
        using var xMlp = TensorFloatExtensions.RandomUniform([64, 128], -1f, 1f, seed: 61);
        using var targetMlp = Tensor<float>.Zeros(64, 16);
        for (int i = 0; i < 64; i++) targetMlp[i, i % 16] = 1.0f;
        using var l1 = new Linear(128, 256, seed: 62);
        using var norm = new LayerNorm(256);
        using var l2 = new Linear(256, 16, seed: 63);
        using var seq = new Sequential(l1, norm, new GELU(), l2);
        var modelParams = new[] { l1.Weight, l1.Bias, norm.Gamma, norm.Beta, l2.Weight, l2.Bias };
        using var opt = new AdamW(modelParams, lr: 1e-3f);
        using var reusableTape = new AutogradTape();

        for (int w = 0; w < 3; w++)
        {
            opt.ZeroGrad();
            reusableTape.Reset();
            using var h = CheckpointScope.Run(seq, xMlp);
            var (_, lt) = LossFunctions.CrossEntropy(h, targetMlp);
            using (lt) reusableTape.Backward(lt);
            opt.Step();
        }

        long bwdAlloc = 0;
        var swStep = Stopwatch.StartNew();
        const int ckptSteps = 50;
        for (int s = 0; s < ckptSteps; s++)
        {
            opt.ZeroGrad();
            reusableTape.Reset();
            using var h = CheckpointScope.Run(seq, xMlp);
            var (_, lt) = LossFunctions.CrossEntropy(h, targetMlp);
            using (lt)
            {
                long a0 = GC.GetAllocatedBytesForCurrentThread();
                reusableTape.Backward(lt);
                bwdAlloc += GC.GetAllocatedBytesForCurrentThread() - a0;
            }
            opt.Step();
        }
        swStep.Stop();
        Console.WriteLine($"  Checkpoint + Tape.Reset (50 steps): {swStep.Elapsed.TotalMilliseconds / ckptSteps:F3} ms/step | Backward Alloc: {bwdAlloc / ckptSteps} B/step");
    }

    private static void MeasureResidentFloatGemm(string label, IGpuEngine engine, Tensor<float> aHost, Tensor<float> bHost, double flops)
    {
        using var aDev = DeviceResidentTensor<float>.FromHost(aHost, engine);
        using var bDev = DeviceResidentTensor<float>.FromHost(bHost, engine);
        using var cDev = DeviceResidentTensor<float>.Allocate(engine, aHost.Shape[0], bHost.Shape[1]);
        aDev.MatMul(bDev, cDev);
        cDev.Synchronize();

        const int iters = 15;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            aDev.MatMul(bDev, cDev);
        }
        cDev.Synchronize();
        sw.Stop();
        double ms = sw.Elapsed.TotalMilliseconds / iters;
        double gflops = flops / (ms * 1e6);
        Console.WriteLine($"  {label,-40}: {ms,7:F3} ms | {gflops,8:F1} GFLOPS");
    }

    private static void MeasureMixedResidentGemm<T>(string label, Tensor<T> aHost, Tensor<T> bHost, bool isCuda, bool isHalf, double flops) where T : unmanaged
    {
        if (typeof(T) == typeof(Half))
        {
            var ah = (Tensor<Half>)(object)aHost;
            var bh = (Tensor<Half>)(object)bHost;
            using var aDev = isCuda ? DeviceResidentTensor<Half>.AllocateCuda(ah.Shape.AsSpan()) : DeviceResidentTensor<Half>.AllocateHip(ah.Shape.AsSpan());
            using var bDev = isCuda ? DeviceResidentTensor<Half>.AllocateCuda(bh.Shape.AsSpan()) : DeviceResidentTensor<Half>.AllocateHip(bh.Shape.AsSpan());
            using var cDev = isCuda ? DeviceResidentTensor<Half>.AllocateCuda(ah.Shape[0], bh.Shape[1]) : DeviceResidentTensor<Half>.AllocateHip(ah.Shape[0], bh.Shape[1]);
            aDev.CopyFrom(ah);
            bDev.CopyFrom(bh);
            aDev.MatMul(bDev, cDev);
            cDev.Synchronize();

            const int iters = 20;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) aDev.MatMul(bDev, cDev);
            cDev.Synchronize();
            sw.Stop();
            double ms = sw.Elapsed.TotalMilliseconds / iters;
            Console.WriteLine($"  {label,-40}: {ms,7:F3} ms | {flops / (ms * 1e6),8:F1} GFLOPS");
        }
        else if (typeof(T) == typeof(BFloat16))
        {
            var ab = (Tensor<BFloat16>)(object)aHost;
            var bb = (Tensor<BFloat16>)(object)bHost;
            using var aDev = isCuda ? DeviceResidentTensor<BFloat16>.AllocateCuda(ab.Shape.AsSpan()) : DeviceResidentTensor<BFloat16>.AllocateHip(ab.Shape.AsSpan());
            using var bDev = isCuda ? DeviceResidentTensor<BFloat16>.AllocateCuda(bb.Shape.AsSpan()) : DeviceResidentTensor<BFloat16>.AllocateHip(bb.Shape.AsSpan());
            using var cDev = isCuda ? DeviceResidentTensor<BFloat16>.AllocateCuda(ab.Shape[0], bb.Shape[1]) : DeviceResidentTensor<BFloat16>.AllocateHip(ab.Shape[0], bb.Shape[1]);
            aDev.CopyFrom(ab);
            bDev.CopyFrom(bb);
            aDev.MatMul(bDev, cDev);
            cDev.Synchronize();

            const int iters = 20;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++) aDev.MatMul(bDev, cDev);
            cDev.Synchronize();
            sw.Stop();
            double ms = sw.Elapsed.TotalMilliseconds / iters;
            Console.WriteLine($"  {label,-40}: {ms,7:F3} ms | {flops / (ms * 1e6),8:F1} GFLOPS");
        }
        _ = isHalf;
    }
}
