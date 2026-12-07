using System;
using System.Diagnostics;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;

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
}
