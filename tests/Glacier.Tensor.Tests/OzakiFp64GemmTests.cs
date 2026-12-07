using System;
using Glacier.Gpu.Drivers;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Xunit;

namespace Glacier.Tensor.Tests;

public class OzakiFp64GemmTests
{
    private static Tensor<double> CreateRandomDoubleTensor(int rows, int cols, int seed, double scale = 1.0)
    {
        var rng = new Random(seed);
        var t = new Tensor<double>(rows, cols);
        var span = t.AsSpan();
        for (int i = 0; i < span.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            span[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2) * scale;
        }
        return t;
    }

    private static Tensor<double> NaiveDoubleMatMul(Tensor<double> a, Tensor<double> b, bool transA, bool transB)
    {
        int m = transA ? a.Shape[1] : a.Shape[0];
        int k = transA ? a.Shape[0] : a.Shape[1];
        int n = transB ? b.Shape[0] : b.Shape[1];
        var c = new Tensor<double>(m, n);
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    double va = transA ? a[kk, i] : a[i, kk];
                    double vb = transB ? b[j, kk] : b[kk, j];
                    sum = Math.FusedMultiplyAdd(va, vb, sum);
                }
                c[i, j] = sum;
            }
        }
        return c;
    }

    private static double ComputeFrobeniusRelError(Tensor<double> actual, Tensor<double> expected)
    {
        double diffSq = 0.0;
        double refSq = 0.0;
        var a = actual.AsSpan();
        var e = expected.AsSpan();
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - e[i];
            diffSq += d * d;
            refSq += e[i] * e[i];
        }
        return refSq > 0.0 ? Math.Sqrt(diffSq / refSq) : Math.Sqrt(diffSq);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void DoubleGemmKernels_AllTransposesAndRectShapes_MatchNaiveReference(bool transA, bool transB)
    {
        const int M = 137, K = 193, N = 251;
        using var a = CreateRandomDoubleTensor(transA ? K : M, transA ? M : K, seed: 11);
        using var b = CreateRandomDoubleTensor(transB ? N : K, transB ? K : N, seed: 22);
        using var actual = new Tensor<double>(M, N);
        using var expected = NaiveDoubleMatMul(a, b, transA, transB);

        DoubleGemmKernels.MatMul(a, b, actual, transA, transB);

        double rel = ComputeFrobeniusRelError(actual, expected);
        Assert.True(rel < 1e-13, $"DoubleGemmKernels ({transA},{transB}) frobRel={rel:E3}");
    }

    [Fact]
    public void DoubleGemmKernels_NonContiguousStridedViews_ProduceExactResult()
    {
        using var aFull = CreateRandomDoubleTensor(64, 64, seed: 31);
        using var bFull = CreateRandomDoubleTensor(64, 64, seed: 32);
        using var aRow = aFull.Slice(0, 4, 32);
        using var aView = aRow.Slice(1, 2, 40); // [32, 40]
        using var bRow = bFull.Slice(0, 1, 40);
        using var bView = bRow.Slice(1, 5, 24); // [40, 24]
        using var actual = new Tensor<double>(32, 24);
        using var expected = NaiveDoubleMatMul(aView, bView, false, false);

        GpuAccelerator.AcceleratedMatMul(aView, bView, actual, Fp64GemmMode.CpuSimd);

        double rel = ComputeFrobeniusRelError(actual, expected);
        Assert.True(rel < 1e-14, $"Strided view double GEMM frobRel={rel:E3}");
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void OzakiFp64Gemm_RectAllTransposes_MatchesCpuReferenceToMachinePrecision(bool transA, bool transB)
    {
        if (!GpuAccelerator.IsOzakiFp64Supported)
        {
            return;
        }

        const int M = 137, K = 193, N = 251;
        using var a = CreateRandomDoubleTensor(transA ? K : M, transA ? M : K, seed: 101);
        using var b = CreateRandomDoubleTensor(transB ? N : K, transB ? K : N, seed: 202);
        using var actual = new Tensor<double>(M, N);
        using var expected = new Tensor<double>(M, N);

        DoubleGemmKernels.MatMul(a, b, expected, transA, transB);
        bool ok = GpuAccelerator.ExecuteNvidiaDoubleGemm(a, b, actual, transA, transB, Fp64GemmMode.OzakiInt8);
        Assert.True(ok);

        double rel = ComputeFrobeniusRelError(actual, expected);
        Assert.True(rel < 1e-14, $"Ozaki ({transA},{transB}) frobRel={rel:E3}");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void OzakiFp64Gemm_WideRangeExtremeScalesAndZeroRows_SucceedWithoutOverflow()
    {
        if (!GpuAccelerator.IsOzakiFp64Supported)
        {
            return;
        }

        const int M = 128, K = 160, N = 144;
        var rng = new Random(77);
        using var a = new Tensor<double>(M, K);
        using var b = new Tensor<double>(K, N);
        for (int i = 0; i < M; i++)
        {
            for (int k = 0; k < K; k++)
            {
                a[i, k] = (i == 0 || i == 77) ? 0.0 : (rng.NextDouble() - 0.5) * 1e150;
            }
        }
        for (int k = 0; k < K; k++)
        {
            for (int j = 0; j < N; j++)
            {
                b[k, j] = j == 13 ? 0.0 : (rng.NextDouble() * 2.0 - 1.0) * 1e-150 * Math.Pow(10.0, rng.NextDouble() * 6.0 - 3.0);
            }
        }

        using var actual = new Tensor<double>(M, N);
        using var expected = new Tensor<double>(M, N);
        DoubleGemmKernels.MatMul(a, b, expected);
        Assert.True(GpuAccelerator.ExecuteNvidiaDoubleGemm(a, b, actual, mode: Fp64GemmMode.OzakiInt8));

        for (int j = 0; j < N; j++)
        {
            Assert.Equal(0.0, actual[0, j]);
            Assert.Equal(0.0, actual[77, j]);
        }
        for (int i = 0; i < M; i++)
        {
            Assert.Equal(0.0, actual[i, 13]);
        }

        double rel = ComputeFrobeniusRelError(actual, expected);
        Assert.True(rel < 1e-14, $"Extreme scale Ozaki frobRel={rel:E3}");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void DeviceResidentDoubleMatMul_OzakiMatchesNativeCublasDgemm()
    {
        if (!GpuAccelerator.IsOzakiFp64Supported)
        {
            return;
        }

        const int N = 1024;
        using var aHost = CreateRandomDoubleTensor(N, N, seed: 501);
        using var bHost = CreateRandomDoubleTensor(N, N, seed: 502);
        using var aDev = DeviceResidentTensor<double>.FromHost(aHost);
        using var bDev = DeviceResidentTensor<double>.FromHost(bHost);
        using var cOzakiDev = DeviceResidentTensor<double>.Allocate(N, N);
        using var cNativeDev = DeviceResidentTensor<double>.Allocate(N, N);

        aDev.MatMul(bDev, cOzakiDev, mode: Fp64GemmMode.OzakiInt8);
        aDev.MatMul(bDev, cNativeDev, mode: Fp64GemmMode.NativeFp64);

        using var cOzaki = cOzakiDev.ToHost();
        using var cNative = cNativeDev.ToHost();
        double rel = ComputeFrobeniusRelError(cOzaki, cNative);
        Assert.True(rel < 1e-14, $"Resident Ozaki vs cuBLAS DGEMM frobRel={rel:E3}");
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void OzakiFp64Gemm_ForcedTiledMNAndKChunkAccumulation_MatchesCpuReference(bool transA, bool transB)
    {
        if (!GpuAccelerator.IsOzakiFp64Supported)
        {
            return;
        }

        const int M = 137, K = 193, N = 251;
        using var a = CreateRandomDoubleTensor(transA ? K : M, transA ? M : K, seed: 301);
        using var b = CreateRandomDoubleTensor(transB ? N : K, transB ? K : N, seed: 302);
        using var expected = new Tensor<double>(M, N);
        DoubleGemmKernels.MatMul(a, b, expected, transA, transB);

        using var aDev = DeviceResidentTensor<double>.FromHost(a);
        using var bDev = DeviceResidentTensor<double>.FromHost(b);
        using var cDev = DeviceResidentTensor<double>.Allocate(M, N);

        var ctx = CudaExecutionContext.Rent();
        try
        {
            bool ok = OzakiFp64GemmKernel.TryExecuteResident(
                ctx,
                aDev.DevicePointer,
                bDev.DevicePointer,
                cDev.DevicePointer,
                M, N, K,
                transA, transB,
                maxSinglePassCModBytes: 1024,
                tileSizeMN: 48,
                kChunkLimit: 64);
            Assert.True(ok);
            CuDriver.Check(CuDriver.StreamSynchronize(ctx.Stream), "cuStreamSynchronize(Tiled)");
        }
        finally
        {
            CudaExecutionContext.Return(ctx);
        }

        using var actual = cDev.ToHost();
        double rel = ComputeFrobeniusRelError(actual, expected);
        Assert.True(rel < 1e-14, $"Tiled Ozaki ({transA},{transB}) frobRel={rel:E3}");
    }
}
