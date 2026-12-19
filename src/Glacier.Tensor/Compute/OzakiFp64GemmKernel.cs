using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using Glacier.Gpu.Drivers;

namespace Glacier.Tensor.Compute;

/// <summary>
/// High-throughput IEEE FP64 (<c>double</c>) GPU GEMM via Ozaki Scheme II (INT8 Chinese Remainder Theorem).
/// Decomposes scaled <c>double</c> operands modulo 16 pairwise-coprime INT8-compatible moduli (&lt;= 256),
/// runs strided batched INT8 Tensor Core GEMMs via <c>cublasGemmStridedBatchedEx</c>,
/// and reconstructs exact 106-bit Double-Double products before rounding once to FP64.
/// Delivers ~5x-9x speedup over native RTX 4060 FP64 while preserving ~1e-16 Frobenius accuracy.
/// </summary>
internal static unsafe partial class OzakiFp64GemmKernel
{
    public const int DefaultModulusCount = 16;
    public const int MinModulusCount = 14;
    public const int MaxModulusCount = 18;
    private const int KChunkLimit = 32768; // Guarantees max |acc| <= 128*128*32768 = 5.36e8 < INT32_MAX
    private const long MaxSinglePassCModBytes = 1088L * 1024L * 1024L; // 4096x4096@16 fits in 1 pass; larger tiles to 2048x2048
    private const int TileSizeMN = 2048;

    private static readonly int[] AllModuli =
        [256, 251, 243, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 169];

    private static readonly OzakiParams[] s_cachedParams = BuildCachedParamsTable();
    private static readonly double[] s_log2ModProducts = BuildLog2ModProductsTable();

    private static readonly Lock s_moduleLock = new();
    private static volatile bool s_moduleInitialized;
    private static bool s_moduleAvailable;
    private static IntPtr s_cuModule;
    private static IntPtr s_fnShifts;
    private static IntPtr s_fnSliceDirect;
    private static IntPtr s_fnSliceTrans;
    private static IntPtr s_fnReconstruct;

    [StructLayout(LayoutKind.Sequential)]
    internal struct OzakiParams
    {
        public int S;
        public int BEff;
        public fixed int Moduli[18];
        public fixed int QInv[18];
        public fixed double WHi[18];
        public fixed double WLo[18];
        public double PHi;
        public double PLo;
    }

    internal sealed class ScratchState : IDisposable
    {
        public IntPtr DevParams;
        public int CachedParamsModulusCount;
        public IntPtr DevSigmaA;
        public IntPtr DevSigmaB;
        public IntPtr DevAMod;
        public IntPtr DevBMod;
        public IntPtr DevCMod;
        public int CapM;
        public int CapN;
        public nuint CapAMod;
        public nuint CapBMod;
        public nuint CapCMod;
        private int _disposed;

        public nuint TotalAllocatedBytes =>
            (nuint)(CapM * sizeof(int)) +
            (nuint)(CapN * sizeof(int)) +
            CapAMod + CapBMod + CapCMod;

        public void EnsureParams(int modulusCount)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (DevParams != IntPtr.Zero && CachedParamsModulusCount == modulusCount)
            {
                return;
            }

            GpuAccelerator.BindNvidiaContext();
            if (DevParams == IntPtr.Zero)
            {
                CuDriver.Check(CuDriver.MemAlloc(out DevParams, (nuint)sizeof(OzakiParams)), "cuMemAlloc(OzakiParams)");
            }

            OzakiParams p = s_cachedParams[modulusCount];
            CuDriver.Check(CuDriver.MemcpyHtoD(DevParams, (IntPtr)(&p), (nuint)sizeof(OzakiParams)), "cuMemcpyHtoD(OzakiParams)");
            CachedParamsModulusCount = modulusCount;
        }

        public void EnsureBuffers(int sCount, int mPad, int nPad, int kPad)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            GpuAccelerator.BindNvidiaContext();

            if (mPad > CapM)
            {
                FreePtr(ref DevSigmaA);
                CuDriver.Check(CuDriver.MemAlloc(out DevSigmaA, checked((nuint)mPad * sizeof(int))), "cuMemAlloc(SigmaA)");
                CapM = mPad;
            }

            if (nPad > CapN)
            {
                FreePtr(ref DevSigmaB);
                CuDriver.Check(CuDriver.MemAlloc(out DevSigmaB, checked((nuint)nPad * sizeof(int))), "cuMemAlloc(SigmaB)");
                CapN = nPad;
            }

            nuint needA = checked((nuint)sCount * (nuint)mPad * (nuint)kPad);
            nuint needB = checked((nuint)sCount * (nuint)nPad * (nuint)kPad);
            nuint needC = checked((nuint)sCount * (nuint)mPad * (nuint)nPad * sizeof(int));

            if (needA > CapAMod)
            {
                FreePtr(ref DevAMod);
                CapAMod = 0;
                CuDriver.Check(CuDriver.MemAlloc(out DevAMod, needA), "cuMemAlloc(AMod)");
                CapAMod = needA;
            }

            if (needB > CapBMod)
            {
                FreePtr(ref DevBMod);
                CapBMod = 0;
                CuDriver.Check(CuDriver.MemAlloc(out DevBMod, needB), "cuMemAlloc(BMod)");
                CapBMod = needB;
            }

            if (needC > CapCMod)
            {
                FreePtr(ref DevCMod);
                CapCMod = 0;
                CuDriver.Check(CuDriver.MemAlloc(out DevCMod, needC), "cuMemAlloc(CMod)");
                CapCMod = needC;
            }
        }

        public void ShrinkIfOversized(nuint maxRetainedTotalBytes)
        {
            if (Volatile.Read(ref _disposed) != 0 || TotalAllocatedBytes <= maxRetainedTotalBytes)
            {
                return;
            }

            GpuAccelerator.BindNvidiaContext();
            FreeSliceBuffers();
        }

        private void FreeSliceBuffers()
        {
            FreePtr(ref DevSigmaA);
            FreePtr(ref DevSigmaB);
            FreePtr(ref DevAMod);
            FreePtr(ref DevBMod);
            FreePtr(ref DevCMod);
            CapM = 0;
            CapN = 0;
            CapAMod = 0;
            CapBMod = 0;
            CapCMod = 0;
        }

        private static void FreePtr(ref IntPtr ptr)
        {
            if (ptr != IntPtr.Zero)
            {
                _ = CuDriver.MemFree(ptr);
                ptr = IntPtr.Zero;
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            GpuAccelerator.BindNvidiaContext();
            FreeSliceBuffers();
            FreePtr(ref DevParams);
            CachedParamsModulusCount = 0;
        }
    }

    public static bool IsSupported => CublasDriver.HasGemmStridedBatchedEx && EnsureModuleLoaded();

    private static OzakiParams[] BuildCachedParamsTable()
    {
        var table = new OzakiParams[MaxModulusCount + 1];
        for (int s = MinModulusCount; s <= MaxModulusCount; s++)
        {
            table[s] = BuildParams(s);
        }
        return table;
    }

    private static double[] BuildLog2ModProductsTable()
    {
        var table = new double[MaxModulusCount + 1];
        for (int s = MinModulusCount; s <= MaxModulusCount; s++)
        {
            BigInteger totalMod = BigInteger.One;
            for (int i = 0; i < s; i++)
            {
                totalMod *= AllModuli[i];
            }
            table[s] = BigInteger.Log(totalMod, 2.0);
        }
        return table;
    }

    internal static OzakiParams GetCachedParams(int modulusCount)
    {
        if (modulusCount < MinModulusCount || modulusCount > MaxModulusCount)
            throw new ArgumentOutOfRangeException(nameof(modulusCount), $"Modulus count must be between {MinModulusCount} and {MaxModulusCount}.");
        return s_cachedParams[modulusCount];
    }

    internal static double GetLog2ModulusProduct(int modulusCount)
    {
        if (modulusCount < MinModulusCount || modulusCount > MaxModulusCount)
            throw new ArgumentOutOfRangeException(nameof(modulusCount), $"Modulus count must be between {MinModulusCount} and {MaxModulusCount}.");
        return s_log2ModProducts[modulusCount];
    }

    internal static double ComputeWorstCaseSafeBits(int modulusCount, int k)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(k, 0);
        return (GetLog2ModulusProduct(modulusCount) - 1.0 - Math.Log2(k)) / 2.0;
    }

    internal static int SelectSafeModulusCount(int requestedModulusCount, int k, double minRequiredSafeBits = 53.0)
    {
        if (requestedModulusCount < MinModulusCount || requestedModulusCount > MaxModulusCount)
            throw new ArgumentOutOfRangeException(nameof(requestedModulusCount), $"Modulus count must be between {MinModulusCount} and {MaxModulusCount}.");
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(k, 0);

        for (int s = requestedModulusCount; s < MaxModulusCount; s++)
        {
            if (ComputeWorstCaseSafeBits(s, k) >= minRequiredSafeBits)
            {
                return s;
            }
        }
        return MaxModulusCount;
    }

    private static OzakiParams BuildParams(int sCount)
    {
        OzakiParams p = default;
        p.S = sCount;
        BigInteger totalMod = BigInteger.One;
        for (int s = 0; s < sCount; s++)
        {
            p.Moduli[s] = AllModuli[s];
            totalMod *= AllModuli[s];
        }

        double log2P = BigInteger.Log(totalMod, 2.0);
        p.BEff = Math.Min(58, (int)Math.Floor((log2P - 3.0) / 2.0));

        for (int s = 0; s < sCount; s++)
        {
            int m = AllModuli[s];
            BigInteger ms = totalMod / m;
            int rem = (int)(ms % m);
            p.QInv[s] = ModInverse(rem, m);

            double hi = 1.0 / m;
            double lo = Math.FusedMultiplyAdd(-hi, m, 1.0) / m;
            p.WHi[s] = hi;
            p.WLo[s] = lo;
        }

        double pHi = (double)totalMod;
        BigInteger pHiBig = BigIntFromFiniteDouble(pHi);
        double pLo = (double)(totalMod - pHiBig);
        p.PHi = pHi;
        p.PLo = pLo;
        return p;
    }

    private static BigInteger BigIntFromFiniteDouble(double x)
    {
        if (x == 0.0) return BigInteger.Zero;
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(x);
        bool neg = (bits >> 63) != 0;
        int exp = (int)((bits >> 52) & 0x7FF) - 1023;
        ulong mant = bits & ((1UL << 52) - 1UL);
        if (exp == -1023) return BigInteger.Zero;
        BigInteger m = new BigInteger(mant | (1UL << 52));
        int shift = exp - 52;
        BigInteger res = shift >= 0 ? (m << shift) : (m >> -shift);
        return neg ? -res : res;
    }

    private static int ModInverse(int a, int m)
    {
        int t = 0, newT = 1;
        int r = m, newR = ((a % m) + m) % m;
        while (newR != 0)
        {
            int q = r / newR;
            (t, newT) = (newT, t - q * newT);
            (r, newR) = (newR, r - q * newR);
        }
        if (r > 1) throw new InvalidOperationException($"{a} is not invertible mod {m}");
        if (t < 0) t += m;
        return t;
    }

    private static bool EnsureModuleLoaded()
    {
        if (s_moduleInitialized) return s_moduleAvailable;
        lock (s_moduleLock)
        {
            if (s_moduleInitialized) return s_moduleAvailable;
            try
            {
                if (!GpuAccelerator.BindNvidiaContext())
                {
                    s_moduleAvailable = false;
                    s_moduleInitialized = true;
                    return false;
                }

                byte[] ptxBytes = Encoding.UTF8.GetBytes(PtxSource + "\0");
                fixed (byte* pPtx = ptxBytes)
                {
                    if (CuDriver.ModuleLoadData(out IntPtr mod, pPtx) != 0 || mod == IntPtr.Zero)
                    {
                        s_moduleAvailable = false;
                        s_moduleInitialized = true;
                        return false;
                    }
                    s_cuModule = mod;
                }

                if (CuDriver.ModuleGetFunction(out s_fnShifts, s_cuModule, "ozaki_compute_shifts") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnSliceDirect, s_cuModule, "ozaki_slice_direct_i8") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnSliceTrans, s_cuModule, "ozaki_slice_transpose_i8") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnReconstruct, s_cuModule, "ozaki_crt_reconstruct") != 0)
                {
                    _ = CuDriver.ModuleUnload(s_cuModule);
                    s_cuModule = IntPtr.Zero;
                    s_moduleAvailable = false;
                    s_moduleInitialized = true;
                    return false;
                }

                s_moduleAvailable = true;
            }
            catch
            {
                s_moduleAvailable = false;
            }
            finally
            {
                s_moduleInitialized = true;
            }
            return s_moduleAvailable;
        }
    }

    private static int PadUp(int x, int align) => (x + align - 1) / align * align;

    internal static void ValidateResidentParameters(int modulusCount, int tileSizeMN, int kChunkLimit)
    {
        if (modulusCount < MinModulusCount || modulusCount > MaxModulusCount)
            throw new ArgumentOutOfRangeException(nameof(modulusCount), $"Modulus count must be between {MinModulusCount} and {MaxModulusCount}.");
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(tileSizeMN, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(kChunkLimit, 0);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(kChunkLimit, KChunkLimit);
    }

    /// <summary>
    /// Executes Ozaki Scheme II INT8-CRT FP64 GEMM on device pointers:
    /// <c>devC[M, N] = op(devA)[M, K] * op(devB)[K, N]</c>.
    /// Automatically tiles M, N when C_mod exceeds the single-pass VRAM budget and chunks K when K &gt; 32768.
    /// </summary>
    public static bool TryExecuteResident(
        CudaExecutionContext ctx,
        IntPtr devA,
        IntPtr devB,
        IntPtr devC,
        int m,
        int n,
        int k,
        bool transposeA,
        bool transposeB,
        IntPtr streamOverride = default,
        int modulusCount = DefaultModulusCount,
        long maxSinglePassCModBytes = MaxSinglePassCModBytes,
        int tileSizeMN = TileSizeMN,
        int kChunkLimit = KChunkLimit)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        ValidateResidentParameters(modulusCount, tileSizeMN, kChunkLimit);
        if (!IsSupported || devA == IntPtr.Zero || devB == IntPtr.Zero || devC == IntPtr.Zero)
            return false;
        if (m <= 0 || n <= 0 || k <= 0)
            return true;

        // Guard against high-cancellation precision loss when requested moduli (e.g. s=14 or s=15)
        // cannot guarantee >= 53 worst-case mantissa bits for the effective inner dimension chunk.
        int effectiveKChunk = Math.Min(k, kChunkLimit);
        modulusCount = SelectSafeModulusCount(modulusCount, effectiveKChunk);

        IntPtr stream = streamOverride != IntPtr.Zero ? streamOverride : ctx.Stream;
        ctx.OzakiScratch ??= new ScratchState();
        var scratch = ctx.OzakiScratch;
        scratch.EnsureParams(modulusCount);

        int mPadFull = PadUp(m, 16);
        int nPadFull = PadUp(n, 16);
        long singlePassCModBytes = (long)modulusCount * mPadFull * nPadFull * sizeof(int);
        int mStep = singlePassCModBytes <= maxSinglePassCModBytes ? m : Math.Min(m, tileSizeMN);
        int nStep = singlePassCModBytes <= maxSinglePassCModBytes ? n : Math.Min(n, tileSizeMN);
        int kStep = Math.Min(k, kChunkLimit);

        int lda = transposeA ? m : k;
        int ldb = transposeB ? k : n;
        int ldc = n;
        int bEff = s_cachedParams[modulusCount].BEff;
        int directA = transposeA ? 0 : 1;
        int directB = transposeB ? 1 : 0; // B_mod layout is [S, N_pad, K_pad], so transB=true is contiguous along K.

        for (int m0 = 0; m0 < m; m0 += mStep)
        {
            int mSub = Math.Min(mStep, m - m0);
            int mPad = PadUp(mSub, 16);

            for (int n0 = 0; n0 < n; n0 += nStep)
            {
                int nSub = Math.Min(nStep, n - n0);
                int nPad = PadUp(nSub, 16);

                long offC = (long)m0 * ldc + n0;
                IntPtr subC = devC + (nint)(offC * sizeof(double));

                for (int k0 = 0; k0 < k; k0 += kStep)
                {
                    int kSub = Math.Min(kStep, k - k0);
                    int kPad = PadUp(kSub, 16);
                    scratch.EnsureBuffers(modulusCount, mPad, nPad, kPad);

                    long offA = transposeA ? ((long)k0 * lda + m0) : ((long)m0 * lda + k0);
                    long offB = transposeB ? ((long)n0 * ldb + k0) : ((long)k0 * ldb + n0);
                    IntPtr subA = devA + (nint)(offA * sizeof(double));
                    IntPtr subB = devB + (nint)(offB * sizeof(double));

                    if (!ExecuteTile(
                        stream,
                        scratch,
                        subA, subB, subC,
                        mSub, nSub, kSub,
                        lda, ldb, ldc,
                        mPad, nPad, kPad,
                        directA, directB,
                        bEff, modulusCount,
                        accumulate: k0 > 0 ? 1 : 0))
                    {
                        return false;
                    }
                }
            }
        }

        return true;
    }

    private static bool ExecuteTile(
        IntPtr stream,
        ScratchState scratch,
        IntPtr subA,
        IntPtr subB,
        IntPtr subC,
        int mSub,
        int nSub,
        int kSub,
        int lda,
        int ldb,
        int ldc,
        int mPad,
        int nPad,
        int kPad,
        int directA,
        int directB,
        int bEff,
        int sCount,
        int accumulate)
    {
        IntPtr dSigA = scratch.DevSigmaA;
        IntPtr dSigB = scratch.DevSigmaB;
        IntPtr dAMod = scratch.DevAMod;
        IntPtr dBMod = scratch.DevBMod;
        IntPtr dCMod = scratch.DevCMod;
        IntPtr dParams = scratch.DevParams;

        // 1. Row/column L2 power-of-2 shifts
        IntPtr* argsShA = stackalloc IntPtr[7];
        argsShA[0] = (IntPtr)(&subA);
        argsShA[1] = (IntPtr)(&dSigA);
        argsShA[2] = (IntPtr)(&mSub);
        argsShA[3] = (IntPtr)(&kSub);
        argsShA[4] = (IntPtr)(&lda);
        argsShA[5] = (IntPtr)(&bEff);
        argsShA[6] = (IntPtr)(&directA);
        if (CuDriver.LaunchKernel(s_fnShifts, (uint)mSub, 1, 1, 256, 1, 1, 0, stream, (IntPtr)argsShA, IntPtr.Zero) != 0)
            return false;

        IntPtr* argsShB = stackalloc IntPtr[7];
        argsShB[0] = (IntPtr)(&subB);
        argsShB[1] = (IntPtr)(&dSigB);
        argsShB[2] = (IntPtr)(&nSub);
        argsShB[3] = (IntPtr)(&kSub);
        argsShB[4] = (IntPtr)(&ldb);
        argsShB[5] = (IntPtr)(&bEff);
        argsShB[6] = (IntPtr)(&directB);
        if (CuDriver.LaunchKernel(s_fnShifts, (uint)nSub, 1, 1, 256, 1, 1, 0, stream, (IntPtr)argsShB, IntPtr.Zero) != 0)
            return false;

        // 2. Centered INT8 residue slicing
        IntPtr* argsSlA = stackalloc IntPtr[9];
        argsSlA[0] = (IntPtr)(&subA);
        argsSlA[1] = (IntPtr)(&dSigA);
        argsSlA[2] = (IntPtr)(&dAMod);
        argsSlA[3] = (IntPtr)(&mSub);
        argsSlA[4] = (IntPtr)(&kSub);
        argsSlA[5] = (IntPtr)(&lda);
        argsSlA[6] = (IntPtr)(&mPad);
        argsSlA[7] = (IntPtr)(&kPad);
        argsSlA[8] = (IntPtr)(&dParams);
        if (directA == 1)
        {
            if (CuDriver.LaunchKernel(s_fnSliceDirect, (uint)((kPad + 31) / 32), (uint)((mPad + 7) / 8), 1, 32, 8, 1, 0, stream, (IntPtr)argsSlA, IntPtr.Zero) != 0)
                return false;
        }
        else
        {
            if (CuDriver.LaunchKernel(s_fnSliceTrans, (uint)((mPad + 31) / 32), (uint)((kPad + 31) / 32), 1, 32, 8, 1, 0, stream, (IntPtr)argsSlA, IntPtr.Zero) != 0)
                return false;
        }

        IntPtr* argsSlB = stackalloc IntPtr[9];
        argsSlB[0] = (IntPtr)(&subB);
        argsSlB[1] = (IntPtr)(&dSigB);
        argsSlB[2] = (IntPtr)(&dBMod);
        argsSlB[3] = (IntPtr)(&nSub);
        argsSlB[4] = (IntPtr)(&kSub);
        argsSlB[5] = (IntPtr)(&ldb);
        argsSlB[6] = (IntPtr)(&nPad);
        argsSlB[7] = (IntPtr)(&kPad);
        argsSlB[8] = (IntPtr)(&dParams);
        if (directB == 1)
        {
            if (CuDriver.LaunchKernel(s_fnSliceDirect, (uint)((kPad + 31) / 32), (uint)((nPad + 7) / 8), 1, 32, 8, 1, 0, stream, (IntPtr)argsSlB, IntPtr.Zero) != 0)
                return false;
        }
        else
        {
            if (CuDriver.LaunchKernel(s_fnSliceTrans, (uint)((nPad + 31) / 32), (uint)((kPad + 31) / 32), 1, 32, 8, 1, 0, stream, (IntPtr)argsSlB, IntPtr.Zero) != 0)
                return false;
        }

        // 3. Strided batched INT8 Tensor Core GEMM
        long strideA = (long)mPad * kPad;
        long strideB = (long)nPad * kPad;
        long strideC = (long)mPad * nPad;
        if (!CublasDriver.TryGemmInt8StridedBatched(
            stream,
            mPad, nPad, kPad,
            dAMod, strideA,
            dBMod, strideB,
            dCMod, strideC,
            sCount))
        {
            return false;
        }

        // 4. Double-Double CRT reconstruction
        IntPtr* argsRec = stackalloc IntPtr[11];
        argsRec[0] = (IntPtr)(&dCMod);
        argsRec[1] = (IntPtr)(&dSigA);
        argsRec[2] = (IntPtr)(&dSigB);
        argsRec[3] = (IntPtr)(&subC);
        argsRec[4] = (IntPtr)(&mSub);
        argsRec[5] = (IntPtr)(&nSub);
        argsRec[6] = (IntPtr)(&ldc);
        argsRec[7] = (IntPtr)(&mPad);
        argsRec[8] = (IntPtr)(&nPad);
        argsRec[9] = (IntPtr)(&accumulate);
        argsRec[10] = (IntPtr)(&dParams);
        return CuDriver.LaunchKernel(s_fnReconstruct, (uint)((nSub + 255) / 256), (uint)mSub, 1, 256, 1, 1, 0, stream, (IntPtr)argsRec, IntPtr.Zero) == 0;
    }
}
