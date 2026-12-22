// <copyright file="glacier_tensor_kernels.hip" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// Scalar Bit-Conversion Helpers (IEEE-754 FP16 & BFloat16 <-> FP32)
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t bits)
{
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value)
{
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
    {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t roundingBias = 0x00007FFFu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + roundingBias) >> 16);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits)
{
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float value)
{
    __half h = __float2half_rn(value);
    __half_raw raw = h;
    return raw.x;
}

// L2-cache friendly 2D CTA tile swizzling (groups of 4 M-tiles share N-column working set in 2 MiB L2)
__device__ __forceinline__ void swizzle_cta_2d(
    uint32_t tileSpanM,
    uint32_t tileSpanN,
    uint32_t& tileRowBase,
    uint32_t& tileColBase)
{
    uint32_t pidN = blockIdx.x;
    uint32_t pidM = blockIdx.y;
    uint32_t numPidN = gridDim.x;
    uint32_t numPidM = gridDim.y;

    if (numPidM >= 4u && numPidN >= 2u)
    {
        const uint32_t GROUP_M = 4u;
        uint32_t linearId = pidM * numPidN + pidN;
        uint32_t numInGroup = GROUP_M * numPidN;
        uint32_t groupId = linearId / numInGroup;
        uint32_t firstPidM = groupId * GROUP_M;
        uint32_t groupSizeM = min(numPidM - firstPidM, GROUP_M);
        uint32_t rem = linearId % numInGroup;
        pidM = firstPidM + (rem % groupSizeM);
        pidN = rem / groupSizeM;
    }

    tileRowBase = pidM * tileSpanM;
    tileColBase = pidN * tileSpanN;
}

// ============================================================================
// 1. High-Occupancy Conflict-Free Double-Buffered FP32 GEMM
//    CTA Tile: BM=64, BN=128, BK=8 | Block: (128, 1, 1) | Thread Tile: 8x8 (2x2 float4)
//    12.5 KiB Double-Buffered LDS -> 9-10 waves/SIMD (36-40 waves/WGP!), 0 bank conflicts on ALL reads & writes!
// ============================================================================

#define F32_BM 64u
#define F32_BN 128u
#define F32_BK 8u
#define F32_PAD 4u
#define F32_STRIDE_A (F32_BM + F32_PAD) // 68 floats (272 B, 16B-aligned; 4*68 mod 32 == 16 -> bijective 32-bank transpose!)
#define F32_STRIDE_B (F32_BN + F32_PAD) // 132 floats (528 B, 16B-aligned, +4 bank shift)

__device__ __noinline__ void f32_load_tiles_fallback(
    float (&sA)[F32_BK][F32_STRIDE_A],
    float (&sB)[F32_BK][F32_STRIDE_B],
    const float* __restrict__ A,
    const float* __restrict__ B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB,
    uint32_t tileRowBase,
    uint32_t tileColBase,
    uint32_t kBase,
    uint32_t tid)
{
    // 128 threads load A [64 x 8 = 512] (4 elems/thread) and B [8 x 128 = 1024] (8 elems/thread)
    if (transA == 0u)
    {
        uint32_t colA = tid & 7u;
        uint32_t rowA0 = tid >> 3; // 0..15
        uint32_t gColA = kBase + colA;
        for (uint32_t p = 0; p < 4u; ++p)
        {
            uint32_t r = rowA0 + p * 16u;
            uint32_t gRowA = tileRowBase + r;
            sA[colA][r] = (gRowA < M && gColA < K) ? A[(size_t)gRowA * K + gColA] : 0.0f;
        }
    }
    else
    {
        uint32_t mLoc = tid & 63u;
        uint32_t kLoc0 = tid >> 6; // 0..1
        uint32_t gRowA = tileRowBase + mLoc;
        for (uint32_t p = 0; p < 4u; ++p)
        {
            uint32_t kLoc = kLoc0 + p * 2u;
            uint32_t gColA = kBase + kLoc;
            sA[kLoc][mLoc] = (gRowA < M && gColA < K) ? A[(size_t)gColA * M + gRowA] : 0.0f;
        }
    }

    if (transB == 0u)
    {
        uint32_t nLoc = tid & 127u;
        uint32_t gColB = tileColBase + nLoc;
        for (uint32_t kLoc = 0; kLoc < 8u; ++kLoc)
        {
            uint32_t gRowB = kBase + kLoc;
            sB[kLoc][nLoc] = (gRowB < K && gColB < N) ? B[(size_t)gRowB * N + gColB] : 0.0f;
        }
    }
    else
    {
        uint32_t kLoc = tid & 7u;
        uint32_t nLoc0 = tid >> 3; // 0..15
        uint32_t gRowB = kBase + kLoc;
        for (uint32_t p = 0; p < 8u; ++p)
        {
            uint32_t nLoc = nLoc0 + p * 16u;
            uint32_t gColB = tileColBase + nLoc;
            sB[kLoc][nLoc] = (gRowB < K && gColB < N) ? B[(size_t)gColB * K + gRowB] : 0.0f;
        }
    }
}

__device__ __forceinline__ void f32_fma_step(
    float4 a0,
    float4 a1,
    float4 b0,
    float4 b1,
    float (&acc00)[4][4],
    float (&acc01)[4][4],
    float (&acc10)[4][4],
    float (&acc11)[4][4])
{
    acc00[0][0] = fmaf(a0.x, b0.x, acc00[0][0]);
    acc00[0][1] = fmaf(a0.x, b0.y, acc00[0][1]);
    acc00[0][2] = fmaf(a0.x, b0.z, acc00[0][2]);
    acc00[0][3] = fmaf(a0.x, b0.w, acc00[0][3]);

    acc00[1][0] = fmaf(a0.y, b0.x, acc00[1][0]);
    acc00[1][1] = fmaf(a0.y, b0.y, acc00[1][1]);
    acc00[1][2] = fmaf(a0.y, b0.z, acc00[1][2]);
    acc00[1][3] = fmaf(a0.y, b0.w, acc00[1][3]);

    acc00[2][0] = fmaf(a0.z, b0.x, acc00[2][0]);
    acc00[2][1] = fmaf(a0.z, b0.y, acc00[2][1]);
    acc00[2][2] = fmaf(a0.z, b0.z, acc00[2][2]);
    acc00[2][3] = fmaf(a0.z, b0.w, acc00[2][3]);

    acc00[3][0] = fmaf(a0.w, b0.x, acc00[3][0]);
    acc00[3][1] = fmaf(a0.w, b0.y, acc00[3][1]);
    acc00[3][2] = fmaf(a0.w, b0.z, acc00[3][2]);
    acc00[3][3] = fmaf(a0.w, b0.w, acc00[3][3]);

    acc01[0][0] = fmaf(a0.x, b1.x, acc01[0][0]);
    acc01[0][1] = fmaf(a0.x, b1.y, acc01[0][1]);
    acc01[0][2] = fmaf(a0.x, b1.z, acc01[0][2]);
    acc01[0][3] = fmaf(a0.x, b1.w, acc01[0][3]);

    acc01[1][0] = fmaf(a0.y, b1.x, acc01[1][0]);
    acc01[1][1] = fmaf(a0.y, b1.y, acc01[1][1]);
    acc01[1][2] = fmaf(a0.y, b1.z, acc01[1][2]);
    acc01[1][3] = fmaf(a0.y, b1.w, acc01[1][3]);

    acc01[2][0] = fmaf(a0.z, b1.x, acc01[2][0]);
    acc01[2][1] = fmaf(a0.z, b1.y, acc01[2][1]);
    acc01[2][2] = fmaf(a0.z, b1.z, acc01[2][2]);
    acc01[2][3] = fmaf(a0.z, b1.w, acc01[2][3]);

    acc01[3][0] = fmaf(a0.w, b1.x, acc01[3][0]);
    acc01[3][1] = fmaf(a0.w, b1.y, acc01[3][1]);
    acc01[3][2] = fmaf(a0.w, b1.z, acc01[3][2]);
    acc01[3][3] = fmaf(a0.w, b1.w, acc01[3][3]);

    acc10[0][0] = fmaf(a1.x, b0.x, acc10[0][0]);
    acc10[0][1] = fmaf(a1.x, b0.y, acc10[0][1]);
    acc10[0][2] = fmaf(a1.x, b0.z, acc10[0][2]);
    acc10[0][3] = fmaf(a1.x, b0.w, acc10[0][3]);

    acc10[1][0] = fmaf(a1.y, b0.x, acc10[1][0]);
    acc10[1][1] = fmaf(a1.y, b0.y, acc10[1][1]);
    acc10[1][2] = fmaf(a1.y, b0.z, acc10[1][2]);
    acc10[1][3] = fmaf(a1.y, b0.w, acc10[1][3]);

    acc10[2][0] = fmaf(a1.z, b0.x, acc10[2][0]);
    acc10[2][1] = fmaf(a1.z, b0.y, acc10[2][1]);
    acc10[2][2] = fmaf(a1.z, b0.z, acc10[2][2]);
    acc10[2][3] = fmaf(a1.z, b0.w, acc10[2][3]);

    acc10[3][0] = fmaf(a1.w, b0.x, acc10[3][0]);
    acc10[3][1] = fmaf(a1.w, b0.y, acc10[3][1]);
    acc10[3][2] = fmaf(a1.w, b0.z, acc10[3][2]);
    acc10[3][3] = fmaf(a1.w, b0.w, acc10[3][3]);

    acc11[0][0] = fmaf(a1.x, b1.x, acc11[0][0]);
    acc11[0][1] = fmaf(a1.x, b1.y, acc11[0][1]);
    acc11[0][2] = fmaf(a1.x, b1.z, acc11[0][2]);
    acc11[0][3] = fmaf(a1.x, b1.w, acc11[0][3]);

    acc11[1][0] = fmaf(a1.y, b1.x, acc11[1][0]);
    acc11[1][1] = fmaf(a1.y, b1.y, acc11[1][1]);
    acc11[1][2] = fmaf(a1.y, b1.z, acc11[1][2]);
    acc11[1][3] = fmaf(a1.y, b1.w, acc11[1][3]);

    acc11[2][0] = fmaf(a1.z, b1.x, acc11[2][0]);
    acc11[2][1] = fmaf(a1.z, b1.y, acc11[2][1]);
    acc11[2][2] = fmaf(a1.z, b1.z, acc11[2][2]);
    acc11[2][3] = fmaf(a1.z, b1.w, acc11[2][3]);

    acc11[3][0] = fmaf(a1.w, b1.x, acc11[3][0]);
    acc11[3][1] = fmaf(a1.w, b1.y, acc11[3][1]);
    acc11[3][2] = fmaf(a1.w, b1.z, acc11[3][2]);
    acc11[3][3] = fmaf(a1.w, b1.w, acc11[3][3]);
}

__device__ __forceinline__ void f32_compute_8k(
    const float (&sA)[F32_BK][F32_STRIDE_A],
    const float (&sB)[F32_BK][F32_STRIDE_B],
    uint32_t row0,
    uint32_t col0,
    float (&acc00)[4][4],
    float (&acc01)[4][4],
    float (&acc10)[4][4],
    float (&acc11)[4][4])
{
    #pragma unroll 4
    for (uint32_t k = 0; k < F32_BK; ++k)
    {
        float4 a0 = *(const float4*)(&sA[k][row0]);
        float4 a1 = *(const float4*)(&sA[k][row0 + 32u]);
        float4 b0 = *(const float4*)(&sB[k][col0]);
        float4 b1 = *(const float4*)(&sB[k][col0 + 16u]);
        f32_fma_step(a0, a1, b0, b1, acc00, acc01, acc10, acc11);
    }
}

extern "C" __global__ __launch_bounds__(128) void gemm_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ __align__(16) float sA[2][F32_BK][F32_STRIDE_A];
    __shared__ __align__(16) float sB[2][F32_BK][F32_STRIDE_B];

    uint32_t tileRowBase, tileColBase;
    swizzle_cta_2d(F32_BM, F32_BN, tileRowBase, tileColBase);
    if (tileRowBase >= M || tileColBase >= N)
    {
        return;
    }

    uint32_t tid      = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t subGroup = tid >> 5;  // 0..3
    uint32_t subLane  = tid & 31u; // 0..31
    uint32_t warpCol  = subGroup * 32u;
    uint32_t row0     = (subLane >> 2) * 4u;
    uint32_t col0     = warpCol + (subLane & 3u) * 4u;

    float acc00[4][4] = {{0.0f}};
    float acc01[4][4] = {{0.0f}};
    float acc10[4][4] = {{0.0f}};
    float acc11[4][4] = {{0.0f}};

    bool fastAligned =
        (transA == 0u) && (transB == 0u) &&
        (tileRowBase + F32_BM <= M) &&
        (tileColBase + F32_BN <= N) &&
        ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u) &&
        ((K & 7u) == 0u) && ((N & 3u) == 0u) && (K > 0u);

    if (fastAligned)
    {
        uint32_t numFullTiles = K >> 3;
        uint32_t aRow  = tid >> 1;         // 0..63 (all 64 A-rows in 1 single float4 load!)
        uint32_t aCol4 = (tid & 1u) << 2;  // 0 or 4 (bijective 32-bank transpose!)
        uint32_t bRow0 = tid >> 5;         // 0..3 (+4 -> all 8 B-rows in 2 float4 loads!)
        uint32_t bCol4 = (tid & 31u) << 2; // 0..124

        const float* aPtr  = A + (size_t)(tileRowBase + aRow) * K + aCol4;
        const float* bPtr0 = B + (size_t)bRow0 * N + tileColBase + bCol4;
        const float* bPtr1 = B + (size_t)(bRow0 + 4u) * N + tileColBase + bCol4;

        {
            float4 va  = *(const float4*)aPtr;
            float4 vb0 = *(const float4*)bPtr0;
            float4 vb1 = *(const float4*)bPtr1;

            sA[0][aCol4 + 0u][aRow] = va.x;
            sA[0][aCol4 + 1u][aRow] = va.y;
            sA[0][aCol4 + 2u][aRow] = va.z;
            sA[0][aCol4 + 3u][aRow] = va.w;

            *(float4*)(&sB[0][bRow0][bCol4])      = vb0;
            *(float4*)(&sB[0][bRow0 + 4u][bCol4]) = vb1;
        }
        __syncthreads();

        for (uint32_t t = 0; t + 1u < numFullTiles; ++t)
        {
            uint32_t cur = t & 1u;
            uint32_t nxt = cur ^ 1u;
            size_t nextAOff = (size_t)(t + 1u) * F32_BK;
            size_t nextBOff = (size_t)(t + 1u) * F32_BK * N;

            float4 nextVa  = *(const float4*)(aPtr + nextAOff);
            float4 nextVb0 = *(const float4*)(bPtr0 + nextBOff);
            float4 nextVb1 = *(const float4*)(bPtr1 + nextBOff);

            f32_compute_8k(sA[cur], sB[cur], row0, col0, acc00, acc01, acc10, acc11);

            sA[nxt][aCol4 + 0u][aRow] = nextVa.x;
            sA[nxt][aCol4 + 1u][aRow] = nextVa.y;
            sA[nxt][aCol4 + 2u][aRow] = nextVa.z;
            sA[nxt][aCol4 + 3u][aRow] = nextVa.w;

            *(float4*)(&sB[nxt][bRow0][bCol4])      = nextVb0;
            *(float4*)(&sB[nxt][bRow0 + 4u][bCol4]) = nextVb1;

            __syncthreads();
        }

        uint32_t lastBuf = (numFullTiles - 1u) & 1u;
        f32_compute_8k(sA[lastBuf], sB[lastBuf], row0, col0, acc00, acc01, acc10, acc11);
    }
    else
    {
        uint32_t numTiles = (K + F32_BK - 1u) / F32_BK;
        for (uint32_t t = 0; t < numTiles; ++t)
        {
            f32_load_tiles_fallback(sA[0], sB[0], A, B, M, N, K, transA, transB, tileRowBase, tileColBase, t * F32_BK, tid);
            __syncthreads();
            f32_compute_8k(sA[0], sB[0], row0, col0, acc00, acc01, acc10, acc11);
            __syncthreads();
        }
    }

    uint32_t gRow0 = tileRowBase + row0;
    uint32_t gCol0 = tileColBase + col0;
    bool fastStore =
        (tileRowBase + F32_BM <= M) &&
        (tileColBase + F32_BN <= N) &&
        (((uintptr_t)C & 15u) == 0u) &&
        ((N & 3u) == 0u);

    if (fastStore)
    {
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r)
        {
            *(float4*)(&C[(size_t)(gRow0 + r) * N + gCol0]) =
                make_float4(acc00[r][0], acc00[r][1], acc00[r][2], acc00[r][3]);
            *(float4*)(&C[(size_t)(gRow0 + r) * N + gCol0 + 16u]) =
                make_float4(acc01[r][0], acc01[r][1], acc01[r][2], acc01[r][3]);
            *(float4*)(&C[(size_t)(gRow0 + 32u + r) * N + gCol0]) =
                make_float4(acc10[r][0], acc10[r][1], acc10[r][2], acc10[r][3]);
            *(float4*)(&C[(size_t)(gRow0 + 32u + r) * N + gCol0 + 16u]) =
                make_float4(acc11[r][0], acc11[r][1], acc11[r][2], acc11[r][3]);
        }
    }
    else
    {
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r)
        {
            uint32_t r0 = gRow0 + r;
            if (r0 < M)
            {
                #pragma unroll
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    if (gCol0 + c < N) C[(size_t)r0 * N + gCol0 + c] = acc00[r][c];
                    if (gCol0 + 16u + c < N) C[(size_t)r0 * N + gCol0 + 16u + c] = acc01[r][c];
                }
            }
            uint32_t r1 = gRow0 + 32u + r;
            if (r1 < M)
            {
                #pragma unroll
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    if (gCol0 + c < N) C[(size_t)r1 * N + gCol0 + c] = acc10[r][c];
                    if (gCol0 + 16u + c < N) C[(size_t)r1 * N + gCol0 + 16u + c] = acc11[r][c];
                }
            }
        }
    }
}

// ============================================================================
// 2. Double-Buffered Mux-Free XOR-Swizzled Multi-Arch WMMA / MFMA GEMM
//    - __GFX11__ (gfx1100, gfx1150): __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32
//    - __GFX12__ (gfx1200, gfx1201): __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12
//    - __gfx90a__/__gfx942__/__gfx950__: __builtin_amdgcn_mfma_f32_16x16x16{f16,bf16_1k}
//    - Fallback: 8x8 FMA
//    Double-Buffered Unpadded XOR-Swizzled LDS: sA[2][128][32] + sB[2][128][32] (32.0 KiB total)
//    Zero VGPR spills, 1 barrier/tile, zero ds_read_b128 & ds_write_b32 bank conflicts!
// ============================================================================

#define MMA_BM 128u
#define MMA_BN 128u
#define MMA_BK 32u
#define MMA_STRIDE 32u

typedef _Float16 wmma_half16_t __attribute__((ext_vector_type(16)));
typedef short    wmma_short16_t __attribute__((ext_vector_type(16)));
typedef _Float16 wmma_half8_t  __attribute__((ext_vector_type(8)));
typedef short    wmma_short8_t __attribute__((ext_vector_type(8)));
typedef _Float16 mfma_half4_t  __attribute__((ext_vector_type(4)));
typedef short    mfma_short4_t __attribute__((ext_vector_type(4)));
typedef float    mma_float8_t  __attribute__((ext_vector_type(8)));
typedef float    mma_float4_t  __attribute__((ext_vector_type(4)));

union MmaFrag16
{
    struct
    {
        uint4 lo;
        uint4 hi;
    } u;
    wmma_half16_t  h16;
    wmma_short16_t s16;
};

// Bijective 16-byte chunk XOR swizzle combining (r >> 3) ^ (r >> 1):
// - Conflict-free across 8 consecutive rows (r = base + 0..7) during WMMA ds_read_b128!
// - Conflict-free across 8-strided lanes (n = 8*t + i) during B-transpose ds_write_b32 with ZERO runtime muxing!
__device__ __forceinline__ uint32_t mma_swz_col(uint32_t r, uint32_t col)
{
    uint32_t c8  = col >> 3;
    uint32_t rem = col & 7u;
    uint32_t swz = (c8 ^ ((r >> 3) ^ (r >> 1))) & 3u;
    return (swz << 3) | rem;
}

__device__ __noinline__ void mma_load_tiles_fallback(
    uint16_t (&sA)[MMA_BM][MMA_STRIDE],
    uint16_t (&sB)[MMA_BN][MMA_STRIDE],
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB,
    uint32_t tileRowBase,
    uint32_t tileColBase,
    uint32_t kBase,
    uint32_t tid)
{
    if (transA == 0u)
    {
        uint32_t kLoc = tid & 31u;
        uint32_t mLoc0 = tid >> 5;
        uint32_t gCol = kBase + kLoc;
        for (uint32_t p = 0; p < 16u; ++p)
        {
            uint32_t mLoc = mLoc0 + p * 8u;
            uint32_t gRow = tileRowBase + mLoc;
            sA[mLoc][mma_swz_col(mLoc, kLoc)] = (gRow < M && gCol < K) ? A[(size_t)gRow * K + gCol] : (uint16_t)0u;
        }
    }
    else
    {
        uint32_t mLoc = tid & 127u;
        uint32_t kLoc0 = tid >> 7;
        uint32_t gRow = tileRowBase + mLoc;
        for (uint32_t p = 0; p < 16u; ++p)
        {
            uint32_t kLoc = kLoc0 + p * 2u;
            uint32_t gCol = kBase + kLoc;
            sA[mLoc][mma_swz_col(mLoc, kLoc)] = (gRow < M && gCol < K) ? A[(size_t)gCol * M + gRow] : (uint16_t)0u;
        }
    }

    if (transB == 0u)
    {
        uint32_t nLoc = tid & 127u;
        uint32_t kLoc0 = tid >> 7;
        uint32_t gCol = tileColBase + nLoc;
        for (uint32_t p = 0; p < 16u; ++p)
        {
            uint32_t kLoc = kLoc0 + p * 2u;
            uint32_t gRow = kBase + kLoc;
            sB[nLoc][mma_swz_col(nLoc, kLoc)] = (gRow < K && gCol < N) ? B[(size_t)gRow * N + gCol] : (uint16_t)0u;
        }
    }
    else
    {
        uint32_t kLoc = tid & 31u;
        uint32_t nLoc0 = tid >> 5;
        uint32_t gRow = kBase + kLoc;
        for (uint32_t p = 0; p < 16u; ++p)
        {
            uint32_t nLoc = nLoc0 + p * 8u;
            uint32_t gCol = tileColBase + nLoc;
            sB[nLoc][mma_swz_col(nLoc, kLoc)] = (gRow < K && gCol < N) ? B[(size_t)gCol * K + gRow] : (uint16_t)0u;
        }
    }
}

__device__ __forceinline__ void mma_store_fast_nn_to_lds(
    uint16_t (&sA)[MMA_BM][MMA_STRIDE],
    uint16_t (&sB)[MMA_BN][MMA_STRIDE],
    uint4 va0,
    uint4 va1,
    uint4 rb0,
    uint4 rb1,
    uint32_t aRow0,
    uint32_t aCol8,
    uint32_t bK0,
    uint32_t bN8)
{
    *(uint4*)(&sA[aRow0][mma_swz_col(aRow0, aCol8)])             = va0;
    *(uint4*)(&sA[aRow0 + 64u][mma_swz_col(aRow0 + 64u, aCol8)]) = va1;

    // Compile-time constant index writes (zero v_cndmask register muxing!)
    *(uint32_t*)(&sB[bN8 + 0u][mma_swz_col(bN8 + 0u, bK0)]) = (rb0.x & 0xFFFFu) | ((rb1.x & 0xFFFFu) << 16);
    *(uint32_t*)(&sB[bN8 + 1u][mma_swz_col(bN8 + 1u, bK0)]) = (rb0.x >> 16)     | (rb1.x & 0xFFFF0000u);
    *(uint32_t*)(&sB[bN8 + 2u][mma_swz_col(bN8 + 2u, bK0)]) = (rb0.y & 0xFFFFu) | ((rb1.y & 0xFFFFu) << 16);
    *(uint32_t*)(&sB[bN8 + 3u][mma_swz_col(bN8 + 3u, bK0)]) = (rb0.y >> 16)     | (rb1.y & 0xFFFF0000u);
    *(uint32_t*)(&sB[bN8 + 4u][mma_swz_col(bN8 + 4u, bK0)]) = (rb0.z & 0xFFFFu) | ((rb1.z & 0xFFFFu) << 16);
    *(uint32_t*)(&sB[bN8 + 5u][mma_swz_col(bN8 + 5u, bK0)]) = (rb0.z >> 16)     | (rb1.z & 0xFFFF0000u);
    *(uint32_t*)(&sB[bN8 + 6u][mma_swz_col(bN8 + 6u, bK0)]) = (rb0.w & 0xFFFFu) | ((rb1.w & 0xFFFFu) << 16);
    *(uint32_t*)(&sB[bN8 + 7u][mma_swz_col(bN8 + 7u, bK0)]) = (rb0.w >> 16)     | (rb1.w & 0xFFFF0000u);
}

template <bool IsBf16>
__device__ __forceinline__ void mma_compute_32k(
    const uint16_t (&sA)[MMA_BM][MMA_STRIDE],
    const uint16_t (&sB)[MMA_BN][MMA_STRIDE],
    uint32_t tid,
#if defined(__GFX11__) || defined(__gfx11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__GFX12__) || defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    mma_float8_t (&acc)[4][2]
#elif defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
    mma_float4_t (&acc)[4][4]
#else
    float (&acc)[8][8]
#endif
)
{
#if defined(__GFX11__) || defined(__gfx11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    uint32_t warpId  = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t idx16   = lane & 15u;
    uint32_t warpRow = (warpId >> 2) * 64u;
    uint32_t warpCol = (warpId & 3u) * 32u;

    #pragma unroll
    for (uint32_t ks = 0; ks < 32u; ks += 16u)
    {
        MmaFrag16 aFrag[4];
        MmaFrag16 bFrag[2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
        {
            uint32_t r = warpRow + (uint32_t)mi * 16u + idx16;
            aFrag[mi].u.lo = *(const uint4*)(&sA[r][mma_swz_col(r, ks)]);
            aFrag[mi].u.hi = *(const uint4*)(&sA[r][mma_swz_col(r, ks + 8u)]);
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
        {
            uint32_t c = warpCol + (uint32_t)ni * 16u + idx16;
            bFrag[ni].u.lo = *(const uint4*)(&sB[c][mma_swz_col(c, ks)]);
            bFrag[ni].u.hi = *(const uint4*)(&sB[c][mma_swz_col(c, ks + 8u)]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
        {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
            {
                if constexpr (IsBf16)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aFrag[mi].s16, bFrag[ni].s16, acc[mi][ni]);
                else
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aFrag[mi].h16, bFrag[ni].h16, acc[mi][ni]);
            }
        }
    }

#elif defined(__GFX12__) || defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t warpId  = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t idx16   = lane & 15u;
    uint32_t halfW   = lane >> 4;
    uint32_t warpRow = (warpId >> 2) * 64u;
    uint32_t warpCol = (warpId & 3u) * 32u;

    #pragma unroll
    for (uint32_t ks = 0; ks < 32u; ks += 16u)
    {
        uint32_t kSub = ks + halfW * 8u;
        if constexpr (IsBf16)
        {
            wmma_short8_t aFrag[4];
            wmma_short8_t bFrag[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
            {
                uint32_t r = warpRow + (uint32_t)mi * 16u + idx16;
                aFrag[mi] = *(const wmma_short8_t*)(&sA[r][mma_swz_col(r, kSub)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
            {
                uint32_t c = warpCol + (uint32_t)ni * 16u + idx16;
                bFrag[ni] = *(const wmma_short8_t*)(&sB[c][mma_swz_col(c, kSub)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aFrag[mi], bFrag[ni], acc[mi][ni]);
        }
        else
        {
            wmma_half8_t aFrag[4];
            wmma_half8_t bFrag[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
            {
                uint32_t r = warpRow + (uint32_t)mi * 16u + idx16;
                aFrag[mi] = *(const wmma_half8_t*)(&sA[r][mma_swz_col(r, kSub)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
            {
                uint32_t c = warpCol + (uint32_t)ni * 16u + idx16;
                bFrag[ni] = *(const wmma_half8_t*)(&sB[c][mma_swz_col(c, kSub)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aFrag[mi], bFrag[ni], acc[mi][ni]);
        }
    }

#elif defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
    uint32_t warpId  = tid >> 6;
    uint32_t lane    = tid & 63u;
    uint32_t idx16   = lane & 15u;
    uint32_t grp     = lane >> 4;
    uint32_t warpRow = (warpId >> 1) * 64u;
    uint32_t warpCol = (warpId & 1u) * 64u;

    #pragma unroll
    for (uint32_t ks = 0; ks < 32u; ks += 16u)
    {
        uint32_t kSub = ks + grp * 4u;
        if constexpr (IsBf16)
        {
            mfma_short4_t aFrag[4];
            mfma_short4_t bFrag[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
            {
                uint32_t r = warpRow + (uint32_t)mi * 16u + idx16;
                aFrag[mi] = *(const mfma_short4_t*)(&sA[r][mma_swz_col(r, kSub)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
            {
                uint32_t c = warpCol + (uint32_t)ni * 16u + idx16;
                bFrag[ni] = *(const mfma_short4_t*)(&sB[c][mma_swz_col(c, kSub)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(aFrag[mi], bFrag[ni], acc[mi][ni], 0, 0, 0);
        }
        else
        {
            mfma_half4_t aFrag[4];
            mfma_half4_t bFrag[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
            {
                uint32_t r = warpRow + (uint32_t)mi * 16u + idx16;
                aFrag[mi] = *(const mfma_half4_t*)(&sA[r][mma_swz_col(r, kSub)]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
            {
                uint32_t c = warpCol + (uint32_t)ni * 16u + idx16;
                bFrag[ni] = *(const mfma_half4_t*)(&sB[c][mma_swz_col(c, kSub)]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_mfma_f32_16x16x16f16(aFrag[mi], bFrag[ni], acc[mi][ni], 0, 0, 0);
        }
    }

#else
    uint32_t tRow = (tid >> 4) * 8u;
    uint32_t tCol = (tid & 15u) * 8u;
    #pragma unroll 4
    for (uint32_t k = 0; k < MMA_BK; ++k)
    {
        float aReg[8];
        float bReg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            uint16_t v = sA[tRow + (uint32_t)r][mma_swz_col(tRow + (uint32_t)r, k)];
            aReg[r] = IsBf16 ? bf16_to_f32(v) : fp16_bits_to_f32(v);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c)
        {
            uint16_t v = sB[tCol + (uint32_t)c][mma_swz_col(tCol + (uint32_t)c, k)];
            bReg[c] = IsBf16 ? bf16_to_f32(v) : fp16_bits_to_f32(v);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                acc[r][c] = fmaf(aReg[r], bReg[c], acc[r][c]);
    }
#endif
}

template <bool IsBf16, typename TOut>
__device__ __forceinline__ void store_mma_scalar(TOut* __restrict__ C, size_t idx, float val)
{
    if constexpr (sizeof(TOut) == 4)
        C[idx] = (TOut)val;
    else if constexpr (IsBf16)
        C[idx] = (TOut)f32_to_bf16(val);
    else
        C[idx] = (TOut)f32_to_fp16_bits(val);
}

template <bool IsBf16, typename TOut>
__device__ __forceinline__ void gemm_mma_body(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    TOut* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ __align__(16) uint16_t sA[2][MMA_BM][MMA_STRIDE];
    __shared__ __align__(16) uint16_t sB[2][MMA_BN][MMA_STRIDE];

    uint32_t tileRowBase, tileColBase;
    swizzle_cta_2d(MMA_BM, MMA_BN, tileRowBase, tileColBase);
    if (tileRowBase >= M || tileColBase >= N)
    {
        return;
    }

    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;

#if defined(__GFX11__) || defined(__gfx11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__GFX12__) || defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    mma_float8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#elif defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
    mma_float4_t acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    float acc[8][8] = {{0.0f}};
#endif

    bool fastNN =
        (transA == 0u) && (transB == 0u) &&
        (tileRowBase + MMA_BM <= M) &&
        (tileColBase + MMA_BN <= N) &&
        ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u) &&
        ((K & 31u) == 0u) && ((N & 7u) == 0u) && (K > 0u);

    if (fastNN)
    {
        uint32_t numFullTiles = K >> 5;
        uint32_t aRow0 = tid >> 2;
        uint32_t aCol8 = (tid & 3u) << 3;
        uint32_t bK0   = (tid >> 4) * 2u;
        uint32_t bN8   = (tid & 15u) << 3;

        const uint16_t* aPtr0 = A + (size_t)(tileRowBase + aRow0) * K + aCol8;
        const uint16_t* aPtr1 = A + (size_t)(tileRowBase + aRow0 + 64u) * K + aCol8;
        const uint16_t* bPtr0 = B + (size_t)bK0 * N + tileColBase + bN8;
        const uint16_t* bPtr1 = B + (size_t)(bK0 + 1u) * N + tileColBase + bN8;

        {
            uint4 va0 = *(const uint4*)aPtr0;
            uint4 va1 = *(const uint4*)aPtr1;
            uint4 rb0 = *(const uint4*)bPtr0;
            uint4 rb1 = *(const uint4*)bPtr1;
            mma_store_fast_nn_to_lds(sA[0], sB[0], va0, va1, rb0, rb1, aRow0, aCol8, bK0, bN8);
        }
        __syncthreads();

        for (uint32_t t = 0; t + 1u < numFullTiles; ++t)
        {
            uint32_t cur = t & 1u;
            uint32_t nxt = cur ^ 1u;
            size_t nextAOff = (size_t)(t + 1u) * MMA_BK;
            size_t nextBOff = (size_t)(t + 1u) * MMA_BK * N;

            uint4 nextVa0 = *(const uint4*)(aPtr0 + nextAOff);
            uint4 nextVa1 = *(const uint4*)(aPtr1 + nextAOff);
            uint4 nextRb0 = *(const uint4*)(bPtr0 + nextBOff);
            uint4 nextRb1 = *(const uint4*)(bPtr1 + nextBOff);

            mma_compute_32k<IsBf16>(sA[cur], sB[cur], tid, acc);

            mma_store_fast_nn_to_lds(sA[nxt], sB[nxt], nextVa0, nextVa1, nextRb0, nextRb1, aRow0, aCol8, bK0, bN8);

            __syncthreads();
        }

        uint32_t lastBuf = (numFullTiles - 1u) & 1u;
        mma_compute_32k<IsBf16>(sA[lastBuf], sB[lastBuf], tid, acc);
    }
    else
    {
        uint32_t numTiles = (K + MMA_BK - 1u) / MMA_BK;
        for (uint32_t t = 0; t < numTiles; ++t)
        {
            mma_load_tiles_fallback(sA[0], sB[0], A, B, M, N, K, transA, transB, tileRowBase, tileColBase, t * MMA_BK, tid);
            __syncthreads();
            mma_compute_32k<IsBf16>(sA[0], sB[0], tid, acc);
            __syncthreads();
        }
    }

#if defined(__GFX11__) || defined(__gfx11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    uint32_t warpId  = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t idx16   = lane & 15u;
    uint32_t halfW   = lane >> 4;
    uint32_t warpRow = (warpId >> 2) * 64u;
    uint32_t warpCol = (warpId & 3u) * 32u;

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
    {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
        {
            uint32_t gCol = tileColBase + warpCol + (uint32_t)ni * 16u + idx16;
            if (gCol < N)
            {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    uint32_t gRow = tileRowBase + warpRow + (uint32_t)mi * 16u + (uint32_t)j * 2u + halfW;
                    if (gRow < M)
                    {
                        store_mma_scalar<IsBf16, TOut>(C, (size_t)gRow * N + gCol, acc[mi][ni][j]);
                    }
                }
            }
        }
    }

#elif defined(__GFX12__) || defined(__gfx12__) || defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t warpId  = tid >> 5;
    uint32_t lane    = tid & 31u;
    uint32_t idx16   = lane & 15u;
    uint32_t halfW   = lane >> 4;
    uint32_t warpRow = (warpId >> 2) * 64u;
    uint32_t warpCol = (warpId & 3u) * 32u;

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
    {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
        {
            uint32_t gCol = tileColBase + warpCol + (uint32_t)ni * 16u + idx16;
            if (gCol < N)
            {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    uint32_t gRow = tileRowBase + warpRow + (uint32_t)mi * 16u + halfW * 8u + (uint32_t)j;
                    if (gRow < M)
                    {
                        store_mma_scalar<IsBf16, TOut>(C, (size_t)gRow * N + gCol, acc[mi][ni][j]);
                    }
                }
            }
        }
    }

#elif defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
    uint32_t warpId  = tid >> 6;
    uint32_t lane    = tid & 63u;
    uint32_t idx16   = lane & 15u;
    uint32_t grp     = lane >> 4;
    uint32_t warpRow = (warpId >> 1) * 64u;
    uint32_t warpCol = (warpId & 1u) * 64u;

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
    {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
        {
            uint32_t gCol = tileColBase + warpCol + (uint32_t)ni * 16u + idx16;
            if (gCol < N)
            {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    uint32_t gRow = tileRowBase + warpRow + (uint32_t)mi * 16u + grp * 4u + (uint32_t)j;
                    if (gRow < M)
                    {
                        store_mma_scalar<IsBf16, TOut>(C, (size_t)gRow * N + gCol, acc[mi][ni][j]);
                    }
                }
            }
        }
    }

#else
    uint32_t tRow = (tid >> 4) * 8u;
    uint32_t tCol = (tid & 15u) * 8u;
    #pragma unroll
    for (int r = 0; r < 8; ++r)
    {
        uint32_t gRow = tileRowBase + tRow + (uint32_t)r;
        if (gRow < M)
        {
            #pragma unroll
            for (int c = 0; c < 8; ++c)
            {
                uint32_t gCol = tileColBase + tCol + (uint32_t)c;
                if (gCol < N)
                {
                    store_mma_scalar<IsBf16, TOut>(C, (size_t)gRow * N + gCol, acc[r][c]);
                }
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void gemm_fp16_f16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    gemm_mma_body<false, uint16_t>(A, B, C, M, N, K, transA, transB);
}

extern "C" __global__ __launch_bounds__(256) void gemm_fp16_f32(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    gemm_mma_body<false, float>(A, B, C, M, N, K, transA, transB);
}

extern "C" __global__ __launch_bounds__(256) void gemm_bf16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    gemm_mma_body<true, uint16_t>(A, B, C, M, N, K, transA, transB);
}

extern "C" __global__ __launch_bounds__(256) void gemm_bf16_f32(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    gemm_mma_body<true, float>(A, B, C, M, N, K, transA, transB);
}

// ============================================================================
// 3. High-Occupancy Sub-Warp Parallel FlashAttention Forward (FP32)
//    - flash_attention_fwd_f32_d64: Dedicated zero-spill dual-Q-row fast path for headDimK <= 64 && headDimV <= 64
//      Block: (128, 1, 1) -> 4 lanes/Q-row (SUBWARP=4) x 2 Q-rows/subwarp = 64 Q-rows/block!
//      Reuses every sK/sV ds_read_b128 load 2x in registers + reverse causal scheduling + 1-expf/lane online softmax.
//    - flash_attention_fwd_f32: Zero-spill general path for 1 <= headDimK, headDimV <= 256
//      Block: (128, 1, 1) -> 4 lanes/Q-row (SUBWARP=4) = 32 Q-rows/block across Wave32 & Wave64!
// ============================================================================

#define FA_MAX_D 256u

struct FaSharedD64
{
    float sK[32][68];
    float sV[32][68];
};

union FaPaddedShared
{
    FaSharedD64 d64;
    struct
    {
        float sK[16][132];
        float sV[16][132];
    } d128;
    struct
    {
        float sK[8][260];
        float sV[8][260];
    } d256;
};

__device__ __forceinline__ float fa_apply_score_modifiers(
    float rawDot,
    float scale,
    uint32_t qRow,
    uint32_t kCol,
    uint32_t b,
    uint32_t h,
    uint32_t isCausal,
    uint32_t hasMask,
    const float* __restrict__ Mask,
    uint32_t maskRank,
    uint32_t maskDim0,
    uint32_t maskDim1,
    uint32_t maskDim2,
    uint32_t maskDim3)
{
    if (isCausal != 0u && kCol > qRow)
    {
        return -INFINITY;
    }
    float s = rawDot * scale;
    if (hasMask != 0u && Mask != nullptr)
    {
        float mv = 0.0f;
        if (maskRank == 2u)
        {
            uint32_t qIdx = (maskDim0 == 1u) ? 0u : qRow;
            uint32_t kIdx = (maskDim1 == 1u) ? 0u : kCol;
            mv = Mask[(size_t)qIdx * maskDim1 + kIdx];
        }
        else if (maskRank == 3u)
        {
            uint32_t bIdx = (maskDim0 == 1u) ? 0u : b;
            uint32_t qIdx = (maskDim1 == 1u) ? 0u : qRow;
            uint32_t kIdx = (maskDim2 == 1u) ? 0u : kCol;
            mv = Mask[((size_t)bIdx * maskDim1 + qIdx) * maskDim2 + kIdx];
        }
        else if (maskRank == 4u)
        {
            uint32_t bIdx = (maskDim0 == 1u) ? 0u : b;
            uint32_t hIdx = (maskDim1 == 1u) ? 0u : h;
            uint32_t qIdx = (maskDim2 == 1u) ? 0u : qRow;
            uint32_t kIdx = (maskDim3 == 1u) ? 0u : kCol;
            mv = Mask[(((size_t)bIdx * maskDim1 + hIdx) * maskDim2 + qIdx) * maskDim3 + kIdx];
        }
        if (!isfinite(mv) && mv < 0.0f)
        {
            return -INFINITY;
        }
        s += mv;
    }
    return s;
}

__device__ __forceinline__ float fa_subwarp4_sum(float v)
{
    v += __shfl_xor(v, 2, warpSize);
    v += __shfl_xor(v, 1, warpSize);
    return v;
}

extern "C" __global__ __launch_bounds__(128) void flash_attention_fwd_f32_d64(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Mask,
    float* __restrict__ O,
    float* __restrict__ L_out,
    uint32_t batch,
    uint32_t headsQ,
    uint32_t headsKv,
    uint32_t seqQ,
    uint32_t seqK,
    uint32_t headDimK,
    uint32_t headDimV,
    float scale,
    uint32_t isCausal,
    uint32_t hasMask,
    uint32_t maskRank,
    uint32_t maskDim0,
    uint32_t maskDim1,
    uint32_t maskDim2,
    uint32_t maskDim3)
{
    __shared__ __align__(16) FaSharedD64 smem;

    uint32_t b = blockIdx.z;
    uint32_t h = blockIdx.y;
    if (b >= batch || h >= headsQ || headDimK > 64u || headDimV > 64u)
    {
        return;
    }

    uint32_t tid           = threadIdx.x;
    uint32_t subLane       = tid & 3u;           // 0..3
    uint32_t subBase       = (tid % warpSize) & ~3u;
    uint32_t qInHalf       = tid >> 2;           // 0..31 for blockDim.x=128
    uint32_t halfRows      = blockDim.x >> 2;    // 32
    uint32_t qRowsPerBlock = halfRows << 1;      // 64 Q-rows/block (Wave32 & Wave64 identical!)
    uint32_t qBlockIdx     = (isCausal != 0u && gridDim.x > 1u) ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
    uint32_t qBlockBase    = qBlockIdx * qRowsPerBlock;

    uint32_t headsPerKv = headsQ / headsKv;
    uint32_t hKv        = h / headsPerKv;

    const float* qBase = Q + ((size_t)b * headsQ + h) * seqQ * headDimK;
    const float* kBase = K + ((size_t)b * headsKv + hKv) * seqK * headDimK;
    const float* vBase = V + ((size_t)b * headsKv + hKv) * seqK * headDimV;
    float*       oBase = O + ((size_t)b * headsQ + h) * seqQ * headDimV;

    uint32_t qRowA = qBlockBase + qInHalf;
    uint32_t qRowB = qBlockBase + halfRows + qInHalf;

    uint32_t blockMaxQ = qBlockBase + qRowsPerBlock - 1u;
    if (blockMaxQ >= seqQ)
    {
        blockMaxQ = (seqQ > 0u) ? (seqQ - 1u) : 0u;
    }
    uint32_t maxK = (isCausal != 0u && seqQ > 0u) ? min(seqK, blockMaxQ + 1u) : seqK;

    float4 qa[4], qb[4], oa[4], ob[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g)
    {
        qa[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        qb[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        oa[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ob[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
        if (qRowA < seqQ)
        {
            const float* qPtr = qBase + (size_t)qRowA * headDimK;
            if (((headDimK & 3u) == 0u) && (((uintptr_t)qPtr & 15u) == 0u))
            {
                if (d < headDimK) qa[g] = *(const float4*)(qPtr + d);
            }
            else
            {
                if (d + 0u < headDimK) qa[g].x = qPtr[d + 0u];
                if (d + 1u < headDimK) qa[g].y = qPtr[d + 1u];
                if (d + 2u < headDimK) qa[g].z = qPtr[d + 2u];
                if (d + 3u < headDimK) qa[g].w = qPtr[d + 3u];
            }
        }
        if (qRowB < seqQ)
        {
            const float* qPtr = qBase + (size_t)qRowB * headDimK;
            if (((headDimK & 3u) == 0u) && (((uintptr_t)qPtr & 15u) == 0u))
            {
                if (d < headDimK) qb[g] = *(const float4*)(qPtr + d);
            }
            else
            {
                if (d + 0u < headDimK) qb[g].x = qPtr[d + 0u];
                if (d + 1u < headDimK) qb[g].y = qPtr[d + 1u];
                if (d + 2u < headDimK) qb[g].z = qPtr[d + 2u];
                if (d + 3u < headDimK) qb[g].w = qPtr[d + 3u];
            }
        }
    }

    float mA = -INFINITY, lA = 0.0f;
    float mB = -INFINITY, lB = 0.0f;

    bool vecLoadK = ((headDimK & 3u) == 0u) && (((uintptr_t)kBase & 15u) == 0u);
    bool vecLoadV = ((headDimV & 3u) == 0u) && (((uintptr_t)vBase & 15u) == 0u);
    uint32_t padDimK = (headDimK + 3u) & ~3u;
    uint32_t padDimV = (headDimV + 3u) & ~3u;

    for (uint32_t kStart = 0; kStart < maxK; kStart += 32u)
    {
        uint32_t tileLen = min(32u, maxK - kStart);

        if (vecLoadK)
        {
            uint32_t vecsPerRowK = headDimK >> 2;
            uint32_t totalVecK = tileLen * vecsPerRowK;
            for (uint32_t idx = tid; idx < totalVecK; idx += blockDim.x)
            {
                uint32_t r = idx / vecsPerRowK;
                uint32_t c4 = (idx % vecsPerRowK) << 2;
                *(float4*)(&smem.sK[r][c4]) = *(const float4*)(kBase + (size_t)(kStart + r) * headDimK + c4);
            }
        }
        else
        {
            uint32_t totalK = tileLen * padDimK;
            for (uint32_t idx = tid; idx < totalK; idx += blockDim.x)
            {
                uint32_t r = idx / padDimK;
                uint32_t c = idx % padDimK;
                smem.sK[r][c] = (c < headDimK) ? kBase[(size_t)(kStart + r) * headDimK + c] : 0.0f;
            }
        }

        if (vecLoadV)
        {
            uint32_t vecsPerRowV = headDimV >> 2;
            uint32_t totalVecV = tileLen * vecsPerRowV;
            for (uint32_t idx = tid; idx < totalVecV; idx += blockDim.x)
            {
                uint32_t r = idx / vecsPerRowV;
                uint32_t c4 = (idx % vecsPerRowV) << 2;
                *(float4*)(&smem.sV[r][c4]) = *(const float4*)(vBase + (size_t)(kStart + r) * headDimV + c4);
            }
        }
        else
        {
            uint32_t totalV = tileLen * padDimV;
            for (uint32_t idx = tid; idx < totalV; idx += blockDim.x)
            {
                uint32_t r = idx / padDimV;
                uint32_t c = idx % padDimV;
                smem.sV[r][c] = (c < headDimV) ? vBase[(size_t)(kStart + r) * headDimV + c] : 0.0f;
            }
        }

        __syncthreads();

        bool validA = (qRowA < seqQ) && !(isCausal != 0u && kStart > qRowA);
        bool validB = (qRowB < seqQ) && !(isCausal != 0u && kStart > qRowB);

        if (validA || validB)
        {
            uint32_t j = 0;
            for (; j + 4u <= tileLen; j += 4u)
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                    if (d < padDimK)
                    {
                        float4 k0 = *(const float4*)(&smem.sK[j + 0u][d]);
                        float4 k1 = *(const float4*)(&smem.sK[j + 1u][d]);
                        float4 k2 = *(const float4*)(&smem.sK[j + 2u][d]);
                        float4 k3 = *(const float4*)(&smem.sK[j + 3u][d]);

                        a0 = fmaf(qa[g].x, k0.x, fmaf(qa[g].y, k0.y, fmaf(qa[g].z, k0.z, fmaf(qa[g].w, k0.w, a0))));
                        a1 = fmaf(qa[g].x, k1.x, fmaf(qa[g].y, k1.y, fmaf(qa[g].z, k1.z, fmaf(qa[g].w, k1.w, a1))));
                        a2 = fmaf(qa[g].x, k2.x, fmaf(qa[g].y, k2.y, fmaf(qa[g].z, k2.z, fmaf(qa[g].w, k2.w, a2))));
                        a3 = fmaf(qa[g].x, k3.x, fmaf(qa[g].y, k3.y, fmaf(qa[g].z, k3.z, fmaf(qa[g].w, k3.w, a3))));

                        b0 = fmaf(qb[g].x, k0.x, fmaf(qb[g].y, k0.y, fmaf(qb[g].z, k0.z, fmaf(qb[g].w, k0.w, b0))));
                        b1 = fmaf(qb[g].x, k1.x, fmaf(qb[g].y, k1.y, fmaf(qb[g].z, k1.z, fmaf(qb[g].w, k1.w, b1))));
                        b2 = fmaf(qb[g].x, k2.x, fmaf(qb[g].y, k2.y, fmaf(qb[g].z, k2.z, fmaf(qb[g].w, k2.w, b2))));
                        b3 = fmaf(qb[g].x, k3.x, fmaf(qb[g].y, k3.y, fmaf(qb[g].z, k3.z, fmaf(qb[g].w, k3.w, b3))));
                    }
                }

                float alphaA = 1.0f, pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
                if (validA)
                {
                    a0 += __shfl_xor(a0, 2, warpSize); a1 += __shfl_xor(a1, 2, warpSize);
                    a2 += __shfl_xor(a2, 2, warpSize); a3 += __shfl_xor(a3, 2, warpSize);
                    a0 += __shfl_xor(a0, 1, warpSize); a1 += __shfl_xor(a1, 1, warpSize);
                    a2 += __shfl_xor(a2, 1, warpSize); a3 += __shfl_xor(a3, 1, warpSize);

                    float myDotA = (subLane == 0u) ? a0 : ((subLane == 1u) ? a1 : ((subLane == 2u) ? a2 : a3));
                    float mySA = fa_apply_score_modifiers(myDotA, scale, qRowA, kStart + j + subLane, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);
                    float mbA = fmaxf(mySA, __shfl_xor(mySA, 2, warpSize));
                    mbA = fmaxf(mbA, __shfl_xor(mbA, 1, warpSize));

                    float mNewA = fmaxf(mA, mbA);
                    bool pNegA = (!isfinite(mA) && mA < 0.0f);
                    bool nNegA = (!isfinite(mNewA) && mNewA < 0.0f);
                    alphaA = (pNegA || nNegA) ? 0.0f : expf(mA - mNewA);
                    float myPA = ((!isfinite(mySA) && mySA < 0.0f) || nNegA) ? 0.0f : expf(mySA - mNewA);

                    pa0 = __shfl(myPA, subBase + 0u, warpSize);
                    pa1 = __shfl(myPA, subBase + 1u, warpSize);
                    pa2 = __shfl(myPA, subBase + 2u, warpSize);
                    pa3 = __shfl(myPA, subBase + 3u, warpSize);
                    lA = alphaA * lA + (pa0 + pa1 + pa2 + pa3);
                    mA = mNewA;
                }

                float alphaB = 1.0f, pb0 = 0.0f, pb1 = 0.0f, pb2 = 0.0f, pb3 = 0.0f;
                if (validB)
                {
                    b0 += __shfl_xor(b0, 2, warpSize); b1 += __shfl_xor(b1, 2, warpSize);
                    b2 += __shfl_xor(b2, 2, warpSize); b3 += __shfl_xor(b3, 2, warpSize);
                    b0 += __shfl_xor(b0, 1, warpSize); b1 += __shfl_xor(b1, 1, warpSize);
                    b2 += __shfl_xor(b2, 1, warpSize); b3 += __shfl_xor(b3, 1, warpSize);

                    float myDotB = (subLane == 0u) ? b0 : ((subLane == 1u) ? b1 : ((subLane == 2u) ? b2 : b3));
                    float mySB = fa_apply_score_modifiers(myDotB, scale, qRowB, kStart + j + subLane, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);
                    float mbB = fmaxf(mySB, __shfl_xor(mySB, 2, warpSize));
                    mbB = fmaxf(mbB, __shfl_xor(mbB, 1, warpSize));

                    float mNewB = fmaxf(mB, mbB);
                    bool pNegB = (!isfinite(mB) && mB < 0.0f);
                    bool nNegB = (!isfinite(mNewB) && mNewB < 0.0f);
                    alphaB = (pNegB || nNegB) ? 0.0f : expf(mB - mNewB);
                    float myPB = ((!isfinite(mySB) && mySB < 0.0f) || nNegB) ? 0.0f : expf(mySB - mNewB);

                    pb0 = __shfl(myPB, subBase + 0u, warpSize);
                    pb1 = __shfl(myPB, subBase + 1u, warpSize);
                    pb2 = __shfl(myPB, subBase + 2u, warpSize);
                    pb3 = __shfl(myPB, subBase + 3u, warpSize);
                    lB = alphaB * lB + (pb0 + pb1 + pb2 + pb3);
                    mB = mNewB;
                }

                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                    if (d < padDimV)
                    {
                        float4 v0 = *(const float4*)(&smem.sV[j + 0u][d]);
                        float4 v1 = *(const float4*)(&smem.sV[j + 1u][d]);
                        float4 v2 = *(const float4*)(&smem.sV[j + 2u][d]);
                        float4 v3 = *(const float4*)(&smem.sV[j + 3u][d]);
                        if (validA)
                        {
                            oa[g].x = fmaf(pa3, v3.x, fmaf(pa2, v2.x, fmaf(pa1, v1.x, fmaf(pa0, v0.x, oa[g].x * alphaA))));
                            oa[g].y = fmaf(pa3, v3.y, fmaf(pa2, v2.y, fmaf(pa1, v1.y, fmaf(pa0, v0.y, oa[g].y * alphaA))));
                            oa[g].z = fmaf(pa3, v3.z, fmaf(pa2, v2.z, fmaf(pa1, v1.z, fmaf(pa0, v0.z, oa[g].z * alphaA))));
                            oa[g].w = fmaf(pa3, v3.w, fmaf(pa2, v2.w, fmaf(pa1, v1.w, fmaf(pa0, v0.w, oa[g].w * alphaA))));
                        }
                        if (validB)
                        {
                            ob[g].x = fmaf(pb3, v3.x, fmaf(pb2, v2.x, fmaf(pb1, v1.x, fmaf(pb0, v0.x, ob[g].x * alphaB))));
                            ob[g].y = fmaf(pb3, v3.y, fmaf(pb2, v2.y, fmaf(pb1, v1.y, fmaf(pb0, v0.y, ob[g].y * alphaB))));
                            ob[g].z = fmaf(pb3, v3.z, fmaf(pb2, v2.z, fmaf(pb1, v1.z, fmaf(pb0, v0.z, ob[g].z * alphaB))));
                            ob[g].w = fmaf(pb3, v3.w, fmaf(pb2, v2.w, fmaf(pb1, v1.w, fmaf(pb0, v0.w, ob[g].w * alphaB))));
                        }
                    }
                }
            }

            for (; j < tileLen; ++j)
            {
                float dotA = 0.0f, dotB = 0.0f;
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                    if (d < padDimK)
                    {
                        float4 kv = *(const float4*)(&smem.sK[j][d]);
                        dotA = fmaf(qa[g].x, kv.x, fmaf(qa[g].y, kv.y, fmaf(qa[g].z, kv.z, fmaf(qa[g].w, kv.w, dotA))));
                        dotB = fmaf(qb[g].x, kv.x, fmaf(qb[g].y, kv.y, fmaf(qb[g].z, kv.z, fmaf(qb[g].w, kv.w, dotB))));
                    }
                }

                float alphaA = 1.0f, pA = 0.0f;
                if (validA)
                {
                    dotA = fa_subwarp4_sum(dotA);
                    float s = fa_apply_score_modifiers(dotA, scale, qRowA, kStart + j, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);
                    float mNew = fmaxf(mA, s);
                    bool pNeg = (!isfinite(mA) && mA < 0.0f);
                    bool nNeg = (!isfinite(mNew) && mNew < 0.0f);
                    alphaA = (pNeg || nNeg) ? 0.0f : expf(mA - mNew);
                    pA = ((!isfinite(s) && s < 0.0f) || nNeg) ? 0.0f : expf(s - mNew);
                    lA = alphaA * lA + pA;
                    mA = mNew;
                }

                float alphaB = 1.0f, pB = 0.0f;
                if (validB)
                {
                    dotB = fa_subwarp4_sum(dotB);
                    float s = fa_apply_score_modifiers(dotB, scale, qRowB, kStart + j, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);
                    float mNew = fmaxf(mB, s);
                    bool pNeg = (!isfinite(mB) && mB < 0.0f);
                    bool nNeg = (!isfinite(mNew) && mNew < 0.0f);
                    alphaB = (pNeg || nNeg) ? 0.0f : expf(mB - mNew);
                    pB = ((!isfinite(s) && s < 0.0f) || nNeg) ? 0.0f : expf(s - mNew);
                    lB = alphaB * lB + pB;
                    mB = mNew;
                }

                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                    if (d < padDimV)
                    {
                        float4 vv = *(const float4*)(&smem.sV[j][d]);
                        if (validA)
                        {
                            oa[g].x = fmaf(pA, vv.x, oa[g].x * alphaA);
                            oa[g].y = fmaf(pA, vv.y, oa[g].y * alphaA);
                            oa[g].z = fmaf(pA, vv.z, oa[g].z * alphaA);
                            oa[g].w = fmaf(pA, vv.w, oa[g].w * alphaA);
                        }
                        if (validB)
                        {
                            ob[g].x = fmaf(pB, vv.x, ob[g].x * alphaB);
                            ob[g].y = fmaf(pB, vv.y, ob[g].y * alphaB);
                            ob[g].z = fmaf(pB, vv.z, ob[g].z * alphaB);
                            ob[g].w = fmaf(pB, vv.w, ob[g].w * alphaB);
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

    if (qRowA < seqQ)
    {
        float invL = (lA > 0.0f) ? (1.0f / lA) : 0.0f;
        float* oPtr = oBase + (size_t)qRowA * headDimV;
        bool vecO = ((headDimV & 3u) == 0u) && (((uintptr_t)oPtr & 15u) == 0u);
        #pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            uint32_t d = (uint32_t)g * 16u + subLane * 4u;
            if (vecO) { if (d < headDimV) *(float4*)(oPtr + d) = make_float4(oa[g].x * invL, oa[g].y * invL, oa[g].z * invL, oa[g].w * invL); }
            else
            {
                if (d + 0u < headDimV) oPtr[d + 0u] = oa[g].x * invL;
                if (d + 1u < headDimV) oPtr[d + 1u] = oa[g].y * invL;
                if (d + 2u < headDimV) oPtr[d + 2u] = oa[g].z * invL;
                if (d + 3u < headDimV) oPtr[d + 3u] = oa[g].w * invL;
            }
        }
        if (subLane == 0u && L_out != nullptr)
            L_out[((size_t)b * headsQ + h) * seqQ + qRowA] = (lA > 0.0f) ? (mA + logf(lA)) : -INFINITY;
    }
    if (qRowB < seqQ)
    {
        float invL = (lB > 0.0f) ? (1.0f / lB) : 0.0f;
        float* oPtr = oBase + (size_t)qRowB * headDimV;
        bool vecO = ((headDimV & 3u) == 0u) && (((uintptr_t)oPtr & 15u) == 0u);
        #pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            uint32_t d = (uint32_t)g * 16u + subLane * 4u;
            if (vecO) { if (d < headDimV) *(float4*)(oPtr + d) = make_float4(ob[g].x * invL, ob[g].y * invL, ob[g].z * invL, ob[g].w * invL); }
            else
            {
                if (d + 0u < headDimV) oPtr[d + 0u] = ob[g].x * invL;
                if (d + 1u < headDimV) oPtr[d + 1u] = ob[g].y * invL;
                if (d + 2u < headDimV) oPtr[d + 2u] = ob[g].z * invL;
                if (d + 3u < headDimV) oPtr[d + 3u] = ob[g].w * invL;
            }
        }
        if (subLane == 0u && L_out != nullptr)
            L_out[((size_t)b * headsQ + h) * seqQ + qRowB] = (lB > 0.0f) ? (mB + logf(lB)) : -INFINITY;
    }
}

extern "C" __global__ __launch_bounds__(128) void flash_attention_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Mask,
    float* __restrict__ O,
    float* __restrict__ L_out,
    uint32_t batch,
    uint32_t headsQ,
    uint32_t headsKv,
    uint32_t seqQ,
    uint32_t seqK,
    uint32_t headDimK,
    uint32_t headDimV,
    float scale,
    uint32_t isCausal,
    uint32_t hasMask,
    uint32_t maskRank,
    uint32_t maskDim0,
    uint32_t maskDim1,
    uint32_t maskDim2,
    uint32_t maskDim3)
{
    __shared__ __align__(16) FaPaddedShared smem;

    uint32_t b = blockIdx.z;
    uint32_t h = blockIdx.y;
    if (b >= batch || h >= headsQ || headDimK > FA_MAX_D || headDimV > FA_MAX_D)
    {
        return;
    }

    uint32_t tid           = threadIdx.x;
    uint32_t subLane       = tid & 3u;           // 0..3
    uint32_t subBase       = (tid % warpSize) & ~3u;
    uint32_t qInBlock      = tid >> 2;           // 0..31 for blockDim.x=128
    uint32_t qRowsPerBlock = blockDim.x >> 2;    // 32 Q-rows/block across Wave32 & Wave64
    uint32_t qBlockIdx     = (isCausal != 0u && gridDim.x > 1u) ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
    uint32_t qBlockBase    = qBlockIdx * qRowsPerBlock;
    uint32_t qRow          = qBlockBase + qInBlock;

    uint32_t headsPerKv = headsQ / headsKv;
    uint32_t hKv        = h / headsPerKv;

    const float* qBase = Q + ((size_t)b * headsQ + h) * seqQ * headDimK;
    const float* kBase = K + ((size_t)b * headsKv + hKv) * seqK * headDimK;
    const float* vBase = V + ((size_t)b * headsKv + hKv) * seqK * headDimV;
    float*       oBase = O + ((size_t)b * headsQ + h) * seqQ * headDimV;

    uint32_t blockMaxQ = qBlockBase + qRowsPerBlock - 1u;
    if (blockMaxQ >= seqQ)
    {
        blockMaxQ = (seqQ > 0u) ? (seqQ - 1u) : 0u;
    }
    uint32_t maxK = (isCausal != 0u && seqQ > 0u) ? min(seqK, blockMaxQ + 1u) : seqK;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    // ========================================================================
    // PATH A: headDimK <= 64 && headDimV <= 64 (BC = 32, 1-expf/lane online softmax)
    // ========================================================================
    if (headDimK <= 64u && headDimV <= 64u)
    {
        float4 qv[4], ov[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            qv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ov[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t d = (uint32_t)g * 16u + subLane * 4u;
            if (qRow < seqQ)
            {
                const float* qPtr = qBase + (size_t)qRow * headDimK;
                if (((headDimK & 3u) == 0u) && (((uintptr_t)qPtr & 15u) == 0u))
                {
                    if (d < headDimK) qv[g] = *(const float4*)(qPtr + d);
                }
                else
                {
                    if (d + 0u < headDimK) qv[g].x = qPtr[d + 0u];
                    if (d + 1u < headDimK) qv[g].y = qPtr[d + 1u];
                    if (d + 2u < headDimK) qv[g].z = qPtr[d + 2u];
                    if (d + 3u < headDimK) qv[g].w = qPtr[d + 3u];
                }
            }
        }

        bool vecLoadK = ((headDimK & 3u) == 0u) && (((uintptr_t)kBase & 15u) == 0u);
        bool vecLoadV = ((headDimV & 3u) == 0u) && (((uintptr_t)vBase & 15u) == 0u);
        uint32_t padDimK = (headDimK + 3u) & ~3u;
        uint32_t padDimV = (headDimV + 3u) & ~3u;

        for (uint32_t kStart = 0; kStart < maxK; kStart += 32u)
        {
            uint32_t tileLen = min(32u, maxK - kStart);
            if (vecLoadK)
            {
                uint32_t vecsPerRowK = headDimK >> 2;
                uint32_t totalVecK = tileLen * vecsPerRowK;
                for (uint32_t idx = tid; idx < totalVecK; idx += blockDim.x)
                {
                    uint32_t r = idx / vecsPerRowK;
                    uint32_t c4 = (idx % vecsPerRowK) << 2;
                    *(float4*)(&smem.d64.sK[r][c4]) = *(const float4*)(kBase + (size_t)(kStart + r) * headDimK + c4);
                }
            }
            else
            {
                uint32_t totalK = tileLen * padDimK;
                for (uint32_t idx = tid; idx < totalK; idx += blockDim.x)
                {
                    uint32_t r = idx / padDimK;
                    uint32_t c = idx % padDimK;
                    smem.d64.sK[r][c] = (c < headDimK) ? kBase[(size_t)(kStart + r) * headDimK + c] : 0.0f;
                }
            }

            if (vecLoadV)
            {
                uint32_t vecsPerRowV = headDimV >> 2;
                uint32_t totalVecV = tileLen * vecsPerRowV;
                for (uint32_t idx = tid; idx < totalVecV; idx += blockDim.x)
                {
                    uint32_t r = idx / vecsPerRowV;
                    uint32_t c4 = (idx % vecsPerRowV) << 2;
                    *(float4*)(&smem.d64.sV[r][c4]) = *(const float4*)(vBase + (size_t)(kStart + r) * headDimV + c4);
                }
            }
            else
            {
                uint32_t totalV = tileLen * padDimV;
                for (uint32_t idx = tid; idx < totalV; idx += blockDim.x)
                {
                    uint32_t r = idx / padDimV;
                    uint32_t c = idx % padDimV;
                    smem.d64.sV[r][c] = (c < headDimV) ? vBase[(size_t)(kStart + r) * headDimV + c] : 0.0f;
                }
            }

            __syncthreads();

            if (qRow < seqQ && !(isCausal != 0u && kStart > qRow))
            {
                uint32_t j = 0;
                for (; j + 4u <= tileLen; j += 4u)
                {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                        if (d < padDimK)
                        {
                            float4 k0 = *(const float4*)(&smem.d64.sK[j + 0u][d]);
                            float4 k1 = *(const float4*)(&smem.d64.sK[j + 1u][d]);
                            float4 k2 = *(const float4*)(&smem.d64.sK[j + 2u][d]);
                            float4 k3 = *(const float4*)(&smem.d64.sK[j + 3u][d]);
                            d0 = fmaf(qv[g].x, k0.x, fmaf(qv[g].y, k0.y, fmaf(qv[g].z, k0.z, fmaf(qv[g].w, k0.w, d0))));
                            d1 = fmaf(qv[g].x, k1.x, fmaf(qv[g].y, k1.y, fmaf(qv[g].z, k1.z, fmaf(qv[g].w, k1.w, d1))));
                            d2 = fmaf(qv[g].x, k2.x, fmaf(qv[g].y, k2.y, fmaf(qv[g].z, k2.z, fmaf(qv[g].w, k2.w, d2))));
                            d3 = fmaf(qv[g].x, k3.x, fmaf(qv[g].y, k3.y, fmaf(qv[g].z, k3.z, fmaf(qv[g].w, k3.w, d3))));
                        }
                    }
                    d0 += __shfl_xor(d0, 2, warpSize); d1 += __shfl_xor(d1, 2, warpSize);
                    d2 += __shfl_xor(d2, 2, warpSize); d3 += __shfl_xor(d3, 2, warpSize);
                    d0 += __shfl_xor(d0, 1, warpSize); d1 += __shfl_xor(d1, 1, warpSize);
                    d2 += __shfl_xor(d2, 1, warpSize); d3 += __shfl_xor(d3, 1, warpSize);

                    float myDot = (subLane == 0u) ? d0 : ((subLane == 1u) ? d1 : ((subLane == 2u) ? d2 : d3));
                    float myS = fa_apply_score_modifiers(myDot, scale, qRow, kStart + j + subLane, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);
                    float mb = fmaxf(myS, __shfl_xor(myS, 2, warpSize));
                    mb = fmaxf(mb, __shfl_xor(mb, 1, warpSize));

                    float m_new = fmaxf(m_prev, mb);
                    bool pNeg = (!isfinite(m_prev) && m_prev < 0.0f);
                    bool nNeg = (!isfinite(m_new) && m_new < 0.0f);
                    float alpha = (pNeg || nNeg) ? 0.0f : expf(m_prev - m_new);
                    float myP = ((!isfinite(myS) && myS < 0.0f) || nNeg) ? 0.0f : expf(myS - m_new);

                    float p0 = __shfl(myP, subBase + 0u, warpSize);
                    float p1 = __shfl(myP, subBase + 1u, warpSize);
                    float p2 = __shfl(myP, subBase + 2u, warpSize);
                    float p3 = __shfl(myP, subBase + 3u, warpSize);
                    l_prev = alpha * l_prev + (p0 + p1 + p2 + p3);
                    m_prev = m_new;

                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                        if (d < padDimV)
                        {
                            float4 v0 = *(const float4*)(&smem.d64.sV[j + 0u][d]);
                            float4 v1 = *(const float4*)(&smem.d64.sV[j + 1u][d]);
                            float4 v2 = *(const float4*)(&smem.d64.sV[j + 2u][d]);
                            float4 v3 = *(const float4*)(&smem.d64.sV[j + 3u][d]);
                            ov[g].x = fmaf(p3, v3.x, fmaf(p2, v2.x, fmaf(p1, v1.x, fmaf(p0, v0.x, ov[g].x * alpha))));
                            ov[g].y = fmaf(p3, v3.y, fmaf(p2, v2.y, fmaf(p1, v1.y, fmaf(p0, v0.y, ov[g].y * alpha))));
                            ov[g].z = fmaf(p3, v3.z, fmaf(p2, v2.z, fmaf(p1, v1.z, fmaf(p0, v0.z, ov[g].z * alpha))));
                            ov[g].w = fmaf(p3, v3.w, fmaf(p2, v2.w, fmaf(p1, v1.w, fmaf(p0, v0.w, ov[g].w * alpha))));
                        }
                    }
                }

                for (; j < tileLen; ++j)
                {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                        if (d < padDimK)
                        {
                            float4 kv = *(const float4*)(&smem.d64.sK[j][d]);
                            dot = fmaf(qv[g].x, kv.x, fmaf(qv[g].y, kv.y, fmaf(qv[g].z, kv.z, fmaf(qv[g].w, kv.w, dot))));
                        }
                    }
                    dot = fa_subwarp4_sum(dot);
                    float s = fa_apply_score_modifiers(dot, scale, qRow, kStart + j, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);

                    float m_new = fmaxf(m_prev, s);
                    bool pNeg = (!isfinite(m_prev) && m_prev < 0.0f);
                    bool nNeg = (!isfinite(m_new) && m_new < 0.0f);
                    float alpha = (pNeg || nNeg) ? 0.0f : expf(m_prev - m_new);
                    float p = ((!isfinite(s) && s < 0.0f) || nNeg) ? 0.0f : expf(s - m_new);
                    l_prev = alpha * l_prev + p;
                    m_prev = m_new;

                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                        if (d < padDimV)
                        {
                            float4 vv = *(const float4*)(&smem.d64.sV[j][d]);
                            ov[g].x = fmaf(p, vv.x, ov[g].x * alpha);
                            ov[g].y = fmaf(p, vv.y, ov[g].y * alpha);
                            ov[g].z = fmaf(p, vv.z, ov[g].z * alpha);
                            ov[g].w = fmaf(p, vv.w, ov[g].w * alpha);
                        }
                    }
                }
            }

            __syncthreads();
        }

        if (qRow < seqQ)
        {
            float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
            float* oPtr = oBase + (size_t)qRow * headDimV;
            bool vecO = ((headDimV & 3u) == 0u) && (((uintptr_t)oPtr & 15u) == 0u);
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                if (vecO) { if (d < headDimV) *(float4*)(oPtr + d) = make_float4(ov[g].x * invL, ov[g].y * invL, ov[g].z * invL, ov[g].w * invL); }
                else
                {
                    if (d + 0u < headDimV) oPtr[d + 0u] = ov[g].x * invL;
                    if (d + 1u < headDimV) oPtr[d + 1u] = ov[g].y * invL;
                    if (d + 2u < headDimV) oPtr[d + 2u] = ov[g].z * invL;
                    if (d + 3u < headDimV) oPtr[d + 3u] = ov[g].w * invL;
                }
            }
            if (subLane == 0u && L_out != nullptr)
                L_out[((size_t)b * headsQ + h) * seqQ + qRow] = (l_prev > 0.0f) ? (m_prev + logf(l_prev)) : -INFINITY;
        }
        return;
    }

    // ========================================================================
    // PATH B: headDimK <= 128 && headDimV <= 128 (BC = 16, float4 register Q/O)
    // ========================================================================
    if (headDimK <= 128u && headDimV <= 128u)
    {
        float4 qv[8], ov[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g)
        {
            qv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ov[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t d = (uint32_t)g * 16u + subLane * 4u;
            if (qRow < seqQ)
            {
                const float* qRowPtr = qBase + (size_t)qRow * headDimK;
                if (d + 0u < headDimK) qv[g].x = qRowPtr[d + 0u];
                if (d + 1u < headDimK) qv[g].y = qRowPtr[d + 1u];
                if (d + 2u < headDimK) qv[g].z = qRowPtr[d + 2u];
                if (d + 3u < headDimK) qv[g].w = qRowPtr[d + 3u];
            }
        }

        uint32_t padDimK = (headDimK + 3u) & ~3u;
        uint32_t padDimV = (headDimV + 3u) & ~3u;

        for (uint32_t kStart = 0; kStart < maxK; kStart += 16u)
        {
            uint32_t tileLen = min(16u, maxK - kStart);
            uint32_t totalK = tileLen * padDimK;
            for (uint32_t idx = tid; idx < totalK; idx += blockDim.x)
            {
                uint32_t r = idx / padDimK;
                uint32_t c = idx % padDimK;
                smem.d128.sK[r][c] = (c < headDimK) ? kBase[(size_t)(kStart + r) * headDimK + c] : 0.0f;
            }
            uint32_t totalV = tileLen * padDimV;
            for (uint32_t idx = tid; idx < totalV; idx += blockDim.x)
            {
                uint32_t r = idx / padDimV;
                uint32_t c = idx % padDimV;
                smem.d128.sV[r][c] = (c < headDimV) ? vBase[(size_t)(kStart + r) * headDimV + c] : 0.0f;
            }
            __syncthreads();

            if (qRow < seqQ && !(isCausal != 0u && kStart > qRow))
            {
                for (uint32_t j = 0; j < tileLen; ++j)
                {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                        if (d < padDimK)
                        {
                            float4 kv = *(const float4*)(&smem.d128.sK[j][d]);
                            dot = fmaf(qv[g].x, kv.x, fmaf(qv[g].y, kv.y, fmaf(qv[g].z, kv.z, fmaf(qv[g].w, kv.w, dot))));
                        }
                    }
                    dot = fa_subwarp4_sum(dot);
                    float s = fa_apply_score_modifiers(dot, scale, qRow, kStart + j, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);

                    float m_new = fmaxf(m_prev, s);
                    bool prevNegInf = (!isfinite(m_prev) && m_prev < 0.0f);
                    bool newNegInf  = (!isfinite(m_new) && m_new < 0.0f);
                    float alpha = (prevNegInf || newNegInf) ? 0.0f : expf(m_prev - m_new);
                    float p = ((!isfinite(s) && s < 0.0f) || newNegInf) ? 0.0f : expf(s - m_new);

                    l_prev = alpha * l_prev + p;
                    m_prev = m_new;

                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                        if (d < padDimV)
                        {
                            float4 vv = *(const float4*)(&smem.d128.sV[j][d]);
                            ov[g].x = fmaf(p, vv.x, ov[g].x * alpha);
                            ov[g].y = fmaf(p, vv.y, ov[g].y * alpha);
                            ov[g].z = fmaf(p, vv.z, ov[g].z * alpha);
                            ov[g].w = fmaf(p, vv.w, ov[g].w * alpha);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (qRow < seqQ)
        {
            float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
            float* oRowPtr = oBase + (size_t)qRow * headDimV;
            #pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                uint32_t d = (uint32_t)g * 16u + subLane * 4u;
                if (d + 0u < headDimV) oRowPtr[d + 0u] = ov[g].x * invL;
                if (d + 1u < headDimV) oRowPtr[d + 1u] = ov[g].y * invL;
                if (d + 2u < headDimV) oRowPtr[d + 2u] = ov[g].z * invL;
                if (d + 3u < headDimV) oRowPtr[d + 3u] = ov[g].w * invL;
            }
            if (subLane == 0u && L_out != nullptr)
                L_out[((size_t)b * headsQ + h) * seqQ + qRow] = (l_prev > 0.0f) ? (m_prev + logf(l_prev)) : -INFINITY;
        }
        return;
    }

    // ========================================================================
    // PATH C: 128 < max(headDimK, headDimV) <= 256 (BC = 8)
    // ========================================================================
    if (qRow < seqQ)
    {
        float* oRowPtr = oBase + (size_t)qRow * headDimV;
        for (uint32_t d = subLane; d < headDimV; d += 4u) oRowPtr[d] = 0.0f;
    }

    for (uint32_t kStart = 0; kStart < maxK; kStart += 8u)
    {
        uint32_t tileLen = min(8u, maxK - kStart);
        uint32_t totalK = tileLen * headDimK;
        for (uint32_t idx = tid; idx < totalK; idx += blockDim.x)
        {
            uint32_t r = idx / headDimK;
            uint32_t c = idx % headDimK;
            smem.d256.sK[r][c] = kBase[(size_t)(kStart + r) * headDimK + c];
        }
        uint32_t totalV = tileLen * headDimV;
        for (uint32_t idx = tid; idx < totalV; idx += blockDim.x)
        {
            uint32_t r = idx / headDimV;
            uint32_t c = idx % headDimV;
            smem.d256.sV[r][c] = vBase[(size_t)(kStart + r) * headDimV + c];
        }
        __syncthreads();

        if (qRow < seqQ && !(isCausal != 0u && kStart > qRow))
        {
            const float* qRowPtr = qBase + (size_t)qRow * headDimK;
            float*       oRowPtr = oBase + (size_t)qRow * headDimV;
            for (uint32_t j = 0; j < tileLen; ++j)
            {
                float dot = 0.0f;
                for (uint32_t d = subLane; d < headDimK; d += 4u)
                    dot = fmaf(qRowPtr[d], smem.d256.sK[j][d], dot);
                dot = fa_subwarp4_sum(dot);
                float s = fa_apply_score_modifiers(dot, scale, qRow, kStart + j, b, h, isCausal, hasMask, Mask, maskRank, maskDim0, maskDim1, maskDim2, maskDim3);

                float m_new = fmaxf(m_prev, s);
                bool prevNegInf = (!isfinite(m_prev) && m_prev < 0.0f);
                bool newNegInf  = (!isfinite(m_new) && m_new < 0.0f);
                float alpha = (prevNegInf || newNegInf) ? 0.0f : expf(m_prev - m_new);
                float p = ((!isfinite(s) && s < 0.0f) || newNegInf) ? 0.0f : expf(s - m_new);

                l_prev = alpha * l_prev + p;
                m_prev = m_new;

                for (uint32_t d = subLane; d < headDimV; d += 4u)
                    oRowPtr[d] = fmaf(p, smem.d256.sV[j][d], oRowPtr[d] * alpha);
            }
        }
        __syncthreads();
    }

    if (qRow < seqQ)
    {
        float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        float* oRowPtr = oBase + (size_t)qRow * headDimV;
        for (uint32_t d = subLane; d < headDimV; d += 4u) oRowPtr[d] *= invL;
        if (subLane == 0u && L_out != nullptr)
            L_out[((size_t)b * headsQ + h) * seqQ + qRow] = (l_prev > 0.0f) ? (m_prev + logf(l_prev)) : -INFINITY;
    }
}
