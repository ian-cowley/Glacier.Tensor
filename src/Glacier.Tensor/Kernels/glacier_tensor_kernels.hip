// <copyright file="glacier_tensor_kernels.hip" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

#define BM 64u
#define BN 64u
#define BK 16u
#define TM 4u
#define TN 4u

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

extern "C" __global__ void gemm_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    uint32_t linearTid = threadIdx.y * 16u + threadIdx.x;
    uint32_t threadRow = threadIdx.y * TM;
    uint32_t threadCol = threadIdx.x * TN;
    uint32_t tileRowBase = blockIdx.y * BM;
    uint32_t tileColBase = blockIdx.x * BN;

    float acc[TM][TN];
    for (uint32_t r = 0; r < TM; ++r)
        for (uint32_t c = 0; c < TN; ++c)
            acc[r][c] = 0.0f;

    uint32_t numTiles = (K + BK - 1u) / BK;
    for (uint32_t t = 0; t < numTiles; ++t)
    {
        uint32_t kBase = t * BK;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            uint32_t idxA = linearTid + i * 256u;
            uint32_t rowA = idxA / BK;
            uint32_t colA = idxA % BK;
            uint32_t gRowA = tileRowBase + rowA;
            uint32_t gColA = kBase + colA;
            float valA = 0.0f;
            if (gRowA < M && gColA < K)
            {
                size_t offsetA = (transA == 0u)
                    ? ((size_t)gRowA * K + gColA)
                    : ((size_t)gColA * M + gRowA);
                valA = A[offsetA];
            }
            sA[idxA] = valA;

            uint32_t idxB = linearTid + i * 256u;
            uint32_t rowB = idxB / BN;
            uint32_t colB = idxB % BN;
            uint32_t gRowB = kBase + rowB;
            uint32_t gColB = tileColBase + colB;
            float valB = 0.0f;
            if (gRowB < K && gColB < N)
            {
                size_t offsetB = (transB == 0u)
                    ? ((size_t)gRowB * N + gColB)
                    : ((size_t)gColB * K + gRowB);
                valB = B[offsetB];
            }
            sB[idxB] = valB;
        }

        __syncthreads();

        for (uint32_t k = 0; k < BK; ++k)
        {
            float aReg[TM];
            float bReg[TN];
            for (uint32_t r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + k];
            for (uint32_t c = 0; c < TN; ++c) bReg[c] = sB[k * BN + threadCol + c];
            for (uint32_t r = 0; r < TM; ++r)
                for (uint32_t c = 0; c < TN; ++c)
                    acc[r][c] = fmaf(aReg[r], bReg[c], acc[r][c]);
        }

        __syncthreads();
    }

    uint32_t globalRowBase = tileRowBase + threadRow;
    uint32_t globalColBase = tileColBase + threadCol;
    for (uint32_t r = 0; r < TM; ++r)
    {
        uint32_t cr = globalRowBase + r;
        if (cr < M)
        {
            for (uint32_t c = 0; c < TN; ++c)
            {
                uint32_t cc = globalColBase + c;
                if (cc < N)
                {
                    C[(size_t)cr * N + cc] = acc[r][c];
                }
            }
        }
    }
}

extern "C" __global__ void gemm_fp16_f16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    uint32_t linearTid = threadIdx.y * 16u + threadIdx.x;
    uint32_t threadRow = threadIdx.y * TM;
    uint32_t threadCol = threadIdx.x * TN;
    uint32_t tileRowBase = blockIdx.y * BM;
    uint32_t tileColBase = blockIdx.x * BN;

    float acc[TM][TN];
    for (uint32_t r = 0; r < TM; ++r)
        for (uint32_t c = 0; c < TN; ++c)
            acc[r][c] = 0.0f;

    uint32_t numTiles = (K + BK - 1u) / BK;
    for (uint32_t t = 0; t < numTiles; ++t)
    {
        uint32_t kBase = t * BK;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            uint32_t idxA = linearTid + i * 256u;
            uint32_t rowA = idxA / BK;
            uint32_t colA = idxA % BK;
            uint32_t gRowA = tileRowBase + rowA;
            uint32_t gColA = kBase + colA;
            float valA = 0.0f;
            if (gRowA < M && gColA < K)
            {
                size_t offsetA = (transA == 0u)
                    ? ((size_t)gRowA * K + gColA)
                    : ((size_t)gColA * M + gRowA);
                valA = fp16_bits_to_f32(A[offsetA]);
            }
            sA[idxA] = valA;

            uint32_t idxB = linearTid + i * 256u;
            uint32_t rowB = idxB / BN;
            uint32_t colB = idxB % BN;
            uint32_t gRowB = kBase + rowB;
            uint32_t gColB = tileColBase + colB;
            float valB = 0.0f;
            if (gRowB < K && gColB < N)
            {
                size_t offsetB = (transB == 0u)
                    ? ((size_t)gRowB * N + gColB)
                    : ((size_t)gColB * K + gRowB);
                valB = fp16_bits_to_f32(B[offsetB]);
            }
            sB[idxB] = valB;
        }

        __syncthreads();

        for (uint32_t k = 0; k < BK; ++k)
        {
            float aReg[TM];
            float bReg[TN];
            for (uint32_t r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + k];
            for (uint32_t c = 0; c < TN; ++c) bReg[c] = sB[k * BN + threadCol + c];
            for (uint32_t r = 0; r < TM; ++r)
                for (uint32_t c = 0; c < TN; ++c)
                    acc[r][c] = fmaf(aReg[r], bReg[c], acc[r][c]);
        }

        __syncthreads();
    }

    uint32_t globalRowBase = tileRowBase + threadRow;
    uint32_t globalColBase = tileColBase + threadCol;
    for (uint32_t r = 0; r < TM; ++r)
    {
        uint32_t cr = globalRowBase + r;
        if (cr < M)
        {
            for (uint32_t c = 0; c < TN; ++c)
            {
                uint32_t cc = globalColBase + c;
                if (cc < N)
                {
                    C[(size_t)cr * N + cc] = f32_to_fp16_bits(acc[r][c]);
                }
            }
        }
    }
}

extern "C" __global__ void gemm_fp16_f32(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    uint32_t linearTid = threadIdx.y * 16u + threadIdx.x;
    uint32_t threadRow = threadIdx.y * TM;
    uint32_t threadCol = threadIdx.x * TN;
    uint32_t tileRowBase = blockIdx.y * BM;
    uint32_t tileColBase = blockIdx.x * BN;

    float acc[TM][TN];
    for (uint32_t r = 0; r < TM; ++r)
        for (uint32_t c = 0; c < TN; ++c)
            acc[r][c] = 0.0f;

    uint32_t numTiles = (K + BK - 1u) / BK;
    for (uint32_t t = 0; t < numTiles; ++t)
    {
        uint32_t kBase = t * BK;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            uint32_t idxA = linearTid + i * 256u;
            uint32_t rowA = idxA / BK;
            uint32_t colA = idxA % BK;
            uint32_t gRowA = tileRowBase + rowA;
            uint32_t gColA = kBase + colA;
            float valA = 0.0f;
            if (gRowA < M && gColA < K)
            {
                size_t offsetA = (transA == 0u)
                    ? ((size_t)gRowA * K + gColA)
                    : ((size_t)gColA * M + gRowA);
                valA = fp16_bits_to_f32(A[offsetA]);
            }
            sA[idxA] = valA;

            uint32_t idxB = linearTid + i * 256u;
            uint32_t rowB = idxB / BN;
            uint32_t colB = idxB % BN;
            uint32_t gRowB = kBase + rowB;
            uint32_t gColB = tileColBase + colB;
            float valB = 0.0f;
            if (gRowB < K && gColB < N)
            {
                size_t offsetB = (transB == 0u)
                    ? ((size_t)gRowB * N + gColB)
                    : ((size_t)gColB * K + gRowB);
                valB = fp16_bits_to_f32(B[offsetB]);
            }
            sB[idxB] = valB;
        }

        __syncthreads();

        for (uint32_t k = 0; k < BK; ++k)
        {
            float aReg[TM];
            float bReg[TN];
            for (uint32_t r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + k];
            for (uint32_t c = 0; c < TN; ++c) bReg[c] = sB[k * BN + threadCol + c];
            for (uint32_t r = 0; r < TM; ++r)
                for (uint32_t c = 0; c < TN; ++c)
                    acc[r][c] = fmaf(aReg[r], bReg[c], acc[r][c]);
        }

        __syncthreads();
    }

    uint32_t globalRowBase = tileRowBase + threadRow;
    uint32_t globalColBase = tileColBase + threadCol;
    for (uint32_t r = 0; r < TM; ++r)
    {
        uint32_t cr = globalRowBase + r;
        if (cr < M)
        {
            for (uint32_t c = 0; c < TN; ++c)
            {
                uint32_t cc = globalColBase + c;
                if (cc < N)
                {
                    C[(size_t)cr * N + cc] = acc[r][c];
                }
            }
        }
    }
}

extern "C" __global__ void gemm_bf16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    uint32_t linearTid = threadIdx.y * 16u + threadIdx.x;
    uint32_t threadRow = threadIdx.y * TM;
    uint32_t threadCol = threadIdx.x * TN;
    uint32_t tileRowBase = blockIdx.y * BM;
    uint32_t tileColBase = blockIdx.x * BN;

    float acc[TM][TN];
    for (uint32_t r = 0; r < TM; ++r)
        for (uint32_t c = 0; c < TN; ++c)
            acc[r][c] = 0.0f;

    uint32_t numTiles = (K + BK - 1u) / BK;
    for (uint32_t t = 0; t < numTiles; ++t)
    {
        uint32_t kBase = t * BK;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            uint32_t idxA = linearTid + i * 256u;
            uint32_t rowA = idxA / BK;
            uint32_t colA = idxA % BK;
            uint32_t gRowA = tileRowBase + rowA;
            uint32_t gColA = kBase + colA;
            float valA = 0.0f;
            if (gRowA < M && gColA < K)
            {
                size_t offsetA = (transA == 0u)
                    ? ((size_t)gRowA * K + gColA)
                    : ((size_t)gColA * M + gRowA);
                valA = bf16_to_f32(A[offsetA]);
            }
            sA[idxA] = valA;

            uint32_t idxB = linearTid + i * 256u;
            uint32_t rowB = idxB / BN;
            uint32_t colB = idxB % BN;
            uint32_t gRowB = kBase + rowB;
            uint32_t gColB = tileColBase + colB;
            float valB = 0.0f;
            if (gRowB < K && gColB < N)
            {
                size_t offsetB = (transB == 0u)
                    ? ((size_t)gRowB * N + gColB)
                    : ((size_t)gColB * K + gRowB);
                valB = bf16_to_f32(B[offsetB]);
            }
            sB[idxB] = valB;
        }

        __syncthreads();

        for (uint32_t k = 0; k < BK; ++k)
        {
            float aReg[TM];
            float bReg[TN];
            for (uint32_t r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + k];
            for (uint32_t c = 0; c < TN; ++c) bReg[c] = sB[k * BN + threadCol + c];
            for (uint32_t r = 0; r < TM; ++r)
                for (uint32_t c = 0; c < TN; ++c)
                    acc[r][c] = fmaf(aReg[r], bReg[c], acc[r][c]);
        }

        __syncthreads();
    }

    uint32_t globalRowBase = tileRowBase + threadRow;
    uint32_t globalColBase = tileColBase + threadCol;
    for (uint32_t r = 0; r < TM; ++r)
    {
        uint32_t cr = globalRowBase + r;
        if (cr < M)
        {
            for (uint32_t c = 0; c < TN; ++c)
            {
                uint32_t cc = globalColBase + c;
                if (cc < N)
                {
                    C[(size_t)cr * N + cc] = f32_to_bf16(acc[r][c]);
                }
            }
        }
    }
}

extern "C" __global__ void gemm_bf16_f32(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t transA,
    uint32_t transB)
{
    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    uint32_t linearTid = threadIdx.y * 16u + threadIdx.x;
    uint32_t threadRow = threadIdx.y * TM;
    uint32_t threadCol = threadIdx.x * TN;
    uint32_t tileRowBase = blockIdx.y * BM;
    uint32_t tileColBase = blockIdx.x * BN;

    float acc[TM][TN];
    for (uint32_t r = 0; r < TM; ++r)
        for (uint32_t c = 0; c < TN; ++c)
            acc[r][c] = 0.0f;

    uint32_t numTiles = (K + BK - 1u) / BK;
    for (uint32_t t = 0; t < numTiles; ++t)
    {
        uint32_t kBase = t * BK;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            uint32_t idxA = linearTid + i * 256u;
            uint32_t rowA = idxA / BK;
            uint32_t colA = idxA % BK;
            uint32_t gRowA = tileRowBase + rowA;
            uint32_t gColA = kBase + colA;
            float valA = 0.0f;
            if (gRowA < M && gColA < K)
            {
                size_t offsetA = (transA == 0u)
                    ? ((size_t)gRowA * K + gColA)
                    : ((size_t)gColA * M + gRowA);
                valA = bf16_to_f32(A[offsetA]);
            }
            sA[idxA] = valA;

            uint32_t idxB = linearTid + i * 256u;
            uint32_t rowB = idxB / BN;
            uint32_t colB = idxB % BN;
            uint32_t gRowB = kBase + rowB;
            uint32_t gColB = tileColBase + colB;
            float valB = 0.0f;
            if (gRowB < K && gColB < N)
            {
                size_t offsetB = (transB == 0u)
                    ? ((size_t)gRowB * N + gColB)
                    : ((size_t)gColB * K + gRowB);
                valB = bf16_to_f32(B[offsetB]);
            }
            sB[idxB] = valB;
        }

        __syncthreads();

        for (uint32_t k = 0; k < BK; ++k)
        {
            float aReg[TM];
            float bReg[TN];
            for (uint32_t r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + k];
            for (uint32_t c = 0; c < TN; ++c) bReg[c] = sB[k * BN + threadCol + c];
            for (uint32_t r = 0; r < TM; ++r)
                for (uint32_t c = 0; c < TN; ++c)
                    acc[r][c] = fmaf(aReg[r], bReg[c], acc[r][c]);
        }

        __syncthreads();
    }

    uint32_t globalRowBase = tileRowBase + threadRow;
    uint32_t globalColBase = tileColBase + threadCol;
    for (uint32_t r = 0; r < TM; ++r)
    {
        uint32_t cr = globalRowBase + r;
        if (cr < M)
        {
            for (uint32_t c = 0; c < TN; ++c)
            {
                uint32_t cc = globalColBase + c;
                if (cc < N)
                {
                    C[(size_t)cr * N + cc] = acc[r][c];
                }
            }
        }
    }
}

#define FA_BC 16u
#define FA_MAX_D 256u

// Wave32/Wave64-safe FlashAttention-style tiled online-softmax kernel.
// Grid: (ceil(seqQ / (128 / warpSize)), headsQ, batch), Block: (128, 1, 1).
extern "C" __global__ void flash_attention_fwd_f32(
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
    __shared__ float s_K[FA_BC * FA_MAX_D];
    __shared__ float s_V[FA_BC * FA_MAX_D];
    __shared__ float s_scores[4u * FA_BC];

    uint32_t b = blockIdx.z;
    uint32_t h = blockIdx.y;
    if (b >= batch || h >= headsQ || headDimK > FA_MAX_D || headDimV > FA_MAX_D)
    {
        return;
    }

    uint32_t tid = threadIdx.x;
    uint32_t warpId = tid / warpSize;
    uint32_t lane = tid & (warpSize - 1u);
    uint32_t warpsPerBlock = blockDim.x / warpSize;
    uint32_t qRow = blockIdx.x * warpsPerBlock + warpId;

    uint32_t headsPerKv = headsQ / headsKv;
    uint32_t hKv = h / headsPerKv;

    const float* qBase = Q + ((size_t)b * headsQ + h) * seqQ * headDimK;
    const float* kBase = K + ((size_t)b * headsKv + hKv) * seqK * headDimK;
    const float* vBase = V + ((size_t)b * headsKv + hKv) * seqK * headDimV;
    float* oBase = O + ((size_t)b * headsQ + h) * seqQ * headDimV;

    float q_reg[8];
    float o_reg[8];
    for (uint32_t r = 0; r < 8u; ++r)
    {
        q_reg[r] = 0.0f;
        o_reg[r] = 0.0f;
        uint32_t d = lane + r * warpSize;
        if (qRow < seqQ && d < headDimK)
        {
            q_reg[r] = qBase[(size_t)qRow * headDimK + d];
        }
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    uint32_t blockMaxQ = blockIdx.x * warpsPerBlock + warpsPerBlock - 1u;
    if (blockMaxQ >= seqQ)
    {
        blockMaxQ = (seqQ > 0u) ? (seqQ - 1u) : 0u;
    }
    uint32_t maxK = (isCausal != 0u && seqQ > 0u) ? min(seqK, blockMaxQ + 1u) : seqK;

    for (uint32_t kStart = 0; kStart < maxK; kStart += FA_BC)
    {
        uint32_t tileLen = min(FA_BC, maxK - kStart);

        uint32_t totalK = tileLen * headDimK;
        for (uint32_t idx = tid; idx < totalK; idx += blockDim.x)
        {
            uint32_t r = idx / headDimK;
            uint32_t c = idx % headDimK;
            s_K[r * headDimK + c] = kBase[(size_t)(kStart + r) * headDimK + c];
        }

        uint32_t totalV = tileLen * headDimV;
        for (uint32_t idx = tid; idx < totalV; idx += blockDim.x)
        {
            uint32_t r = idx / headDimV;
            uint32_t c = idx % headDimV;
            s_V[r * headDimV + c] = vBase[(size_t)(kStart + r) * headDimV + c];
        }

        __syncthreads();

        for (uint32_t j = 0; j < tileLen; ++j)
        {
            float partial = 0.0f;
            if (qRow < seqQ)
            {
                const float* kRowPtr = s_K + j * headDimK;
                for (uint32_t r = 0; r < 8u; ++r)
                {
                    uint32_t d = lane + r * warpSize;
                    if (d < headDimK)
                    {
                        partial = fmaf(q_reg[r], kRowPtr[d], partial);
                    }
                }
            }

            for (uint32_t off = warpSize >> 1; off > 0u; off >>= 1)
            {
                partial += __shfl_xor(partial, off);
            }

            if (lane == 0u && qRow < seqQ)
            {
                uint32_t kCol = kStart + j;
                float s = partial * scale;
                if (hasMask != 0u && Mask != nullptr)
                {
                    if (maskRank == 2u)
                    {
                        uint32_t qIdx = (maskDim0 == 1u) ? 0u : qRow;
                        uint32_t kIdx = (maskDim1 == 1u) ? 0u : kCol;
                        s += Mask[(size_t)qIdx * maskDim1 + kIdx];
                    }
                    else if (maskRank == 3u)
                    {
                        uint32_t bIdx = (maskDim0 == 1u) ? 0u : b;
                        uint32_t qIdx = (maskDim1 == 1u) ? 0u : qRow;
                        uint32_t kIdx = (maskDim2 == 1u) ? 0u : kCol;
                        s += Mask[((size_t)bIdx * maskDim1 + qIdx) * maskDim2 + kIdx];
                    }
                    else if (maskRank == 4u)
                    {
                        uint32_t bIdx = (maskDim0 == 1u) ? 0u : b;
                        uint32_t hIdx = (maskDim1 == 1u) ? 0u : h;
                        uint32_t qIdx = (maskDim2 == 1u) ? 0u : qRow;
                        uint32_t kIdx = (maskDim3 == 1u) ? 0u : kCol;
                        s += Mask[(((size_t)bIdx * maskDim1 + hIdx) * maskDim2 + qIdx) * maskDim3 + kIdx];
                    }
                }
                if (isCausal != 0u && kCol > qRow)
                {
                    s = -INFINITY;
                }
                s_scores[warpId * FA_BC + j] = s;
            }
        }

        __syncthreads();

        if (qRow < seqQ)
        {
            float m_tile = -INFINITY;
            for (uint32_t j = 0; j < tileLen; ++j)
            {
                float s = s_scores[warpId * FA_BC + j];
                if (s > m_tile) m_tile = s;
            }

            float m_new = fmaxf(m_prev, m_tile);
            bool prevNegInf = (!isfinite(m_prev) && m_prev < 0.0f);
            bool newNegInf = (!isfinite(m_new) && m_new < 0.0f);
            float alpha = (prevNegInf || newNegInf) ? 0.0f : expf(m_prev - m_new);

            float p_vals[FA_BC];
            float l_tile = 0.0f;
            for (uint32_t j = 0; j < tileLen; ++j)
            {
                float s = s_scores[warpId * FA_BC + j];
                bool sNegInf = (!isfinite(s) && s < 0.0f);
                float p = (sNegInf || newNegInf) ? 0.0f : expf(s - m_new);
                p_vals[j] = p;
                l_tile += p;
            }

            l_prev = alpha * l_prev + l_tile;
            m_prev = m_new;

            for (uint32_t r = 0; r < 8u; ++r)
            {
                uint32_t d = lane + r * warpSize;
                if (d < headDimV)
                {
                    float acc = o_reg[r] * alpha;
                    for (uint32_t j = 0; j < tileLen; ++j)
                    {
                        acc = fmaf(p_vals[j], s_V[j * headDimV + d], acc);
                    }
                    o_reg[r] = acc;
                }
            }
        }

        __syncthreads();
    }

    if (qRow < seqQ)
    {
        float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
        for (uint32_t r = 0; r < 8u; ++r)
        {
            uint32_t d = lane + r * warpSize;
            if (d < headDimV)
            {
                oBase[(size_t)qRow * headDimV + d] = o_reg[r] * invL;
            }
        }
        if (lane == 0u && L_out != nullptr)
        {
            L_out[((size_t)b * headsQ + h) * seqQ + qRow] = (l_prev > 0.0f) ? (m_prev + logf(l_prev)) : -INFINITY;
        }
    }
}
