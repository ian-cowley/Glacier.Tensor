// <copyright file="glacier_tensor_sm80.cu" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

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

// 16x16x16 WMMA Tensor Core BF16 GEMM (BFloat16 * BFloat16 -> float) on Ampere/Ada (sm_80+).
// Grid: (ceil(M/16), ceil(N/16), 1), Block: (32, 1, 1).
extern "C" __global__ void tensor_core_gemm_bf16_f32(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    float* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    uint32_t tileRow = blockIdx.x * 16u;
    uint32_t tileCol = blockIdx.y * 16u;
    if (tileRow >= M || tileCol >= N) return;

    __shared__ __nv_bfloat16 s_a[256];
    __shared__ __nv_bfloat16 s_b[256];
    __shared__ float s_c[256];

    uint32_t tid = threadIdx.x;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);

    for (uint32_t kBase = 0; kBase < K; kBase += 16u)
    {
        for (uint32_t idx = tid; idx < 256u; idx += 32u)
        {
            uint32_t r = idx >> 4;
            uint32_t c = idx & 15u;

            uint32_t grA = tileRow + r;
            uint32_t gcA = kBase + c;
            __nv_bfloat16 va = zero_bf;
            if (grA < M && gcA < K)
            {
                __nv_bfloat16_raw ra;
                ra.x = A[(size_t)grA * K + gcA];
                va = __nv_bfloat16(ra);
            }
            s_a[idx] = va;

            uint32_t grB = kBase + r;
            uint32_t gcB = tileCol + c;
            __nv_bfloat16 vb = zero_bf;
            if (grB < K && gcB < N)
            {
                __nv_bfloat16_raw rb;
                rb.x = B[(size_t)grB * N + gcB];
                vb = __nv_bfloat16(rb);
            }
            s_b[idx] = vb;
        }
        __syncwarp();

        wmma::load_matrix_sync(frag_a, s_a, 16);
        wmma::load_matrix_sync(frag_b, s_b, 16);
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        __syncwarp();
    }

    wmma::store_matrix_sync(s_c, frag_c, 16, wmma::mem_row_major);
    __syncwarp();

    for (uint32_t idx = tid; idx < 256u; idx += 32u)
    {
        uint32_t r = idx >> 4;
        uint32_t c = idx & 15u;
        uint32_t gr = tileRow + r;
        uint32_t gc = tileCol + c;
        if (gr < M && gc < N)
        {
            C[(size_t)gr * N + gc] = s_c[idx];
        }
    }
}

// 16x16x16 WMMA Tensor Core BF16 GEMM (BFloat16 * BFloat16 -> BFloat16) on Ampere/Ada (sm_80+).
extern "C" __global__ void tensor_core_gemm_bf16_bf16(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    uint32_t tileRow = blockIdx.x * 16u;
    uint32_t tileCol = blockIdx.y * 16u;
    if (tileRow >= M || tileCol >= N) return;

    __shared__ __nv_bfloat16 s_a[256];
    __shared__ __nv_bfloat16 s_b[256];
    __shared__ float s_c[256];

    uint32_t tid = threadIdx.x;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);

    for (uint32_t kBase = 0; kBase < K; kBase += 16u)
    {
        for (uint32_t idx = tid; idx < 256u; idx += 32u)
        {
            uint32_t r = idx >> 4;
            uint32_t c = idx & 15u;

            uint32_t grA = tileRow + r;
            uint32_t gcA = kBase + c;
            __nv_bfloat16 va = zero_bf;
            if (grA < M && gcA < K)
            {
                __nv_bfloat16_raw ra;
                ra.x = A[(size_t)grA * K + gcA];
                va = __nv_bfloat16(ra);
            }
            s_a[idx] = va;

            uint32_t grB = kBase + r;
            uint32_t gcB = tileCol + c;
            __nv_bfloat16 vb = zero_bf;
            if (grB < K && gcB < N)
            {
                __nv_bfloat16_raw rb;
                rb.x = B[(size_t)grB * N + gcB];
                vb = __nv_bfloat16(rb);
            }
            s_b[idx] = vb;
        }
        __syncwarp();

        wmma::load_matrix_sync(frag_a, s_a, 16);
        wmma::load_matrix_sync(frag_b, s_b, 16);
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        __syncwarp();
    }

    wmma::store_matrix_sync(s_c, frag_c, 16, wmma::mem_row_major);
    __syncwarp();

    for (uint32_t idx = tid; idx < 256u; idx += 32u)
    {
        uint32_t r = idx >> 4;
        uint32_t c = idx & 15u;
        uint32_t gr = tileRow + r;
        uint32_t gc = tileCol + c;
        if (gr < M && gc < N)
        {
            C[(size_t)gr * N + gc] = f32_to_bf16(s_c[idx]);
        }
    }
}
