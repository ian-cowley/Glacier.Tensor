// <copyright file="MetalGemmKernel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Core;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 compute kernels leveraging zero-copy <c>MTLStorageModeShared</c>
/// unified memory for FP32, FP16 (<see cref="Half"/>), and BF16 (<see cref="BFloat16"/>)
/// <c>simdgroup_matrix</c> GEMM as well as FlashAttention-style tiled scaled dot-product attention
/// with GQA, causal masking, and log-sum-exp output.
/// </summary>
internal static unsafe class MetalGemmKernel
{
    private const int MaxGpuHeadDim = 256;
    private const int MaxScratchSlots = 4;
    private const long MaxPooledSlotBytes = 16L * 1024 * 1024;
    private const long MaxTotalPooledBytes = 48L * 1024 * 1024;

    // All kernels respect Apple Silicon's 32,768-byte threadgroup memory ceiling:
    // - gemm_fp32 / gemm_bf16_* : (64*20 + 16*68 + 4*64)*4 = 10,496 B
    // - gemm_fp16_*             : (64*36 + 32*68)*2 + (4*64)*4 = 9,984 B
    // - flash_attention_fwd_f32_sg : (128*20 + 16*132 + 4*8*20)*4 = 21,248 B
    // - flash_attention_fwd_f32    : (8*256 + 8*256 + 4*8)*4 = 16,512 B
    internal const string MetalTensorKernelSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        constant uint BM = 64u;
        constant uint BN = 64u;
        constant uint BK = 16u;
        constant uint BK_HALF = 32u;
        constant uint BM_F32 = 32u;
        constant uint BN_F32 = 32u;
        constant uint SA_STRIDE_F32 = 20u;
        constant uint SB_STRIDE_F32 = 36u;
        constant uint SA_STRIDE_F16 = 36u;
        constant uint SB_STRIDE_F16 = 68u;

        struct GemmParams {
            uint M;
            uint N;
            uint K;
            uint transA;
            uint transB;
        };

        struct FlashAttnParams {
            uint batch;
            uint headsQ;
            uint headsKv;
            uint seqQ;
            uint seqK;
            uint headDimK;
            uint headDimV;
            float scale;
            uint isCausal;
            uint hasMask;
            uint hasLogSumExp;
            uint maskRank;
            uint maskDim0;
            uint maskDim1;
            uint maskDim2;
            uint maskDim3;
        };

        inline float bf16_to_f32(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline ushort f32_to_bf16(float value) {
            uint bits = as_type<uint>(value);
            if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
                return ushort((bits >> 16) | 0x0040u);
            }
            uint roundingBias = 0x00007FFFu + ((bits >> 16) & 1u);
            return ushort((bits + roundingBias) >> 16);
        }

        inline float fp16_bits_to_f32(ushort bits) {
            return float(as_type<half>(bits));
        }

        inline ushort f32_to_fp16_bits(float value) {
            return as_type<ushort>(half(value));
        }

        inline float read_attn_mask(
            device const float* Mask,
            constant FlashAttnParams& params,
            uint b, uint h, uint qRow, uint kCol)
        {
            if (params.maskRank == 2u) {
                uint qIdx = (params.maskDim0 == 1u) ? 0u : qRow;
                uint kIdx = (params.maskDim1 == 1u) ? 0u : kCol;
                return Mask[ulong(qIdx) * params.maskDim1 + kIdx];
            } else if (params.maskRank == 3u) {
                uint bIdx = (params.maskDim0 == 1u) ? 0u : b;
                uint qIdx = (params.maskDim1 == 1u) ? 0u : qRow;
                uint kIdx = (params.maskDim2 == 1u) ? 0u : kCol;
                return Mask[(ulong(bIdx) * params.maskDim1 + qIdx) * params.maskDim2 + kIdx];
            } else if (params.maskRank == 4u) {
                uint bIdx = (params.maskDim0 == 1u) ? 0u : b;
                uint hIdx = (params.maskDim1 == 1u) ? 0u : h;
                uint qIdx = (params.maskDim2 == 1u) ? 0u : qRow;
                uint kIdx = (params.maskDim3 == 1u) ? 0u : kCol;
                return Mask[((ulong(bIdx) * params.maskDim1 + hIdx) * params.maskDim2 + qIdx) * params.maskDim3 + kIdx];
            }
            return 0.0f;
        }

        // 32x32 tiled simdgroup_matrix<float, 8, 8> FP32 GEMM (128 threads = 4 simdgroups, acc[2][2], 5,888 B TG).
        kernel void gemm_fp32(
            device const float* A [[buffer(0)]],
            device const float* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[BM_F32 * SA_STRIDE_F32];
            threadgroup float sB[BK * SB_STRIDE_F32];
            threadgroup float sOut[4u * 64u];

            uint blockRow = tgid.y * BM_F32;
            uint blockCol = tgid.x * BN_F32;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fastAB = (params.transA == 0u) && (params.transB == 0u) &&
                          (blockRow + BM_F32 <= params.M) && (blockCol + BN_F32 <= params.N) &&
                          ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);

            for (uint kBase = 0; kBase < params.K; kBase += BK) {
                if (fastAB && kBase + BK <= params.K) {
                    // Single unlooped float4 load per thread: 128 * 4 = 512 = 32*16 = 16*32.
                    uint rA = tidLinear >> 2;
                    uint cA = (tidLinear & 3u) << 2;
                    float4 va = *(device const float4*)(A + ulong(blockRow + rA) * params.K + kBase + cA);
                    threadgroup float* da = sA + rA * SA_STRIDE_F32 + cA;
                    da[0] = va.x; da[1] = va.y; da[2] = va.z; da[3] = va.w;

                    uint rB = tidLinear >> 3;
                    uint cB = (tidLinear & 7u) << 2;
                    float4 vb = *(device const float4*)(B + ulong(kBase + rB) * params.N + blockCol + cB);
                    threadgroup float* db = sB + rB * SB_STRIDE_F32 + cB;
                    db[0] = vb.x; db[1] = vb.y; db[2] = vb.z; db[3] = vb.w;
                } else {
                    for (uint idx = tidLinear; idx < BM_F32 * BK; idx += 128u) {
                        uint rA = idx >> 4;
                        uint cA = idx & 15u;
                        uint gRowA = blockRow + rA;
                        uint gColA = kBase + cA;
                        float valA = 0.0f;
                        if (gRowA < params.M && gColA < params.K) {
                            ulong offsetA = (params.transA == 0u)
                                ? (ulong(gRowA) * params.K + gColA)
                                : (ulong(gColA) * params.M + gRowA);
                            valA = A[offsetA];
                        }
                        sA[rA * SA_STRIDE_F32 + cA] = valA;
                    }
                    for (uint idx = tidLinear; idx < BK * BN_F32; idx += 128u) {
                        uint rB = idx >> 5;
                        uint cB = idx & 31u;
                        uint gRowB = kBase + rB;
                        uint gColB = blockCol + cB;
                        float valB = 0.0f;
                        if (gRowB < params.K && gColB < params.N) {
                            ulong offsetB = (params.transB == 0u)
                                ? (ulong(gRowB) * params.N + gColB)
                                : (ulong(gColB) * params.K + gRowB);
                            valB = B[offsetB];
                        }
                        sB[rB * SB_STRIDE_F32 + cB] = valB;
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragA[2];
                    simdgroup_matrix<float, 8, 8> fragB[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragA[ti], &sA[(sgRow + ti * 8u) * SA_STRIDE_F32 + kk], SA_STRIDE_F32);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragB[tj], &sB[kk * SB_STRIDE_F32 + sgCol + tj * 8u], SB_STRIDE_F32);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (blockRow + BM_F32 <= params.M && blockCol + BN_F32 <= params.N) {
                for (uint ti = 0; ti < 2u; ++ti)
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_store(acc[ti][tj], &C[ulong(blockRow + sgRow + ti * 8u) * params.N + blockCol + sgCol + tj * 8u], params.N);
            } else {
                threadgroup float* sgOut = &sOut[simdId * 64u];
                uint lane = tidLinear & 31u;
                for (uint ti = 0; ti < 2u; ++ti) {
                    for (uint tj = 0; tj < 2u; ++tj) {
                        simdgroup_store(acc[ti][tj], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        uint baseR = blockRow + sgRow + ti * 8u;
                        uint baseC = blockCol + sgCol + tj * 8u;
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint cr = baseR + (e >> 3);
                            uint cc = baseC + (e & 7u);
                            if (cr < params.M && cc < params.N) {
                                C[ulong(cr) * params.N + cc] = sgOut[e];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // 64x64 tiled simdgroup_matrix<half, 8, 8> -> FP32 accumulate -> FP16 output GEMM (BK=32).
        kernel void gemm_fp16_f16(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device ushort* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup half sA[BM * SA_STRIDE_F16];
            threadgroup half sB[BK_HALF * SB_STRIDE_F16];
            threadgroup float sOut[4u * 64u];

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fastAB = (params.transA == 0u) && (params.transB == 0u) &&
                          (blockRow + BM <= params.M) && (blockCol + BN <= params.N) &&
                          ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);

            device const half* Ah = (device const half*)A;
            device const half* Bh = (device const half*)B;
            device half* Ch = (device half*)C;

            for (uint kBase = 0; kBase < params.K; kBase += BK_HALF) {
                if (fastAB && kBase + BK_HALF <= params.K) {
                    // 128 threads * 4 half4s = 2048 elements = 64*32
                    for (uint i = 0; i < 4u; ++i) {
                        uint vIdx = tidLinear + i * 128u;
                        uint rA = vIdx >> 3;
                        uint cA = (vIdx & 7u) << 2;
                        half4 va = *(device const half4*)(Ah + ulong(blockRow + rA) * params.K + kBase + cA);
                        threadgroup half* da = sA + rA * SA_STRIDE_F16 + cA;
                        da[0] = va.x; da[1] = va.y; da[2] = va.z; da[3] = va.w;

                        uint rB = vIdx >> 4;
                        uint cB = (vIdx & 15u) << 2;
                        half4 vb = *(device const half4*)(Bh + ulong(kBase + rB) * params.N + blockCol + cB);
                        threadgroup half* db = sB + rB * SB_STRIDE_F16 + cB;
                        db[0] = vb.x; db[1] = vb.y; db[2] = vb.z; db[3] = vb.w;
                    }
                } else {
                    for (uint idx = tidLinear; idx < BM * BK_HALF; idx += 128u) {
                        uint rA = idx >> 5;
                        uint cA = idx & 31u;
                        uint gRowA = blockRow + rA;
                        uint gColA = kBase + cA;
                        half valA = half(0.0h);
                        if (gRowA < params.M && gColA < params.K) {
                            ulong offsetA = (params.transA == 0u)
                                ? (ulong(gRowA) * params.K + gColA)
                                : (ulong(gColA) * params.M + gRowA);
                            valA = Ah[offsetA];
                        }
                        sA[rA * SA_STRIDE_F16 + cA] = valA;
                    }
                    for (uint idx = tidLinear; idx < BK_HALF * BN; idx += 128u) {
                        uint rB = idx >> 6;
                        uint cB = idx & 63u;
                        uint gRowB = kBase + rB;
                        uint gColB = blockCol + cB;
                        half valB = half(0.0h);
                        if (gRowB < params.K && gColB < params.N) {
                            ulong offsetB = (params.transB == 0u)
                                ? (ulong(gRowB) * params.N + gColB)
                                : (ulong(gColB) * params.K + gRowB);
                            valB = Bh[offsetB];
                        }
                        sB[rB * SB_STRIDE_F16 + cB] = valB;
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK_HALF; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fragA[4];
                    simdgroup_matrix<half, 8, 8> fragB[4];
                    for (uint ti = 0; ti < 4u; ++ti)
                        simdgroup_load(fragA[ti], &sA[(sgRow + ti * 8u) * SA_STRIDE_F16 + kk], SA_STRIDE_F16);
                    for (uint tj = 0; tj < 4u; ++tj)
                        simdgroup_load(fragB[tj], &sB[kk * SB_STRIDE_F16 + sgCol + tj * 8u], SB_STRIDE_F16);
                    for (uint ti = 0; ti < 4u; ++ti)
                        for (uint tj = 0; tj < 4u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* sgOut = &sOut[simdId * 64u];
            uint lane = tidLinear & 31u;
            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);

            for (uint ti = 0; ti < 4u; ++ti) {
                for (uint tj = 0; tj < 4u; ++tj) {
                    simdgroup_store(acc[ti][tj], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    uint baseR = blockRow + sgRow + ti * 8u;
                    uint baseC = blockCol + sgCol + tj * 8u;
                    if (fullTile && ((params.N & 3u) == 0u)) {
                        if (lane < 16u) {
                            uint e = lane * 4u;
                            uint cr = baseR + (e >> 3);
                            uint cc = baseC + (e & 7u);
                            *(device half4*)(Ch + ulong(cr) * params.N + cc) = half4(half(sgOut[e]), half(sgOut[e + 1u]), half(sgOut[e + 2u]), half(sgOut[e + 3u]));
                        }
                    } else {
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint cr = baseR + (e >> 3);
                            uint cc = baseC + (e & 7u);
                            if (cr < params.M && cc < params.N) {
                                Ch[ulong(cr) * params.N + cc] = half(sgOut[e]);
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // 64x64 tiled simdgroup_matrix<half, 8, 8> -> FP32 accumulate -> FP32 output GEMM (BK=32).
        kernel void gemm_fp16_f32(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup half sA[BM * SA_STRIDE_F16];
            threadgroup half sB[BK_HALF * SB_STRIDE_F16];
            threadgroup float sOut[4u * 64u];

            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fastAB = (params.transA == 0u) && (params.transB == 0u) &&
                          (blockRow + BM <= params.M) && (blockCol + BN <= params.N) &&
                          ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);

            device const half* Ah = (device const half*)A;
            device const half* Bh = (device const half*)B;

            for (uint kBase = 0; kBase < params.K; kBase += BK_HALF) {
                if (fastAB && kBase + BK_HALF <= params.K) {
                    for (uint i = 0; i < 4u; ++i) {
                        uint vIdx = tidLinear + i * 128u;
                        uint rA = vIdx >> 3;
                        uint cA = (vIdx & 7u) << 2;
                        half4 va = *(device const half4*)(Ah + ulong(blockRow + rA) * params.K + kBase + cA);
                        threadgroup half* da = sA + rA * SA_STRIDE_F16 + cA;
                        da[0] = va.x; da[1] = va.y; da[2] = va.z; da[3] = va.w;

                        uint rB = vIdx >> 4;
                        uint cB = (vIdx & 15u) << 2;
                        half4 vb = *(device const half4*)(Bh + ulong(kBase + rB) * params.N + blockCol + cB);
                        threadgroup half* db = sB + rB * SB_STRIDE_F16 + cB;
                        db[0] = vb.x; db[1] = vb.y; db[2] = vb.z; db[3] = vb.w;
                    }
                } else {
                    for (uint idx = tidLinear; idx < BM * BK_HALF; idx += 128u) {
                        uint rA = idx >> 5;
                        uint cA = idx & 31u;
                        uint gRowA = blockRow + rA;
                        uint gColA = kBase + cA;
                        half valA = half(0.0h);
                        if (gRowA < params.M && gColA < params.K) {
                            ulong offsetA = (params.transA == 0u)
                                ? (ulong(gRowA) * params.K + gColA)
                                : (ulong(gColA) * params.M + gRowA);
                            valA = Ah[offsetA];
                        }
                        sA[rA * SA_STRIDE_F16 + cA] = valA;
                    }
                    for (uint idx = tidLinear; idx < BK_HALF * BN; idx += 128u) {
                        uint rB = idx >> 6;
                        uint cB = idx & 63u;
                        uint gRowB = kBase + rB;
                        uint gColB = blockCol + cB;
                        half valB = half(0.0h);
                        if (gRowB < params.K && gColB < params.N) {
                            ulong offsetB = (params.transB == 0u)
                                ? (ulong(gRowB) * params.N + gColB)
                                : (ulong(gColB) * params.K + gRowB);
                            valB = Bh[offsetB];
                        }
                        sB[rB * SB_STRIDE_F16 + cB] = valB;
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK_HALF; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fragA[4];
                    simdgroup_matrix<half, 8, 8> fragB[4];
                    for (uint ti = 0; ti < 4u; ++ti)
                        simdgroup_load(fragA[ti], &sA[(sgRow + ti * 8u) * SA_STRIDE_F16 + kk], SA_STRIDE_F16);
                    for (uint tj = 0; tj < 4u; ++tj)
                        simdgroup_load(fragB[tj], &sB[kk * SB_STRIDE_F16 + sgCol + tj * 8u], SB_STRIDE_F16);
                    for (uint ti = 0; ti < 4u; ++ti)
                        for (uint tj = 0; tj < 4u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (blockRow + BM <= params.M && blockCol + BN <= params.N) {
                for (uint ti = 0; ti < 4u; ++ti)
                    for (uint tj = 0; tj < 4u; ++tj)
                        simdgroup_store(acc[ti][tj], &C[ulong(blockRow + sgRow + ti * 8u) * params.N + blockCol + sgCol + tj * 8u], params.N);
            } else {
                threadgroup float* sgOut = &sOut[simdId * 64u];
                uint lane = tidLinear & 31u;
                for (uint ti = 0; ti < 4u; ++ti) {
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_store(acc[ti][tj], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        uint baseR = blockRow + sgRow + ti * 8u;
                        uint baseC = blockCol + sgCol + tj * 8u;
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint cr = baseR + (e >> 3);
                            uint cc = baseC + (e & 7u);
                            if (cr < params.M && cc < params.N) {
                                C[ulong(cr) * params.N + cc] = sgOut[e];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // 32x32 tiled simdgroup_matrix<float, 8, 8> BF16 -> BF16 GEMM (portable IEEE ushort decode).
        kernel void gemm_bf16_bf16(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device ushort* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[BM_F32 * SA_STRIDE_F32];
            threadgroup float sB[BK * SB_STRIDE_F32];
            threadgroup float sOut[4u * 64u];

            uint blockRow = tgid.y * BM_F32;
            uint blockCol = tgid.x * BN_F32;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fastAB = (params.transA == 0u) && (params.transB == 0u) &&
                          (blockRow + BM_F32 <= params.M) && (blockCol + BN_F32 <= params.N) &&
                          ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);

            for (uint kBase = 0; kBase < params.K; kBase += BK) {
                if (fastAB && kBase + BK <= params.K) {
                    uint rA = tidLinear >> 2;
                    uint cA = (tidLinear & 3u) << 2;
                    ushort4 va = *(device const ushort4*)(A + ulong(blockRow + rA) * params.K + kBase + cA);
                    threadgroup float* da = sA + rA * SA_STRIDE_F32 + cA;
                    da[0] = bf16_to_f32(va.x); da[1] = bf16_to_f32(va.y); da[2] = bf16_to_f32(va.z); da[3] = bf16_to_f32(va.w);

                    uint rB = tidLinear >> 3;
                    uint cB = (tidLinear & 7u) << 2;
                    ushort4 vb = *(device const ushort4*)(B + ulong(kBase + rB) * params.N + blockCol + cB);
                    threadgroup float* db = sB + rB * SB_STRIDE_F32 + cB;
                    db[0] = bf16_to_f32(vb.x); db[1] = bf16_to_f32(vb.y); db[2] = bf16_to_f32(vb.z); db[3] = bf16_to_f32(vb.w);
                } else {
                    for (uint idx = tidLinear; idx < BM_F32 * BK; idx += 128u) {
                        uint rA = idx >> 4;
                        uint cA = idx & 15u;
                        uint gRowA = blockRow + rA;
                        uint gColA = kBase + cA;
                        float valA = 0.0f;
                        if (gRowA < params.M && gColA < params.K) {
                            ulong offsetA = (params.transA == 0u)
                                ? (ulong(gRowA) * params.K + gColA)
                                : (ulong(gColA) * params.M + gRowA);
                            valA = bf16_to_f32(A[offsetA]);
                        }
                        sA[rA * SA_STRIDE_F32 + cA] = valA;
                    }
                    for (uint idx = tidLinear; idx < BK * BN_F32; idx += 128u) {
                        uint rB = idx >> 5;
                        uint cB = idx & 31u;
                        uint gRowB = kBase + rB;
                        uint gColB = blockCol + cB;
                        float valB = 0.0f;
                        if (gRowB < params.K && gColB < params.N) {
                            ulong offsetB = (params.transB == 0u)
                                ? (ulong(gRowB) * params.N + gColB)
                                : (ulong(gColB) * params.K + gRowB);
                            valB = bf16_to_f32(B[offsetB]);
                        }
                        sB[rB * SB_STRIDE_F32 + cB] = valB;
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragA[2];
                    simdgroup_matrix<float, 8, 8> fragB[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragA[ti], &sA[(sgRow + ti * 8u) * SA_STRIDE_F32 + kk], SA_STRIDE_F32);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragB[tj], &sB[kk * SB_STRIDE_F32 + sgCol + tj * 8u], SB_STRIDE_F32);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* sgOut = &sOut[simdId * 64u];
            uint lane = tidLinear & 31u;
            for (uint ti = 0; ti < 2u; ++ti) {
                for (uint tj = 0; tj < 2u; ++tj) {
                    simdgroup_store(acc[ti][tj], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    uint baseR = blockRow + sgRow + ti * 8u;
                    uint baseC = blockCol + sgCol + tj * 8u;
                    for (uint e = lane; e < 64u; e += 32u) {
                        uint cr = baseR + (e >> 3);
                        uint cc = baseC + (e & 7u);
                        if (cr < params.M && cc < params.N) {
                            C[ulong(cr) * params.N + cc] = f32_to_bf16(sgOut[e]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // 32x32 tiled simdgroup_matrix<float, 8, 8> BF16 -> FP32 output GEMM.
        kernel void gemm_bf16_f32(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[BM_F32 * SA_STRIDE_F32];
            threadgroup float sB[BK * SB_STRIDE_F32];
            threadgroup float sOut[4u * 64u];

            uint blockRow = tgid.y * BM_F32;
            uint blockCol = tgid.x * BN_F32;
            uint sgRow = (simdId >> 1) * 16u;
            uint sgCol = (simdId & 1u) * 16u;

            simdgroup_matrix<float, 8, 8> acc[2][2];
            for (uint ti = 0; ti < 2u; ++ti)
                for (uint tj = 0; tj < 2u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fastAB = (params.transA == 0u) && (params.transB == 0u) &&
                          (blockRow + BM_F32 <= params.M) && (blockCol + BN_F32 <= params.N) &&
                          ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);

            for (uint kBase = 0; kBase < params.K; kBase += BK) {
                if (fastAB && kBase + BK <= params.K) {
                    uint rA = tidLinear >> 2;
                    uint cA = (tidLinear & 3u) << 2;
                    ushort4 va = *(device const ushort4*)(A + ulong(blockRow + rA) * params.K + kBase + cA);
                    threadgroup float* da = sA + rA * SA_STRIDE_F32 + cA;
                    da[0] = bf16_to_f32(va.x); da[1] = bf16_to_f32(va.y); da[2] = bf16_to_f32(va.z); da[3] = bf16_to_f32(va.w);

                    uint rB = tidLinear >> 3;
                    uint cB = (tidLinear & 7u) << 2;
                    ushort4 vb = *(device const ushort4*)(B + ulong(kBase + rB) * params.N + blockCol + cB);
                    threadgroup float* db = sB + rB * SB_STRIDE_F32 + cB;
                    db[0] = bf16_to_f32(vb.x); db[1] = bf16_to_f32(vb.y); db[2] = bf16_to_f32(vb.z); db[3] = bf16_to_f32(vb.w);
                } else {
                    for (uint idx = tidLinear; idx < BM_F32 * BK; idx += 128u) {
                        uint rA = idx >> 4;
                        uint cA = idx & 15u;
                        uint gRowA = blockRow + rA;
                        uint gColA = kBase + cA;
                        float valA = 0.0f;
                        if (gRowA < params.M && gColA < params.K) {
                            ulong offsetA = (params.transA == 0u)
                                ? (ulong(gRowA) * params.K + gColA)
                                : (ulong(gColA) * params.M + gRowA);
                            valA = bf16_to_f32(A[offsetA]);
                        }
                        sA[rA * SA_STRIDE_F32 + cA] = valA;
                    }
                    for (uint idx = tidLinear; idx < BK * BN_F32; idx += 128u) {
                        uint rB = idx >> 5;
                        uint cB = idx & 31u;
                        uint gRowB = kBase + rB;
                        uint gColB = blockCol + cB;
                        float valB = 0.0f;
                        if (gRowB < params.K && gColB < params.N) {
                            ulong offsetB = (params.transB == 0u)
                                ? (ulong(gRowB) * params.N + gColB)
                                : (ulong(gColB) * params.K + gRowB);
                            valB = bf16_to_f32(B[offsetB]);
                        }
                        sB[rB * SB_STRIDE_F32 + cB] = valB;
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fragA[2];
                    simdgroup_matrix<float, 8, 8> fragB[2];
                    for (uint ti = 0; ti < 2u; ++ti)
                        simdgroup_load(fragA[ti], &sA[(sgRow + ti * 8u) * SA_STRIDE_F32 + kk], SA_STRIDE_F32);
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_load(fragB[tj], &sB[kk * SB_STRIDE_F32 + sgCol + tj * 8u], SB_STRIDE_F32);
                    for (uint ti = 0; ti < 2u; ++ti)
                        for (uint tj = 0; tj < 2u; ++tj)
                            simdgroup_multiply_accumulate(acc[ti][tj], fragA[ti], fragB[tj], acc[ti][tj]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (blockRow + BM_F32 <= params.M && blockCol + BN_F32 <= params.N) {
                for (uint ti = 0; ti < 2u; ++ti)
                    for (uint tj = 0; tj < 2u; ++tj)
                        simdgroup_store(acc[ti][tj], &C[ulong(blockRow + sgRow + ti * 8u) * params.N + blockCol + sgCol + tj * 8u], params.N);
            } else {
                threadgroup float* sgOut = &sOut[simdId * 64u];
                uint lane = tidLinear & 31u;
                for (uint ti = 0; ti < 2u; ++ti) {
                    for (uint tj = 0; tj < 2u; ++tj) {
                        simdgroup_store(acc[ti][tj], sgOut, 8u);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        uint baseR = blockRow + sgRow + ti * 8u;
                        uint baseC = blockCol + sgCol + tj * 8u;
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint cr = baseR + (e >> 3);
                            uint cc = baseC + (e & 7u);
                            if (cr < params.M && cc < params.N) {
                                C[ulong(cr) * params.N + cc] = sgOut[e];
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // simdgroup_matrix FlashAttention forward kernel (BR=32, BC=16, D <= 128, D % 8 == 0, D_K == D_V).
        // Threadgroup memory: (128*20 + 16*132 + 4*8*20) * 4 = 21,248 B (< 32 KiB).
        // Grid: (ceil(seqQ / 32), headsQ, batch), Threadgroup: (128, 1, 1) (4 simdgroups, 8 Q rows each).
        constant uint FA_SG_BR = 32u;
        constant uint FA_SG_BC = 16u;
        constant uint FA_KT_STRIDE = 20u;
        constant uint FA_V_STRIDE = 132u;
        constant uint FA_S_STRIDE = 20u;

        kernel void flash_attention_fwd_f32_sg(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device const float* Mask [[buffer(3)]],
            device float* O [[buffer(4)]],
            device float* L_out [[buffer(5)]],
            constant FlashAttnParams& params [[buffer(6)]],
            uint3 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]])
        {
            threadgroup float s_Kt[128u * FA_KT_STRIDE];
            threadgroup float s_V[FA_SG_BC * FA_V_STRIDE];
            threadgroup float s_S[4u * 8u * FA_S_STRIDE];

            uint b = tgid.z;
            uint h = tgid.y;
            uint D = params.headDimK;
            if (b >= params.batch || h >= params.headsQ ||
                params.headsKv == 0u || params.seqQ == 0u || params.seqK == 0u ||
                D == 0u || D > 128u || params.headDimV != D || (D & 7u) != 0u ||
                (params.headsQ % params.headsKv) != 0u) {
                return;
            }

            uint headsPerKv = params.headsQ / params.headsKv;
            uint hKv = h / headsPerKv;
            uint dBlocks = D >> 3;

            device const float* qBase = Q + (ulong(b) * params.headsQ + h) * params.seqQ * D;
            device const float* kBase = K + (ulong(b) * params.headsKv + hKv) * params.seqK * D;
            device const float* vBase = V + (ulong(b) * params.headsKv + hKv) * params.seqK * D;
            device float* oBase = O + (ulong(b) * params.headsQ + h) * params.seqQ * D;

            uint qBlockStart = tgid.x * FA_SG_BR;
            uint qSgStart = qBlockStart + simdId * 8u;

            // Load Q[32 x D] into s_V? Wait: reuse s_Kt[32 x 132]? No, stage 8xD per simdgroup via s_V[simdId*4..]?
            // Better: load Q directly from global when full 8 rows in bounds, or stage via s_Kt (128*20=2560 floats >= 4*8*D? 4*8*128=4096).
            // Simply stage 2 halves of 16 Q rows via s_V (16*132 floats) sequentially, 1 barrier per half.
            simdgroup_matrix<float, 8, 8> qFrag[16];
            simdgroup_matrix<float, 8, 8> oAcc[16];
            for (uint db = 0; db < dBlocks; ++db) {
                oAcc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

            for (uint halfIdx = 0; halfIdx < 2u; ++halfIdx) {
                uint rowBase = qBlockStart + halfIdx * 16u;
                uint totalQ = 16u * D;
                for (uint idx = tid; idx < totalQ; idx += 128u) {
                    uint r = idx / D;
                    uint c = idx - r * D;
                    uint qr = rowBase + r;
                    s_V[r * FA_V_STRIDE + c] = (qr < params.seqQ) ? qBase[ulong(qr) * D + c] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if ((simdId >> 1) == halfIdx) {
                    uint localRow = (simdId & 1u) * 8u;
                    for (uint db = 0; db < dBlocks; ++db) {
                        simdgroup_load(qFrag[db], &s_V[localRow * FA_V_STRIDE + db * 8u], FA_V_STRIDE);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* myS = &s_S[simdId * (8u * FA_S_STRIDE)];
            uint rowInSg = lane >> 2;  // 0..7
            uint subLane = lane & 3u;  // 0..3
            uint qRow = qSgStart + rowInSg;
            float m_prev = -INFINITY;
            float l_prev = 0.0f;

            uint blockMaxQ = min(qBlockStart + FA_SG_BR - 1u, params.seqQ - 1u);
            uint maxK = (params.isCausal != 0u) ? min(params.seqK, blockMaxQ + 1u) : params.seqK;

            for (uint kStart = 0; kStart < maxK; kStart += FA_SG_BC) {
                uint tileLen = min(FA_SG_BC, maxK - kStart);
                uint totalKV = FA_SG_BC * D;

                for (uint idx = tid; idx < totalKV; idx += 128u) {
                    uint j = idx / D;
                    uint d = idx - j * D;
                    float kv = (j < tileLen) ? kBase[ulong(kStart + j) * D + d] : 0.0f;
                    float vv = (j < tileLen) ? vBase[ulong(kStart + j) * D + d] : 0.0f;
                    s_Kt[d * FA_KT_STRIDE + j] = kv;
                    s_V[j * FA_V_STRIDE + d] = vv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // S[8 x 16] = Q[8 x D] * K^T[D x 16]
                simdgroup_matrix<float, 8, 8> sFrag0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> sFrag1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint db = 0; db < dBlocks; ++db) {
                    simdgroup_matrix<float, 8, 8> k0, k1;
                    simdgroup_load(k0, &s_Kt[(db * 8u) * FA_KT_STRIDE], FA_KT_STRIDE);
                    simdgroup_load(k1, &s_Kt[(db * 8u) * FA_KT_STRIDE + 8u], FA_KT_STRIDE);
                    simdgroup_multiply_accumulate(sFrag0, qFrag[db], k0, sFrag0);
                    simdgroup_multiply_accumulate(sFrag1, qFrag[db], k1, sFrag1);
                }

                simdgroup_store(sFrag0, myS, FA_S_STRIDE);
                simdgroup_store(sFrag1, myS + 8u, FA_S_STRIDE);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // Online softmax over 8 rows x 16 cols (4 lanes per row, 4 cols per lane).
                uint cBase = subLane * 4u;
                float sVals[4];
                float m_tile = -INFINITY;
                for (uint u = 0; u < 4u; ++u) {
                    uint j = cBase + u;
                    float s = -INFINITY;
                    if (j < tileLen && qRow < params.seqQ) {
                        uint kCol = kStart + j;
                        if (params.isCausal == 0u || kCol <= qRow) {
                            s = myS[rowInSg * FA_S_STRIDE + j] * params.scale;
                            if (params.hasMask != 0u) {
                                s += read_attn_mask(Mask, params, b, h, qRow, kCol);
                            }
                        }
                    }
                    sVals[u] = s;
                    m_tile = fmax(m_tile, s);
                }
                m_tile = fmax(m_tile, simd_shuffle_xor(m_tile, 1u));
                m_tile = fmax(m_tile, simd_shuffle_xor(m_tile, 2u));

                float m_new = fmax(m_prev, m_tile);
                bool prevNegInf = (!isfinite(m_prev) && m_prev < 0.0f);
                bool newNegInf = (!isfinite(m_new) && m_new < 0.0f);
                float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(m_prev - m_new);

                float l_tile = 0.0f;
                for (uint u = 0; u < 4u; ++u) {
                    float s = sVals[u];
                    bool sNegInf = (!isfinite(s) && s < 0.0f);
                    float p = (sNegInf || newNegInf) ? 0.0f : exp(s - m_new);
                    myS[rowInSg * FA_S_STRIDE + cBase + u] = p;
                    l_tile += p;
                }
                l_tile += simd_shuffle_xor(l_tile, 1u);
                l_tile += simd_shuffle_xor(l_tile, 2u);

                l_prev = alpha * l_prev + l_tile;
                m_prev = m_new;
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_matrix<float, 8, 8> pFrag0, pFrag1;
                simdgroup_load(pFrag0, myS, FA_S_STRIDE);
                simdgroup_load(pFrag1, myS + 8u, FA_S_STRIDE);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // Rescale existing oAcc[db] via diagonal alpha matrix if not first tile.
                if (kStart > 0u) {
                    // Clear 8x8 diagonal tile in myS using 2 stores/lane.
                    myS[rowInSg * FA_S_STRIDE + cBase + 0u] = (cBase + 0u == rowInSg) ? alpha : 0.0f;
                    myS[rowInSg * FA_S_STRIDE + cBase + 1u] = (cBase + 1u == rowInSg) ? alpha : 0.0f;
                    myS[rowInSg * FA_S_STRIDE + cBase + 2u] = (cBase + 2u == rowInSg) ? alpha : 0.0f;
                    myS[rowInSg * FA_S_STRIDE + cBase + 3u] = (cBase + 3u == rowInSg) ? alpha : 0.0f;
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    simdgroup_matrix<float, 8, 8> alphaMat;
                    simdgroup_load(alphaMat, myS, FA_S_STRIDE);
                    for (uint db = 0; db < dBlocks; ++db) {
                        simdgroup_matrix<float, 8, 8> scaled = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        simdgroup_multiply_accumulate(scaled, alphaMat, oAcc[db], scaled);
                        oAcc[db] = scaled;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                // O += P * V
                for (uint db = 0; db < dBlocks; ++db) {
                    simdgroup_matrix<float, 8, 8> v0, v1;
                    simdgroup_load(v0, &s_V[db * 8u], FA_V_STRIDE);
                    simdgroup_load(v1, &s_V[8u * FA_V_STRIDE + db * 8u], FA_V_STRIDE);
                    simdgroup_multiply_accumulate(oAcc[db], pFrag0, v0, oAcc[db]);
                    simdgroup_multiply_accumulate(oAcc[db], pFrag1, v1, oAcc[db]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Final 1/l_prev row normalization via diagonal matrix.
            float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
            uint cBase = subLane * 4u;
            myS[rowInSg * FA_S_STRIDE + cBase + 0u] = (cBase + 0u == rowInSg) ? invL : 0.0f;
            myS[rowInSg * FA_S_STRIDE + cBase + 1u] = (cBase + 1u == rowInSg) ? invL : 0.0f;
            myS[rowInSg * FA_S_STRIDE + cBase + 2u] = (cBase + 2u == rowInSg) ? invL : 0.0f;
            myS[rowInSg * FA_S_STRIDE + cBase + 3u] = (cBase + 3u == rowInSg) ? invL : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> invLMat;
            simdgroup_load(invLMat, myS, FA_S_STRIDE);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            bool fullRows = (qSgStart + 8u <= params.seqQ);
            for (uint db = 0; db < dBlocks; ++db) {
                simdgroup_matrix<float, 8, 8> outFrag = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(outFrag, invLMat, oAcc[db], outFrag);
                if (fullRows) {
                    simdgroup_store(outFrag, &oBase[ulong(qSgStart) * D + db * 8u], D);
                } else {
                    simdgroup_store(outFrag, myS, FA_S_STRIDE);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = lane; e < 64u; e += 32u) {
                        uint rr = e >> 3;
                        uint cc = e & 7u;
                        uint gr = qSgStart + rr;
                        if (gr < params.seqQ) {
                            oBase[ulong(gr) * D + db * 8u + cc] = myS[rr * FA_S_STRIDE + cc];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (subLane == 0u && params.hasLogSumExp != 0u && qRow < params.seqQ) {
                L_out[(ulong(b) * params.headsQ + h) * params.seqQ + qRow] =
                    (l_prev > 0.0f) ? (m_prev + log(l_prev)) : -INFINITY;
            }
        }

        // General fallback FlashAttention kernel (handles D up to 256, non-multiples of 8, D_K != D_V).
        // Uses FA_BC = 8 so threadgroup memory = (8*256 + 8*256 + 4*8) * 4 = 16,512 B (< 32 KiB).
        constant uint FA_BC = 8u;
        constant uint FA_MAX_D = 256u;

        kernel void flash_attention_fwd_f32(
            device const float* Q [[buffer(0)]],
            device const float* K [[buffer(1)]],
            device const float* V [[buffer(2)]],
            device const float* Mask [[buffer(3)]],
            device float* O [[buffer(4)]],
            device float* L_out [[buffer(5)]],
            constant FlashAttnParams& params [[buffer(6)]],
            uint3 tgid [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint3 tgSize3 [[threads_per_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint numSimds [[simdgroups_per_threadgroup]])
        {
            const uint tgSize = tgSize3.x;
            threadgroup float s_K[8u * 256u];
            threadgroup float s_V[8u * 256u];
            threadgroup float s_scores[4u * 8u];

            uint b = tgid.z;
            uint h = tgid.y;
            if (b >= params.batch || h >= params.headsQ ||
                params.headsKv == 0u || params.seqQ == 0u || params.seqK == 0u ||
                params.headDimK == 0u || params.headDimV == 0u ||
                params.headDimK > FA_MAX_D || params.headDimV > FA_MAX_D ||
                (params.headsQ % params.headsKv) != 0u) {
                return;
            }

            uint qRow = tgid.x * numSimds + simdId;
            uint headsPerKv = params.headsQ / params.headsKv;
            uint hKv = h / headsPerKv;
            uint rEndK = (params.headDimK + 31u) >> 5;
            uint rEndV = (params.headDimV + 31u) >> 5;

            device const float* qBase = Q + (ulong(b) * params.headsQ + h) * params.seqQ * params.headDimK;
            device const float* kBase = K + (ulong(b) * params.headsKv + hKv) * params.seqK * params.headDimK;
            device const float* vBase = V + (ulong(b) * params.headsKv + hKv) * params.seqK * params.headDimV;
            device float* oBase = O + (ulong(b) * params.headsQ + h) * params.seqQ * params.headDimV;

            float q_reg[8];
            float o_reg[8];
            for (uint r = 0; r < rEndK; ++r) {
                uint d = lane + r * 32u;
                q_reg[r] = (qRow < params.seqQ && d < params.headDimK) ? qBase[ulong(qRow) * params.headDimK + d] : 0.0f;
            }
            for (uint r = 0; r < rEndV; ++r) {
                o_reg[r] = 0.0f;
            }

            float m_prev = -INFINITY;
            float l_prev = 0.0f;

            uint blockMaxQ = tgid.x * numSimds + numSimds - 1u;
            if (blockMaxQ >= params.seqQ) {
                blockMaxQ = (params.seqQ > 0u) ? (params.seqQ - 1u) : 0u;
            }
            uint maxK = (params.isCausal != 0u && params.seqQ > 0u) ? min(params.seqK, blockMaxQ + 1u) : params.seqK;

            for (uint kStart = 0; kStart < maxK; kStart += FA_BC) {
                uint tileLen = min(FA_BC, maxK - kStart);

                uint totalK = tileLen * params.headDimK;
                for (uint idx = tid; idx < totalK; idx += tgSize) {
                    uint r = idx / params.headDimK;
                    uint c = idx - r * params.headDimK;
                    s_K[r * params.headDimK + c] = kBase[ulong(kStart + r) * params.headDimK + c];
                }

                uint totalV = tileLen * params.headDimV;
                for (uint idx = tid; idx < totalV; idx += tgSize) {
                    uint r = idx / params.headDimV;
                    uint c = idx - r * params.headDimV;
                    s_V[r * params.headDimV + c] = vBase[ulong(kStart + r) * params.headDimV + c];
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0; j < tileLen; ++j) {
                    float partial = 0.0f;
                    if (qRow < params.seqQ) {
                        threadgroup const float* kRowPtr = s_K + j * params.headDimK;
                        for (uint r = 0; r < rEndK; ++r) {
                            uint d = lane + r * 32u;
                            if (d < params.headDimK) {
                                partial = fma(q_reg[r], kRowPtr[d], partial);
                            }
                        }
                    }

                    float sum = simd_sum(partial);
                    if (lane == 0u && qRow < params.seqQ) {
                        uint kCol = kStart + j;
                        float s = sum * params.scale;
                        if (params.hasMask != 0u) {
                            s += read_attn_mask(Mask, params, b, h, qRow, kCol);
                        }
                        if (params.isCausal != 0u && kCol > qRow) {
                            s = -INFINITY;
                        }
                        s_scores[simdId * FA_BC + j] = s;
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (qRow < params.seqQ) {
                    float m_tile = -INFINITY;
                    for (uint j = 0; j < tileLen; ++j) {
                        float s = s_scores[simdId * FA_BC + j];
                        if (s > m_tile) m_tile = s;
                    }

                    float m_new = fmax(m_prev, m_tile);
                    bool prevNegInf = (!isfinite(m_prev) && m_prev < 0.0f);
                    bool newNegInf = (!isfinite(m_new) && m_new < 0.0f);
                    float alpha = (prevNegInf || newNegInf) ? 0.0f : exp(m_prev - m_new);

                    float p_vals[8];
                    float l_tile = 0.0f;
                    for (uint j = 0; j < tileLen; ++j) {
                        float s = s_scores[simdId * FA_BC + j];
                        bool sNegInf = (!isfinite(s) && s < 0.0f);
                        float p = (sNegInf || newNegInf) ? 0.0f : exp(s - m_new);
                        p_vals[j] = p;
                        l_tile += p;
                    }

                    l_prev = alpha * l_prev + l_tile;
                    m_prev = m_new;

                    for (uint r = 0; r < rEndV; ++r) {
                        uint d = lane + r * 32u;
                        if (d < params.headDimV) {
                            float acc = o_reg[r] * alpha;
                            for (uint j = 0; j < tileLen; ++j) {
                                acc = fma(p_vals[j], s_V[j * params.headDimV + d], acc);
                            }
                            o_reg[r] = acc;
                        }
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (qRow < params.seqQ) {
                float invL = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
                for (uint r = 0; r < rEndV; ++r) {
                    uint d = lane + r * 32u;
                    if (d < params.headDimV) {
                        oBase[ulong(qRow) * params.headDimV + d] = o_reg[r] * invL;
                    }
                }
                if (lane == 0u && params.hasLogSumExp != 0u) {
                    L_out[(ulong(b) * params.headsQ + h) * params.seqQ + qRow] = (l_prev > 0.0f) ? (m_prev + log(l_prev)) : -INFINITY;
                }
            }
        }
        """;

    private sealed class ScratchEntry
    {
        public UnifiedMemoryBlock<byte> Block;
        public long ByteSize;
        public bool InUse;

        public ScratchEntry(UnifiedMemoryBlock<byte> block, long byteSize)
        {
            Block = block;
            ByteSize = byteSize;
            InUse = true;
        }
    }

    private readonly struct ScratchLease : IDisposable
    {
        private readonly ScratchEntry? _pooled;
        private readonly UnifiedMemoryBlock<byte>? _transient;
        public readonly IntPtr BufferHandle;
        public readonly void* HostPtr;

        public ScratchLease(ScratchEntry pooled)
        {
            _pooled = pooled;
            _transient = null;
            BufferHandle = pooled.Block.DevicePointer;
            HostPtr = (void*)pooled.Block.HostPointer;
        }

        public ScratchLease(UnifiedMemoryBlock<byte> transient)
        {
            _pooled = null;
            _transient = transient;
            BufferHandle = transient.DevicePointer;
            HostPtr = (void*)transient.HostPointer;
        }

        public void Dispose()
        {
            if (_pooled != null)
            {
                lock (s_scratchLock)
                {
                    _pooled.InUse = false;
                }
            }
            else
            {
                _transient?.Dispose();
            }
        }
    }

    private static readonly Lock s_lock = new();
    private static readonly Lock s_scratchLock = new();
    private static readonly List<ScratchEntry> s_scratchPool = [];
    private static long s_totalPooledBytes;

    private static volatile bool s_initialized;
    private static bool s_available;
    private static MetalComputeEngine? s_engine;
    private static MetalComputePipeline? s_psoGemmFp32;
    private static MetalComputePipeline? s_psoGemmFp16F16;
    private static MetalComputePipeline? s_psoGemmFp16F32;
    private static MetalComputePipeline? s_psoGemmBf16Bf16;
    private static MetalComputePipeline? s_psoGemmBf16F32;
    private static MetalComputePipeline? s_psoFlashAttentionF32;
    private static MetalComputePipeline? s_psoFlashAttentionF32Sg;
    private static UnifiedMemoryBlock<float>? s_dummyBuffer;

    static MetalGemmKernel()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Cleanup();
    }

    public static bool IsSupported => EnsureInitialized();
    public static string DeviceName => EnsureInitialized() && s_engine != null ? s_engine.DeviceInfo.DeviceName : string.Empty;
    internal static MetalComputeEngine? Engine => EnsureInitialized() ? s_engine : null;

    private static ScratchLease RentScratch<T>(int elementCount) where T : unmanaged
    {
        long bytes = checked((long)elementCount * sizeof(T));
        if (bytes < 16) bytes = 16;

        if (bytes <= MaxPooledSlotBytes && s_engine != null)
        {
            lock (s_scratchLock)
            {
                // Best-fit existing idle slot
                int bestIdx = -1;
                long bestSize = long.MaxValue;
                for (int i = 0; i < s_scratchPool.Count; i++)
                {
                    var e = s_scratchPool[i];
                    if (!e.InUse && e.ByteSize >= bytes && e.ByteSize < bestSize)
                    {
                        bestIdx = i;
                        bestSize = e.ByteSize;
                    }
                }
                if (bestIdx >= 0)
                {
                    var entry = s_scratchPool[bestIdx];
                    entry.InUse = true;
                    return new ScratchLease(entry);
                }

                // Evict smallest idle slot if growing would exceed budget
                if (s_scratchPool.Count >= MaxScratchSlots || s_totalPooledBytes + bytes > MaxTotalPooledBytes)
                {
                    for (int i = s_scratchPool.Count - 1; i >= 0; i--)
                    {
                        if (!s_scratchPool[i].InUse)
                        {
                            s_totalPooledBytes -= s_scratchPool[i].ByteSize;
                            s_scratchPool[i].Block.Dispose();
                            s_scratchPool.RemoveAt(i);
                            if (s_scratchPool.Count < MaxScratchSlots && s_totalPooledBytes + bytes <= MaxTotalPooledBytes)
                                break;
                        }
                    }
                }

                if (s_scratchPool.Count < MaxScratchSlots && s_totalPooledBytes + bytes <= MaxTotalPooledBytes)
                {
                    var block = s_engine.AllocateUnifiedMemory<byte>(checked((int)bytes));
                    var entry = new ScratchEntry(block, bytes);
                    s_scratchPool.Add(entry);
                    s_totalPooledBytes += bytes;
                    return new ScratchLease(entry);
                }
            }
        }

        return new ScratchLease(s_engine!.AllocateUnifiedMemory<byte>(checked((int)bytes)));
    }

    private static void DisposeScratchPool()
    {
        lock (s_scratchLock)
        {
            foreach (var e in s_scratchPool)
            {
                try { e.Block.Dispose(); }
                catch { /* Ignore during teardown */ }
            }
            s_scratchPool.Clear();
            s_totalPooledBytes = 0;
        }
    }

    private static void Cleanup()
    {
        lock (s_lock)
        {
            DisposeScratchPool();
            s_dummyBuffer?.Dispose();
            s_dummyBuffer = null;

            s_psoGemmFp32 = null;
            s_psoGemmFp16F16 = null;
            s_psoGemmFp16F32 = null;
            s_psoGemmBf16Bf16 = null;
            s_psoGemmBf16F32 = null;
            s_psoFlashAttentionF32 = null;
            s_psoFlashAttentionF32Sg = null;

            if (s_engine != null)
            {
                try { s_engine.Dispose(); }
                catch (Exception ex) { _ = ex; }
                s_engine = null;
            }
            s_available = false;
            s_initialized = false;
        }
    }

    internal static bool EnsureInitialized()
    {
        if (s_initialized) return s_available;
        lock (s_lock)
        {
            if (s_initialized) return s_available;
            try
            {
                if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
                {
                    s_available = false;
                    s_initialized = true;
                    return false;
                }

                if (!MetalDriver.IsAvailable())
                {
                    s_available = false;
                    s_initialized = true;
                    return false;
                }

                s_available = InitializeCore();
            }
            catch
            {
                CleanupHandlesLocked();
                s_available = false;
            }
            finally
            {
                s_initialized = true;
            }
            return s_available;
        }
    }

    private static void CleanupHandlesLocked()
    {
        DisposeScratchPool();
        s_dummyBuffer?.Dispose();
        s_dummyBuffer = null;
        s_psoGemmFp32 = null;
        s_psoGemmFp16F16 = null;
        s_psoGemmFp16F32 = null;
        s_psoGemmBf16Bf16 = null;
        s_psoGemmBf16F32 = null;
        s_psoFlashAttentionF32 = null;
        s_psoFlashAttentionF32Sg = null;
        if (s_engine != null)
        {
            try { s_engine.Dispose(); }
            catch (Exception ex) { _ = ex; }
            s_engine = null;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool InitializeCore()
    {
        var engine = new MetalComputeEngine();
        engine.Initialize();

        s_psoGemmFp32 = engine.CompilePipeline(MetalTensorKernelSource, "gemm_fp32");
        s_psoGemmFp16F16 = engine.CompilePipeline(MetalTensorKernelSource, "gemm_fp16_f16");
        s_psoGemmFp16F32 = engine.CompilePipeline(MetalTensorKernelSource, "gemm_fp16_f32");
        s_psoGemmBf16Bf16 = engine.CompilePipeline(MetalTensorKernelSource, "gemm_bf16_bf16");
        s_psoGemmBf16F32 = engine.CompilePipeline(MetalTensorKernelSource, "gemm_bf16_f32");
        s_psoFlashAttentionF32 = engine.CompilePipeline(MetalTensorKernelSource, "flash_attention_fwd_f32");
        s_psoFlashAttentionF32Sg = engine.CompilePipeline(MetalTensorKernelSource, "flash_attention_fwd_f32_sg");
        s_dummyBuffer = engine.AllocateUnifiedMemory<float>(4);
        s_engine = engine;
        return true;
    }

    public static bool ExecuteResident(
        DeviceResidentTensor<float> a,
        DeviceResidentTensor<float> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
        => ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false);

    public static bool ExecuteResidentHalf(
        DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> b,
        DeviceResidentTensor<Half> c,
        IntPtr stream = default)
        => ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false);

    public static bool ExecuteResidentHalfToFloat(
        DeviceResidentTensor<Half> a,
        DeviceResidentTensor<Half> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
        => ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false);

    public static bool ExecuteResidentBFloat16(
        DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> b,
        DeviceResidentTensor<BFloat16> c,
        IntPtr stream = default)
        => ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false);

    public static bool ExecuteResidentBFloat16ToFloat(
        DeviceResidentTensor<BFloat16> a,
        DeviceResidentTensor<BFloat16> b,
        DeviceResidentTensor<float> c,
        IntPtr stream = default)
        => ExecuteResidentGemmTyped(a, b, c, transposeA: false, transposeB: false);

    private static bool ExecuteResidentGemmTyped<TA, TB, TC>(
        DeviceResidentTensor<TA> a,
        DeviceResidentTensor<TB> b,
        DeviceResidentTensor<TC> c,
        bool transposeA,
        bool transposeB)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (!EnsureInitialized() || s_engine == null)
            return false;

        MetalComputePipeline? pso = ResolveGemmPipeline<TA, TB, TC>();
        if (pso == null)
            return false;

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int n = transposeB ? b.Shape[0] : b.Shape[1];
        if (m == 0 || k == 0 || n == 0)
            return true;

        try
        {
            if (TryGetMetalBufferHandle(a.Buffer, out IntPtr hA) &&
                TryGetMetalBufferHandle(b.Buffer, out IntPtr hB) &&
                TryGetMetalBufferHandle(c.Buffer, out IntPtr hC))
            {
                nuint offA = checked((nuint)((ulong)a.ElementOffset * (ulong)sizeof(TA)));
                nuint offB = checked((nuint)((ulong)b.ElementOffset * (ulong)sizeof(TB)));
                nuint offC = checked((nuint)((ulong)c.ElementOffset * (ulong)sizeof(TC)));
                return LaunchGemm(pso, hA, offA, hB, offB, hC, offC, (uint)m, (uint)n, (uint)k, transposeA, transposeB);
            }

            if (a.DevicePointer == IntPtr.Zero || b.DevicePointer == IntPtr.Zero || c.DevicePointer == IntPtr.Zero)
                return false;

            int countA = checked((int)a.ElementCount);
            int countB = checked((int)b.ElementCount);
            int countC = checked((int)c.ElementCount);
            using var uA = RentScratch<TA>(countA);
            using var uB = RentScratch<TB>(countB);
            using var uC = RentScratch<TC>(countC);
            new ReadOnlySpan<TA>((void*)a.DevicePointer, countA).CopyTo(new Span<TA>(uA.HostPtr, countA));
            new ReadOnlySpan<TB>((void*)b.DevicePointer, countB).CopyTo(new Span<TB>(uB.HostPtr, countB));

            if (!LaunchGemm(pso, uA.BufferHandle, 0, uB.BufferHandle, 0, uC.BufferHandle, 0, (uint)m, (uint)n, (uint)k, transposeA, transposeB))
                return false;

            new ReadOnlySpan<TC>(uC.HostPtr, countC).CopyTo(new Span<TC>((void*)c.DevicePointer, countC));
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static bool Execute<TA, TB, TC>(
        Tensor<TA> a,
        Tensor<TB> b,
        Tensor<TC> c,
        bool transposeA,
        bool transposeB)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (!EnsureInitialized() || s_engine == null)
            return false;

        MetalComputePipeline? pso = ResolveGemmPipeline<TA, TB, TC>();
        if (pso == null)
            return false;

        int m = transposeA ? a.Shape[1] : a.Shape[0];
        int k = transposeA ? a.Shape[0] : a.Shape[1];
        int n = transposeB ? b.Shape[0] : b.Shape[1];
        if (m == 0 || k == 0 || n == 0)
        {
            if (m > 0 && n > 0) c.AsSpan().Clear();
            return true;
        }

        Tensor<TA>? aContig = (a.IsContiguous && a.ElementOffset == 0) ? null : a.Contiguous();
        Tensor<TB>? bContig = (b.IsContiguous && b.ElementOffset == 0) ? null : b.Contiguous();
        Tensor<TC>? cContig = (c.IsContiguous && c.ElementOffset == 0) ? null : new Tensor<TC>(c.Shape);

        try
        {
            var aSrc = aContig ?? a;
            var bSrc = bContig ?? b;
            var cDst = cContig ?? c;

            var aSpan = aSrc.AsSpan();
            var bSpan = bSrc.AsSpan();
            var cSpan = cDst.AsSpan();
            using var bufA = RentScratch<TA>(aSpan.Length);
            using var bufB = RentScratch<TB>(bSpan.Length);
            using var bufC = RentScratch<TC>(cSpan.Length);
            aSpan.CopyTo(new Span<TA>(bufA.HostPtr, aSpan.Length));
            bSpan.CopyTo(new Span<TB>(bufB.HostPtr, bSpan.Length));

            if (!LaunchGemm(
                pso,
                bufA.BufferHandle, 0,
                bufB.BufferHandle, 0,
                bufC.BufferHandle, 0,
                (uint)m, (uint)n, (uint)k,
                transposeA, transposeB))
            {
                return false;
            }

            new ReadOnlySpan<TC>(bufC.HostPtr, cSpan.Length).CopyTo(cSpan);
            if (cContig != null)
            {
                Tensor<TC>.CopyElements(cContig, c);
            }
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            aContig?.Dispose();
            bContig?.Dispose();
            cContig?.Dispose();
        }
    }

    private static bool ValidateFlashAttentionDims(
        int batch,
        int headsQ,
        int headsKv,
        int seqQ,
        int seqK,
        int headDimK,
        int headDimV)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(batch);
        ArgumentOutOfRangeException.ThrowIfNegative(headsQ);
        ArgumentOutOfRangeException.ThrowIfNegative(headsKv);
        ArgumentOutOfRangeException.ThrowIfNegative(seqQ);
        ArgumentOutOfRangeException.ThrowIfNegative(seqK);
        ArgumentOutOfRangeException.ThrowIfNegative(headDimK);
        ArgumentOutOfRangeException.ThrowIfNegative(headDimV);

        return batch > 0 && headsQ > 0 && headsKv > 0 && seqQ > 0 && seqK > 0 &&
            headDimK > 0 && headDimV > 0 &&
            headDimK <= MaxGpuHeadDim && headDimV <= MaxGpuHeadDim &&
            headsQ % headsKv == 0;
    }

    public static bool ExecuteFlashAttentionHost(
        Tensor<float> q,
        Tensor<float> k,
        Tensor<float> v,
        Tensor<float>? mask,
        Tensor<float> output,
        Tensor<float>? logSumExpOut,
        int batch,
        int headsQ,
        int headsKv,
        int seqQ,
        int seqK,
        int headDimK,
        int headDimV,
        float scale,
        bool isCausal)
    {
        if (!ValidateFlashAttentionDims(batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV))
            return false;
        if (!EnsureInitialized() || s_engine == null || s_psoFlashAttentionF32 == null || s_dummyBuffer == null)
            return false;

        try
        {
            var qSpan = q.AsSpan();
            var kSpan = k.AsSpan();
            var vSpan = v.AsSpan();
            var oSpan = output.AsSpan();
            using var bufQ = RentScratch<float>(qSpan.Length);
            using var bufK = RentScratch<float>(kSpan.Length);
            using var bufV = RentScratch<float>(vSpan.Length);
            using var bufO = RentScratch<float>(oSpan.Length);
            qSpan.CopyTo(new Span<float>(bufQ.HostPtr, qSpan.Length));
            kSpan.CopyTo(new Span<float>(bufK.HostPtr, kSpan.Length));
            vSpan.CopyTo(new Span<float>(bufV.HostPtr, vSpan.Length));

            ScratchLease bufMask = default;
            ScratchLease bufL = default;
            try
            {
                if (mask != null)
                {
                    var mSpan = mask.AsSpan();
                    bufMask = RentScratch<float>(mSpan.Length);
                    mSpan.CopyTo(new Span<float>(bufMask.HostPtr, mSpan.Length));
                }
                if (logSumExpOut != null)
                {
                    bufL = RentScratch<float>(checked((int)logSumExpOut.ElementCount));
                }

                FlashAttentionKernels.ExtractMaskDims(mask, out int maskRank, out int d0, out int d1, out int d2, out int d3);

                bool ok = LaunchFlashAttention(
                    bufQ.BufferHandle, 0,
                    bufK.BufferHandle, 0,
                    bufV.BufferHandle, 0,
                    mask != null ? bufMask.BufferHandle : s_dummyBuffer.DevicePointer, 0,
                    bufO.BufferHandle, 0,
                    logSumExpOut != null ? bufL.BufferHandle : s_dummyBuffer.DevicePointer, 0,
                    batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                    scale, isCausal, mask != null, logSumExpOut != null,
                    maskRank, d0, d1, d2, d3);

                if (!ok) return false;

                new ReadOnlySpan<float>(bufO.HostPtr, oSpan.Length).CopyTo(oSpan);
                if (logSumExpOut != null)
                {
                    int lLen = checked((int)logSumExpOut.ElementCount);
                    new ReadOnlySpan<float>(bufL.HostPtr, lLen).CopyTo(logSumExpOut.AsSpan());
                }
                return true;
            }
            finally
            {
                bufMask.Dispose();
                bufL.Dispose();
            }
        }
        catch
        {
            return false;
        }
    }

    public static bool ExecuteFlashAttentionResident(
        DeviceResidentTensor<float> q,
        DeviceResidentTensor<float> k,
        DeviceResidentTensor<float> v,
        DeviceResidentTensor<float>? mask,
        DeviceResidentTensor<float> output,
        DeviceResidentTensor<float>? logSumExpOut,
        int batch,
        int headsQ,
        int headsKv,
        int seqQ,
        int seqK,
        int headDimK,
        int headDimV,
        float scale,
        bool isCausal)
    {
        if (!ValidateFlashAttentionDims(batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV))
            return false;
        if (!EnsureInitialized() || s_engine == null || s_psoFlashAttentionF32 == null || s_dummyBuffer == null)
            return false;

        int maskRank = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        if (mask != null)
        {
            maskRank = mask.Rank;
            d0 = mask.Shape[0];
            d1 = mask.Shape[1];
            d2 = maskRank > 2 ? mask.Shape[2] : 0;
            d3 = maskRank > 3 ? mask.Shape[3] : 0;
        }

        try
        {
            IntPtr hDummy = s_dummyBuffer.DevicePointer;
            if (TryGetMetalBufferHandle(q.Buffer, out IntPtr hQ) &&
                TryGetMetalBufferHandle(k.Buffer, out IntPtr hK) &&
                TryGetMetalBufferHandle(v.Buffer, out IntPtr hV) &&
                TryGetMetalBufferHandle(output.Buffer, out IntPtr hO))
            {
                IntPtr hMask = hDummy;
                nuint offMask = 0;
                bool maskOk = true;
                if (mask != null)
                {
                    maskOk = TryGetMetalBufferHandle(mask.Buffer, out hMask);
                    offMask = checked((nuint)((ulong)mask.ElementOffset * sizeof(float)));
                }

                IntPtr hL = hDummy;
                nuint offL = 0;
                bool lseOk = true;
                if (logSumExpOut != null)
                {
                    lseOk = TryGetMetalBufferHandle(logSumExpOut.Buffer, out hL);
                    offL = checked((nuint)((ulong)logSumExpOut.ElementOffset * sizeof(float)));
                }

                if (maskOk && lseOk)
                {
                    return LaunchFlashAttention(
                        hQ, checked((nuint)((ulong)q.ElementOffset * sizeof(float))),
                        hK, checked((nuint)((ulong)k.ElementOffset * sizeof(float))),
                        hV, checked((nuint)((ulong)v.ElementOffset * sizeof(float))),
                        hMask, offMask,
                        hO, checked((nuint)((ulong)output.ElementOffset * sizeof(float))),
                        hL, offL,
                        batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                        scale, isCausal, mask != null, logSumExpOut != null,
                        maskRank, d0, d1, d2, d3);
                }
            }

            if (q.DevicePointer == IntPtr.Zero || k.DevicePointer == IntPtr.Zero || v.DevicePointer == IntPtr.Zero || output.DevicePointer == IntPtr.Zero)
                return false;

            int nQ = checked((int)q.ElementCount);
            int nK = checked((int)k.ElementCount);
            int nV = checked((int)v.ElementCount);
            int nO = checked((int)output.ElementCount);
            using var uQ = RentScratch<float>(nQ);
            using var uK = RentScratch<float>(nK);
            using var uV = RentScratch<float>(nV);
            using var uO = RentScratch<float>(nO);
            new ReadOnlySpan<float>((void*)q.DevicePointer, nQ).CopyTo(new Span<float>(uQ.HostPtr, nQ));
            new ReadOnlySpan<float>((void*)k.DevicePointer, nK).CopyTo(new Span<float>(uK.HostPtr, nK));
            new ReadOnlySpan<float>((void*)v.DevicePointer, nV).CopyTo(new Span<float>(uV.HostPtr, nV));

            ScratchLease uM = default;
            ScratchLease uL = default;
            try
            {
                if (mask != null)
                {
                    int nM = checked((int)mask.ElementCount);
                    uM = RentScratch<float>(nM);
                    new ReadOnlySpan<float>((void*)mask.DevicePointer, nM).CopyTo(new Span<float>(uM.HostPtr, nM));
                }
                if (logSumExpOut != null)
                {
                    uL = RentScratch<float>(checked((int)logSumExpOut.ElementCount));
                }

                bool ok = LaunchFlashAttention(
                    uQ.BufferHandle, 0,
                    uK.BufferHandle, 0,
                    uV.BufferHandle, 0,
                    mask != null ? uM.BufferHandle : hDummy, 0,
                    uO.BufferHandle, 0,
                    logSumExpOut != null ? uL.BufferHandle : hDummy, 0,
                    batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                    scale, isCausal, mask != null, logSumExpOut != null,
                    maskRank, d0, d1, d2, d3);
                if (!ok) return false;

                new ReadOnlySpan<float>(uO.HostPtr, nO).CopyTo(new Span<float>((void*)output.DevicePointer, nO));
                if (logSumExpOut != null)
                {
                    int nL = checked((int)logSumExpOut.ElementCount);
                    new ReadOnlySpan<float>(uL.HostPtr, nL).CopyTo(new Span<float>((void*)logSumExpOut.DevicePointer, nL));
                }
                return true;
            }
            finally
            {
                uM.Dispose();
                uL.Dispose();
            }
        }
        catch
        {
            return false;
        }
    }

    private static bool TryGetMetalBufferHandle<T>(GpuBuffer<T> buffer, out IntPtr mtlBuffer) where T : unmanaged
    {
        mtlBuffer = MetalComputeEngine.GetBufferHandle(buffer);
        return mtlBuffer != IntPtr.Zero;
    }

    private static MetalComputePipeline? ResolveGemmPipeline<TA, TB, TC>()
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (typeof(TA) == typeof(float) && typeof(TB) == typeof(float) && typeof(TC) == typeof(float))
            return s_psoGemmFp32;
        if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(Half))
            return s_psoGemmFp16F16;
        if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(float))
            return s_psoGemmFp16F32;
        if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(BFloat16))
            return s_psoGemmBf16Bf16;
        if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(float))
            return s_psoGemmBf16F32;
        return null;
    }

    private static bool LaunchGemm(
        MetalComputePipeline pso,
        IntPtr hA, nuint offA,
        IntPtr hB, nuint offB,
        IntPtr hC, nuint offC,
        uint m, uint n, uint k,
        bool transposeA, bool transposeB)
    {
        if (s_engine == null || !s_engine.IsInitialized)
            return false;

        var paramsNative = new GemmParamsNative(m, n, k, transposeA ? 1u : 0u, transposeB ? 1u : 0u);
        bool isHalfTile64 = ReferenceEquals(pso, s_psoGemmFp16F16) || ReferenceEquals(pso, s_psoGemmFp16F32);
        uint tile = isHalfTile64 ? 64u : 32u;
        uint gridX = (n + tile - 1u) / tile;
        uint gridY = (m + tile - 1u) / tile;

        lock (s_lock)
        {
            try
            {
                Span<MetalBufferBinding> bindings =
                [
                    new(hA, offA, 0),
                    new(hB, offB, 1),
                    new(hC, offC, 2)
                ];
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsNative, 1));
                s_engine.DispatchCompute(
                    pso,
                    MTLSize.Create2D(gridX, gridY),
                    MTLSize.Create1D(128),
                    bindings,
                    paramBytes,
                    inlineConstantIndex: 3,
                    waitForCompletion: true);
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    private static bool LaunchFlashAttention(
        IntPtr hQ, nuint offQ,
        IntPtr hK, nuint offK,
        IntPtr hV, nuint offV,
        IntPtr hMask, nuint offMask,
        IntPtr hO, nuint offO,
        IntPtr hL, nuint offL,
        int batch, int headsQ, int headsKv,
        int seqQ, int seqK, int headDimK, int headDimV,
        float scale, bool isCausal, bool hasMask, bool hasLogSumExp,
        int maskRank, int maskDim0, int maskDim1, int maskDim2, int maskDim3)
    {
        if (s_engine == null || !s_engine.IsInitialized || s_psoFlashAttentionF32 == null)
            return false;
        if (batch <= 0 || headsQ <= 0 || headsKv <= 0 || seqQ <= 0 || seqK <= 0 ||
            headDimK <= 0 || headDimV <= 0 || headDimK > MaxGpuHeadDim || headDimV > MaxGpuHeadDim ||
            headsQ % headsKv != 0)
        {
            return false;
        }

        var paramsNative = new FlashAttnParamsNative(
            (uint)batch,
            (uint)headsQ,
            (uint)headsKv,
            (uint)seqQ,
            (uint)seqK,
            (uint)headDimK,
            (uint)headDimV,
            scale,
            isCausal ? 1u : 0u,
            hasMask ? 1u : 0u,
            hasLogSumExp ? 1u : 0u,
            (uint)maskRank,
            (uint)maskDim0,
            (uint)maskDim1,
            (uint)maskDim2,
            (uint)maskDim3);

        bool useSimdgroup = s_psoFlashAttentionF32Sg != null &&
                            headDimK == headDimV &&
                            headDimK <= 128 &&
                            (headDimK & 7) == 0;
        MetalComputePipeline pso = useSimdgroup ? s_psoFlashAttentionF32Sg! : s_psoFlashAttentionF32;
        uint gridX = useSimdgroup ? (((uint)seqQ + 31u) / 32u) : (((uint)seqQ + 3u) / 4u);

        lock (s_lock)
        {
            try
            {
                Span<MetalBufferBinding> bindings =
                [
                    new(hQ, offQ, 0),
                    new(hK, offK, 1),
                    new(hV, offV, 2),
                    new(hMask, offMask, 3),
                    new(hO, offO, 4),
                    new(hL, offL, 5)
                ];
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsNative, 1));
                s_engine.DispatchCompute(
                    pso,
                    new MTLSize(gridX, (nuint)headsQ, (nuint)batch),
                    MTLSize.Create1D(128),
                    bindings,
                    paramBytes,
                    inlineConstantIndex: 6,
                    waitForCompletion: true);
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct GemmParamsNative(uint M, uint N, uint K, uint TransA, uint TransB);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct FlashAttnParamsNative(
        uint Batch,
        uint HeadsQ,
        uint HeadsKv,
        uint SeqQ,
        uint SeqK,
        uint HeadDimK,
        uint HeadDimV,
        float Scale,
        uint IsCausal,
        uint HasMask,
        uint HasLogSumExp,
        uint MaskRank,
        uint MaskDim0,
        uint MaskDim1,
        uint MaskDim2,
        uint MaskDim3);
}
