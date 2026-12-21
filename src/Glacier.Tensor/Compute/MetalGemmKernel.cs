// <copyright file="MetalGemmKernel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Core;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 compute kernels leveraging zero-copy <c>MTLStorageModeShared</c>
/// unified memory for FP32, FP16 (<see cref="Half"/>), and BF16 (<see cref="BFloat16"/>) GEMM as well as
/// FlashAttention-style tiled scaled dot-product attention with GQA, causal masking, and log-sum-exp output.
/// </summary>
internal static unsafe class MetalGemmKernel
{
    private const int MaxGpuHeadDim = 256;

    // FA_BC = 8 keeps threadgroup memory at (8*256 + 8*256 + 4*8) * 4 = 16,512 B,
    // comfortably below Apple Silicon's 32,768-byte threadgroup memory ceiling.
    internal const string MetalTensorKernelSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        constant uint BM = 64u;
        constant uint BN = 64u;
        constant uint BK = 16u;
        constant uint TM = 4u;
        constant uint TN = 4u;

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

        kernel void gemm_fp32(
            device const float* A [[buffer(0)]],
            device const float* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint2 tid [[thread_position_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[64u * 16u];
            threadgroup float sB[16u * 64u];

            uint linearTid = tid.y * 16u + tid.x;
            uint threadRow = tid.y * TM;
            uint threadCol = tid.x * TN;
            uint tileRowBase = tgid.y * BM;
            uint tileColBase = tgid.x * BN;

            float acc[4][4];
            for (uint r = 0; r < TM; ++r)
                for (uint c = 0; c < TN; ++c)
                    acc[r][c] = 0.0f;

            uint numTiles = (params.K + BK - 1u) / BK;
            for (uint t = 0; t < numTiles; ++t) {
                uint kBase = t * BK;
                for (uint i = 0; i < 4u; ++i) {
                    uint idxA = linearTid + i * 256u;
                    uint rowA = idxA / BK;
                    uint colA = idxA % BK;
                    uint gRowA = tileRowBase + rowA;
                    uint gColA = kBase + colA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offsetA = (params.transA == 0u)
                            ? (ulong(gRowA) * params.K + gColA)
                            : (ulong(gColA) * params.M + gRowA);
                        valA = A[offsetA];
                    }
                    sA[idxA] = valA;

                    uint idxB = linearTid + i * 256u;
                    uint rowB = idxB / BN;
                    uint colB = idxB % BN;
                    uint gRowB = kBase + rowB;
                    uint gColB = tileColBase + colB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offsetB = (params.transB == 0u)
                            ? (ulong(gRowB) * params.N + gColB)
                            : (ulong(gColB) * params.K + gRowB);
                        valB = B[offsetB];
                    }
                    sB[idxB] = valB;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; ++kk) {
                    float aReg[4];
                    float bReg[4];
                    for (uint r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + kk];
                    for (uint c = 0; c < TN; ++c) bReg[c] = sB[kk * BN + threadCol + c];
                    for (uint r = 0; r < TM; ++r)
                        for (uint c = 0; c < TN; ++c)
                            acc[r][c] = fma(aReg[r], bReg[c], acc[r][c]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint globalRowBase = tileRowBase + threadRow;
            uint globalColBase = tileColBase + threadCol;
            for (uint r = 0; r < TM; ++r) {
                uint cr = globalRowBase + r;
                if (cr < params.M) {
                    for (uint c = 0; c < TN; ++c) {
                        uint cc = globalColBase + c;
                        if (cc < params.N) {
                            C[ulong(cr) * params.N + cc] = acc[r][c];
                        }
                    }
                }
            }
        }

        kernel void gemm_fp16_f16(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device ushort* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint2 tid [[thread_position_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[64u * 16u];
            threadgroup float sB[16u * 64u];

            uint linearTid = tid.y * 16u + tid.x;
            uint threadRow = tid.y * TM;
            uint threadCol = tid.x * TN;
            uint tileRowBase = tgid.y * BM;
            uint tileColBase = tgid.x * BN;

            float acc[4][4];
            for (uint r = 0; r < TM; ++r)
                for (uint c = 0; c < TN; ++c)
                    acc[r][c] = 0.0f;

            uint numTiles = (params.K + BK - 1u) / BK;
            for (uint t = 0; t < numTiles; ++t) {
                uint kBase = t * BK;
                for (uint i = 0; i < 4u; ++i) {
                    uint idxA = linearTid + i * 256u;
                    uint rowA = idxA / BK;
                    uint colA = idxA % BK;
                    uint gRowA = tileRowBase + rowA;
                    uint gColA = kBase + colA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offsetA = (params.transA == 0u)
                            ? (ulong(gRowA) * params.K + gColA)
                            : (ulong(gColA) * params.M + gRowA);
                        valA = fp16_bits_to_f32(A[offsetA]);
                    }
                    sA[idxA] = valA;

                    uint idxB = linearTid + i * 256u;
                    uint rowB = idxB / BN;
                    uint colB = idxB % BN;
                    uint gRowB = kBase + rowB;
                    uint gColB = tileColBase + colB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offsetB = (params.transB == 0u)
                            ? (ulong(gRowB) * params.N + gColB)
                            : (ulong(gColB) * params.K + gRowB);
                        valB = fp16_bits_to_f32(B[offsetB]);
                    }
                    sB[idxB] = valB;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; ++kk) {
                    float aReg[4];
                    float bReg[4];
                    for (uint r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + kk];
                    for (uint c = 0; c < TN; ++c) bReg[c] = sB[kk * BN + threadCol + c];
                    for (uint r = 0; r < TM; ++r)
                        for (uint c = 0; c < TN; ++c)
                            acc[r][c] = fma(aReg[r], bReg[c], acc[r][c]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint globalRowBase = tileRowBase + threadRow;
            uint globalColBase = tileColBase + threadCol;
            for (uint r = 0; r < TM; ++r) {
                uint cr = globalRowBase + r;
                if (cr < params.M) {
                    for (uint c = 0; c < TN; ++c) {
                        uint cc = globalColBase + c;
                        if (cc < params.N) {
                            C[ulong(cr) * params.N + cc] = f32_to_fp16_bits(acc[r][c]);
                        }
                    }
                }
            }
        }

        kernel void gemm_fp16_f32(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint2 tid [[thread_position_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[64u * 16u];
            threadgroup float sB[16u * 64u];

            uint linearTid = tid.y * 16u + tid.x;
            uint threadRow = tid.y * TM;
            uint threadCol = tid.x * TN;
            uint tileRowBase = tgid.y * BM;
            uint tileColBase = tgid.x * BN;

            float acc[4][4];
            for (uint r = 0; r < TM; ++r)
                for (uint c = 0; c < TN; ++c)
                    acc[r][c] = 0.0f;

            uint numTiles = (params.K + BK - 1u) / BK;
            for (uint t = 0; t < numTiles; ++t) {
                uint kBase = t * BK;
                for (uint i = 0; i < 4u; ++i) {
                    uint idxA = linearTid + i * 256u;
                    uint rowA = idxA / BK;
                    uint colA = idxA % BK;
                    uint gRowA = tileRowBase + rowA;
                    uint gColA = kBase + colA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offsetA = (params.transA == 0u)
                            ? (ulong(gRowA) * params.K + gColA)
                            : (ulong(gColA) * params.M + gRowA);
                        valA = fp16_bits_to_f32(A[offsetA]);
                    }
                    sA[idxA] = valA;

                    uint idxB = linearTid + i * 256u;
                    uint rowB = idxB / BN;
                    uint colB = idxB % BN;
                    uint gRowB = kBase + rowB;
                    uint gColB = tileColBase + colB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offsetB = (params.transB == 0u)
                            ? (ulong(gRowB) * params.N + gColB)
                            : (ulong(gColB) * params.K + gRowB);
                        valB = fp16_bits_to_f32(B[offsetB]);
                    }
                    sB[idxB] = valB;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; ++kk) {
                    float aReg[4];
                    float bReg[4];
                    for (uint r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + kk];
                    for (uint c = 0; c < TN; ++c) bReg[c] = sB[kk * BN + threadCol + c];
                    for (uint r = 0; r < TM; ++r)
                        for (uint c = 0; c < TN; ++c)
                            acc[r][c] = fma(aReg[r], bReg[c], acc[r][c]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint globalRowBase = tileRowBase + threadRow;
            uint globalColBase = tileColBase + threadCol;
            for (uint r = 0; r < TM; ++r) {
                uint cr = globalRowBase + r;
                if (cr < params.M) {
                    for (uint c = 0; c < TN; ++c) {
                        uint cc = globalColBase + c;
                        if (cc < params.N) {
                            C[ulong(cr) * params.N + cc] = acc[r][c];
                        }
                    }
                }
            }
        }

        kernel void gemm_bf16_bf16(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device ushort* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint2 tid [[thread_position_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[64u * 16u];
            threadgroup float sB[16u * 64u];

            uint linearTid = tid.y * 16u + tid.x;
            uint threadRow = tid.y * TM;
            uint threadCol = tid.x * TN;
            uint tileRowBase = tgid.y * BM;
            uint tileColBase = tgid.x * BN;

            float acc[4][4];
            for (uint r = 0; r < TM; ++r)
                for (uint c = 0; c < TN; ++c)
                    acc[r][c] = 0.0f;

            uint numTiles = (params.K + BK - 1u) / BK;
            for (uint t = 0; t < numTiles; ++t) {
                uint kBase = t * BK;
                for (uint i = 0; i < 4u; ++i) {
                    uint idxA = linearTid + i * 256u;
                    uint rowA = idxA / BK;
                    uint colA = idxA % BK;
                    uint gRowA = tileRowBase + rowA;
                    uint gColA = kBase + colA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offsetA = (params.transA == 0u)
                            ? (ulong(gRowA) * params.K + gColA)
                            : (ulong(gColA) * params.M + gRowA);
                        valA = bf16_to_f32(A[offsetA]);
                    }
                    sA[idxA] = valA;

                    uint idxB = linearTid + i * 256u;
                    uint rowB = idxB / BN;
                    uint colB = idxB % BN;
                    uint gRowB = kBase + rowB;
                    uint gColB = tileColBase + colB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offsetB = (params.transB == 0u)
                            ? (ulong(gRowB) * params.N + gColB)
                            : (ulong(gColB) * params.K + gRowB);
                        valB = bf16_to_f32(B[offsetB]);
                    }
                    sB[idxB] = valB;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; ++kk) {
                    float aReg[4];
                    float bReg[4];
                    for (uint r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + kk];
                    for (uint c = 0; c < TN; ++c) bReg[c] = sB[kk * BN + threadCol + c];
                    for (uint r = 0; r < TM; ++r)
                        for (uint c = 0; c < TN; ++c)
                            acc[r][c] = fma(aReg[r], bReg[c], acc[r][c]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint globalRowBase = tileRowBase + threadRow;
            uint globalColBase = tileColBase + threadCol;
            for (uint r = 0; r < TM; ++r) {
                uint cr = globalRowBase + r;
                if (cr < params.M) {
                    for (uint c = 0; c < TN; ++c) {
                        uint cc = globalColBase + c;
                        if (cc < params.N) {
                            C[ulong(cr) * params.N + cc] = f32_to_bf16(acc[r][c]);
                        }
                    }
                }
            }
        }

        kernel void gemm_bf16_f32(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint2 tid [[thread_position_in_threadgroup]],
            uint2 tgid [[threadgroup_position_in_grid]])
        {
            threadgroup float sA[64u * 16u];
            threadgroup float sB[16u * 64u];

            uint linearTid = tid.y * 16u + tid.x;
            uint threadRow = tid.y * TM;
            uint threadCol = tid.x * TN;
            uint tileRowBase = tgid.y * BM;
            uint tileColBase = tgid.x * BN;

            float acc[4][4];
            for (uint r = 0; r < TM; ++r)
                for (uint c = 0; c < TN; ++c)
                    acc[r][c] = 0.0f;

            uint numTiles = (params.K + BK - 1u) / BK;
            for (uint t = 0; t < numTiles; ++t) {
                uint kBase = t * BK;
                for (uint i = 0; i < 4u; ++i) {
                    uint idxA = linearTid + i * 256u;
                    uint rowA = idxA / BK;
                    uint colA = idxA % BK;
                    uint gRowA = tileRowBase + rowA;
                    uint gColA = kBase + colA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offsetA = (params.transA == 0u)
                            ? (ulong(gRowA) * params.K + gColA)
                            : (ulong(gColA) * params.M + gRowA);
                        valA = bf16_to_f32(A[offsetA]);
                    }
                    sA[idxA] = valA;

                    uint idxB = linearTid + i * 256u;
                    uint rowB = idxB / BN;
                    uint colB = idxB % BN;
                    uint gRowB = kBase + rowB;
                    uint gColB = tileColBase + colB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offsetB = (params.transB == 0u)
                            ? (ulong(gRowB) * params.N + gColB)
                            : (ulong(gColB) * params.K + gRowB);
                        valB = bf16_to_f32(B[offsetB]);
                    }
                    sB[idxB] = valB;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < BK; ++kk) {
                    float aReg[4];
                    float bReg[4];
                    for (uint r = 0; r < TM; ++r) aReg[r] = sA[(threadRow + r) * BK + kk];
                    for (uint c = 0; c < TN; ++c) bReg[c] = sB[kk * BN + threadCol + c];
                    for (uint r = 0; r < TM; ++r)
                        for (uint c = 0; c < TN; ++c)
                            acc[r][c] = fma(aReg[r], bReg[c], acc[r][c]);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint globalRowBase = tileRowBase + threadRow;
            uint globalColBase = tileColBase + threadCol;
            for (uint r = 0; r < TM; ++r) {
                uint cr = globalRowBase + r;
                if (cr < params.M) {
                    for (uint c = 0; c < TN; ++c) {
                        uint cc = globalColBase + c;
                        if (cc < params.N) {
                            C[ulong(cr) * params.N + cc] = acc[r][c];
                        }
                    }
                }
            }
        }

        // FlashAttention-style tiled online-softmax kernel for Apple Silicon (32-lane simdgroup).
        // Uses FA_BC = 8 so threadgroup memory = (8*256 + 8*256 + 4*8) * 4 = 16,512 B (< 32 KiB).
        // Grid: (ceil(seqQ / 4), headsQ, batch), Threadgroup: (128, 1, 1).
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
            if (b >= params.batch || h >= params.headsQ || params.headDimK > FA_MAX_D || params.headDimV > FA_MAX_D) {
                return;
            }

            uint qRow = tgid.x * numSimds + simdId;
            uint headsPerKv = params.headsQ / params.headsKv;
            uint hKv = h / headsPerKv;

            device const float* qBase = Q + (ulong(b) * params.headsQ + h) * params.seqQ * params.headDimK;
            device const float* kBase = K + (ulong(b) * params.headsKv + hKv) * params.seqK * params.headDimK;
            device const float* vBase = V + (ulong(b) * params.headsKv + hKv) * params.seqK * params.headDimV;
            device float* oBase = O + (ulong(b) * params.headsQ + h) * params.seqQ * params.headDimV;

            float q_reg[8];
            float o_reg[8];
            for (uint r = 0; r < 8u; ++r) {
                q_reg[r] = 0.0f;
                o_reg[r] = 0.0f;
                uint d = lane + r * 32u;
                if (qRow < params.seqQ && d < params.headDimK) {
                    q_reg[r] = qBase[ulong(qRow) * params.headDimK + d];
                }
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
                    uint c = idx % params.headDimK;
                    s_K[r * params.headDimK + c] = kBase[ulong(kStart + r) * params.headDimK + c];
                }

                uint totalV = tileLen * params.headDimV;
                for (uint idx = tid; idx < totalV; idx += tgSize) {
                    uint r = idx / params.headDimV;
                    uint c = idx % params.headDimV;
                    s_V[r * params.headDimV + c] = vBase[ulong(kStart + r) * params.headDimV + c];
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0; j < tileLen; ++j) {
                    float partial = 0.0f;
                    if (qRow < params.seqQ) {
                        threadgroup const float* kRowPtr = s_K + j * params.headDimK;
                        for (uint r = 0; r < 8u; ++r) {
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
                            if (params.maskRank == 2u) {
                                uint qIdx = (params.maskDim0 == 1u) ? 0u : qRow;
                                uint kIdx = (params.maskDim1 == 1u) ? 0u : kCol;
                                s += Mask[ulong(qIdx) * params.maskDim1 + kIdx];
                            } else if (params.maskRank == 3u) {
                                uint bIdx = (params.maskDim0 == 1u) ? 0u : b;
                                uint qIdx = (params.maskDim1 == 1u) ? 0u : qRow;
                                uint kIdx = (params.maskDim2 == 1u) ? 0u : kCol;
                                s += Mask[(ulong(bIdx) * params.maskDim1 + qIdx) * params.maskDim2 + kIdx];
                            } else if (params.maskRank == 4u) {
                                uint bIdx = (params.maskDim0 == 1u) ? 0u : b;
                                uint hIdx = (params.maskDim1 == 1u) ? 0u : h;
                                uint qIdx = (params.maskDim2 == 1u) ? 0u : qRow;
                                uint kIdx = (params.maskDim3 == 1u) ? 0u : kCol;
                                s += Mask[((ulong(bIdx) * params.maskDim1 + hIdx) * params.maskDim2 + qIdx) * params.maskDim3 + kIdx];
                            }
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

                    for (uint r = 0; r < 8u; ++r) {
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
                for (uint r = 0; r < 8u; ++r) {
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

    private static readonly Lock s_lock = new();
    private static volatile bool s_initialized;
    private static bool s_available;
    private static MetalComputeEngine? s_engine;
    private static MetalComputePipeline? s_psoGemmFp32;
    private static MetalComputePipeline? s_psoGemmFp16F16;
    private static MetalComputePipeline? s_psoGemmFp16F32;
    private static MetalComputePipeline? s_psoGemmBf16Bf16;
    private static MetalComputePipeline? s_psoGemmBf16F32;
    private static MetalComputePipeline? s_psoFlashAttentionF32;
    private static GpuBuffer<float>? s_dummyBuffer;

    static MetalGemmKernel()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Cleanup();
    }

    public static bool IsSupported => EnsureInitialized();
    public static string DeviceName => EnsureInitialized() && s_engine != null ? s_engine.DeviceInfo.DeviceName : string.Empty;
    internal static MetalComputeEngine? Engine => EnsureInitialized() ? s_engine : null;

    private static void Cleanup()
    {
        lock (s_lock)
        {
            s_dummyBuffer?.Dispose();
            s_dummyBuffer = null;

            s_psoGemmFp32 = null;
            s_psoGemmFp16F16 = null;
            s_psoGemmFp16F32 = null;
            s_psoGemmBf16Bf16 = null;
            s_psoGemmBf16F32 = null;
            s_psoFlashAttentionF32 = null;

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
        s_dummyBuffer?.Dispose();
        s_dummyBuffer = null;
        s_psoGemmFp32 = null;
        s_psoGemmFp16F16 = null;
        s_psoGemmFp16F32 = null;
        s_psoGemmBf16Bf16 = null;
        s_psoGemmBf16F32 = null;
        s_psoFlashAttentionF32 = null;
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
        s_dummyBuffer = engine.AllocateSharedBuffer<float>(4);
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
            IntPtr hA = MetalComputeEngine.GetBufferHandle(a.Buffer);
            IntPtr hB = MetalComputeEngine.GetBufferHandle(b.Buffer);
            IntPtr hC = MetalComputeEngine.GetBufferHandle(c.Buffer);
            nuint offA = checked((nuint)((ulong)a.ElementOffset * (ulong)sizeof(TA)));
            nuint offB = checked((nuint)((ulong)b.ElementOffset * (ulong)sizeof(TB)));
            nuint offC = checked((nuint)((ulong)c.ElementOffset * (ulong)sizeof(TC)));

            return LaunchGemm(pso, hA, offA, hB, offB, hC, offC, (uint)m, (uint)n, (uint)k, transposeA, transposeB);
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

            using var bufA = s_engine.AllocateSharedBuffer(aSrc.AsSpan());
            using var bufB = s_engine.AllocateSharedBuffer(bSrc.AsSpan());
            using var bufC = s_engine.AllocateSharedBuffer<TC>(checked((int)cDst.ElementCount));

            if (!LaunchGemm(
                pso,
                MetalComputeEngine.GetBufferHandle(bufA), 0,
                MetalComputeEngine.GetBufferHandle(bufB), 0,
                MetalComputeEngine.GetBufferHandle(bufC), 0,
                (uint)m, (uint)n, (uint)k,
                transposeA, transposeB))
            {
                return false;
            }

            bufC.CopyToHost(cDst.AsSpan());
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
        if (!EnsureInitialized() || s_engine == null || s_psoFlashAttentionF32 == null || s_dummyBuffer == null)
            return false;
        if (headDimK > MaxGpuHeadDim || headDimV > MaxGpuHeadDim)
            return false;

        try
        {
            using var bufQ = s_engine.AllocateSharedBuffer(q.AsSpan());
            using var bufK = s_engine.AllocateSharedBuffer(k.AsSpan());
            using var bufV = s_engine.AllocateSharedBuffer(v.AsSpan());
            using var bufO = s_engine.AllocateSharedBuffer<float>(checked((int)output.ElementCount));
            using var bufMask = mask != null ? s_engine.AllocateSharedBuffer(mask.AsSpan()) : null;
            using var bufL = logSumExpOut != null ? s_engine.AllocateSharedBuffer<float>(checked((int)logSumExpOut.ElementCount)) : null;

            FlashAttentionKernels.ExtractMaskDims(mask, out int maskRank, out int d0, out int d1, out int d2, out int d3);

            bool ok = LaunchFlashAttention(
                MetalComputeEngine.GetBufferHandle(bufQ), 0,
                MetalComputeEngine.GetBufferHandle(bufK), 0,
                MetalComputeEngine.GetBufferHandle(bufV), 0,
                bufMask != null ? MetalComputeEngine.GetBufferHandle(bufMask) : MetalComputeEngine.GetBufferHandle(s_dummyBuffer), 0,
                MetalComputeEngine.GetBufferHandle(bufO), 0,
                bufL != null ? MetalComputeEngine.GetBufferHandle(bufL) : MetalComputeEngine.GetBufferHandle(s_dummyBuffer), 0,
                batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                scale, isCausal, mask != null, logSumExpOut != null,
                maskRank, d0, d1, d2, d3);

            if (!ok) return false;

            bufO.CopyToHost(output.AsSpan());
            bufL?.CopyToHost(logSumExpOut!.AsSpan());
            return true;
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
        if (!EnsureInitialized() || s_engine == null || s_psoFlashAttentionF32 == null || s_dummyBuffer == null)
            return false;
        if (headDimK > MaxGpuHeadDim || headDimV > MaxGpuHeadDim)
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
            IntPtr hDummy = MetalComputeEngine.GetBufferHandle(s_dummyBuffer);
            return LaunchFlashAttention(
                MetalComputeEngine.GetBufferHandle(q.Buffer), checked((nuint)((ulong)q.ElementOffset * sizeof(float))),
                MetalComputeEngine.GetBufferHandle(k.Buffer), checked((nuint)((ulong)k.ElementOffset * sizeof(float))),
                MetalComputeEngine.GetBufferHandle(v.Buffer), checked((nuint)((ulong)v.ElementOffset * sizeof(float))),
                mask != null ? MetalComputeEngine.GetBufferHandle(mask.Buffer) : hDummy,
                mask != null ? checked((nuint)((ulong)mask.ElementOffset * sizeof(float))) : 0,
                MetalComputeEngine.GetBufferHandle(output.Buffer), checked((nuint)((ulong)output.ElementOffset * sizeof(float))),
                logSumExpOut != null ? MetalComputeEngine.GetBufferHandle(logSumExpOut.Buffer) : hDummy,
                logSumExpOut != null ? checked((nuint)((ulong)logSumExpOut.ElementOffset * sizeof(float))) : 0,
                batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                scale, isCausal, mask != null, logSumExpOut != null,
                maskRank, d0, d1, d2, d3);
        }
        catch
        {
            return false;
        }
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
        uint gridX = (n + 63u) / 64u;
        uint gridY = (m + 63u) / 64u;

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
                    MTLSize.Create2D(16, 16),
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

        uint gridX = ((uint)seqQ + 3u) / 4u;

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
                    s_psoFlashAttentionF32,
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
