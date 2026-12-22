// <copyright file="MetalGemmKernel.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Text;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Tensor.Core;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 compute kernels leveraging zero-copy <c>MTLStorageModeShared</c>
/// unified memory (including 16 KiB page-aligned <c>newBufferWithBytesNoCopy:</c> host tensor binding)
/// for FP32, FP16 (<see cref="Half"/>), and BF16 (<see cref="BFloat16"/>) <c>simdgroup_matrix</c> and
/// Metal 4 <c>mpp::tensor_ops::matmul2d</c> GEMM, plus FlashAttention-style tiled scaled dot-product
/// attention with GQA, causal masking, and log-sum-exp output.
/// </summary>
internal static unsafe partial class MetalGemmKernel
{
    private const string LibObjc = "/usr/lib/libobjc.A.dylib";
    private const nuint ApplePageBytes = NativeMemoryBlock<byte>.AppleVmPageAlignment; // 16,384 B
    private const nuint ApplePageMask = ApplePageBytes - 1;
    private const nuint MtlLanguageVersion4_1 = (4u << 16) + 1u;
    private const nuint MtlLanguageVersion4_0 = 4u << 16;

    private const int MaxGpuHeadDim = 256;
    private const int MaxScratchSlots = 4;
    private const long MaxPooledSlotBytes = 16L * 1024 * 1024;
    private const long MaxTotalPooledBytes = 48L * 1024 * 1024;

    // =========================================================================
    // Objective-C Runtime Trampolines (AAPCS64 typed non-variadic, NO SuppressGCTransition)
    // =========================================================================

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_getClass", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr ObjcGetClassNative(string className);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "sel_registerName", StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr SelRegisterNameNative(string selectorName);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_release")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void ObjcReleaseNative(IntPtr obj);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_autoreleasePoolPush")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr AutoreleasePoolPushNative();

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_autoreleasePoolPop")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void AutoreleasePoolPopNative(IntPtr pool);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr(IntPtr receiver, IntPtr selector);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_IntPtr_IntPtr(IntPtr receiver, IntPtr selector, IntPtr arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void MsgSend_Void_NUInt(IntPtr receiver, IntPtr selector, nuint arg1);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_NewBufferNoCopy(
        IntPtr receiver,
        IntPtr selector,
        IntPtr pointer,
        nuint length,
        nuint options,
        IntPtr deallocator);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [LibraryImport(LibObjc, EntryPoint = "objc_msgSend")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial IntPtr MsgSend_NewLibraryWithOptions(
        IntPtr receiver,
        IntPtr selector,
        IntPtr nsSource,
        IntPtr compileOptions,
        ref IntPtr nsError);

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    private static class AppleExtraSelectors
    {
        public static readonly IntPtr NewBufferWithBytesNoCopy =
            SelRegisterNameNative("newBufferWithBytesNoCopy:length:options:deallocator:");
        public static readonly IntPtr NewLibraryWithSourceOptionsError =
            SelRegisterNameNative("newLibraryWithSource:options:error:");
        public static readonly IntPtr Alloc = SelRegisterNameNative("alloc");
        public static readonly IntPtr Init = SelRegisterNameNative("init");
        public static readonly IntPtr SetLanguageVersion = SelRegisterNameNative("setLanguageVersion:");
        public static readonly IntPtr StringWithUtf8String = SelRegisterNameNative("stringWithUTF8String:");
        public static readonly IntPtr NsStringClass = ObjcGetClassNative("NSString");
        public static readonly IntPtr MtlCompileOptionsClass = ObjcGetClassNative("MTLCompileOptions");
    }

    // =========================================================================
    // Tier 1: Universal M1–M6 MSL 3.0 simdgroup_matrix Kernels (< 32,768 B TG ceiling)
    // - gemm_fp32 / gemm_bf16_* : (2*64*12 + 2*8*68 + 4*64)*4 = 11,520 B (< 16 KiB)
    // - gemm_fp16_*             : (2*64*20 + 2*16*68)*2 + (4*64)*4 = 10,496 B (< 16 KiB)
    // - flash_attention_fwd_f32_sg : (128*20 + 16*132 + 4*8*20)*4 = 21,248 B
    // - flash_attention_fwd_f32    : (8*256 + 8*256 + 4*8)*4 = 16,512 B
    // =========================================================================
    internal const string MetalTensorKernelSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        using namespace metal;

        constant uint BM = 64u;
        constant uint BN = 64u;
        constant uint BK_DB8 = 8u;
        constant uint BK_DB16 = 16u;
        constant uint SA_STRIDE_DB8 = 12u;
        constant uint SB_STRIDE_DB8 = 68u;
        constant uint SA_STRIDE_F16_DB16 = 20u;
        constant uint SB_STRIDE_F16_DB16 = 68u;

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

        // Bijective 2D threadgroup swizzling across 4-row strips to maximize SLC/L2 reuse of B.
        inline uint2 swizzle_tg(uint2 tgid, uint gridX, uint gridY, uint swizzleM) {
            uint groupIdx = tgid.y / swizzleM;
            uint firstM = groupIdx * swizzleM;
            uint groupSizeM = min(swizzleM, gridY - firstM);
            uint linearStrip = (tgid.y - firstM) * gridX + tgid.x;
            return uint2(linearStrip / groupSizeM, firstM + (linearStrip % groupSizeM));
        }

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

        // 64x64 zero-spill streamed simdgroup_matrix<float, 8, 8> FP32 GEMM (128 threads = 4 simdgroups, 11,520 B TG).
        // Interior NN tiles use zero-barrier streamed direct-device simdgroup_load; boundary/transposed tiles use
        // double-buffered 1-barrier/K-step staging.
        kernel void gemm_fp32(
            device const float* A [[buffer(0)]],
            device const float* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 rawTgid [[threadgroup_position_in_grid]],
            uint2 numTg [[threadgroups_per_grid]])
        {
            threadgroup float sA[2][BM * SA_STRIDE_DB8];
            threadgroup float sB[2][BK_DB8 * SB_STRIDE_DB8];
            threadgroup float sOut[4u * 64u];

            uint2 tgid = swizzle_tg(rawTgid, numTg.x, numTg.y, 4u);
            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= params.M || blockCol >= params.N) {
                return;
            }

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);
            bool fastDirect = (params.transA == 0u) && (params.transB == 0u) && fullTile && ((params.K & 7u) == 0u);

            if (fastDirect) {
                device const float* aPtr = A + ulong(blockRow + sgRow) * params.K;
                device const float* bPtr = B + (blockCol + sgCol);
                for (uint kk = 0; kk < params.K; kk += 8u) {
                    simdgroup_matrix<float, 8, 8> fA0, fA1, fB;
                    simdgroup_load(fA0, aPtr + kk, params.K);
                    simdgroup_load(fA1, aPtr + ulong(8u) * params.K + kk, params.K);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, bPtr + ulong(kk) * params.N + tj * 8u, params.N);
                        simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                        simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                    }
                    simdgroup_load(fA0, aPtr + ulong(16u) * params.K + kk, params.K);
                    simdgroup_load(fA1, aPtr + ulong(24u) * params.K + kk, params.K);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, bPtr + ulong(kk) * params.N + tj * 8u, params.N);
                        simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                        simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                    }
                }
            } else {
                uint kTiles = (params.K + BK_DB8 - 1u) / BK_DB8;
                // Prologue: load tile 0 into buffer 0
                for (uint idx = tidLinear; idx < BM * BK_DB8; idx += 128u) {
                    uint rA = idx >> 3;
                    uint cA = idx & 7u;
                    uint gRowA = blockRow + rA;
                    uint gColA = cA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                        valA = A[offA];
                    }
                    sA[0][rA * SA_STRIDE_DB8 + cA] = valA;
                }
                for (uint idx = tidLinear; idx < BK_DB8 * BN; idx += 128u) {
                    uint rB = idx >> 6;
                    uint cB = idx & 63u;
                    uint gRowB = rB;
                    uint gColB = blockCol + cB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                        valB = B[offB];
                    }
                    sB[0][rB * SB_STRIDE_DB8 + cB] = valB;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint buf = 0u;
                for (uint kt = 0u; kt < kTiles; ++kt) {
                    uint nxt = 1u - buf;
                    if (kt + 1u < kTiles) {
                        uint nextK = (kt + 1u) * BK_DB8;
                        for (uint idx = tidLinear; idx < BM * BK_DB8; idx += 128u) {
                            uint rA = idx >> 3;
                            uint cA = idx & 7u;
                            uint gRowA = blockRow + rA;
                            uint gColA = nextK + cA;
                            float valA = 0.0f;
                            if (gRowA < params.M && gColA < params.K) {
                                ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                                valA = A[offA];
                            }
                            sA[nxt][rA * SA_STRIDE_DB8 + cA] = valA;
                        }
                        for (uint idx = tidLinear; idx < BK_DB8 * BN; idx += 128u) {
                            uint rB = idx >> 6;
                            uint cB = idx & 63u;
                            uint gRowB = nextK + rB;
                            uint gColB = blockCol + cB;
                            float valB = 0.0f;
                            if (gRowB < params.K && gColB < params.N) {
                                ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                                valB = B[offB];
                            }
                            sB[nxt][rB * SB_STRIDE_DB8 + cB] = valB;
                        }
                    }

                    simdgroup_matrix<float, 8, 8> fA0, fA1, fB;
                    simdgroup_load(fA0, &sA[buf][(sgRow + 0u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                    simdgroup_load(fA1, &sA[buf][(sgRow + 8u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, &sB[buf][sgCol + tj * 8u], SB_STRIDE_DB8);
                        simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                        simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                    }
                    simdgroup_load(fA0, &sA[buf][(sgRow + 16u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                    simdgroup_load(fA1, &sA[buf][(sgRow + 24u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, &sB[buf][sgCol + tj * 8u], SB_STRIDE_DB8);
                        simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                        simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                    }

                    if (kt + 1u < kTiles) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    buf = nxt;
                }
            }

            if (fullTile) {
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

        // 64x64 zero-spill streamed simdgroup_matrix<half, 8, 8> -> FP32 acc -> FP16 output GEMM (10,496 B TG).
        // Eliminates the legacy 32-barrier epilogue on interior tiles via in-register thread_elements() conversion.
        kernel void gemm_fp16_f16(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device ushort* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 rawTgid [[threadgroup_position_in_grid]],
            uint2 numTg [[threadgroups_per_grid]])
        {
            threadgroup half sA[2][BM * SA_STRIDE_F16_DB16];
            threadgroup half sB[2][BK_DB16 * SB_STRIDE_F16_DB16];
            threadgroup float sOut[4u * 64u];

            uint2 tgid = swizzle_tg(rawTgid, numTg.x, numTg.y, 4u);
            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= params.M || blockCol >= params.N) {
                return;
            }

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            device const half* Ah = (device const half*)A;
            device const half* Bh = (device const half*)B;
            device half* Ch = (device half*)C;

            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);
            bool fastDirect = (params.transA == 0u) && (params.transB == 0u) && fullTile && ((params.K & 7u) == 0u);

            if (fastDirect) {
                device const half* aPtr = Ah + ulong(blockRow + sgRow) * params.K;
                device const half* bPtr = Bh + (blockCol + sgCol);
                for (uint kk = 0; kk < params.K; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fA0, fA1, fB;
                    simdgroup_load(fA0, aPtr + kk, params.K);
                    simdgroup_load(fA1, aPtr + ulong(8u) * params.K + kk, params.K);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, bPtr + ulong(kk) * params.N + tj * 8u, params.N);
                        simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                        simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                    }
                    simdgroup_load(fA0, aPtr + ulong(16u) * params.K + kk, params.K);
                    simdgroup_load(fA1, aPtr + ulong(24u) * params.K + kk, params.K);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, bPtr + ulong(kk) * params.N + tj * 8u, params.N);
                        simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                        simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                    }
                }
            } else {
                uint kTiles = (params.K + BK_DB16 - 1u) / BK_DB16;
                for (uint idx = tidLinear; idx < BM * BK_DB16; idx += 128u) {
                    uint rA = idx >> 4;
                    uint cA = idx & 15u;
                    uint gRowA = blockRow + rA;
                    uint gColA = cA;
                    half valA = half(0.0h);
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                        valA = Ah[offA];
                    }
                    sA[0][rA * SA_STRIDE_F16_DB16 + cA] = valA;
                }
                for (uint idx = tidLinear; idx < BK_DB16 * BN; idx += 128u) {
                    uint rB = idx >> 6;
                    uint cB = idx & 63u;
                    uint gRowB = rB;
                    uint gColB = blockCol + cB;
                    half valB = half(0.0h);
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                        valB = Bh[offB];
                    }
                    sB[0][rB * SB_STRIDE_F16_DB16 + cB] = valB;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint buf = 0u;
                for (uint kt = 0u; kt < kTiles; ++kt) {
                    uint nxt = 1u - buf;
                    if (kt + 1u < kTiles) {
                        uint nextK = (kt + 1u) * BK_DB16;
                        for (uint idx = tidLinear; idx < BM * BK_DB16; idx += 128u) {
                            uint rA = idx >> 4;
                            uint cA = idx & 15u;
                            uint gRowA = blockRow + rA;
                            uint gColA = nextK + cA;
                            half valA = half(0.0h);
                            if (gRowA < params.M && gColA < params.K) {
                                ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                                valA = Ah[offA];
                            }
                            sA[nxt][rA * SA_STRIDE_F16_DB16 + cA] = valA;
                        }
                        for (uint idx = tidLinear; idx < BK_DB16 * BN; idx += 128u) {
                            uint rB = idx >> 6;
                            uint cB = idx & 63u;
                            uint gRowB = nextK + rB;
                            uint gColB = blockCol + cB;
                            half valB = half(0.0h);
                            if (gRowB < params.K && gColB < params.N) {
                                ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                                valB = Bh[offB];
                            }
                            sB[nxt][rB * SB_STRIDE_F16_DB16 + cB] = valB;
                        }
                    }

                    for (uint kk = 0; kk < BK_DB16; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> fA0, fA1, fB;
                        simdgroup_load(fA0, &sA[buf][(sgRow + 0u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        simdgroup_load(fA1, &sA[buf][(sgRow + 8u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        for (uint tj = 0; tj < 4u; ++tj) {
                            simdgroup_load(fB, &sB[buf][kk * SB_STRIDE_F16_DB16 + sgCol + tj * 8u], SB_STRIDE_F16_DB16);
                            simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                            simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                        }
                        simdgroup_load(fA0, &sA[buf][(sgRow + 16u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        simdgroup_load(fA1, &sA[buf][(sgRow + 24u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        for (uint tj = 0; tj < 4u; ++tj) {
                            simdgroup_load(fB, &sB[buf][kk * SB_STRIDE_F16_DB16 + sgCol + tj * 8u], SB_STRIDE_F16_DB16);
                            simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                            simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                        }
                    }

                    if (kt + 1u < kTiles) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    buf = nxt;
                }
            }

            if (fullTile) {
                for (uint ti = 0; ti < 4u; ++ti) {
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_matrix<half, 8, 8> outH;
                        auto srcElems = acc[ti][tj].thread_elements();
                        outH.thread_elements()[0] = half(srcElems[0]);
                        outH.thread_elements()[1] = half(srcElems[1]);
                        simdgroup_store(outH, &Ch[ulong(blockRow + sgRow + ti * 8u) * params.N + blockCol + sgCol + tj * 8u], params.N);
                    }
                }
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
                                Ch[ulong(cr) * params.N + cc] = half(sgOut[e]);
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // 64x64 zero-spill streamed simdgroup_matrix<half, 8, 8> -> FP32 acc -> FP32 output GEMM (10,496 B TG).
        kernel void gemm_fp16_f32(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 rawTgid [[threadgroup_position_in_grid]],
            uint2 numTg [[threadgroups_per_grid]])
        {
            threadgroup half sA[2][BM * SA_STRIDE_F16_DB16];
            threadgroup half sB[2][BK_DB16 * SB_STRIDE_F16_DB16];
            threadgroup float sOut[4u * 64u];

            uint2 tgid = swizzle_tg(rawTgid, numTg.x, numTg.y, 4u);
            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= params.M || blockCol >= params.N) {
                return;
            }

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            device const half* Ah = (device const half*)A;
            device const half* Bh = (device const half*)B;

            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);
            bool fastDirect = (params.transA == 0u) && (params.transB == 0u) && fullTile && ((params.K & 7u) == 0u);

            if (fastDirect) {
                device const half* aPtr = Ah + ulong(blockRow + sgRow) * params.K;
                device const half* bPtr = Bh + (blockCol + sgCol);
                for (uint kk = 0; kk < params.K; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> fA0, fA1, fB;
                    simdgroup_load(fA0, aPtr + kk, params.K);
                    simdgroup_load(fA1, aPtr + ulong(8u) * params.K + kk, params.K);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, bPtr + ulong(kk) * params.N + tj * 8u, params.N);
                        simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                        simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                    }
                    simdgroup_load(fA0, aPtr + ulong(16u) * params.K + kk, params.K);
                    simdgroup_load(fA1, aPtr + ulong(24u) * params.K + kk, params.K);
                    for (uint tj = 0; tj < 4u; ++tj) {
                        simdgroup_load(fB, bPtr + ulong(kk) * params.N + tj * 8u, params.N);
                        simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                        simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                    }
                }
            } else {
                uint kTiles = (params.K + BK_DB16 - 1u) / BK_DB16;
                for (uint idx = tidLinear; idx < BM * BK_DB16; idx += 128u) {
                    uint rA = idx >> 4;
                    uint cA = idx & 15u;
                    uint gRowA = blockRow + rA;
                    uint gColA = cA;
                    half valA = half(0.0h);
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                        valA = Ah[offA];
                    }
                    sA[0][rA * SA_STRIDE_F16_DB16 + cA] = valA;
                }
                for (uint idx = tidLinear; idx < BK_DB16 * BN; idx += 128u) {
                    uint rB = idx >> 6;
                    uint cB = idx & 63u;
                    uint gRowB = rB;
                    uint gColB = blockCol + cB;
                    half valB = half(0.0h);
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                        valB = Bh[offB];
                    }
                    sB[0][rB * SB_STRIDE_F16_DB16 + cB] = valB;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint buf = 0u;
                for (uint kt = 0u; kt < kTiles; ++kt) {
                    uint nxt = 1u - buf;
                    if (kt + 1u < kTiles) {
                        uint nextK = (kt + 1u) * BK_DB16;
                        for (uint idx = tidLinear; idx < BM * BK_DB16; idx += 128u) {
                            uint rA = idx >> 4;
                            uint cA = idx & 15u;
                            uint gRowA = blockRow + rA;
                            uint gColA = nextK + cA;
                            half valA = half(0.0h);
                            if (gRowA < params.M && gColA < params.K) {
                                ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                                valA = Ah[offA];
                            }
                            sA[nxt][rA * SA_STRIDE_F16_DB16 + cA] = valA;
                        }
                        for (uint idx = tidLinear; idx < BK_DB16 * BN; idx += 128u) {
                            uint rB = idx >> 6;
                            uint cB = idx & 63u;
                            uint gRowB = nextK + rB;
                            uint gColB = blockCol + cB;
                            half valB = half(0.0h);
                            if (gRowB < params.K && gColB < params.N) {
                                ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                                valB = Bh[offB];
                            }
                            sB[nxt][rB * SB_STRIDE_F16_DB16 + cB] = valB;
                        }
                    }

                    for (uint kk = 0; kk < BK_DB16; kk += 8u) {
                        simdgroup_matrix<half, 8, 8> fA0, fA1, fB;
                        simdgroup_load(fA0, &sA[buf][(sgRow + 0u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        simdgroup_load(fA1, &sA[buf][(sgRow + 8u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        for (uint tj = 0; tj < 4u; ++tj) {
                            simdgroup_load(fB, &sB[buf][kk * SB_STRIDE_F16_DB16 + sgCol + tj * 8u], SB_STRIDE_F16_DB16);
                            simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                            simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                        }
                        simdgroup_load(fA0, &sA[buf][(sgRow + 16u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        simdgroup_load(fA1, &sA[buf][(sgRow + 24u) * SA_STRIDE_F16_DB16 + kk], SA_STRIDE_F16_DB16);
                        for (uint tj = 0; tj < 4u; ++tj) {
                            simdgroup_load(fB, &sB[buf][kk * SB_STRIDE_F16_DB16 + sgCol + tj * 8u], SB_STRIDE_F16_DB16);
                            simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                            simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                        }
                    }

                    if (kt + 1u < kTiles) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    buf = nxt;
                }
            }

            if (fullTile) {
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

        // 64x64 double-buffered streamed simdgroup_matrix<float, 8, 8> BF16 -> BF16 GEMM (portable M1-M6 ushort decode, 11,520 B TG).
        kernel void gemm_bf16_bf16(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device ushort* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 rawTgid [[threadgroup_position_in_grid]],
            uint2 numTg [[threadgroups_per_grid]])
        {
            threadgroup float sA[2][BM * SA_STRIDE_DB8];
            threadgroup float sB[2][BK_DB8 * SB_STRIDE_DB8];
            threadgroup float sOut[4u * 64u];

            uint2 tgid = swizzle_tg(rawTgid, numTg.x, numTg.y, 4u);
            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= params.M || blockCol >= params.N) {
                return;
            }

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);
            bool fastVec = (params.transA == 0u) && (params.transB == 0u) && fullTile &&
                           ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);
            uint kTiles = (params.K + BK_DB8 - 1u) / BK_DB8;

            if (fastVec && BK_DB8 <= params.K) {
                uint rA = tidLinear >> 1, cA = (tidLinear & 1u) << 2;
                ushort4 va = *(device const ushort4*)(A + ulong(blockRow + rA) * params.K + cA);
                *(threadgroup float4*)(&sA[0][rA * SA_STRIDE_DB8 + cA]) = float4(bf16_to_f32(va.x), bf16_to_f32(va.y), bf16_to_f32(va.z), bf16_to_f32(va.w));
                uint rB = tidLinear >> 4, cB = (tidLinear & 15u) << 2;
                ushort4 vb = *(device const ushort4*)(B + ulong(rB) * params.N + blockCol + cB);
                *(threadgroup float4*)(&sB[0][rB * SB_STRIDE_DB8 + cB]) = float4(bf16_to_f32(vb.x), bf16_to_f32(vb.y), bf16_to_f32(vb.z), bf16_to_f32(vb.w));
            } else {
                for (uint idx = tidLinear; idx < BM * BK_DB8; idx += 128u) {
                    uint rA = idx >> 3, cA = idx & 7u;
                    uint gRowA = blockRow + rA, gColA = cA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                        valA = bf16_to_f32(A[offA]);
                    }
                    sA[0][rA * SA_STRIDE_DB8 + cA] = valA;
                }
                for (uint idx = tidLinear; idx < BK_DB8 * BN; idx += 128u) {
                    uint rB = idx >> 6, cB = idx & 63u;
                    uint gRowB = rB, gColB = blockCol + cB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                        valB = bf16_to_f32(B[offB]);
                    }
                    sB[0][rB * SB_STRIDE_DB8 + cB] = valB;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint buf = 0u;
            for (uint kt = 0u; kt < kTiles; ++kt) {
                uint nxt = 1u - buf;
                if (kt + 1u < kTiles) {
                    uint nextK = (kt + 1u) * BK_DB8;
                    if (fastVec && nextK + BK_DB8 <= params.K) {
                        uint rA = tidLinear >> 1, cA = (tidLinear & 1u) << 2;
                        ushort4 va = *(device const ushort4*)(A + ulong(blockRow + rA) * params.K + nextK + cA);
                        *(threadgroup float4*)(&sA[nxt][rA * SA_STRIDE_DB8 + cA]) = float4(bf16_to_f32(va.x), bf16_to_f32(va.y), bf16_to_f32(va.z), bf16_to_f32(va.w));
                        uint rB = tidLinear >> 4, cB = (tidLinear & 15u) << 2;
                        ushort4 vb = *(device const ushort4*)(B + ulong(nextK + rB) * params.N + blockCol + cB);
                        *(threadgroup float4*)(&sB[nxt][rB * SB_STRIDE_DB8 + cB]) = float4(bf16_to_f32(vb.x), bf16_to_f32(vb.y), bf16_to_f32(vb.z), bf16_to_f32(vb.w));
                    } else {
                        for (uint idx = tidLinear; idx < BM * BK_DB8; idx += 128u) {
                            uint rA = idx >> 3, cA = idx & 7u;
                            uint gRowA = blockRow + rA, gColA = nextK + cA;
                            float valA = 0.0f;
                            if (gRowA < params.M && gColA < params.K) {
                                ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                                valA = bf16_to_f32(A[offA]);
                            }
                            sA[nxt][rA * SA_STRIDE_DB8 + cA] = valA;
                        }
                        for (uint idx = tidLinear; idx < BK_DB8 * BN; idx += 128u) {
                            uint rB = idx >> 6, cB = idx & 63u;
                            uint gRowB = nextK + rB, gColB = blockCol + cB;
                            float valB = 0.0f;
                            if (gRowB < params.K && gColB < params.N) {
                                ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                                valB = bf16_to_f32(B[offB]);
                            }
                            sB[nxt][rB * SB_STRIDE_DB8 + cB] = valB;
                        }
                    }
                }

                simdgroup_matrix<float, 8, 8> fA0, fA1, fB;
                simdgroup_load(fA0, &sA[buf][(sgRow + 0u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                simdgroup_load(fA1, &sA[buf][(sgRow + 8u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                for (uint tj = 0; tj < 4u; ++tj) {
                    simdgroup_load(fB, &sB[buf][sgCol + tj * 8u], SB_STRIDE_DB8);
                    simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                    simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                }
                simdgroup_load(fA0, &sA[buf][(sgRow + 16u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                simdgroup_load(fA1, &sA[buf][(sgRow + 24u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                for (uint tj = 0; tj < 4u; ++tj) {
                    simdgroup_load(fB, &sB[buf][sgCol + tj * 8u], SB_STRIDE_DB8);
                    simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                    simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                }

                if (kt + 1u < kTiles) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                buf = nxt;
            }

            threadgroup float* sgOut = &sOut[simdId * 64u];
            uint lane = tidLinear & 31u;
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
                            *(device ushort4*)(C + ulong(cr) * params.N + cc) =
                                ushort4(f32_to_bf16(sgOut[e]), f32_to_bf16(sgOut[e + 1u]), f32_to_bf16(sgOut[e + 2u]), f32_to_bf16(sgOut[e + 3u]));
                        }
                    } else {
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint cr = baseR + (e >> 3);
                            uint cc = baseC + (e & 7u);
                            if (cr < params.M && cc < params.N) {
                                C[ulong(cr) * params.N + cc] = f32_to_bf16(sgOut[e]);
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // 64x64 double-buffered streamed simdgroup_matrix<float, 8, 8> BF16 -> FP32 output GEMM (11,520 B TG).
        kernel void gemm_bf16_f32(
            device const ushort* A [[buffer(0)]],
            device const ushort* B [[buffer(1)]],
            device float* C [[buffer(2)]],
            constant GemmParams& params [[buffer(3)]],
            uint tidLinear [[thread_index_in_threadgroup]],
            uint simdId [[simdgroup_index_in_threadgroup]],
            uint2 rawTgid [[threadgroup_position_in_grid]],
            uint2 numTg [[threadgroups_per_grid]])
        {
            threadgroup float sA[2][BM * SA_STRIDE_DB8];
            threadgroup float sB[2][BK_DB8 * SB_STRIDE_DB8];
            threadgroup float sOut[4u * 64u];

            uint2 tgid = swizzle_tg(rawTgid, numTg.x, numTg.y, 4u);
            uint blockRow = tgid.y * BM;
            uint blockCol = tgid.x * BN;
            if (blockRow >= params.M || blockCol >= params.N) {
                return;
            }

            uint sgRow = (simdId >> 1) * 32u;
            uint sgCol = (simdId & 1u) * 32u;

            simdgroup_matrix<float, 8, 8> acc[4][4];
            for (uint ti = 0; ti < 4u; ++ti)
                for (uint tj = 0; tj < 4u; ++tj)
                    acc[ti][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            bool fullTile = (blockRow + BM <= params.M) && (blockCol + BN <= params.N);
            bool fastVec = (params.transA == 0u) && (params.transB == 0u) && fullTile &&
                           ((params.K & 3u) == 0u) && ((params.N & 3u) == 0u);
            uint kTiles = (params.K + BK_DB8 - 1u) / BK_DB8;

            if (fastVec && BK_DB8 <= params.K) {
                uint rA = tidLinear >> 1, cA = (tidLinear & 1u) << 2;
                ushort4 va = *(device const ushort4*)(A + ulong(blockRow + rA) * params.K + cA);
                *(threadgroup float4*)(&sA[0][rA * SA_STRIDE_DB8 + cA]) = float4(bf16_to_f32(va.x), bf16_to_f32(va.y), bf16_to_f32(va.z), bf16_to_f32(va.w));
                uint rB = tidLinear >> 4, cB = (tidLinear & 15u) << 2;
                ushort4 vb = *(device const ushort4*)(B + ulong(rB) * params.N + blockCol + cB);
                *(threadgroup float4*)(&sB[0][rB * SB_STRIDE_DB8 + cB]) = float4(bf16_to_f32(vb.x), bf16_to_f32(vb.y), bf16_to_f32(vb.z), bf16_to_f32(vb.w));
            } else {
                for (uint idx = tidLinear; idx < BM * BK_DB8; idx += 128u) {
                    uint rA = idx >> 3, cA = idx & 7u;
                    uint gRowA = blockRow + rA, gColA = cA;
                    float valA = 0.0f;
                    if (gRowA < params.M && gColA < params.K) {
                        ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                        valA = bf16_to_f32(A[offA]);
                    }
                    sA[0][rA * SA_STRIDE_DB8 + cA] = valA;
                }
                for (uint idx = tidLinear; idx < BK_DB8 * BN; idx += 128u) {
                    uint rB = idx >> 6, cB = idx & 63u;
                    uint gRowB = rB, gColB = blockCol + cB;
                    float valB = 0.0f;
                    if (gRowB < params.K && gColB < params.N) {
                        ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                        valB = bf16_to_f32(B[offB]);
                    }
                    sB[0][rB * SB_STRIDE_DB8 + cB] = valB;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint buf = 0u;
            for (uint kt = 0u; kt < kTiles; ++kt) {
                uint nxt = 1u - buf;
                if (kt + 1u < kTiles) {
                    uint nextK = (kt + 1u) * BK_DB8;
                    if (fastVec && nextK + BK_DB8 <= params.K) {
                        uint rA = tidLinear >> 1, cA = (tidLinear & 1u) << 2;
                        ushort4 va = *(device const ushort4*)(A + ulong(blockRow + rA) * params.K + nextK + cA);
                        *(threadgroup float4*)(&sA[nxt][rA * SA_STRIDE_DB8 + cA]) = float4(bf16_to_f32(va.x), bf16_to_f32(va.y), bf16_to_f32(va.z), bf16_to_f32(va.w));
                        uint rB = tidLinear >> 4, cB = (tidLinear & 15u) << 2;
                        ushort4 vb = *(device const ushort4*)(B + ulong(nextK + rB) * params.N + blockCol + cB);
                        *(threadgroup float4*)(&sB[nxt][rB * SB_STRIDE_DB8 + cB]) = float4(bf16_to_f32(vb.x), bf16_to_f32(vb.y), bf16_to_f32(vb.z), bf16_to_f32(vb.w));
                    } else {
                        for (uint idx = tidLinear; idx < BM * BK_DB8; idx += 128u) {
                            uint rA = idx >> 3, cA = idx & 7u;
                            uint gRowA = blockRow + rA, gColA = nextK + cA;
                            float valA = 0.0f;
                            if (gRowA < params.M && gColA < params.K) {
                                ulong offA = (params.transA == 0u) ? (ulong(gRowA) * params.K + gColA) : (ulong(gColA) * params.M + gRowA);
                                valA = bf16_to_f32(A[offA]);
                            }
                            sA[nxt][rA * SA_STRIDE_DB8 + cA] = valA;
                        }
                        for (uint idx = tidLinear; idx < BK_DB8 * BN; idx += 128u) {
                            uint rB = idx >> 6, cB = idx & 63u;
                            uint gRowB = nextK + rB, gColB = blockCol + cB;
                            float valB = 0.0f;
                            if (gRowB < params.K && gColB < params.N) {
                                ulong offB = (params.transB == 0u) ? (ulong(gRowB) * params.N + gColB) : (ulong(gColB) * params.K + gRowB);
                                valB = bf16_to_f32(B[offB]);
                            }
                            sB[nxt][rB * SB_STRIDE_DB8 + cB] = valB;
                        }
                    }
                }

                simdgroup_matrix<float, 8, 8> fA0, fA1, fB;
                simdgroup_load(fA0, &sA[buf][(sgRow + 0u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                simdgroup_load(fA1, &sA[buf][(sgRow + 8u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                for (uint tj = 0; tj < 4u; ++tj) {
                    simdgroup_load(fB, &sB[buf][sgCol + tj * 8u], SB_STRIDE_DB8);
                    simdgroup_multiply_accumulate(acc[0][tj], fA0, fB, acc[0][tj]);
                    simdgroup_multiply_accumulate(acc[1][tj], fA1, fB, acc[1][tj]);
                }
                simdgroup_load(fA0, &sA[buf][(sgRow + 16u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                simdgroup_load(fA1, &sA[buf][(sgRow + 24u) * SA_STRIDE_DB8], SA_STRIDE_DB8);
                for (uint tj = 0; tj < 4u; ++tj) {
                    simdgroup_load(fB, &sB[buf][sgCol + tj * 8u], SB_STRIDE_DB8);
                    simdgroup_multiply_accumulate(acc[2][tj], fA0, fB, acc[2][tj]);
                    simdgroup_multiply_accumulate(acc[3][tj], fA1, fB, acc[3][tj]);
                }

                if (kt + 1u < kTiles) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                buf = nxt;
            }

            if (fullTile) {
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

        // simdgroup_matrix FlashAttention forward kernel (BR=32, BC=16, D <= 128, D % 8 == 0, D_K == D_V).
        // Threadgroup memory: (128*20 + 16*132 + 4*8*20) * 4 = 21,248 B (< 32 KiB).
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
            uint rowInSg = lane >> 2;
            uint subLane = lane & 3u;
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

                if (kStart > 0u) {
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

                for (uint db = 0; db < dBlocks; ++db) {
                    simdgroup_matrix<float, 8, 8> v0, v1;
                    simdgroup_load(v0, &s_V[db * 8u], FA_V_STRIDE);
                    simdgroup_load(v1, &s_V[8u * FA_V_STRIDE + db * 8u], FA_V_STRIDE);
                    simdgroup_multiply_accumulate(oAcc[db], pFrag0, v0, oAcc[db]);
                    simdgroup_multiply_accumulate(oAcc[db], pFrag1, v1, oAcc[db]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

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

    // =========================================================================
    // Tier 2: Metal 4.0/4.1 mpp::tensor_ops::matmul2d In-Core Neural Accelerator Kernels
    // Compiled dynamically on Apple10/Apple11+ (M5/M6) with graceful fallback to Tier 1.
    // Dedicated per-(TransA, TransB) entry points eliminate branch/register union bloat.
    // =========================================================================
    internal const string Metal4TensorOpsKernelSource = """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        struct GemmParams {
            uint M;
            uint N;
            uint K;
            uint transA;
            uint transB;
        };

        inline uint2 swizzle_tg(uint2 tgid, uint gridX, uint gridY, uint swizzleM) {
            uint groupIdx = tgid.y / swizzleM;
            uint firstM = groupIdx * swizzleM;
            uint groupSizeM = min(swizzleM, gridY - firstM);
            uint linearStrip = (tgid.y - firstM) * gridX + tgid.x;
            return uint2(linearStrip / groupSizeM, firstM + (linearStrip % groupSizeM));
        }

        template <typename TIn, typename TOut, int BM, int BN, int NumSg, bool TransA, bool TransB, uint SwizzleM>
        inline void run_m4_matmul2d(
            device const TIn* A,
            device const TIn* B,
            device TOut* C,
            constant GemmParams& p,
            uint2 rawTgid,
            uint2 numTg)
        {
            uint2 tgid = swizzle_tg(rawTgid, numTg.x, numTg.y, SwizzleM);
            int mStart = int(tgid.y) * BM;
            int nStart = int(tgid.x) * BN;
            if (mStart >= int(p.M) || nStart >= int(p.N)) {
                return;
            }

            int aExt0 = TransA ? int(p.M) : int(p.K);
            int aExt1 = TransA ? int(p.K) : int(p.M);
            int bExt0 = TransB ? int(p.K) : int(p.N);
            int bExt1 = TransB ? int(p.N) : int(p.K);

            tensor<device TIn, dextents<int32_t, 2>, tensor_inline> tA((device TIn*)A, dextents<int32_t, 2>(aExt0, aExt1));
            tensor<device TIn, dextents<int32_t, 2>, tensor_inline> tB((device TIn*)B, dextents<int32_t, 2>(bExt0, bExt1));
            tensor<device TOut, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(int(p.N), int(p.M)));

            constexpr auto desc = matmul2d_descriptor(
                BM,
                BN,
                static_cast<int>(dynamic_extent),
                TransA,
                TransB,
                false,
                matmul2d_descriptor::mode::multiply);
            using Scope = conditional_t<NumSg == 1, execution_simdgroup, execution_simdgroups<NumSg>>;
            matmul2d<desc, Scope> op;

            if constexpr (is_same_v<TOut, float>) {
                if constexpr (!TransA && !TransB) {
                    if (mStart + BM <= int(p.M) && nStart + BN <= int(p.N)) {
                        auto sA = tA.template slice<dynamic_extent, BM>(0, mStart);
                        auto sB = tB.template slice<BN, dynamic_extent>(nStart, 0);
                        auto sC = tC.template slice<BN, BM>(nStart, mStart);
                        op.run(sA, sB, sC);
                        return;
                    }
                }
                auto mA = TransA ? tA.slice(mStart, 0) : tA.slice(0, mStart);
                auto mB = TransB ? tB.slice(0, nStart) : tB.slice(nStart, 0);
                auto mC = tC.slice(nStart, mStart);
                op.run(mA, mB, mC);
            } else {
                if constexpr (!TransA && !TransB) {
                    if (mStart + BM <= int(p.M) && nStart + BN <= int(p.N)) {
                        auto sA = tA.template slice<dynamic_extent, BM>(0, mStart);
                        auto sB = tB.template slice<BN, dynamic_extent>(nStart, 0);
                        auto sC = tC.template slice<BN, BM>(nStart, mStart);
                        auto cT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(sA)>, remove_addrspace_t<decltype(sB)>, float>();
                        #pragma clang loop unroll(full)
                        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                            if (cT.is_valid_element(i)) cT[i] = 0.0f;
                        }
                        op.run(sA, sB, cT);
                        auto cOut = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(sA)>, remove_addrspace_t<decltype(sB)>, TOut>();
                        #pragma clang loop unroll(full)
                        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                            if (cT.is_valid_element(i)) cOut[i] = TOut(cT[i]);
                        }
                        cOut.store(sC);
                        return;
                    }
                }
                auto mA = TransA ? tA.slice(mStart, 0) : tA.slice(0, mStart);
                auto mB = TransB ? tB.slice(0, nStart) : tB.slice(nStart, 0);
                auto mC = tC.slice(nStart, mStart);
                auto cT = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) cT[i] = 0.0f;
                }
                op.run(mA, mB, cT);
                auto cOut = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, TOut>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) cOut[i] = TOut(cT[i]);
                }
                cOut.store(mC);
            }
        }

        // FP32 (32x32, 1 simdgroup = 32 threads)
        kernel void m4_fp32_nn(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<float, float, 32, 32, 1, false, false, 8u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp32_nt(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<float, float, 32, 32, 1, false, true,  8u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp32_tn(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<float, float, 32, 32, 1, true,  false, 8u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp32_tt(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<float, float, 32, 32, 1, true,  true,  8u>(A, B, C, p, tgid, numTg); }

        // FP16 -> FP16 (64x128, 4 simdgroups = 128 threads, IEEE FP32 cooperative_tensor acc)
        kernel void m4_fp16_f16_nn(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device half* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, half, 64, 128, 4, false, false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp16_f16_nt(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device half* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, half, 64, 128, 4, false, true,  4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp16_f16_tn(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device half* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, half, 64, 128, 4, true,  false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp16_f16_tt(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device half* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, half, 64, 128, 4, true,  true,  4u>(A, B, C, p, tgid, numTg); }

        // FP16 -> FP32 (64x128, 4 simdgroups = 128 threads)
        kernel void m4_fp16_f32_nn(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, float, 64, 128, 4, false, false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp16_f32_nt(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, float, 64, 128, 4, false, true,  4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp16_f32_tn(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, float, 64, 128, 4, true,  false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_fp16_f32_tt(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<half, float, 64, 128, 4, true,  true,  4u>(A, B, C, p, tgid, numTg); }

        // BF16 -> BF16 (64x128, 4 simdgroups = 128 threads, IEEE FP32 cooperative_tensor acc)
        kernel void m4_bf16_bf16_nn(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, bfloat, 64, 128, 4, false, false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_bf16_bf16_nt(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, bfloat, 64, 128, 4, false, true,  4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_bf16_bf16_tn(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, bfloat, 64, 128, 4, true,  false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_bf16_bf16_tt(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, bfloat, 64, 128, 4, true,  true,  4u>(A, B, C, p, tgid, numTg); }

        // BF16 -> FP32 (64x128, 4 simdgroups = 128 threads)
        kernel void m4_bf16_f32_nn(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, float, 64, 128, 4, false, false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_bf16_f32_nt(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, float, 64, 128, 4, false, true,  4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_bf16_f32_tn(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, float, 64, 128, 4, true,  false, 4u>(A, B, C, p, tgid, numTg); }
        kernel void m4_bf16_f32_tt(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]], device float* C [[buffer(2)]], constant GemmParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint2 numTg [[threadgroups_per_grid]]) { run_m4_matmul2d<bfloat, float, 64, 128, 4, true,  true,  4u>(A, B, C, p, tgid, numTg); }
        """;

    private sealed class CachedNoCopyBufferLease : IDisposable
    {
        public readonly IntPtr DeviceHandle;
        private IntPtr _bufferHandle;

        public IntPtr BufferHandle => Volatile.Read(ref _bufferHandle);

        public CachedNoCopyBufferLease(IntPtr deviceHandle, IntPtr bufferHandle)
        {
            DeviceHandle = deviceHandle;
            _bufferHandle = bufferHandle;
        }

        public void Dispose()
        {
            IntPtr h = Interlocked.Exchange(ref _bufferHandle, IntPtr.Zero);
            if (h != IntPtr.Zero && (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()))
            {
                ReleaseObjectiveCObjectSafe(h);
            }
        }
    }

    private readonly struct HostTensorBinding<T> : IDisposable where T : unmanaged
    {
        private readonly NativeMemoryBlock<T>? _pinnedBlock;
        private readonly IntPtr _tempMtlBuffer;
        private readonly ScratchLease _scratch;
        public readonly IntPtr BufferHandle;
        public readonly nuint ByteOffset;
        public readonly bool IsZeroCopy;

        public HostTensorBinding(NativeMemoryBlock<T> pinnedBlock, IntPtr bufferHandle, nuint byteOffset, IntPtr tempMtlBuffer = default)
        {
            _pinnedBlock = pinnedBlock;
            _tempMtlBuffer = tempMtlBuffer;
            _scratch = default;
            BufferHandle = bufferHandle;
            ByteOffset = byteOffset;
            IsZeroCopy = true;
        }

        public HostTensorBinding(ScratchLease scratch)
        {
            _pinnedBlock = null;
            _tempMtlBuffer = IntPtr.Zero;
            _scratch = scratch;
            BufferHandle = scratch.BufferHandle;
            ByteOffset = 0;
            IsZeroCopy = false;
        }

        public void CommitWriteBack(Span<T> destination)
        {
            if (!IsZeroCopy)
            {
                new ReadOnlySpan<T>(_scratch.HostPtr, destination.Length).CopyTo(destination);
            }
        }

        public void Dispose()
        {
            if (IsZeroCopy)
            {
                if (_tempMtlBuffer != IntPtr.Zero && (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()))
                {
                    ReleaseObjectiveCObjectSafe(_tempMtlBuffer);
                }
                _pinnedBlock?.Dispose();
            }
            else
            {
                _scratch.Dispose();
            }
        }
    }

    private readonly record struct Metal4GemmGroup(
        IntPtr Nn,
        IntPtr Nt,
        IntPtr Tn,
        IntPtr Tt,
        uint TileM,
        uint TileN,
        uint ThreadsPerTg)
    {
        public IntPtr Select(bool transA, bool transB)
            => (!transA, !transB) switch
            {
                (true, true) => Nn,
                (true, false) => Nt,
                (false, true) => Tn,
                (false, false) => Tt
            };

        public void ReleaseAll()
        {
            ReleaseObjectiveCObjectSafe(Nn);
            ReleaseObjectiveCObjectSafe(Nt);
            ReleaseObjectiveCObjectSafe(Tn);
            ReleaseObjectiveCObjectSafe(Tt);
        }
    }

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

    private static bool s_hasMetal4TensorOps;
    private static IntPtr s_metal4Library;
    private static Metal4GemmGroup s_m4Fp32;
    private static Metal4GemmGroup s_m4Fp16F16;
    private static Metal4GemmGroup s_m4Fp16F32;
    private static Metal4GemmGroup s_m4Bf16Bf16;
    private static Metal4GemmGroup s_m4Bf16F32;

    static MetalGemmKernel()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => Cleanup();
    }

    public static bool IsSupported => EnsureInitialized();
    public static string DeviceName => EnsureInitialized() && s_engine != null ? s_engine.DeviceInfo.DeviceName : string.Empty;
    internal static MetalComputeEngine? Engine => EnsureInitialized() ? s_engine : null;
    internal static bool HasMetal4TensorOps => EnsureInitialized() && s_hasMetal4TensorOps;

    private static void ReleaseObjectiveCObjectSafe(IntPtr handle)
    {
        if (handle == IntPtr.Zero) return;
        if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
        {
            try { ReleaseObjectiveCObjectApple(handle); }
            catch { /* Ignore during process teardown */ }
        }
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseObjectiveCObjectApple(IntPtr handle)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            ObjcReleaseNative(handle);
        }
        finally
        {
            AutoreleasePoolPopNative(pool);
        }
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr TryCreateNoCopyBufferApple(IntPtr device, IntPtr alignedPtr, nuint alignedByteLength)
    {
        if (device == IntPtr.Zero || alignedPtr == IntPtr.Zero || alignedByteLength < ApplePageBytes)
            return IntPtr.Zero;
        if (((nuint)alignedPtr & ApplePageMask) != 0 || (alignedByteLength & ApplePageMask) != 0)
            return IntPtr.Zero;

        IntPtr pool = AutoreleasePoolPushNative();
        try
        {
            return MsgSend_NewBufferNoCopy(
                device,
                AppleExtraSelectors.NewBufferWithBytesNoCopy,
                alignedPtr,
                alignedByteLength,
                (nuint)MTLResourceOptions.StorageModeShared,
                IntPtr.Zero);
        }
        catch
        {
            return IntPtr.Zero;
        }
        finally
        {
            AutoreleasePoolPopNative(pool);
        }
    }

    private static HostTensorBinding<T> BindHostTensorRead<T>(Tensor<T> tensor) where T : unmanaged
    {
        if (TryBindHostTensorZeroCopy(tensor, out var zeroCopy))
        {
            return zeroCopy;
        }

        var span = tensor.AsSpan();
        var scratch = RentScratch<T>(span.Length);
        span.CopyTo(new Span<T>(scratch.HostPtr, span.Length));
        return new HostTensorBinding<T>(scratch);
    }

    private static HostTensorBinding<T> BindHostTensorWrite<T>(Tensor<T> tensor, bool disallowZeroCopy) where T : unmanaged
    {
        if (!disallowZeroCopy && TryBindHostTensorZeroCopy(tensor, out var zeroCopy))
        {
            return zeroCopy;
        }

        int count = checked((int)tensor.ElementCount);
        return new HostTensorBinding<T>(RentScratch<T>(count));
    }

    private static bool TryBindHostTensorZeroCopy<T>(Tensor<T> tensor, out HostTensorBinding<T> binding) where T : unmanaged
    {
        binding = default;
        if ((!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) || s_engine == null || !tensor.IsContiguous)
        {
            return false;
        }

        IntPtr device = s_engine.DeviceHandle;
        if (device == IntPtr.Zero)
        {
            return false;
        }

        NativeMemoryBlock<T> block = tensor.MemoryBlock;
        T* rawBasePtr = block.Pointer;
        nuint allocBytes = block.AllocatedByteLength;
        if (rawBasePtr == null || allocBytes < ApplePageBytes)
        {
            return false;
        }

        if (((nuint)rawBasePtr & ApplePageMask) != 0 || (allocBytes & ApplePageMask) != 0)
        {
            return false;
        }

        ulong byteOffset64 = checked((ulong)tensor.ElementOffset * (ulong)sizeof(T));
        if ((byteOffset64 & 15UL) != 0UL)
        {
            return false;
        }

        ulong byteLen64 = checked((ulong)tensor.ElementCount * (ulong)sizeof(T));
        if (byteLen64 == 0UL || checked(byteOffset64 + byteLen64) > allocBytes)
        {
            return false;
        }

        if (!block.TryAddRef())
        {
            return false;
        }

        bool handOffBlockRef = false;
        try
        {
            if (block.OwnsMemory)
            {
                IntPtr baseAddr = (IntPtr)rawBasePtr;
                var lease = block.GetOrAttachGpuResource(() =>
                {
                    if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS()) return null;
                    IntPtr h = TryCreateNoCopyBufferApple(device, baseAddr, allocBytes);
                    return h != IntPtr.Zero ? new CachedNoCopyBufferLease(device, h) : null;
                });

                if (lease != null && lease.DeviceHandle == device)
                {
                    IntPtr cachedHandle = lease.BufferHandle;
                    if (cachedHandle != IntPtr.Zero)
                    {
                        binding = new HostTensorBinding<T>(block, cachedHandle, checked((nuint)byteOffset64));
                        handOffBlockRef = true;
                        return true;
                    }
                }
            }

            if (OperatingSystem.IsMacOS() || OperatingSystem.IsIOS())
            {
                IntPtr tempHandle = TryCreateNoCopyBufferApple(device, (IntPtr)rawBasePtr, allocBytes);
                if (tempHandle != IntPtr.Zero)
                {
                    binding = new HostTensorBinding<T>(block, tempHandle, checked((nuint)byteOffset64), tempHandle);
                    handOffBlockRef = true;
                    return true;
                }
            }

            return false;
        }
        finally
        {
            if (!handOffBlockRef)
            {
                block.Dispose();
            }
        }
    }

    internal static bool IsZeroCopyEligibleForTesting<T>(Tensor<T> tensor) where T : unmanaged
    {
        if (!EnsureInitialized()) return false;
        if (!TryBindHostTensorZeroCopy(tensor, out var bind)) return false;
        bind.Dispose();
        return true;
    }

    private static ScratchLease RentScratch<T>(int elementCount) where T : unmanaged
    {
        long bytes = checked((long)elementCount * sizeof(T));
        if (bytes < 16) bytes = 16;

        if (bytes <= MaxPooledSlotBytes && s_engine != null)
        {
            lock (s_scratchLock)
            {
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
            CleanupHandlesLocked();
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

    private static void CleanupMetal4Locked()
    {
        s_hasMetal4TensorOps = false;
        s_m4Fp32.ReleaseAll();
        s_m4Fp16F16.ReleaseAll();
        s_m4Fp16F32.ReleaseAll();
        s_m4Bf16Bf16.ReleaseAll();
        s_m4Bf16F32.ReleaseAll();
        s_m4Fp32 = default;
        s_m4Fp16F16 = default;
        s_m4Fp16F32 = default;
        s_m4Bf16Bf16 = default;
        s_m4Bf16F32 = default;
        if (s_metal4Library != IntPtr.Zero)
        {
            ReleaseObjectiveCObjectSafe(s_metal4Library);
            s_metal4Library = IntPtr.Zero;
        }
    }

    private static void CleanupHandlesLocked()
    {
        DisposeScratchPool();
        CleanupMetal4Locked();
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

        if ((OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()) &&
            engine.FamilyInfo.MetalGpuFamily >= MTLGPUFamily.Apple10)
        {
            TryInitializeMetal4TensorOpsApple(engine.DeviceHandle);
        }

        return true;
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void TryInitializeMetal4TensorOpsApple(IntPtr device)
    {
        if (device == IntPtr.Zero) return;
        try
        {
            IntPtr lib = TryCompileMetal4LibraryApple(device, Metal4TensorOpsKernelSource, MtlLanguageVersion4_1);
            if (lib == IntPtr.Zero)
            {
                lib = TryCompileMetal4LibraryApple(device, Metal4TensorOpsKernelSource, MtlLanguageVersion4_0);
            }
            if (lib == IntPtr.Zero)
            {
                return;
            }

            s_metal4Library = lib;
            s_m4Fp32 = CreateMetal4Group(device, lib, "m4_fp32", tileM: 32u, tileN: 32u, threadsPerTg: 32u);
            s_m4Fp16F16 = CreateMetal4Group(device, lib, "m4_fp16_f16", tileM: 64u, tileN: 128u, threadsPerTg: 128u);
            s_m4Fp16F32 = CreateMetal4Group(device, lib, "m4_fp16_f32", tileM: 64u, tileN: 128u, threadsPerTg: 128u);
            s_m4Bf16Bf16 = CreateMetal4Group(device, lib, "m4_bf16_bf16", tileM: 64u, tileN: 128u, threadsPerTg: 128u);
            s_m4Bf16F32 = CreateMetal4Group(device, lib, "m4_bf16_f32", tileM: 64u, tileN: 128u, threadsPerTg: 128u);
            s_hasMetal4TensorOps = true;
        }
        catch
        {
            CleanupMetal4Locked();
        }
    }

    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr TryCompileMetal4LibraryApple(IntPtr device, string mslSource, nuint languageVersion)
    {
        IntPtr pool = AutoreleasePoolPushNative();
        IntPtr opts = IntPtr.Zero;
        try
        {
            if (AppleExtraSelectors.MtlCompileOptionsClass == IntPtr.Zero ||
                AppleExtraSelectors.NsStringClass == IntPtr.Zero)
            {
                return IntPtr.Zero;
            }

            opts = MsgSend_IntPtr(MsgSend_IntPtr(AppleExtraSelectors.MtlCompileOptionsClass, AppleExtraSelectors.Alloc), AppleExtraSelectors.Init);
            if (opts == IntPtr.Zero)
            {
                return IntPtr.Zero;
            }

            MsgSend_Void_NUInt(opts, AppleExtraSelectors.SetLanguageVersion, languageVersion);

            byte[] utf8 = Encoding.UTF8.GetBytes(mslSource + "\0");
            IntPtr nsSource;
            fixed (byte* pUtf8 = utf8)
            {
                nsSource = MsgSend_IntPtr_IntPtr(AppleExtraSelectors.NsStringClass, AppleExtraSelectors.StringWithUtf8String, (IntPtr)pUtf8);
            }
            if (nsSource == IntPtr.Zero)
            {
                return IntPtr.Zero;
            }

            IntPtr nsError = IntPtr.Zero;
            return MsgSend_NewLibraryWithOptions(
                device,
                AppleExtraSelectors.NewLibraryWithSourceOptionsError,
                nsSource,
                opts,
                ref nsError);
        }
        catch
        {
            return IntPtr.Zero;
        }
        finally
        {
            if (opts != IntPtr.Zero)
            {
                ObjcReleaseNative(opts);
            }
            AutoreleasePoolPopNative(pool);
        }
    }

    private static Metal4GemmGroup CreateMetal4Group(IntPtr device, IntPtr library, string prefix, uint tileM, uint tileN, uint threadsPerTg)
    {
        IntPtr nn = CreateMetal4PsoOrThrow(device, library, $"{prefix}_nn");
        IntPtr nt = IntPtr.Zero;
        IntPtr tn = IntPtr.Zero;
        IntPtr tt = IntPtr.Zero;
        try
        {
            nt = CreateMetal4PsoOrThrow(device, library, $"{prefix}_nt");
            tn = CreateMetal4PsoOrThrow(device, library, $"{prefix}_tn");
            tt = CreateMetal4PsoOrThrow(device, library, $"{prefix}_tt");
            return new Metal4GemmGroup(nn, nt, tn, tt, tileM, tileN, threadsPerTg);
        }
        catch
        {
            ReleaseObjectiveCObjectSafe(tt);
            ReleaseObjectiveCObjectSafe(tn);
            ReleaseObjectiveCObjectSafe(nt);
            ReleaseObjectiveCObjectSafe(nn);
            throw;
        }
    }

    private static IntPtr CreateMetal4PsoOrThrow(IntPtr device, IntPtr library, string functionName)
    {
        var rt = MetalDriver.NativeRuntime;
        IntPtr fn = rt.GetFunction(library, functionName);
        if (fn == IntPtr.Zero)
            throw new InvalidOperationException($"Metal 4 function '{functionName}' not found.");
        try
        {
            IntPtr pso = rt.CreateComputePipelineState(device, fn, out string? err);
            if (pso == IntPtr.Zero)
                throw new InvalidOperationException($"Metal 4 PSO creation failed for '{functionName}': {err}");
            return pso;
        }
        finally
        {
            rt.ReleaseObject(fn);
        }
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
                return LaunchGemmTyped<TA, TB, TC>(pso, hA, offA, hB, offB, hC, offC, (uint)m, (uint)n, (uint)k, transposeA, transposeB, allowMetal4: true);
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

            if (!LaunchGemmTyped<TA, TB, TC>(pso, uA.BufferHandle, 0, uB.BufferHandle, 0, uC.BufferHandle, 0, (uint)m, (uint)n, (uint)k, transposeA, transposeB, allowMetal4: true))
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
        => ExecuteCore(a, b, c, transposeA, transposeB, allowMetal4: true);

    internal static bool ExecuteSimdgroupMatrixOnlyForTesting<TA, TB, TC>(
        Tensor<TA> a,
        Tensor<TB> b,
        Tensor<TC> c,
        bool transposeA,
        bool transposeB)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
        => ExecuteCore(a, b, c, transposeA, transposeB, allowMetal4: false);

    private static bool ExecuteCore<TA, TB, TC>(
        Tensor<TA> a,
        Tensor<TB> b,
        Tensor<TC> c,
        bool transposeA,
        bool transposeB,
        bool allowMetal4)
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
            if (m > 0 && n > 0) c.Fill(default);
            return true;
        }

        Tensor<TA>? aContig = a.IsContiguous ? null : a.Contiguous();
        Tensor<TB>? bContig = b.IsContiguous ? null : b.Contiguous();
        Tensor<TC>? cContig = c.IsContiguous ? null : new Tensor<TC>(c.Shape);

        try
        {
            var aSrc = aContig ?? a;
            var bSrc = bContig ?? b;
            var cDst = cContig ?? c;

            bool cAliasesInputs = ReferenceEquals(cDst.MemoryBlock, aSrc.MemoryBlock) ||
                                  ReferenceEquals(cDst.MemoryBlock, bSrc.MemoryBlock);

            using var bindA = BindHostTensorRead(aSrc);
            using var bindB = BindHostTensorRead(bSrc);
            using var bindC = BindHostTensorWrite(cDst, disallowZeroCopy: cAliasesInputs);

            if (!LaunchGemmTyped<TA, TB, TC>(
                pso,
                bindA.BufferHandle, bindA.ByteOffset,
                bindB.BufferHandle, bindB.ByteOffset,
                bindC.BufferHandle, bindC.ByteOffset,
                (uint)m, (uint)n, (uint)k,
                transposeA, transposeB,
                allowMetal4))
            {
                return false;
            }

            if (!bindC.IsZeroCopy)
            {
                bindC.CommitWriteBack(cDst.AsSpan());
            }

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
            bool outAliases = ReferenceEquals(output.MemoryBlock, q.MemoryBlock) ||
                              ReferenceEquals(output.MemoryBlock, k.MemoryBlock) ||
                              ReferenceEquals(output.MemoryBlock, v.MemoryBlock) ||
                              (mask != null && ReferenceEquals(output.MemoryBlock, mask.MemoryBlock));

            using var bindQ = BindHostTensorRead(q);
            using var bindK = BindHostTensorRead(k);
            using var bindV = BindHostTensorRead(v);
            using var bindO = BindHostTensorWrite(output, disallowZeroCopy: outAliases);

            HostTensorBinding<float> bindMask = default;
            HostTensorBinding<float> bindL = default;
            bool hasMaskBind = false;
            bool hasLBind = false;
            try
            {
                if (mask != null)
                {
                    bindMask = BindHostTensorRead(mask);
                    hasMaskBind = true;
                }
                if (logSumExpOut != null)
                {
                    bool lAliases = ReferenceEquals(logSumExpOut.MemoryBlock, q.MemoryBlock) ||
                                    ReferenceEquals(logSumExpOut.MemoryBlock, k.MemoryBlock) ||
                                    ReferenceEquals(logSumExpOut.MemoryBlock, v.MemoryBlock) ||
                                    ReferenceEquals(logSumExpOut.MemoryBlock, output.MemoryBlock) ||
                                    (mask != null && ReferenceEquals(logSumExpOut.MemoryBlock, mask.MemoryBlock));
                    bindL = BindHostTensorWrite(logSumExpOut, disallowZeroCopy: lAliases);
                    hasLBind = true;
                }

                FlashAttentionKernels.ExtractMaskDims(mask, out int maskRank, out int d0, out int d1, out int d2, out int d3);

                bool ok = LaunchFlashAttention(
                    bindQ.BufferHandle, bindQ.ByteOffset,
                    bindK.BufferHandle, bindK.ByteOffset,
                    bindV.BufferHandle, bindV.ByteOffset,
                    hasMaskBind ? bindMask.BufferHandle : s_dummyBuffer.DevicePointer, hasMaskBind ? bindMask.ByteOffset : 0,
                    bindO.BufferHandle, bindO.ByteOffset,
                    hasLBind ? bindL.BufferHandle : s_dummyBuffer.DevicePointer, hasLBind ? bindL.ByteOffset : 0,
                    batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                    scale, isCausal, mask != null, logSumExpOut != null,
                    maskRank, d0, d1, d2, d3);

                if (!ok) return false;

                if (!bindO.IsZeroCopy)
                {
                    bindO.CommitWriteBack(output.AsSpan());
                }
                if (hasLBind && !bindL.IsZeroCopy)
                {
                    bindL.CommitWriteBack(logSumExpOut!.AsSpan());
                }
                return true;
            }
            finally
            {
                if (hasMaskBind) bindMask.Dispose();
                if (hasLBind) bindL.Dispose();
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

    private static bool TrySelectMetal4Pipeline<TA, TB, TC>(
        uint m, uint n, uint k,
        bool transposeA, bool transposeB,
        nuint offA, nuint offB, nuint offC,
        out IntPtr psoHandle,
        out uint tileM,
        out uint tileN,
        out uint threadsPerTg)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        psoHandle = IntPtr.Zero;
        tileM = 64u;
        tileN = 64u;
        threadsPerTg = 128u;

        if (!s_hasMetal4TensorOps || ((offA | offB | offC) & 15u) != 0u)
            return false;
        if ((ulong)m * k > int.MaxValue || (ulong)k * n > int.MaxValue || (ulong)m * n > int.MaxValue)
            return false;

        Metal4GemmGroup grp;
        if (typeof(TA) == typeof(float) && typeof(TB) == typeof(float) && typeof(TC) == typeof(float))
        {
            // Below 1536x1536, Tier-1 zero-spill streamed simdgroup_matrix (0.61 ms / 3.52 TFLOPS at 1024^3)
            // beats Metal 4 matmul2d; at >= 1536x1536, Metal 4 matmul2d reaches 4.77 TFLOPS.
            if ((ulong)m * n < 1536UL * 1536UL)
                return false;
            grp = s_m4Fp32;
        }
        else if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(Half))
        {
            grp = s_m4Fp16F16;
        }
        else if (typeof(TA) == typeof(Half) && typeof(TB) == typeof(Half) && typeof(TC) == typeof(float))
        {
            grp = s_m4Fp16F32;
        }
        else if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(BFloat16))
        {
            grp = s_m4Bf16Bf16;
        }
        else if (typeof(TA) == typeof(BFloat16) && typeof(TB) == typeof(BFloat16) && typeof(TC) == typeof(float))
        {
            grp = s_m4Bf16F32;
        }
        else
        {
            return false;
        }

        psoHandle = grp.Select(transposeA, transposeB);
        tileM = grp.TileM;
        tileN = grp.TileN;
        threadsPerTg = grp.ThreadsPerTg;
        return psoHandle != IntPtr.Zero;
    }

    private static bool LaunchGemmTyped<TA, TB, TC>(
        MetalComputePipeline fallbackPso,
        IntPtr hA, nuint offA,
        IntPtr hB, nuint offB,
        IntPtr hC, nuint offC,
        uint m, uint n, uint k,
        bool transposeA, bool transposeB,
        bool allowMetal4)
        where TA : unmanaged
        where TB : unmanaged
        where TC : unmanaged
    {
        if (s_engine == null || !s_engine.IsInitialized)
            return false;

        var paramsNative = new GemmParamsNative(m, n, k, transposeA ? 1u : 0u, transposeB ? 1u : 0u);

        if (allowMetal4 && TrySelectMetal4Pipeline<TA, TB, TC>(
            m, n, k, transposeA, transposeB, offA, offB, offC,
            out IntPtr m4Pso, out uint m4TileM, out uint m4TileN, out uint m4Threads))
        {
            uint m4GridX = (n + m4TileN - 1u) / m4TileN;
            uint m4GridY = (m + m4TileM - 1u) / m4TileM;
            return DispatchNativePsoSync(
                m4Pso,
                MTLSize.Create2D(m4GridX, m4GridY),
                MTLSize.Create1D(m4Threads),
                hA, offA,
                hB, offB,
                hC, offC,
                in paramsNative);
        }

        const uint tile = 64u;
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
                    fallbackPso,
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

    private static bool DispatchNativePsoSync(
        IntPtr psoHandle,
        MTLSize grid,
        MTLSize threadsPerTg,
        IntPtr hA, nuint offA,
        IntPtr hB, nuint offB,
        IntPtr hC, nuint offC,
        in GemmParamsNative paramsNative)
    {
        if (s_engine == null || !s_engine.IsInitialized || psoHandle == IntPtr.Zero)
            return false;

        var rt = MetalDriver.NativeRuntime;
        lock (s_lock)
        {
            IntPtr cmdBuffer = IntPtr.Zero;
            IntPtr encoder = IntPtr.Zero;
            bool ended = false;
            try
            {
                cmdBuffer = rt.CreateCommandBuffer(s_engine.CommandQueueHandle);
                encoder = rt.CreateComputeCommandEncoder(cmdBuffer);
                rt.SetComputePipelineState(encoder, psoHandle);
                rt.SetBuffer(encoder, hA, offA, 0);
                rt.SetBuffer(encoder, hB, offB, 1);
                rt.SetBuffer(encoder, hC, offC, 2);

                GemmParamsNative localParams = paramsNative;
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref localParams, 1));
                rt.SetBytes(encoder, paramBytes, 3);

                rt.DispatchThreadgroups(encoder, grid, threadsPerTg);
                rt.EndEncoding(encoder);
                ended = true;

                rt.Commit(cmdBuffer);
                rt.WaitUntilCompleted(cmdBuffer);
                return true;
            }
            catch
            {
                return false;
            }
            finally
            {
                if (encoder != IntPtr.Zero)
                {
                    if (!ended)
                    {
                        try { rt.EndEncoding(encoder); }
                        catch { /* Best-effort encoder teardown */ }
                    }
                    rt.ReleaseObject(encoder);
                }
                if (cmdBuffer != IntPtr.Zero)
                {
                    rt.ReleaseObject(cmdBuffer);
                }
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
