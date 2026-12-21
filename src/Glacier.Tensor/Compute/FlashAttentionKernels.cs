// <copyright file="FlashAttentionKernels.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Compute;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Tensor.Core;

/// <summary>
/// Fused FlashAttention-style tiled scaled dot-product attention kernels with online softmax rescaling.
/// Eliminates <c>O(seqQ * seqK)</c> attention matrix materialization on CPU SIMD, NVIDIA CUDA, and AMD ROCm/HIP,
/// and supports <c>O(B * H * seqQ)</c> log-sum-exp recomputation in reverse-mode autograd.
/// </summary>
public static unsafe class FlashAttentionKernels
{
    private const int TileBr = 32;
    private const int TileBc = 64;
    private const int MaxGpuHeadDim = 256;

    /// <summary>
    /// Executes fused tiled scaled dot-product attention on the selected <see cref="GpuTarget"/>
    /// with optional log-sum-exp output (<paramref name="logSumExpOut"/>) for autograd backward recomputation.
    /// </summary>
    public static void Forward(
        Tensor<float> query,
        Tensor<float> key,
        Tensor<float> value,
        Tensor<float> output,
        Tensor<float>? attnMask = null,
        bool isCausal = false,
        float? scale = null,
        Tensor<float>? logSumExpOut = null,
        GpuTarget target = GpuTarget.Auto)
    {
        ValidateAttentionOperands(query, key, value, output, attnMask, logSumExpOut,
            out int batch, out int headsQ, out int headsKv, out int seqQ, out int seqK, out int headDimK, out int headDimV);

        if (batch == 0 || headsQ == 0 || seqQ == 0 || headDimV == 0)
            return;

        float scaleVal = scale ?? (1.0f / MathF.Sqrt(Math.Max(1, headDimK)));

        if (seqK == 0 || headDimK == 0)
        {
            output.Fill(0.0f);
            if (logSumExpOut != null) logSumExpOut.Fill(float.NegativeInfinity);
            return;
        }

        using var qContig = (query.IsContiguous && query.ElementOffset == 0) ? null : query.Contiguous();
        using var kContig = (key.IsContiguous && key.ElementOffset == 0) ? null : key.Contiguous();
        using var vContig = (value.IsContiguous && value.ElementOffset == 0) ? null : value.Contiguous();
        using var mContig = (attnMask == null || (attnMask.IsContiguous && attnMask.ElementOffset == 0)) ? null : attnMask.Contiguous();
        using var oContig = (output.IsContiguous && output.ElementOffset == 0) ? null : new Tensor<float>(output.Shape);
        using var lContig = (logSumExpOut == null || (logSumExpOut.IsContiguous && logSumExpOut.ElementOffset == 0))
            ? null
            : new Tensor<float>(logSumExpOut.Shape);

        var qSrc = qContig ?? query;
        var kSrc = kContig ?? key;
        var vSrc = vContig ?? value;
        var mSrc = mContig ?? attnMask;
        var oDst = oContig ?? output;
        var lDst = lContig ?? logSumExpOut;

        bool executedGpu = false;
        if (target != GpuTarget.Cpu)
        {
            long work = (long)batch * headsQ * seqQ * seqK * (headDimK + headDimV);
            bool tryGpu = target != GpuTarget.Auto || work >= 2_000_000L;
            if (tryGpu && headDimK <= MaxGpuHeadDim && headDimV <= MaxGpuHeadDim)
            {
                if (target is GpuTarget.Metal or GpuTarget.Auto)
                {
                    executedGpu = MetalGemmKernel.ExecuteFlashAttentionHost(qSrc, kSrc, vSrc, mSrc, oDst, lDst, batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV, scaleVal, isCausal);
                }
                if (!executedGpu && target is GpuTarget.Nvidia or GpuTarget.NvidiaTensorCore or GpuTarget.Auto)
                {
                    executedGpu = TryForwardCudaHost(qSrc, kSrc, vSrc, mSrc, oDst, lDst, batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV, scaleVal, isCausal);
                }
                if (!executedGpu && target is GpuTarget.Amd or GpuTarget.Auto)
                {
                    executedGpu = TryForwardHipHost(qSrc, kSrc, vSrc, mSrc, oDst, lDst, batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV, scaleVal, isCausal);
                }
            }
        }

        if (!executedGpu)
        {
            ForwardCpuCore(
                qSrc.DataPointer,
                kSrc.DataPointer,
                vSrc.DataPointer,
                mSrc,
                oDst.DataPointer,
                lDst != null ? lDst.DataPointer : null,
                batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV, scaleVal, isCausal);
        }

        if (oContig != null) Tensor<float>.CopyElements(oContig, output);
        if (lContig != null && logSumExpOut != null) Tensor<float>.CopyElements(lContig, logSumExpOut);
    }

    private static bool TryForwardCudaHost(
        Tensor<float> q,
        Tensor<float> k,
        Tensor<float> v,
        Tensor<float>? mask,
        Tensor<float> output,
        Tensor<float>? logSumExpOut,
        int batch, int headsQ, int headsKv, int seqQ, int seqK, int headDimK, int headDimV,
        float scale, bool isCausal)
    {
        if (!GpuAccelerator.HasNvidiaGpu || !CudaTensorV2Module.HasFlashAttention)
            return false;
        if (!GpuAccelerator.BindNvidiaContext())
            return false;

        try
        {
            using var bufQ = GpuBuffer<float>.AllocateCuda(checked((int)q.ElementCount));
            using var bufK = GpuBuffer<float>.AllocateCuda(checked((int)k.ElementCount));
            using var bufV = GpuBuffer<float>.AllocateCuda(checked((int)v.ElementCount));
            using var bufO = GpuBuffer<float>.AllocateCuda(checked((int)output.ElementCount));
            using var bufMask = mask != null ? GpuBuffer<float>.AllocateCuda(checked((int)mask.ElementCount)) : null;
            using var bufL = logSumExpOut != null ? GpuBuffer<float>.AllocateCuda(checked((int)logSumExpOut.ElementCount)) : null;

            bufQ.CopyFromHost(q.AsSpan());
            bufK.CopyFromHost(k.AsSpan());
            bufV.CopyFromHost(v.AsSpan());
            bufMask?.CopyFromHost(mask!.AsSpan());

            ExtractMaskDims(mask, out int maskRank, out int d0, out int d1, out int d2, out int d3);

            bool ok = CudaTensorV2Module.ExecuteFlashAttention(
                bufQ.DevicePointer,
                bufK.DevicePointer,
                bufV.DevicePointer,
                bufMask != null ? bufMask.DevicePointer : IntPtr.Zero,
                bufO.DevicePointer,
                bufL != null ? bufL.DevicePointer : IntPtr.Zero,
                batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                scale, isCausal, mask != null, maskRank, d0, d1, d2, d3);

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

    private static bool TryForwardHipHost(
        Tensor<float> q,
        Tensor<float> k,
        Tensor<float> v,
        Tensor<float>? mask,
        Tensor<float> output,
        Tensor<float>? logSumExpOut,
        int batch, int headsQ, int headsKv, int seqQ, int seqK, int headDimK, int headDimV,
        float scale, bool isCausal)
    {
        if (!HipGemmKernel.IsSupported || HipGemmKernel.Engine is not { } hipEngine)
            return false;

        try
        {
            using var bufQ = GpuBuffer<float>.AllocateHip(hipEngine, checked((int)q.ElementCount));
            using var bufK = GpuBuffer<float>.AllocateHip(hipEngine, checked((int)k.ElementCount));
            using var bufV = GpuBuffer<float>.AllocateHip(hipEngine, checked((int)v.ElementCount));
            using var bufO = GpuBuffer<float>.AllocateHip(hipEngine, checked((int)output.ElementCount));
            using var bufMask = mask != null ? GpuBuffer<float>.AllocateHip(hipEngine, checked((int)mask.ElementCount)) : null;
            using var bufL = logSumExpOut != null ? GpuBuffer<float>.AllocateHip(hipEngine, checked((int)logSumExpOut.ElementCount)) : null;

            bufQ.CopyFromHost(q.AsSpan());
            bufK.CopyFromHost(k.AsSpan());
            bufV.CopyFromHost(v.AsSpan());
            bufMask?.CopyFromHost(mask!.AsSpan());

            ExtractMaskDims(mask, out int maskRank, out int d0, out int d1, out int d2, out int d3);

            bool ok = HipGemmKernel.ExecuteFlashAttention(
                bufQ.DevicePointer,
                bufK.DevicePointer,
                bufV.DevicePointer,
                bufMask != null ? bufMask.DevicePointer : IntPtr.Zero,
                bufO.DevicePointer,
                bufL != null ? bufL.DevicePointer : IntPtr.Zero,
                batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                scale, isCausal, mask != null, maskRank, d0, d1, d2, d3);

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

    internal static void ExtractMaskDims(Tensor<float>? mask, out int rank, out int d0, out int d1, out int d2, out int d3)
    {
        if (mask == null)
        {
            rank = 0; d0 = 0; d1 = 0; d2 = 0; d3 = 0;
            return;
        }

        rank = mask.Rank;
        d0 = rank > 0 ? mask.Shape[0] : 0;
        d1 = rank > 1 ? mask.Shape[1] : 0;
        d2 = rank > 2 ? mask.Shape[2] : 0;
        d3 = rank > 3 ? mask.Shape[3] : 0;
    }

    private static void ForwardCpuCore(
        float* pQ,
        float* pK,
        float* pV,
        Tensor<float>? mask,
        float* pO,
        float* pL,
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
        int headsPerKv = headsQ / headsKv;
        int totalHeads = batch * headsQ;

        if (totalHeads > 1 && (long)totalHeads * seqQ * seqK >= 65_536)
        {
            Parallel.For(0, totalHeads, bh =>
            {
                int b = bh / headsQ;
                int h = bh % headsQ;
                ForwardCpuSingleHead(pQ, pK, pV, mask, pO, pL, b, h, headsQ, headsKv, headsPerKv, seqQ, seqK, headDimK, headDimV, scale, isCausal);
            });
        }
        else
        {
            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < headsQ; h++)
                {
                    ForwardCpuSingleHead(pQ, pK, pV, mask, pO, pL, b, h, headsQ, headsKv, headsPerKv, seqQ, seqK, headDimK, headDimV, scale, isCausal);
                }
            }
        }
    }

    private static void ForwardCpuSingleHead(
        float* pQ,
        float* pK,
        float* pV,
        Tensor<float>? mask,
        float* pO,
        float* pL,
        int b,
        int h,
        int headsQ,
        int headsKv,
        int headsPerKv,
        int seqQ,
        int seqK,
        int headDimK,
        int headDimV,
        float scale,
        bool isCausal)
    {
        int hKv = h / headsPerKv;
        float* qHead = pQ + ((long)b * headsQ + h) * seqQ * headDimK;
        float* kHead = pK + ((long)b * headsKv + hKv) * seqK * headDimK;
        float* vHead = pV + ((long)b * headsKv + hKv) * seqK * headDimV;
        float* oHead = pO + ((long)b * headsQ + h) * seqQ * headDimV;
        float* lHead = pL != null ? pL + ((long)b * headsQ + h) * seqQ : null;

        float[] scoresTile = ArrayPool<float>.Shared.Rent(TileBr * TileBc);
        float[] mPrevArr = ArrayPool<float>.Shared.Rent(TileBr);
        float[] lPrevArr = ArrayPool<float>.Shared.Rent(TileBr);

        try
        {
            for (int qStart = 0; qStart < seqQ; qStart += TileBr)
            {
                int br = Math.Min(TileBr, seqQ - qStart);
                int maxKForTile = isCausal ? Math.Min(seqK, qStart + br) : seqK;

                for (int r = 0; r < br; r++)
                {
                    mPrevArr[r] = float.NegativeInfinity;
                    lPrevArr[r] = 0.0f;
                    new Span<float>(oHead + (long)(qStart + r) * headDimV, headDimV).Clear();
                }

                for (int kStart = 0; kStart < maxKForTile; kStart += TileBc)
                {
                    int bc = Math.Min(TileBc, maxKForTile - kStart);

                    for (int r = 0; r < br; r++)
                    {
                        int qRow = qStart + r;
                        float* qPtr = qHead + (long)qRow * headDimK;
                        int scoreOffset = r * bc;
                        float mTile = float.NegativeInfinity;

                        for (int c = 0; c < bc; c++)
                        {
                            int kCol = kStart + c;
                            float s;
                            if (isCausal && kCol > qRow)
                            {
                                s = float.NegativeInfinity;
                            }
                            else
                            {
                                s = DotProductSimd(qPtr, kHead + (long)kCol * headDimK, headDimK) * scale;
                                if (mask != null)
                                {
                                    s += ReadBroadcastMask(mask, b, h, qRow, kCol);
                                }
                            }
                            scoresTile[scoreOffset + c] = s;
                            if (s > mTile) mTile = s;
                        }

                        float mPrev = mPrevArr[r];
                        float mNew = MathF.Max(mPrev, mTile);
                        bool prevNegInf = float.IsNegativeInfinity(mPrev);
                        bool newNegInf = float.IsNegativeInfinity(mNew);
                        float alpha = (prevNegInf || newNegInf) ? 0.0f : MathF.Exp(mPrev - mNew);

                        float lTile = 0.0f;
                        for (int c = 0; c < bc; c++)
                        {
                            float s = scoresTile[scoreOffset + c];
                            float p = (float.IsNegativeInfinity(s) || newNegInf) ? 0.0f : MathF.Exp(s - mNew);
                            scoresTile[scoreOffset + c] = p;
                            lTile += p;
                        }

                        lPrevArr[r] = alpha * lPrevArr[r] + lTile;
                        mPrevArr[r] = mNew;

                        float* oRow = oHead + (long)qRow * headDimV;
                        if (alpha != 1.0f)
                        {
                            ScaleInPlaceSimd(oRow, alpha, headDimV);
                        }

                        for (int c = 0; c < bc; c++)
                        {
                            float p = scoresTile[scoreOffset + c];
                            if (p != 0.0f)
                            {
                                FmaAccumulateSimd(oRow, vHead + (long)(kStart + c) * headDimV, p, headDimV);
                            }
                        }
                    }
                }

                for (int r = 0; r < br; r++)
                {
                    int qRow = qStart + r;
                    float lVal = lPrevArr[r];
                    float invL = lVal > 0.0f ? (1.0f / lVal) : 0.0f;
                    ScaleInPlaceSimd(oHead + (long)qRow * headDimV, invL, headDimV);
                    if (lHead != null)
                    {
                        lHead[qRow] = lVal > 0.0f ? (mPrevArr[r] + MathF.Log(lVal)) : float.NegativeInfinity;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scoresTile);
            ArrayPool<float>.Shared.Return(mPrevArr);
            ArrayPool<float>.Shared.Return(lPrevArr);
        }
    }

    /// <summary>
    /// Memory-bounded tiled FlashAttention backward recomputation using saved <c>logsumexp</c> (<paramref name="logSumExp"/>)
    /// and forward <paramref name="output"/> without allocating an <c>O(seqQ * seqK)</c> probability matrix.
    /// </summary>
    internal static void BackwardTiled(
        Tensor<float> dO,
        Tensor<float> query,
        Tensor<float> key,
        Tensor<float> value,
        Tensor<float> output,
        Tensor<float> logSumExp,
        Tensor<float>? attnMask,
        bool isCausal,
        float scale,
        int batch,
        int headsQ,
        int headsKv,
        int seqQ,
        int seqK,
        int headDimK,
        int headDimV,
        Tensor<float>? dQ,
        Tensor<float>? dK,
        Tensor<float>? dV)
    {
        if (dQ != null) dQ.Fill(0.0f);
        if (dK != null) dK.Fill(0.0f);
        if (dV != null) dV.Fill(0.0f);

        if (batch == 0 || headsQ == 0 || seqQ == 0 || seqK == 0 || headDimK == 0 || headDimV == 0)
            return;

        using var doContig = (dO.IsContiguous && dO.ElementOffset == 0) ? null : dO.Contiguous();
        using var qContig = (query.IsContiguous && query.ElementOffset == 0) ? null : query.Contiguous();
        using var kContig = (key.IsContiguous && key.ElementOffset == 0) ? null : key.Contiguous();
        using var vContig = (value.IsContiguous && value.ElementOffset == 0) ? null : value.Contiguous();
        using var oContig = (output.IsContiguous && output.ElementOffset == 0) ? null : output.Contiguous();
        using var lContig = (logSumExp.IsContiguous && logSumExp.ElementOffset == 0) ? null : logSumExp.Contiguous();
        using var mContig = (attnMask == null || (attnMask.IsContiguous && attnMask.ElementOffset == 0)) ? null : attnMask.Contiguous();

        float* pDo = (doContig ?? dO).DataPointer;
        float* pQ = (qContig ?? query).DataPointer;
        float* pK = (kContig ?? key).DataPointer;
        float* pV = (vContig ?? value).DataPointer;
        float* pO = (oContig ?? output).DataPointer;
        float* pL = (lContig ?? logSumExp).DataPointer;
        var mSrc = mContig ?? attnMask;

        float* pDq = dQ != null ? dQ.DataPointer : null;
        float* pDk = dK != null ? dK.DataPointer : null;
        float* pDv = dV != null ? dV.DataPointer : null;

        int headsPerKv = headsQ / headsKv;
        float[] pTile = ArrayPool<float>.Shared.Rent(TileBr * TileBc);
        float[] dSTile = ArrayPool<float>.Shared.Rent(TileBr * TileBc);
        float[] dRowArr = ArrayPool<float>.Shared.Rent(TileBr);

        try
        {
            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < headsQ; h++)
                {
                    int hKv = h / headsPerKv;
                    float* doHead = pDo + ((long)b * headsQ + h) * seqQ * headDimV;
                    float* qHead = pQ + ((long)b * headsQ + h) * seqQ * headDimK;
                    float* kHead = pK + ((long)b * headsKv + hKv) * seqK * headDimK;
                    float* vHead = pV + ((long)b * headsKv + hKv) * seqK * headDimV;
                    float* oHead = pO + ((long)b * headsQ + h) * seqQ * headDimV;
                    float* lHead = pL + ((long)b * headsQ + h) * seqQ;

                    float* dqHead = pDq != null ? pDq + ((long)b * headsQ + h) * seqQ * headDimK : null;
                    float* dkHead = pDk != null ? pDk + ((long)b * headsKv + hKv) * seqK * headDimK : null;
                    float* dvHead = pDv != null ? pDv + ((long)b * headsKv + hKv) * seqK * headDimV : null;

                    for (int qStart = 0; qStart < seqQ; qStart += TileBr)
                    {
                        int br = Math.Min(TileBr, seqQ - qStart);
                        int maxKForTile = isCausal ? Math.Min(seqK, qStart + br) : seqK;

                        for (int r = 0; r < br; r++)
                        {
                            int qRow = qStart + r;
                            dRowArr[r] = DotProductSimd(doHead + (long)qRow * headDimV, oHead + (long)qRow * headDimV, headDimV);
                        }

                        for (int kStart = 0; kStart < maxKForTile; kStart += TileBc)
                        {
                            int bc = Math.Min(TileBc, maxKForTile - kStart);

                            for (int r = 0; r < br; r++)
                            {
                                int qRow = qStart + r;
                                float lVal = lHead[qRow];
                                bool lNegInf = float.IsNegativeInfinity(lVal);
                                float* qPtr = qHead + (long)qRow * headDimK;
                                float* doPtr = doHead + (long)qRow * headDimV;
                                float dVal = dRowArr[r];
                                int rowOff = r * bc;

                                for (int c = 0; c < bc; c++)
                                {
                                    int kCol = kStart + c;
                                    if (lNegInf || (isCausal && kCol > qRow))
                                    {
                                        pTile[rowOff + c] = 0.0f;
                                        dSTile[rowOff + c] = 0.0f;
                                        continue;
                                    }

                                    float s = DotProductSimd(qPtr, kHead + (long)kCol * headDimK, headDimK) * scale;
                                    if (mSrc != null) s += ReadBroadcastMask(mSrc, b, h, qRow, kCol);

                                    float p = float.IsNegativeInfinity(s) ? 0.0f : MathF.Exp(s - lVal);
                                    pTile[rowOff + c] = p;

                                    if (pDq != null || pDk != null)
                                    {
                                        float dp = DotProductSimd(doPtr, vHead + (long)kCol * headDimV, headDimV);
                                        dSTile[rowOff + c] = p * (dp - dVal) * scale;
                                    }
                                }
                            }

                            if (dvHead != null)
                            {
                                for (int r = 0; r < br; r++)
                                {
                                    float* doPtr = doHead + (long)(qStart + r) * headDimV;
                                    int rowOff = r * bc;
                                    for (int c = 0; c < bc; c++)
                                    {
                                        float p = pTile[rowOff + c];
                                        if (p != 0.0f)
                                        {
                                            FmaAccumulateSimd(dvHead + (long)(kStart + c) * headDimV, doPtr, p, headDimV);
                                        }
                                    }
                                }
                            }

                            if (dqHead != null)
                            {
                                for (int r = 0; r < br; r++)
                                {
                                    float* dqPtr = dqHead + (long)(qStart + r) * headDimK;
                                    int rowOff = r * bc;
                                    for (int c = 0; c < bc; c++)
                                    {
                                        float ds = dSTile[rowOff + c];
                                        if (ds != 0.0f)
                                        {
                                            FmaAccumulateSimd(dqPtr, kHead + (long)(kStart + c) * headDimK, ds, headDimK);
                                        }
                                    }
                                }
                            }

                            if (dkHead != null)
                            {
                                for (int r = 0; r < br; r++)
                                {
                                    float* qPtr = qHead + (long)(qStart + r) * headDimK;
                                    int rowOff = r * bc;
                                    for (int c = 0; c < bc; c++)
                                    {
                                        float ds = dSTile[rowOff + c];
                                        if (ds != 0.0f)
                                        {
                                            FmaAccumulateSimd(dkHead + (long)(kStart + c) * headDimK, qPtr, ds, headDimK);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(pTile);
            ArrayPool<float>.Shared.Return(dSTile);
            ArrayPool<float>.Shared.Return(dRowArr);
        }
    }

    internal static void ValidateAttentionOperands(
        Tensor<float> query,
        Tensor<float> key,
        Tensor<float> value,
        Tensor<float> output,
        Tensor<float>? attnMask,
        Tensor<float>? logSumExpOut,
        out int batch,
        out int headsQ,
        out int headsKv,
        out int seqQ,
        out int seqK,
        out int headDimK,
        out int headDimV)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(key);
        ArgumentNullException.ThrowIfNull(value);
        ArgumentNullException.ThrowIfNull(output);

        if (query.Rank is < 2 or > 4 || key.Rank != query.Rank || value.Rank != query.Rank || output.Rank != query.Rank)
            throw new ArgumentException("ScaledDotProductAttention expects matching 2D, 3D, or 4D tensors.");

        bool is2D = query.Rank == 2;
        bool is3D = query.Rank == 3;

        batch = is2D ? 1 : query.Shape[0];
        headsQ = (is2D || is3D) ? 1 : query.Shape[1];
        headsKv = (is2D || is3D) ? 1 : key.Shape[1];
        seqQ = query.Shape[query.Rank - 2];
        seqK = key.Shape[key.Rank - 2];
        headDimK = query.Shape[query.Rank - 1];
        headDimV = value.Shape[value.Rank - 1];

        if (key.Shape[key.Rank - 1] != headDimK || value.Shape[value.Rank - 2] != seqK)
            throw new ArgumentException("Query/Key/Value inner dimensions do not match.");
        if (!is2D && (key.Shape[0] != batch || value.Shape[0] != batch || output.Shape[0] != batch))
            throw new ArgumentException("Batch size mismatch across Query/Key/Value/Output.");
        if (!is2D && !is3D && (value.Shape[1] != headsKv || output.Shape[1] != headsQ || headsQ % headsKv != 0))
            throw new ArgumentException("Head count mismatch across Query/Key/Value/Output.");
        if (output.Shape[output.Rank - 2] != seqQ || output.Shape[output.Rank - 1] != headDimV)
            throw new ArgumentException("Output tensor shape does not match [..., seqQ, headDimV].");
        if (attnMask != null)
        {
            if (attnMask.Rank is < 2 or > 4)
                throw new ArgumentException($"Unsupported attention mask rank {attnMask.Rank}; expected 2, 3, or 4.", nameof(attnMask));
            int mr = attnMask.Rank;
            bool ok = mr switch
            {
                2 => (attnMask.Shape[0] == 1 || attnMask.Shape[0] == seqQ) &&
                     (attnMask.Shape[1] == 1 || attnMask.Shape[1] == seqK),
                3 => (attnMask.Shape[0] == 1 || attnMask.Shape[0] == batch) &&
                     (attnMask.Shape[1] == 1 || attnMask.Shape[1] == seqQ) &&
                     (attnMask.Shape[2] == 1 || attnMask.Shape[2] == seqK),
                _ => (attnMask.Shape[0] == 1 || attnMask.Shape[0] == batch) &&
                     (attnMask.Shape[1] == 1 || attnMask.Shape[1] == headsQ) &&
                     (attnMask.Shape[2] == 1 || attnMask.Shape[2] == seqQ) &&
                     (attnMask.Shape[3] == 1 || attnMask.Shape[3] == seqK)
            };
            if (!ok)
                throw new ArgumentException($"Attention mask shape {attnMask.Shape} is not broadcast-compatible with [{batch}, {headsQ}, {seqQ}, {seqK}].", nameof(attnMask));
        }
        if (logSumExpOut != null && (logSumExpOut.Rank != 3 || logSumExpOut.Shape[0] != batch || logSumExpOut.Shape[1] != headsQ || logSumExpOut.Shape[2] != seqQ))
            throw new ArgumentException("logSumExpOut shape must be [batch, headsQ, seqQ].", nameof(logSumExpOut));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ReadBroadcastMask(Tensor<float> mask, int b, int h, int q, int k)
    {
        int rank = mask.Rank;
        if (rank == 2)
        {
            int qIdx = mask.Shape[0] == 1 ? 0 : q;
            int kIdx = mask.Shape[1] == 1 ? 0 : k;
            return mask[qIdx, kIdx];
        }
        if (rank == 3)
        {
            int bIdx = mask.Shape[0] == 1 ? 0 : b;
            int qIdx = mask.Shape[1] == 1 ? 0 : q;
            int kIdx = mask.Shape[2] == 1 ? 0 : k;
            return mask[bIdx, qIdx, kIdx];
        }
        if (rank == 4)
        {
            int bIdx = mask.Shape[0] == 1 ? 0 : b;
            int hIdx = mask.Shape[1] == 1 ? 0 : h;
            int qIdx = mask.Shape[2] == 1 ? 0 : q;
            int kIdx = mask.Shape[3] == 1 ? 0 : k;
            return mask[bIdx, hIdx, qIdx, kIdx];
        }
        throw new ArgumentException($"Unsupported attention mask rank {rank}; expected 2, 3, or 4.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotProductSimd(float* a, float* b, int length)
    {
        int i = 0;
        float sum = 0.0f;

        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vSum = Vector512<float>.Zero;
            int limit = length - 16;
            for (; i <= limit; i += 16)
            {
                vSum += Vector512.Load(a + i) * Vector512.Load(b + i);
            }
            sum += Vector512.Sum(vSum);
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vSum = Vector256<float>.Zero;
            int limit = length - 8;
            for (; i <= limit; i += 8)
            {
                vSum += Vector256.Load(a + i) * Vector256.Load(b + i);
            }
            sum += Vector256.Sum(vSum);
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vSum = Vector128<float>.Zero;
            int limit = length - 4;
            for (; i <= limit; i += 4)
            {
                vSum += Vector128.Load(a + i) * Vector128.Load(b + i);
            }
            sum += Vector128.Sum(vSum);
        }
        for (; i < length; i++)
        {
            sum = MathF.FusedMultiplyAdd(a[i], b[i], sum);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleInPlaceSimd(float* dst, float scale, int length)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vScale = Vector512.Create(scale);
            int limit = length - 16;
            for (; i <= limit; i += 16)
            {
                (Vector512.Load(dst + i) * vScale).Store(dst + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vScale = Vector256.Create(scale);
            int limit = length - 8;
            for (; i <= limit; i += 8)
            {
                (Vector256.Load(dst + i) * vScale).Store(dst + i);
            }
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vScale = Vector128.Create(scale);
            int limit = length - 4;
            for (; i <= limit; i += 4)
            {
                (Vector128.Load(dst + i) * vScale).Store(dst + i);
            }
        }
        for (; i < length; i++)
        {
            dst[i] *= scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FmaAccumulateSimd(float* dst, float* src, float scalar, int length)
    {
        int i = 0;
        if (Vector512.IsHardwareAccelerated && length >= 16)
        {
            var vScalar = Vector512.Create(scalar);
            int limit = length - 16;
            for (; i <= limit; i += 16)
            {
                var vDst = Vector512.Load(dst + i);
                var vSrc = Vector512.Load(src + i);
                (vDst + vSrc * vScalar).Store(dst + i);
            }
        }
        if (Vector256.IsHardwareAccelerated && i <= length - 8)
        {
            var vScalar = Vector256.Create(scalar);
            int limit = length - 8;
            for (; i <= limit; i += 8)
            {
                var vDst = Vector256.Load(dst + i);
                var vSrc = Vector256.Load(src + i);
                (vDst + vSrc * vScalar).Store(dst + i);
            }
        }
        if (Vector128.IsHardwareAccelerated && i <= length - 4)
        {
            var vScalar = Vector128.Create(scalar);
            int limit = length - 4;
            for (; i <= limit; i += 4)
            {
                var vDst = Vector128.Load(dst + i);
                var vSrc = Vector128.Load(src + i);
                (vDst + vSrc * vScalar).Store(dst + i);
            }
        }
        for (; i < length; i++)
        {
            dst[i] = MathF.FusedMultiplyAdd(src[i], scalar, dst[i]);
        }
    }
}
