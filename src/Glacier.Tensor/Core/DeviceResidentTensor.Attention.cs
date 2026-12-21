// <copyright file="DeviceResidentTensor.Attention.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Core;

using System;
using Glacier.Gpu.Common;
using Glacier.Tensor.Compute;

/// <summary>
/// Fused FlashAttention-style tiled scaled dot-product attention extensions for <see cref="DeviceResidentTensor{T}"/>.
/// </summary>
public static class DeviceResidentTensorAttentionExtensions
{
    /// <summary>
    /// Executes fused tiled scaled dot-product attention directly on GPU-resident 2D/3D/4D tensors
    /// (including GQA and causal masking) on CUDA and AMD ROCm/HIP without materializing the <c>O(seqQ * seqK)</c> attention matrix.
    /// Falls back cleanly for Vulkan/D3D12 resident operands.
    /// </summary>
    public static DeviceResidentTensor<float> ScaledDotProductAttention(
        this DeviceResidentTensor<float> query,
        DeviceResidentTensor<float> key,
        DeviceResidentTensor<float> value,
        DeviceResidentTensor<float>? attnMask = null,
        bool isCausal = false,
        float? scale = null,
        DeviceResidentTensor<float>? destination = null,
        IntPtr stream = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ObjectDisposedException.ThrowIf(query.IsDisposed, query);
        ArgumentNullException.ThrowIfNull(key);
        ObjectDisposedException.ThrowIf(key.IsDisposed, key);
        ArgumentNullException.ThrowIfNull(value);
        ObjectDisposedException.ThrowIf(value.IsDisposed, value);

        if (query.Rank is < 2 or > 4 || key.Rank != query.Rank || value.Rank != query.Rank)
            throw new ArgumentException("ScaledDotProductAttention expects matching 2D, 3D, or 4D tensors.");
        if (!query.IsContiguous || !key.IsContiguous || !value.IsContiguous)
            throw new InvalidOperationException("Device-resident attention requires contiguous Query, Key, and Value tensors.");
        if (query.BackendKind != key.BackendKind || query.BackendKind != value.BackendKind)
            throw new NotSupportedException($"Resident attention requires Query, Key, and Value on the same GPU backend (got {query.BackendKind}, {key.BackendKind}, {value.BackendKind}).");

        if (attnMask != null)
        {
            ObjectDisposedException.ThrowIf(attnMask.IsDisposed, attnMask);
            if (!attnMask.IsContiguous)
                throw new InvalidOperationException("Device-resident attention mask must be contiguous.");
            if (attnMask.BackendKind != query.BackendKind)
                throw new NotSupportedException("Resident attention mask must reside on the same GPU backend.");
        }

        bool is2D = query.Rank == 2;
        bool is3D = query.Rank == 3;
        int batch = is2D ? 1 : query.Shape[0];
        int headsQ = (is2D || is3D) ? 1 : query.Shape[1];
        int headsKv = (is2D || is3D) ? 1 : key.Shape[1];
        int seqQ = query.Shape[query.Rank - 2];
        int seqK = key.Shape[key.Rank - 2];
        int headDimK = query.Shape[query.Rank - 1];
        int headDimV = value.Shape[value.Rank - 1];

        if (key.Shape[key.Rank - 1] != headDimK || value.Shape[value.Rank - 2] != seqK)
            throw new ArgumentException("Query/Key/Value inner dimensions do not match.");
        if (!is2D && (key.Shape[0] != batch || value.Shape[0] != batch))
            throw new ArgumentException("Batch size mismatch across Query/Key/Value.");
        if (!is2D && !is3D && (value.Shape[1] != headsKv || headsQ % headsKv != 0))
            throw new ArgumentException("Head count mismatch across Query/Key/Value.");

        Span<int> outDims = stackalloc int[query.Rank];
        query.Shape.CopyTo(outDims);
        outDims[query.Rank - 1] = headDimV;
        var expectedOutShape = new Shape8(outDims);

        bool ownsDest = destination == null;
        if (destination != null)
        {
            ObjectDisposedException.ThrowIf(destination.IsDisposed, destination);
            if (!destination.Shape.Equals(expectedOutShape))
                throw new ArgumentException($"Destination shape {destination.Shape} does not match expected {expectedOutShape}.", nameof(destination));
            if (!destination.IsContiguous)
                throw new InvalidOperationException("Device-resident attention destination must be contiguous.");
            if (destination.BackendKind != query.BackendKind)
                throw new NotSupportedException("Resident attention destination must reside on the same GPU backend.");
        }
        else
        {
            destination = DeviceResidentTensor<float>.AllocateLike(query.Buffer, outDims);
        }

        try
        {
            if (batch == 0 || headsQ == 0 || seqQ == 0 || headDimV == 0)
                return destination;

            float scaleVal = scale ?? (1.0f / MathF.Sqrt(Math.Max(1, headDimK)));

            int maskRank = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (attnMask != null)
            {
                maskRank = attnMask.Rank;
                if (maskRank is < 2 or > 4)
                    throw new ArgumentException($"Unsupported attention mask rank {maskRank}; expected 2, 3, or 4.");
                d0 = attnMask.Shape[0];
                d1 = attnMask.Shape[1];
                d2 = maskRank > 2 ? attnMask.Shape[2] : 0;
                d3 = maskRank > 3 ? attnMask.Shape[3] : 0;
            }

            if (headDimK <= 256 && headDimV <= 256 && seqK > 0 && headDimK > 0)
            {
                if (query.BackendKind == GpuBackendKind.Metal &&
                    MetalGemmKernel.ExecuteFlashAttentionResident(
                        query, key, value, attnMask, destination, logSumExpOut: null,
                        batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                        scaleVal, isCausal))
                {
                    return destination;
                }

                if (query.BackendKind == GpuBackendKind.Cuda &&
                    CudaTensorV2Module.ExecuteFlashAttention(
                        query.DevicePointer, key.DevicePointer, value.DevicePointer,
                        attnMask != null ? attnMask.DevicePointer : IntPtr.Zero,
                        destination.DevicePointer, IntPtr.Zero,
                        batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                        scaleVal, isCausal, attnMask != null, maskRank, d0, d1, d2, d3, stream))
                {
                    return destination;
                }

                if (query.BackendKind == GpuBackendKind.Hip &&
                    HipGemmKernel.ExecuteFlashAttention(
                        query.DevicePointer, key.DevicePointer, value.DevicePointer,
                        attnMask != null ? attnMask.DevicePointer : IntPtr.Zero,
                        destination.DevicePointer, IntPtr.Zero,
                        batch, headsQ, headsKv, seqQ, seqK, headDimK, headDimV,
                        scaleVal, isCausal, attnMask != null, maskRank, d0, d1, d2, d3, stream))
                {
                    return destination;
                }
            }

            // General fallback for Vulkan/D3D12 or headDim > 256
            using var qHost = query.ToHost(stream);
            using var kHost = key.ToHost(stream);
            using var vHost = value.ToHost(stream);
            using var mHost = attnMask?.ToHost(stream);
            using var outHost = new Tensor<float>(expectedOutShape);

            FlashAttentionKernels.Forward(qHost, kHost, vHost, outHost, mHost, isCausal, scaleVal, logSumExpOut: null, target: GpuTarget.Cpu);
            destination.CopyFrom(outHost, stream);
            return destination;
        }
        catch
        {
            if (ownsDest) destination.Dispose();
            throw;
        }
    }
}
