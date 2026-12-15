using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Autograd;

/// <summary>
/// Pre-allocated unmanaged autograd scratch workspace shared across transformer layers and tape passes.
/// Uses <c>[ThreadStatic]</c> storage with a deterministic finalizer and weak-reference registry so
/// unmanaged slabs are reclaimed when worker threads exit without pinning dead <see cref="Thread"/> objects.
/// </summary>
public sealed unsafe class AutogradScratchWorkspace : IDisposable
{
    [ThreadStatic]
    private static AutogradScratchWorkspace? t_workspace;

    private static readonly ConcurrentBag<WeakReference<AutogradScratchWorkspace>> s_instances = new();

    public float* FfnScratchA { get; private set; }
    public float* FfnScratchB { get; private set; }
    public float* FfnScratchC { get; private set; }

    public float* HiddenScratchA { get; private set; }
    public float* HiddenScratchB { get; private set; }
    public float* HiddenScratchC { get; private set; }
    public float* HiddenScratchD { get; private set; }
    public float* HiddenScratchE { get; private set; }
    public float* HiddenScratchF { get; private set; }

    public float* QDimScratchA { get; private set; }
    public float* QDimScratchB { get; private set; }
    public float* KvDimScratchA { get; private set; }
    public float* KvDimScratchB { get; private set; }
    public float* AttentionScratchA { get; private set; }
    public float* AttentionScratchB { get; private set; }

    private int _maxSeqLen;
    private int _hiddenDim;
    private int _ffnDim;
    private int _qDim;
    private int _kvDim;
    private readonly AutogradScratchArena _tensorPoolArena = new();
    private readonly Dictionary<IGpuEngine, IDisposable> _gpuPools = new();
    private int _disposed;

    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    private bool HasValidBuffers =>
        FfnScratchA != null && FfnScratchB != null && FfnScratchC != null &&
        HiddenScratchA != null && HiddenScratchB != null && HiddenScratchC != null &&
        HiddenScratchD != null && HiddenScratchE != null && HiddenScratchF != null &&
        QDimScratchA != null && QDimScratchB != null &&
        KvDimScratchA != null && KvDimScratchB != null &&
        AttentionScratchA != null && AttentionScratchB != null;

    public static AutogradScratchWorkspace GetOrCreate(int seqLen, int hiddenDim, int ffnDim, int nHeadsQ, int nHeadsKv, int headDim)
    {
        var ws = t_workspace;
        if (ws == null || ws.IsDisposed || !ws.HasValidBuffers)
        {
            if (ws != null)
            {
                t_workspace = null;
                ws.Dispose();
            }
            ws = new AutogradScratchWorkspace(seqLen, hiddenDim, ffnDim, nHeadsQ, nHeadsKv, headDim);
            t_workspace = ws;
        }
        else
        {
            try
            {
                ws.EnsureCapacity(seqLen, hiddenDim, ffnDim, nHeadsQ, nHeadsKv, headDim);
            }
            catch
            {
                if (!ws.HasValidBuffers || ws.IsDisposed)
                {
                    t_workspace = null;
                    ws.Dispose();
                }
                throw;
            }
        }
        return ws;
    }

    public static void DisposeAllThreadLocal()
    {
        while (s_instances.TryTake(out var weak))
        {
            if (weak.TryGetTarget(out var ws) && !ws.IsDisposed)
            {
                ws.Dispose();
            }
        }
    }

    public AutogradScratchWorkspace(int maxSeqLen, int hiddenDim, int ffnDim, int nHeadsQ, int nHeadsKv, int headDim)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(ffnDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nHeadsQ);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nHeadsKv);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);

        int qDim = checked(nHeadsQ * headDim);
        int kvDim = checked(nHeadsKv * headDim);
        Allocate(maxSeqLen, hiddenDim, ffnDim, qDim, kvDim);
        s_instances.Add(new WeakReference<AutogradScratchWorkspace>(this));
    }

    ~AutogradScratchWorkspace()
    {
        DisposeCore();
    }

    public void EnsureCapacity(int seqLen, int hiddenDim, int ffnDim, int nHeadsQ, int nHeadsKv, int headDim)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(ffnDim);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nHeadsQ);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(nHeadsKv);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);

        int qDim = checked(nHeadsQ * headDim);
        int kvDim = checked(nHeadsKv * headDim);

        if (seqLen > _maxSeqLen || hiddenDim > _hiddenDim || ffnDim > _ffnDim || qDim > _qDim || kvDim > _kvDim || !HasValidBuffers)
        {
            int newSeqLen = Math.Max(seqLen, _maxSeqLen);
            int newHiddenDim = Math.Max(hiddenDim, _hiddenDim);
            int newFfnDim = Math.Max(ffnDim, _ffnDim);
            int newQDim = Math.Max(qDim, _qDim);
            int newKvDim = Math.Max(kvDim, _kvDim);
            FreeAll();
            Allocate(newSeqLen, newHiddenDim, newFfnDim, newQDim, newKvDim);
        }
    }

    private void Allocate(int seqLen, int hiddenDim, int ffnDim, int qDim, int kvDim)
    {
        nuint bytesFfn = checked((nuint)seqLen * (nuint)ffnDim * sizeof(float));
        nuint bytesHidden = checked((nuint)seqLen * (nuint)hiddenDim * sizeof(float));
        nuint bytesQ = checked((nuint)seqLen * (nuint)qDim * sizeof(float));
        nuint bytesKv = checked((nuint)seqLen * (nuint)kvDim * sizeof(float));

        try
        {
            FfnScratchA = AllocCleared(bytesFfn);
            FfnScratchB = AllocCleared(bytesFfn);
            FfnScratchC = AllocCleared(bytesFfn);

            HiddenScratchA = AllocCleared(bytesHidden);
            HiddenScratchB = AllocCleared(bytesHidden);
            HiddenScratchC = AllocCleared(bytesHidden);
            HiddenScratchD = AllocCleared(bytesHidden);
            HiddenScratchE = AllocCleared(bytesHidden);
            HiddenScratchF = AllocCleared(bytesHidden);

            QDimScratchA = AllocCleared(bytesQ);
            QDimScratchB = AllocCleared(bytesQ);
            KvDimScratchA = AllocCleared(bytesKv);
            KvDimScratchB = AllocCleared(bytesKv);
            AttentionScratchA = AllocCleared(bytesQ);
            AttentionScratchB = AllocCleared(bytesQ);

            _maxSeqLen = seqLen;
            _hiddenDim = hiddenDim;
            _ffnDim = ffnDim;
            _qDim = qDim;
            _kvDim = kvDim;
        }
        catch
        {
            FreeAll();
            throw;
        }
    }

    private static float* AllocCleared(nuint bytes)
    {
        float* ptr = (float*)NativeMemory.AlignedAlloc(bytes, 64);
        NativeMemory.Clear(ptr, bytes);
        return ptr;
    }

    private void FreeAll()
    {
        if (FfnScratchA != null) { NativeMemory.AlignedFree(FfnScratchA); FfnScratchA = null; }
        if (FfnScratchB != null) { NativeMemory.AlignedFree(FfnScratchB); FfnScratchB = null; }
        if (FfnScratchC != null) { NativeMemory.AlignedFree(FfnScratchC); FfnScratchC = null; }

        if (HiddenScratchA != null) { NativeMemory.AlignedFree(HiddenScratchA); HiddenScratchA = null; }
        if (HiddenScratchB != null) { NativeMemory.AlignedFree(HiddenScratchB); HiddenScratchB = null; }
        if (HiddenScratchC != null) { NativeMemory.AlignedFree(HiddenScratchC); HiddenScratchC = null; }
        if (HiddenScratchD != null) { NativeMemory.AlignedFree(HiddenScratchD); HiddenScratchD = null; }
        if (HiddenScratchE != null) { NativeMemory.AlignedFree(HiddenScratchE); HiddenScratchE = null; }
        if (HiddenScratchF != null) { NativeMemory.AlignedFree(HiddenScratchF); HiddenScratchF = null; }

        if (QDimScratchA != null) { NativeMemory.AlignedFree(QDimScratchA); QDimScratchA = null; }
        if (QDimScratchB != null) { NativeMemory.AlignedFree(QDimScratchB); QDimScratchB = null; }
        if (KvDimScratchA != null) { NativeMemory.AlignedFree(KvDimScratchA); KvDimScratchA = null; }
        if (KvDimScratchB != null) { NativeMemory.AlignedFree(KvDimScratchB); KvDimScratchB = null; }
        if (AttentionScratchA != null) { NativeMemory.AlignedFree(AttentionScratchA); AttentionScratchA = null; }
        if (AttentionScratchB != null) { NativeMemory.AlignedFree(AttentionScratchB); AttentionScratchB = null; }

        _maxSeqLen = 0;
        _hiddenDim = 0;
        _ffnDim = 0;
        _qDim = 0;
        _kvDim = 0;
    }

    public static Tensor<float> Wrap(float* ptr, params ReadOnlySpan<int> shape)
    {
        if (ptr == null)
            throw new ArgumentNullException(nameof(ptr), "Scratch pointer cannot be null.");
        var s = new Shape8(shape);
        long count = s.ElementCount;
        if (s.Rank == 0 || count <= 0 || count > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(shape), "Scratch tensor element count must be positive and within Span length.");
        new Span<float>(ptr, (int)count).Clear();
        var strides = Strides8.ComputeContiguous(s);
        var block = new NativeMemoryBlock<float>(ptr, count, ownsMemory: false);
        return new Tensor<float>(block, s, strides, 0, addRef: false);
    }

    /// <summary>
    /// Rents a pooled unmanaged scratch <see cref="Tensor{T}"/> from the workspace arena to avoid
    /// per-step native allocation churn. Call <see cref="ResetScratchTensors"/> between steps.
    /// </summary>
    public Tensor<float> RentScratchTensor(in Shape8 shape, bool clear = false)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        return clear ? _tensorPoolArena.RentZeroed(shape) : _tensorPoolArena.RentUninitialized(shape);
    }

    /// <summary>
    /// Resets the scratch tensor cursor so pooled slabs are reused on the next training step without freeing native memory.
    /// </summary>
    public void ResetScratchTensors()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        _tensorPoolArena.BeginPass();
    }

    /// <summary>
    /// Gets or creates a <see cref="GpuBufferPool{T}"/> bound to <paramref name="engine"/> and owned by this workspace.
    /// </summary>
    public GpuBufferPool<T> GetOrCreateGpuPool<T>(IGpuEngine engine) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentNullException.ThrowIfNull(engine);
        if (_gpuPools.TryGetValue(engine, out var existing) && existing is GpuBufferPool<T> typedPool && !typedPool.IsDisposed)
        {
            return typedPool;
        }

        var created = new GpuBufferPool<T>(engine);
        _gpuPools[engine] = created;
        return created;
    }

    private void DisposeCore()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            FreeAll();
            _tensorPoolArena.Dispose();
            foreach (var pool in _gpuPools.Values)
            {
                pool.Dispose();
            }
            _gpuPools.Clear();
        }
    }

    public void Dispose()
    {
        DisposeCore();
        GC.SuppressFinalize(this);
    }
}

/// <summary>
/// Reusable unmanaged slab arena used internally by <see cref="AutogradTape"/> during backward passes
/// to eliminate per-operation <see cref="NativeMemory.AlignedAlloc"/> / <see cref="NativeMemory.AlignedFree"/> churn.
/// </summary>
internal sealed unsafe class AutogradScratchArena : IDisposable
{
    private const int MaxThreadPoolSlabs = 16;
    private const long MaxPooledSlabElements = 4L * 1024L * 1024L;

    [ThreadStatic]
    private static List<NativeMemoryBlock<float>>? t_slabPool;

    private readonly List<NativeMemoryBlock<float>> _slabs = new(8);
    private int _cursor;
    private bool _disposed;

    public void BeginPass()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _cursor = 0;
    }

    public Tensor<float> RentZeroed(in Shape8 shape) => RentCore(shape, clear: true);

    public Tensor<float> RentUninitialized(in Shape8 shape) => RentCore(shape, clear: false);

    private Tensor<float> RentCore(in Shape8 shape, bool clear)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        long count = shape.ElementCount;
        NativeMemoryBlock<float> slab;

        if (_cursor < _slabs.Count)
        {
            slab = _slabs[_cursor];
            if (slab.IsDisposed || slab.ElementCount < count)
            {
                slab.Dispose();
                slab = AcquireSlab(count, clear);
                _slabs[_cursor] = slab;
            }
            else if (clear && count > 0)
            {
                NativeMemory.Clear(slab.Pointer, checked((nuint)count * sizeof(float)));
            }
        }
        else
        {
            slab = AcquireSlab(count, clear);
            _slabs.Add(slab);
        }

        _cursor++;
        return new Tensor<float>(slab, shape, Strides8.ComputeContiguous(shape), 0, addRef: true);
    }

    private static NativeMemoryBlock<float> AcquireSlab(long count, bool clear)
    {
        var pool = t_slabPool;
        if (pool != null && pool.Count > 0)
        {
            int bestIdx = -1;
            long bestDiff = long.MaxValue;
            for (int i = pool.Count - 1; i >= 0; i--)
            {
                var candidate = pool[i];
                if (candidate.IsDisposed)
                {
                    pool.RemoveAt(i);
                    if (bestIdx > i) bestIdx--;
                    continue;
                }

                if (candidate.ElementCount >= count)
                {
                    long diff = candidate.ElementCount - count;
                    if (diff < bestDiff)
                    {
                        bestDiff = diff;
                        bestIdx = i;
                        if (diff == 0) break;
                    }
                }
            }

            if (bestIdx >= 0)
            {
                var reused = pool[bestIdx];
                pool.RemoveAt(bestIdx);
                if (clear && count > 0)
                {
                    NativeMemory.Clear(reused.Pointer, checked((nuint)count * sizeof(float)));
                }
                return reused;
            }
        }

        return new NativeMemoryBlock<float>(count, clear: clear);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            var pool = t_slabPool ??= new List<NativeMemoryBlock<float>>(MaxThreadPoolSlabs);
            for (int i = 0; i < _slabs.Count; i++)
            {
                var slab = _slabs[i];
                if (slab.HasExclusiveRef &&
                    slab.ElementCount > 0 &&
                    slab.ElementCount <= MaxPooledSlabElements &&
                    pool.Count < MaxThreadPoolSlabs)
                {
                    pool.Add(slab);
                }
                else
                {
                    slab.Dispose();
                }
            }
            _slabs.Clear();
        }
    }
}
