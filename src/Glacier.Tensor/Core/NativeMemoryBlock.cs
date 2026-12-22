using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Glacier.Tensor.Core;

/// <summary>
/// Reference-counted 64-byte aligned unmanaged memory block.
/// Eliminates GC overhead and guarantees AVX-512 cache-line alignment.
/// </summary>
public sealed unsafe class NativeMemoryBlock<T> : IDisposable where T : unmanaged
{
    internal const nuint AppleVmPageAlignment = 16384;

    private T* _pointer;
    private readonly long _elementCount;
    private readonly nuint _byteLength;
    private readonly nuint _allocatedByteLength;
    private readonly bool _ownsMemory;
    private readonly IDisposable? _lifetimeOwner;
    private IDisposable? _associatedGpuResource;
    private int _refCount;
    private int _disposed;

    public T* Pointer => _pointer;
    public long ElementCount => _elementCount;
    public nuint ByteLength => _byteLength;
    internal nuint AllocatedByteLength => _allocatedByteLength;
    internal bool OwnsMemory => _ownsMemory;
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;
    internal bool HasExclusiveRef => Volatile.Read(ref _refCount) == 1 && Volatile.Read(ref _disposed) == 0;

    public NativeMemoryBlock(long elementCount, bool clear = true)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount));

        _elementCount = elementCount;
        _byteLength = checked((nuint)elementCount * (nuint)sizeof(T));
        _ownsMemory = true;
        _lifetimeOwner = null;
        _refCount = 1;

        if (_byteLength > 0)
        {
            if ((OperatingSystem.IsMacOS() || OperatingSystem.IsIOS()) &&
                _byteLength >= AppleVmPageAlignment &&
                _byteLength <= nuint.MaxValue - (AppleVmPageAlignment - 1))
            {
                nuint alignedBytes = (_byteLength + (AppleVmPageAlignment - 1)) & ~(AppleVmPageAlignment - 1);
                _allocatedByteLength = alignedBytes;
                _pointer = (T*)NativeMemory.AlignedAlloc(alignedBytes, AppleVmPageAlignment);
                if (clear)
                {
                    NativeMemory.Clear(_pointer, alignedBytes);
                }
                else if (alignedBytes > _byteLength)
                {
                    NativeMemory.Clear((byte*)_pointer + _byteLength, alignedBytes - _byteLength);
                }
            }
            else
            {
                _allocatedByteLength = _byteLength;
                _pointer = (T*)NativeMemory.AlignedAlloc(_byteLength, 64);
                if (clear)
                {
                    NativeMemory.Clear(_pointer, _byteLength);
                }
            }
        }
        else
        {
            _allocatedByteLength = 0;
            _pointer = null;
            GC.SuppressFinalize(this);
        }
    }

    public NativeMemoryBlock(T* externalPointer, long elementCount, bool ownsMemory = false, IDisposable? lifetimeOwner = null)
    {
        if (elementCount < 0)
            throw new ArgumentOutOfRangeException(nameof(elementCount));
        if (externalPointer == null && elementCount > 0)
            throw new ArgumentNullException(nameof(externalPointer));

        _pointer = externalPointer;
        _elementCount = elementCount;
        _byteLength = checked((nuint)elementCount * (nuint)sizeof(T));
        _allocatedByteLength = _byteLength;
        _ownsMemory = ownsMemory;
        _lifetimeOwner = lifetimeOwner;
        _refCount = 1;

        if (!ownsMemory && lifetimeOwner == null)
        {
            GC.SuppressFinalize(this);
        }
    }

    private void ReleaseResources()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            Interlocked.Exchange(ref _associatedGpuResource, null)?.Dispose();
            if (_ownsMemory && _pointer != null)
            {
                NativeMemory.AlignedFree(_pointer);
                _pointer = null;
            }
            _lifetimeOwner?.Dispose();
        }
    }

    ~NativeMemoryBlock()
    {
        ReleaseResources();
    }

    internal bool TryAddRef()
    {
        while (true)
        {
            int current = Volatile.Read(ref _refCount);
            if (current <= 0 || Volatile.Read(ref _disposed) != 0)
            {
                return false;
            }

            if (Interlocked.CompareExchange(ref _refCount, current + 1, current) == current)
            {
                return true;
            }
        }
    }

    internal TResource? GetOrAttachGpuResource<TResource>(Func<TResource?> factory)
        where TResource : class, IDisposable
    {
        if (!_ownsMemory || Volatile.Read(ref _disposed) != 0)
        {
            return null;
        }

        IDisposable? current = Volatile.Read(ref _associatedGpuResource);
        if (current is TResource existing)
        {
            return existing;
        }
        if (current != null)
        {
            return null;
        }

        TResource? created = factory();
        if (created == null)
        {
            return null;
        }

        if (Volatile.Read(ref _disposed) != 0)
        {
            created.Dispose();
            return null;
        }

        IDisposable? winner = Interlocked.CompareExchange(ref _associatedGpuResource, created, null);
        if (winner == null)
        {
            return created;
        }

        created.Dispose();
        return winner as TResource;
    }

    public void AddRef()
    {
        while (true)
        {
            int current = Volatile.Read(ref _refCount);
            if (current <= 0 || Volatile.Read(ref _disposed) != 0)
            {
                throw new ObjectDisposedException(nameof(NativeMemoryBlock<T>));
            }

            if (Interlocked.CompareExchange(ref _refCount, current + 1, current) == current)
            {
                return;
            }
        }
    }

    public Span<T> AsSpan(long offset = 0, int length = -1)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        ArgumentOutOfRangeException.ThrowIfNegative(offset, nameof(offset));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(offset, _elementCount, nameof(offset));

        int len;
        if (length == -1)
        {
            long remaining = _elementCount - offset;
            if (remaining > int.MaxValue)
            {
                throw new ArgumentOutOfRangeException(nameof(length), remaining, "Remaining element count exceeds maximum Span<T> length.");
            }
            len = (int)remaining;
        }
        else
        {
            ArgumentOutOfRangeException.ThrowIfNegative(length, nameof(length));
            if (length > _elementCount - offset)
            {
                throw new ArgumentOutOfRangeException(nameof(length), length, "Requested length exceeds available element capacity.");
            }
            len = length;
        }

        if (_pointer == null || len == 0) return Span<T>.Empty;

        return new Span<T>(_pointer + offset, len);
    }

    public void Dispose()
    {
        while (true)
        {
            int current = Volatile.Read(ref _refCount);
            if (current <= 0)
            {
                return;
            }

            int next = current - 1;
            if (Interlocked.CompareExchange(ref _refCount, next, current) == current)
            {
                if (next == 0)
                {
                    ReleaseResources();
                    GC.SuppressFinalize(this);
                }
                return;
            }
        }
    }
}
