using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Glacier.Tensor.Core;

namespace Glacier.Tensor.Serialization;

/// <summary>
/// Pure C# Native AOT-compatible reader and writer for HuggingFace <c>.safetensors</c> binary checkpoints.
/// </summary>
public static class SafeTensorsSerializer
{
    private const ulong MaxHeaderBytes = 100_000_000UL;

    public static void Save(string filePath, StateDict stateDict, IReadOnlyDictionary<string, string>? extraMetadata = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        ArgumentNullException.ThrowIfNull(stateDict);
        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        Write(fs, stateDict, extraMetadata);
    }

    public static byte[] ToBytes(StateDict stateDict, IReadOnlyDictionary<string, string>? extraMetadata = null)
    {
        ArgumentNullException.ThrowIfNull(stateDict);
        using var ms = new MemoryStream();
        Write(ms, stateDict, extraMetadata);
        return ms.ToArray();
    }

    public static void Write(Stream stream, StateDict stateDict, IReadOnlyDictionary<string, string>? extraMetadata = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(stateDict);

        var sortedKeys = stateDict.Keys.OrderBy(static k => k, StringComparer.Ordinal).ToArray();

        var jsonBuf = new ArrayBufferWriter<byte>();
        using (var writer = new Utf8JsonWriter(jsonBuf, new JsonWriterOptions { Indented = false }))
        {
            writer.WriteStartObject();

            if (stateDict.Metadata.Count > 0 || (extraMetadata != null && extraMetadata.Count > 0))
            {
                writer.WriteStartObject("__metadata__");
                foreach (var kv in stateDict.Metadata)
                {
                    writer.WriteString(kv.Key, kv.Value);
                }
                if (extraMetadata != null)
                {
                    foreach (var kv in extraMetadata)
                    {
                        if (!stateDict.Metadata.ContainsKey(kv.Key))
                        {
                            writer.WriteString(kv.Key, kv.Value);
                        }
                    }
                }
                writer.WriteEndObject();
            }

            ulong offset = 0;
            foreach (string key in sortedKeys)
            {
                var entry = stateDict[key];
                ulong len = (ulong)entry.RawBytes.Length;
                ulong end = checked(offset + len);

                writer.WriteStartObject(key);
                writer.WriteString("dtype", DTypeToWire(entry.DType));
                writer.WriteStartArray("shape");
                for (int d = 0; d < entry.Shape.Rank; d++)
                {
                    writer.WriteNumberValue(entry.Shape[d]);
                }
                writer.WriteEndArray();
                writer.WriteStartArray("data_offsets");
                writer.WriteNumberValue(offset);
                writer.WriteNumberValue(end);
                writer.WriteEndArray();
                writer.WriteEndObject();

                offset = end;
            }

            writer.WriteEndObject();
        }

        // Pad JSON header with spaces (0x20) to 8-byte boundary
        int rawHeaderLen = jsonBuf.WrittenCount;
        int paddedHeaderLen = (rawHeaderLen + 7) & ~7;
        int padBytes = paddedHeaderLen - rawHeaderLen;

        Span<byte> lenBytes = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBytes, (ulong)paddedHeaderLen);
        stream.Write(lenBytes);
        stream.Write(jsonBuf.WrittenSpan);

        if (padBytes > 0)
        {
            Span<byte> spaces = stackalloc byte[8];
            spaces.Fill(0x20);
            stream.Write(spaces.Slice(0, padBytes));
        }

        foreach (string key in sortedKeys)
        {
            var raw = stateDict[key].RawBytes;
            if (raw.Length > 0)
            {
                stream.Write(raw, 0, raw.Length);
            }
        }
    }

    public static StateDict Load(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        byte[] data = File.ReadAllBytes(filePath);
        return FromBytes(data);
    }

    public static StateDict Read(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return FromBytes(ms.GetBuffer().AsSpan(0, (int)ms.Length));
    }

    public static StateDict FromBytes(ReadOnlySpan<byte> data)
    {
        if (data.Length < 8)
            throw new InvalidDataException("Invalid safetensors file: shorter than 8-byte header length.");

        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(0, 8));
        if (headerLen == 0 || headerLen > MaxHeaderBytes)
            throw new InvalidDataException($"Invalid safetensors header length: {headerLen}.");
        if (headerLen > (ulong)(data.Length - 8))
            throw new InvalidDataException($"Truncated safetensors file: header requires {headerLen} bytes, only {data.Length - 8} available.");

        int hLen = (int)headerLen;
        var headerSpan = data.Slice(8, hLen);
        var dataSection = data.Slice(8 + hLen);

        var sd = new StateDict();
        var reader = new Utf8JsonReader(headerSpan);
        using var doc = JsonDocument.ParseValue(ref reader);
        if (doc.RootElement.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Safetensors header root must be a JSON object.");

        Span<int> dimsBuf = stackalloc int[8];
        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__")
            {
                if (prop.Value.ValueKind == JsonValueKind.Object)
                {
                    foreach (var meta in prop.Value.EnumerateObject())
                    {
                        sd.SetMetadata(meta.Name, meta.Value.GetString() ?? string.Empty);
                    }
                }
                continue;
            }

            if (prop.Value.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException($"Invalid entry '{prop.Name}' in safetensors header.");

            if (!prop.Value.TryGetProperty("dtype", out var dtypeProp) ||
                !prop.Value.TryGetProperty("shape", out var shapeProp) ||
                !prop.Value.TryGetProperty("data_offsets", out var offsetsProp))
            {
                throw new InvalidDataException($"Missing required fields for tensor '{prop.Name}'.");
            }

            var dtype = ParseDType(dtypeProp.GetString() ?? throw new InvalidDataException("Missing dtype."));
            int elemSize = GetElementByteSize(dtype);

            int rank = shapeProp.GetArrayLength();
            if (rank > 8)
                throw new NotSupportedException($"Tensor '{prop.Name}' rank {rank} exceeds max supported rank 8.");

            Span<int> dims = dimsBuf.Slice(0, rank);
            int dIdx = 0;
            foreach (var dimEl in shapeProp.EnumerateArray())
            {
                dims[dIdx++] = dimEl.GetInt32();
            }
            var shape = new Shape8(dims);

            if (offsetsProp.GetArrayLength() != 2)
                throw new InvalidDataException($"Invalid data_offsets for '{prop.Name}'.");

            var offEnum = offsetsProp.EnumerateArray();
            offEnum.MoveNext();
            ulong begin = offEnum.Current.GetUInt64();
            offEnum.MoveNext();
            ulong end = offEnum.Current.GetUInt64();

            if (end < begin || end > (ulong)dataSection.Length)
                throw new InvalidDataException($"Out-of-bounds data_offsets [{begin}, {end}] for '{prop.Name}' (data length {dataSection.Length}).");

            ulong expectedBytes = checked((ulong)shape.ElementCount * (ulong)elemSize);
            if (end - begin != expectedBytes)
                throw new InvalidDataException($"Byte size mismatch for '{prop.Name}': offsets span {end - begin} bytes, shape {shape} * {dtype} expects {expectedBytes}.");

            byte[] raw = dataSection.Slice((int)begin, (int)(end - begin)).ToArray();
            sd[prop.Name] = new StateDictTensorEntry(dtype, shape, raw);
        }

        return sd;
    }

    private static string DTypeToWire(SafeTensorDType dtype) => dtype switch
    {
        SafeTensorDType.Float32 => "F32",
        SafeTensorDType.Float16 => "F16",
        SafeTensorDType.BFloat16 => "BF16",
        SafeTensorDType.Float64 => "F64",
        SafeTensorDType.Int32 => "I32",
        SafeTensorDType.Int64 => "I64",
        SafeTensorDType.Int8 => "I8",
        SafeTensorDType.UInt8 => "U8",
        SafeTensorDType.Bool => "BOOL",
        _ => throw new NotSupportedException($"Unsupported SafeTensorDType: {dtype}")
    };

    private static SafeTensorDType ParseDType(string wire) => wire switch
    {
        "F32" => SafeTensorDType.Float32,
        "F16" => SafeTensorDType.Float16,
        "BF16" => SafeTensorDType.BFloat16,
        "F64" => SafeTensorDType.Float64,
        "I32" => SafeTensorDType.Int32,
        "I64" => SafeTensorDType.Int64,
        "I8" => SafeTensorDType.Int8,
        "U8" => SafeTensorDType.UInt8,
        "BOOL" => SafeTensorDType.Bool,
        _ => throw new NotSupportedException($"Unsupported safetensors dtype '{wire}'.")
    };

    private static int GetElementByteSize(SafeTensorDType dtype) => dtype switch
    {
        SafeTensorDType.Float32 => 4,
        SafeTensorDType.Float16 => 2,
        SafeTensorDType.BFloat16 => 2,
        SafeTensorDType.Float64 => 8,
        SafeTensorDType.Int32 => 4,
        SafeTensorDType.Int64 => 8,
        SafeTensorDType.Int8 => 1,
        SafeTensorDType.UInt8 => 1,
        SafeTensorDType.Bool => 1,
        _ => throw new NotSupportedException()
    };
}
