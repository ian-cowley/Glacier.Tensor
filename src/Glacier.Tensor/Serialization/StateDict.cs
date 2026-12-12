using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

namespace Glacier.Tensor.Serialization;

/// <summary>
/// Element data types supported by SafeTensors checkpoints.
/// </summary>
public enum SafeTensorDType
{
    Float32 = 0,
    Float16 = 1,
    BFloat16 = 2,
    Float64 = 3,
    Int32 = 4,
    Int64 = 5,
    Int8 = 6,
    UInt8 = 7,
    Bool = 8
}

/// <summary>
/// Immutable snapshot of a named tensor in a <see cref="StateDict"/>.
/// </summary>
public sealed class StateDictTensorEntry
{
    public SafeTensorDType DType { get; }
    public Shape8 Shape { get; }
    public byte[] RawBytes { get; }

    public StateDictTensorEntry(SafeTensorDType dtype, Shape8 shape, byte[] rawBytes)
    {
        DType = dtype;
        Shape = shape;
        RawBytes = rawBytes ?? throw new ArgumentNullException(nameof(rawBytes));
    }

    public Tensor<float> ToFloat32Tensor()
    {
        var t = new Tensor<float>(Shape);
        var dst = t.AsSpan();
        int count = dst.Length;
        switch (DType)
        {
            case SafeTensorDType.Float32:
                MemoryMarshal.Cast<byte, float>(RawBytes).Slice(0, count).CopyTo(dst);
                break;
            case SafeTensorDType.Float16:
            {
                var src = MemoryMarshal.Cast<byte, Half>(RawBytes);
                for (int i = 0; i < count; i++) dst[i] = (float)src[i];
                break;
            }
            case SafeTensorDType.BFloat16:
            {
                var src = MemoryMarshal.Cast<byte, BFloat16>(RawBytes);
                for (int i = 0; i < count; i++) dst[i] = src[i].ToSingle();
                break;
            }
            case SafeTensorDType.Float64:
            {
                var src = MemoryMarshal.Cast<byte, double>(RawBytes);
                for (int i = 0; i < count; i++) dst[i] = (float)src[i];
                break;
            }
            case SafeTensorDType.Int32:
            {
                var src = MemoryMarshal.Cast<byte, int>(RawBytes);
                for (int i = 0; i < count; i++) dst[i] = src[i];
                break;
            }
            case SafeTensorDType.Int64:
            {
                var src = MemoryMarshal.Cast<byte, long>(RawBytes);
                for (int i = 0; i < count; i++) dst[i] = src[i];
                break;
            }
            default:
                throw new NotSupportedException($"Cannot convert {DType} entry directly to Float32 Tensor.");
        }
        return t;
    }

    public Tensor<T> ToTensor<T>() where T : unmanaged
    {
        var expected = StateDict.GetDType<T>();
        if (expected != DType)
            throw new InvalidOperationException($"Entry dtype is {DType}, requested {expected}.");
        var t = new Tensor<T>(Shape);
        var dstBytes = MemoryMarshal.AsBytes(t.AsSpan());
        RawBytes.AsSpan(0, dstBytes.Length).CopyTo(dstBytes);
        return t;
    }
}

/// <summary>
/// Named parameter/buffer dictionary for checkpointing <see cref="Glacier.Tensor"/> layers and models.
/// </summary>
public sealed class StateDict : IReadOnlyDictionary<string, StateDictTensorEntry>
{
    private readonly Dictionary<string, StateDictTensorEntry> _entries = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> _metadata = new(StringComparer.Ordinal);

    public IReadOnlyDictionary<string, string> Metadata => _metadata;
    public int Count => _entries.Count;
    public IEnumerable<string> Keys => _entries.Keys;
    public IEnumerable<StateDictTensorEntry> Values => _entries.Values;

    public StateDictTensorEntry this[string key]
    {
        get => _entries[key];
        set => _entries[key] = value ?? throw new ArgumentNullException(nameof(value));
    }

    public bool ContainsKey(string key) => _entries.ContainsKey(key);
    public bool TryGetValue(string key, out StateDictTensorEntry value) => _entries.TryGetValue(key, out value!);
    public IEnumerator<KeyValuePair<string, StateDictTensorEntry>> GetEnumerator() => _entries.GetEnumerator();
    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    public void SetMetadata(string key, string value)
    {
        ArgumentException.ThrowIfNullOrEmpty(key);
        _metadata[key] = value ?? string.Empty;
    }

    public void Set<T>(string name, Tensor<T> tensor) where T : unmanaged
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(tensor);

        var dtype = GetDType<T>();
        using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
        var src = contig ?? tensor;
        var bytes = MemoryMarshal.AsBytes(src.AsSpan()).ToArray();
        _entries[name] = new StateDictTensorEntry(dtype, src.Shape, bytes);
    }

    public Tensor<float> GetFloat32(string name)
    {
        if (!_entries.TryGetValue(name, out var entry))
            throw new KeyNotFoundException($"Tensor '{name}' not found in StateDict.");
        return entry.ToFloat32Tensor();
    }

    public Tensor<T> GetTensor<T>(string name) where T : unmanaged
    {
        if (!_entries.TryGetValue(name, out var entry))
            throw new KeyNotFoundException($"Tensor '{name}' not found in StateDict.");
        return entry.ToTensor<T>();
    }

    public static SafeTensorDType GetDType<T>() where T : unmanaged
    {
        if (typeof(T) == typeof(float)) return SafeTensorDType.Float32;
        if (typeof(T) == typeof(Half)) return SafeTensorDType.Float16;
        if (typeof(T) == typeof(BFloat16)) return SafeTensorDType.BFloat16;
        if (typeof(T) == typeof(double)) return SafeTensorDType.Float64;
        if (typeof(T) == typeof(int)) return SafeTensorDType.Int32;
        if (typeof(T) == typeof(long)) return SafeTensorDType.Int64;
        if (typeof(T) == typeof(sbyte)) return SafeTensorDType.Int8;
        if (typeof(T) == typeof(byte)) return SafeTensorDType.UInt8;
        if (typeof(T) == typeof(bool)) return SafeTensorDType.Bool;
        throw new NotSupportedException($"Unsupported tensor element type '{typeof(T).Name}' for StateDict.");
    }

    public static StateDict FromLayer(ILayer layer, string prefix = "")
    {
        ArgumentNullException.ThrowIfNull(layer);
        var sd = new StateDict();
        CollectLayer(sd, layer, prefix);
        return sd;
    }

    public void LoadInto(ILayer layer, string prefix = "", bool strict = true)
    {
        ArgumentNullException.ThrowIfNull(layer);
        ApplyToLayer(this, layer, prefix, strict);
    }

    public void SaveSafeTensors(string filePath) => SafeTensorsSerializer.Save(filePath, this);
    public byte[] ToSafeTensorsBytes() => SafeTensorsSerializer.ToBytes(this);

    public static StateDict LoadSafeTensors(string filePath) => SafeTensorsSerializer.Load(filePath);
    public static StateDict FromSafeTensorsBytes(ReadOnlySpan<byte> data) => SafeTensorsSerializer.FromBytes(data);

    private static void CollectLayer(StateDict sd, ILayer layer, string prefix)
    {
        switch (layer)
        {
            case Sequential seq:
                for (int i = 0; i < seq.Layers.Count; i++)
                {
                    CollectLayer(sd, seq.Layers[i], $"{prefix}{i}.");
                }
                break;

            case Linear lin:
                sd.Set($"{prefix}weight", lin.Weight);
                sd.Set($"{prefix}bias", lin.Bias);
                break;

            case LoraLinear lora:
                sd.Set($"{prefix}base_weight", lora.BaseWeight);
                if (lora.BaseBias != null) sd.Set($"{prefix}base_bias", lora.BaseBias);
                sd.Set($"{prefix}adapter_a", lora.AdapterA);
                sd.Set($"{prefix}adapter_b", lora.AdapterB);
                break;

            case LayerNorm ln:
                sd.Set($"{prefix}weight", ln.Gamma);
                sd.Set($"{prefix}bias", ln.Beta);
                break;

            case Conv1D c1:
                sd.Set($"{prefix}weight", c1.Weight);
                if (c1.Bias != null) sd.Set($"{prefix}bias", c1.Bias);
                break;

            case Conv2D c2:
                sd.Set($"{prefix}weight", c2.Weight);
                if (c2.Bias != null) sd.Set($"{prefix}bias", c2.Bias);
                break;

            case DepthwiseConv2D dw:
                sd.Set($"{prefix}weight", dw.Weight);
                if (dw.Bias != null) sd.Set($"{prefix}bias", dw.Bias);
                break;

            case ConvTranspose2D ct:
                sd.Set($"{prefix}weight", ct.Weight);
                if (ct.Bias != null) sd.Set($"{prefix}bias", ct.Bias);
                break;

            case BatchNorm1D bn1:
                if (bn1.Weight != null) sd.Set($"{prefix}weight", bn1.Weight);
                if (bn1.Bias != null) sd.Set($"{prefix}bias", bn1.Bias);
                if (bn1.RunningMean != null) sd.Set($"{prefix}running_mean", bn1.RunningMean);
                if (bn1.RunningVar != null) sd.Set($"{prefix}running_var", bn1.RunningVar);
                break;

            case BatchNorm2D bn2:
                if (bn2.Weight != null) sd.Set($"{prefix}weight", bn2.Weight);
                if (bn2.Bias != null) sd.Set($"{prefix}bias", bn2.Bias);
                if (bn2.RunningMean != null) sd.Set($"{prefix}running_mean", bn2.RunningMean);
                if (bn2.RunningVar != null) sd.Set($"{prefix}running_var", bn2.RunningVar);
                break;

            case GroupNorm gn:
                if (gn.Weight != null) sd.Set($"{prefix}weight", gn.Weight);
                if (gn.Bias != null) sd.Set($"{prefix}bias", gn.Bias);
                break;

            case Embedding emb:
                sd.Set($"{prefix}weight", emb.Weight);
                break;

            case MultiHeadAttention mha:
                sd.Set($"{prefix}w_query", mha.WQuery);
                sd.Set($"{prefix}w_key", mha.WKey);
                sd.Set($"{prefix}w_value", mha.WValue);
                sd.Set($"{prefix}w_out", mha.WOut);
                if (mha.BQuery != null) sd.Set($"{prefix}b_query", mha.BQuery);
                if (mha.BKey != null) sd.Set($"{prefix}b_key", mha.BKey);
                if (mha.BValue != null) sd.Set($"{prefix}b_value", mha.BValue);
                if (mha.BOut != null) sd.Set($"{prefix}b_out", mha.BOut);
                break;

            case LSTM lstm:
                for (int l = 0; l < lstm.NumLayers; l++)
                {
                    sd.Set($"{prefix}weight_ih_l{l}", lstm.WeightIh[l]);
                    sd.Set($"{prefix}weight_hh_l{l}", lstm.WeightHh[l]);
                    if (lstm.BiasIh[l] != null) sd.Set($"{prefix}bias_ih_l{l}", lstm.BiasIh[l]!);
                    if (lstm.BiasHh[l] != null) sd.Set($"{prefix}bias_hh_l{l}", lstm.BiasHh[l]!);
                }
                break;

            case GRU gru:
                for (int l = 0; l < gru.NumLayers; l++)
                {
                    sd.Set($"{prefix}weight_ih_l{l}", gru.WeightIh[l]);
                    sd.Set($"{prefix}weight_hh_l{l}", gru.WeightHh[l]);
                    if (gru.BiasIh[l] != null) sd.Set($"{prefix}bias_ih_l{l}", gru.BiasIh[l]!);
                    if (gru.BiasHh[l] != null) sd.Set($"{prefix}bias_hh_l{l}", gru.BiasHh[l]!);
                }
                break;

            default:
                for (int i = 0; i < layer.Parameters.Count; i++)
                {
                    sd.Set($"{prefix}param_{i}", layer.Parameters[i]);
                }
                break;
        }
    }

    private static void ApplyToLayer(StateDict sd, ILayer layer, string prefix, bool strict)
    {
        switch (layer)
        {
            case Sequential seq:
                for (int i = 0; i < seq.Layers.Count; i++)
                {
                    ApplyToLayer(sd, seq.Layers[i], $"{prefix}{i}.", strict);
                }
                break;

            case Linear lin:
                CopyIfPresent(sd, $"{prefix}weight", lin.Weight, strict);
                CopyIfPresent(sd, $"{prefix}bias", lin.Bias, strict);
                break;

            case LoraLinear lora:
                CopyIfPresent(sd, $"{prefix}base_weight", lora.BaseWeight, strict);
                if (lora.BaseBias != null) CopyIfPresent(sd, $"{prefix}base_bias", lora.BaseBias, strict);
                CopyIfPresent(sd, $"{prefix}adapter_a", lora.AdapterA, strict);
                CopyIfPresent(sd, $"{prefix}adapter_b", lora.AdapterB, strict);
                break;

            case LayerNorm ln:
                CopyIfPresent(sd, $"{prefix}weight", ln.Gamma, strict);
                CopyIfPresent(sd, $"{prefix}bias", ln.Beta, strict);
                break;

            case Conv1D c1:
                CopyIfPresent(sd, $"{prefix}weight", c1.Weight, strict);
                if (c1.Bias != null) CopyIfPresent(sd, $"{prefix}bias", c1.Bias, strict);
                break;

            case Conv2D c2:
                CopyIfPresent(sd, $"{prefix}weight", c2.Weight, strict);
                if (c2.Bias != null) CopyIfPresent(sd, $"{prefix}bias", c2.Bias, strict);
                break;

            case DepthwiseConv2D dw:
                CopyIfPresent(sd, $"{prefix}weight", dw.Weight, strict);
                if (dw.Bias != null) CopyIfPresent(sd, $"{prefix}bias", dw.Bias, strict);
                break;

            case ConvTranspose2D ct:
                CopyIfPresent(sd, $"{prefix}weight", ct.Weight, strict);
                if (ct.Bias != null) CopyIfPresent(sd, $"{prefix}bias", ct.Bias, strict);
                break;

            case BatchNorm1D bn1:
                if (bn1.Weight != null) CopyIfPresent(sd, $"{prefix}weight", bn1.Weight, strict);
                if (bn1.Bias != null) CopyIfPresent(sd, $"{prefix}bias", bn1.Bias, strict);
                if (bn1.RunningMean != null) CopyIfPresent(sd, $"{prefix}running_mean", bn1.RunningMean, strict);
                if (bn1.RunningVar != null) CopyIfPresent(sd, $"{prefix}running_var", bn1.RunningVar, strict);
                break;

            case BatchNorm2D bn2:
                if (bn2.Weight != null) CopyIfPresent(sd, $"{prefix}weight", bn2.Weight, strict);
                if (bn2.Bias != null) CopyIfPresent(sd, $"{prefix}bias", bn2.Bias, strict);
                if (bn2.RunningMean != null) CopyIfPresent(sd, $"{prefix}running_mean", bn2.RunningMean, strict);
                if (bn2.RunningVar != null) CopyIfPresent(sd, $"{prefix}running_var", bn2.RunningVar, strict);
                break;

            case GroupNorm gn:
                if (gn.Weight != null) CopyIfPresent(sd, $"{prefix}weight", gn.Weight, strict);
                if (gn.Bias != null) CopyIfPresent(sd, $"{prefix}bias", gn.Bias, strict);
                break;

            case Embedding emb:
                CopyIfPresent(sd, $"{prefix}weight", emb.Weight, strict);
                break;

            case MultiHeadAttention mha:
                CopyIfPresent(sd, $"{prefix}w_query", mha.WQuery, strict);
                CopyIfPresent(sd, $"{prefix}w_key", mha.WKey, strict);
                CopyIfPresent(sd, $"{prefix}w_value", mha.WValue, strict);
                CopyIfPresent(sd, $"{prefix}w_out", mha.WOut, strict);
                if (mha.BQuery != null) CopyIfPresent(sd, $"{prefix}b_query", mha.BQuery, strict);
                if (mha.BKey != null) CopyIfPresent(sd, $"{prefix}b_key", mha.BKey, strict);
                if (mha.BValue != null) CopyIfPresent(sd, $"{prefix}b_value", mha.BValue, strict);
                if (mha.BOut != null) CopyIfPresent(sd, $"{prefix}b_out", mha.BOut, strict);
                break;

            case LSTM lstm:
                for (int l = 0; l < lstm.NumLayers; l++)
                {
                    CopyIfPresent(sd, $"{prefix}weight_ih_l{l}", lstm.WeightIh[l], strict);
                    CopyIfPresent(sd, $"{prefix}weight_hh_l{l}", lstm.WeightHh[l], strict);
                    if (lstm.BiasIh[l] != null) CopyIfPresent(sd, $"{prefix}bias_ih_l{l}", lstm.BiasIh[l]!, strict);
                    if (lstm.BiasHh[l] != null) CopyIfPresent(sd, $"{prefix}bias_hh_l{l}", lstm.BiasHh[l]!, strict);
                }
                break;

            case GRU gru:
                for (int l = 0; l < gru.NumLayers; l++)
                {
                    CopyIfPresent(sd, $"{prefix}weight_ih_l{l}", gru.WeightIh[l], strict);
                    CopyIfPresent(sd, $"{prefix}weight_hh_l{l}", gru.WeightHh[l], strict);
                    if (gru.BiasIh[l] != null) CopyIfPresent(sd, $"{prefix}bias_ih_l{l}", gru.BiasIh[l]!, strict);
                    if (gru.BiasHh[l] != null) CopyIfPresent(sd, $"{prefix}bias_hh_l{l}", gru.BiasHh[l]!, strict);
                }
                break;

            default:
                for (int i = 0; i < layer.Parameters.Count; i++)
                {
                    CopyIfPresent(sd, $"{prefix}param_{i}", layer.Parameters[i], strict);
                }
                break;
        }
    }

    private static void CopyIfPresent(StateDict sd, string key, Tensor<float> target, bool strict)
    {
        if (!sd.TryGetValue(key, out var entry))
        {
            if (strict)
                throw new KeyNotFoundException($"Missing key '{key}' in StateDict.");
            return;
        }

        if (!entry.Shape.Equals(target.Shape))
            throw new InvalidOperationException($"Shape mismatch for '{key}': StateDict has {entry.Shape}, model expects {target.Shape}.");

        using var loaded = entry.ToFloat32Tensor();
        Tensor<float>.CopyElements(loaded, target);
    }
}
