using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Serialization;
using Xunit;

namespace Glacier.Tensor.Tests;

public class SerializationTests
{
    [Fact]
    public void SafeTensors_RoundTrip_MultiDType_And_Metadata()
    {
        var sd = new StateDict();
        sd.SetMetadata("format", "glacier");
        sd.SetMetadata("version", "1.3.0");

        using var f32 = Tensor<float>.FromArray([1.25f, -2.5f, 3.75f, 0.5f], 2, 2);
        using var f16 = f32.ToHalf();
        using var bf16 = f32.ToBFloat16();
        using var i32 = Tensor<int>.FromArray([10, 20, 30], 3);
        using var i64 = Tensor<long>.FromArray([10000000000L, -42L], 2);

        sd.Set("w_f32", f32);
        sd.Set("w_f16", f16);
        sd.Set("w_bf16", bf16);
        sd.Set("idx_i32", i32);
        sd.Set("idx_i64", i64);

        string tempPath = Path.Combine(Path.GetTempPath(), $"glacier_test_{Guid.NewGuid():N}.safetensors");
        try
        {
            sd.SaveSafeTensors(tempPath);
            byte[] rawFile = File.ReadAllBytes(tempPath);

            // Verify 8-byte header alignment
            ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(rawFile.AsSpan(0, 8));
            Assert.Equal(0UL, headerLen % 8UL);

            var loaded = StateDict.LoadSafeTensors(tempPath);
            Assert.Equal("glacier", loaded.Metadata["format"]);
            Assert.Equal("1.3.0", loaded.Metadata["version"]);

            using var lF32 = loaded.GetTensor<float>("w_f32");
            using var lF16 = loaded.GetTensor<Half>("w_f16");
            using var lBf16 = loaded.GetTensor<BFloat16>("w_bf16");
            using var lI32 = loaded.GetTensor<int>("idx_i32");
            using var lI64 = loaded.GetTensor<long>("idx_i64");

            Assert.Equal(f32.ToArray(), lF32.ToArray());
            Assert.Equal(f16.ToArray(), lF16.ToArray());
            Assert.Equal(bf16.ToArray(), lBf16.ToArray());
            Assert.Equal(i32.ToArray(), lI32.ToArray());
            Assert.Equal(i64.ToArray(), lI64.ToArray());
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public void SafeTensors_CorruptOrTruncated_ThrowsInvalidData()
    {
        Assert.Throws<InvalidDataException>(() => SafeTensorsSerializer.FromBytes([1, 2, 3]));

        var sd = new StateDict();
        using var t = Tensor<float>.FromArray([1f, 2f], 2);
        sd.Set("x", t);
        byte[] valid = sd.ToSafeTensorsBytes();

        // Truncate payload
        Assert.Throws<InvalidDataException>(() => SafeTensorsSerializer.FromBytes(valid.AsSpan(0, valid.Length - 2)));
    }

    [Fact]
    public void StateDict_SaveAndLoadInto_FullModel_PreservesExactOutputs()
    {
        using var modelA = new Sequential(
            new Conv2D(2, 4, kernelSize: 3, padding: 1, seed: 10),
            new BatchNorm2D(4),
            new GroupNorm(2, 4),
            new MaxPool2D(2)
        );
        using var modelB = new Sequential(
            new Conv2D(2, 4, kernelSize: 3, padding: 1, seed: 99),
            new BatchNorm2D(4),
            new GroupNorm(2, 4),
            new MaxPool2D(2)
        );

        using var x = TensorFloatExtensions.RandomUniform([2, 2, 4, 4], -1f, 1f, seed: 7);
        // Warmup BatchNorm running stats in modelA, then switch both to eval
        using (var _ = modelA.Forward(x)) { }
        ((BatchNorm2D)modelA.Layers[1]).Training = false;
        ((BatchNorm2D)modelB.Layers[1]).Training = false;

        byte[] bytes = StateDict.FromLayer(modelA).ToSafeTensorsBytes();
        var loaded = StateDict.FromSafeTensorsBytes(bytes);
        loaded.LoadInto(modelB, strict: true);

        using var outA = modelA.Forward(x);
        using var outB = modelB.Forward(x);
        var spanA = outA.AsSpan();
        var spanB = outB.AsSpan();
        for (int i = 0; i < spanA.Length; i++)
        {
            Assert.Equal(spanA[i], spanB[i], 6);
        }
    }

    [Fact]
    public void OnnxGraphExporter_ExportsValidProtobuf_ForVisionSequenceAndAttentionModels()
    {
        // 1. Vision CNN
        using var cnn = new Sequential(
            new Conv2D(3, 4, kernelSize: 3, padding: 1, seed: 1),
            new BatchNorm2D(4),
            new DepthwiseConv2D(4, kernelSize: 3, padding: 1, seed: 2),
            new GroupNorm(2, 4),
            new MaxPool2D(2),
            new ConvTranspose2D(4, 2, kernelSize: 2, stride: 2, seed: 3)
        );

        byte[] cnnOnnx = OnnxGraphExporter.ExportToBytes(cnn, [1, 3, 8, 8], "vision_net");
        var cnnModel = ParseOnnxModelSummary(cnnOnnx);
        Assert.Equal(8L, cnnModel.IrVersion);
        Assert.Equal(18L, cnnModel.OpsetVersion);
        Assert.Equal("Glacier.Tensor", cnnModel.ProducerName);
        Assert.Equal(["Conv", "BatchNormalization", "Conv", "GroupNormalization", "MaxPool", "ConvTranspose"], cnnModel.OpTypes);
        Assert.Equal([1, 2, 8, 8], cnnModel.OutputShape);

        // 2. Transformer MHA + LayerNorm + Linear
        using var tx = new Sequential(
            new MultiHeadAttention(embedDim: 8, numHeads: 2, seed: 4),
            new LayerNorm(8),
            new Linear(8, 4, seed: 5)
        );
        byte[] txOnnx = OnnxGraphExporter.ExportToBytes(tx, [2, 5, 8], "transformer_block");
        var txModel = ParseOnnxModelSummary(txOnnx);
        Assert.Contains("Softmax", txModel.OpTypes);
        Assert.Contains("LayerNormalization", txModel.OpTypes);
        Assert.Contains("MatMul", txModel.OpTypes);
        Assert.Equal([2, 5, 4], txModel.OutputShape);

        // 3. Recurrent LSTM + GRU + Embedding
        using var lstm = new LSTM(inputSize: 6, hiddenSize: 4, numLayers: 2, batchFirst: true, seed: 6);
        byte[] lstmOnnx = OnnxGraphExporter.ExportToBytes(lstm, [2, 3, 6], "lstm_net");
        var lstmModel = ParseOnnxModelSummary(lstmOnnx);
        Assert.Contains("LSTM", lstmModel.OpTypes);
        Assert.Equal([2, 3, 4], lstmModel.OutputShape);

        using var gru = new GRU(inputSize: 6, hiddenSize: 4, numLayers: 1, batchFirst: false, seed: 7);
        byte[] gruOnnx = OnnxGraphExporter.ExportToBytes(gru, [3, 2, 6], "gru_net");
        var gruModel = ParseOnnxModelSummary(gruOnnx);
        Assert.Contains("GRU", gruModel.OpTypes);
        Assert.Equal([3, 2, 4], gruModel.OutputShape);

        using var emb = new Embedding(16, 8, seed: 8);
        string onnxPath = Path.Combine(Path.GetTempPath(), $"glacier_emb_{Guid.NewGuid():N}.onnx");
        try
        {
            OnnxGraphExporter.Export(emb, [2, 4], onnxPath, "emb_net", OnnxTensorDataType.Int64);
            var embModel = ParseOnnxModelSummary(File.ReadAllBytes(onnxPath));
            Assert.Equal(["Gather"], embModel.OpTypes);
            Assert.Equal([2, 4, 8], embModel.OutputShape);
        }
        finally
        {
            if (File.Exists(onnxPath)) File.Delete(onnxPath);
        }
    }

    private sealed class OnnxSummary
    {
        public long IrVersion;
        public long OpsetVersion;
        public string ProducerName = string.Empty;
        public List<string> OpTypes = new();
        public List<long> OutputShape = new();
    }

    private static OnnxSummary ParseOnnxModelSummary(ReadOnlySpan<byte> data)
    {
        var summary = new OnnxSummary();
        int pos = 0;
        while (pos < data.Length)
        {
            var (field, wire) = ReadTag(data, ref pos);
            switch (field)
            {
                case 1 when wire == 0:
                    summary.IrVersion = (long)ReadVarint(data, ref pos);
                    break;
                case 2 when wire == 2:
                    summary.ProducerName = ReadString(data, ref pos);
                    break;
                case 7 when wire == 2:
                    var graphSpan = ReadBytes(data, ref pos);
                    ParseGraph(graphSpan, summary);
                    break;
                case 8 when wire == 2:
                    var opsetSpan = ReadBytes(data, ref pos);
                    summary.OpsetVersion = ParseOpsetVersion(opsetSpan);
                    break;
                default:
                    SkipField(data, wire, ref pos);
                    break;
            }
        }
        return summary;
    }

    private static long ParseOpsetVersion(ReadOnlySpan<byte> data)
    {
        int pos = 0;
        long ver = 0;
        while (pos < data.Length)
        {
            var (field, wire) = ReadTag(data, ref pos);
            if (field == 2 && wire == 0) ver = (long)ReadVarint(data, ref pos);
            else SkipField(data, wire, ref pos);
        }
        return ver;
    }

    private static void ParseGraph(ReadOnlySpan<byte> data, OnnxSummary summary)
    {
        int pos = 0;
        while (pos < data.Length)
        {
            var (field, wire) = ReadTag(data, ref pos);
            if (field == 1 && wire == 2)
            {
                summary.OpTypes.Add(ParseNodeOpType(ReadBytes(data, ref pos)));
            }
            else if (field == 12 && wire == 2)
            {
                summary.OutputShape = ParseValueInfoShape(ReadBytes(data, ref pos));
            }
            else
            {
                SkipField(data, wire, ref pos);
            }
        }
    }

    private static string ParseNodeOpType(ReadOnlySpan<byte> data)
    {
        int pos = 0;
        while (pos < data.Length)
        {
            var (field, wire) = ReadTag(data, ref pos);
            if (field == 4 && wire == 2) return ReadString(data, ref pos);
            SkipField(data, wire, ref pos);
        }
        return string.Empty;
    }

    private static List<long> ParseValueInfoShape(ReadOnlySpan<byte> data)
    {
        var dims = new List<long>();
        int pos = 0;
        while (pos < data.Length)
        {
            var (field, wire) = ReadTag(data, ref pos);
            if (field == 2 && wire == 2)
            {
                var typeSpan = ReadBytes(data, ref pos);
                int tPos = 0;
                while (tPos < typeSpan.Length)
                {
                    var (tf, tw) = ReadTag(typeSpan, ref tPos);
                    if (tf == 1 && tw == 2)
                    {
                        var ttSpan = ReadBytes(typeSpan, ref tPos);
                        int ttPos = 0;
                        while (ttPos < ttSpan.Length)
                        {
                            var (ttf, ttw) = ReadTag(ttSpan, ref ttPos);
                            if (ttf == 2 && ttw == 2)
                            {
                                var sSpan = ReadBytes(ttSpan, ref ttPos);
                                int sPos = 0;
                                while (sPos < sSpan.Length)
                                {
                                    var (sf, sw) = ReadTag(sSpan, ref sPos);
                                    if (sf == 1 && sw == 2)
                                    {
                                        var dSpan = ReadBytes(sSpan, ref sPos);
                                        int dPos = 0;
                                        while (dPos < dSpan.Length)
                                        {
                                            var (df, dw) = ReadTag(dSpan, ref dPos);
                                            if (df == 1 && dw == 0) dims.Add((long)ReadVarint(dSpan, ref dPos));
                                            else SkipField(dSpan, dw, ref dPos);
                                        }
                                    }
                                    else SkipField(sSpan, sw, ref sPos);
                                }
                            }
                            else SkipField(ttSpan, ttw, ref ttPos);
                        }
                    }
                    else SkipField(typeSpan, tw, ref tPos);
                }
            }
            else SkipField(data, wire, ref pos);
        }
        return dims;
    }

    private static (int Field, int Wire) ReadTag(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong tag = ReadVarint(data, ref pos);
        return ((int)(tag >> 3), (int)(tag & 0x7));
    }

    private static ulong ReadVarint(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong res = 0;
        int shift = 0;
        while (true)
        {
            byte b = data[pos++];
            res |= (ulong)(b & 0x7F) << shift;
            if ((b & 0x80) == 0) return res;
            shift += 7;
        }
    }

    private static ReadOnlySpan<byte> ReadBytes(ReadOnlySpan<byte> data, ref int pos)
    {
        int len = (int)ReadVarint(data, ref pos);
        var slice = data.Slice(pos, len);
        pos += len;
        return slice;
    }

    private static string ReadString(ReadOnlySpan<byte> data, ref int pos)
        => Encoding.UTF8.GetString(ReadBytes(data, ref pos));

    private static void SkipField(ReadOnlySpan<byte> data, int wire, ref int pos)
    {
        switch (wire)
        {
            case 0: ReadVarint(data, ref pos); break;
            case 1: pos += 8; break;
            case 2: _ = ReadBytes(data, ref pos); break;
            case 5: pos += 4; break;
            default: throw new InvalidDataException($"Unsupported wire type {wire}");
        }
    }
}
