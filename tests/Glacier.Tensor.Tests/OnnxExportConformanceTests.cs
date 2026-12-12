using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Serialization;
using Xunit;

namespace Glacier.Tensor.Tests;

public class OnnxExportConformanceTests
{
    [Fact]
    public void ExportModels_ForOnnxRuntimeConformance_SucceedsAndWritesArtifacts()
    {
        string exportRoot = ResolveFixturesExportDir();
        Directory.CreateDirectory(exportRoot);

        // 1. Linear + GELU MLP
        using (var mlp = new Sequential(
            new Linear(6, 12, seed: 101),
            new GELU(),
            new Linear(12, 4, seed: 102)))
        {
            ExportCase(exportRoot, "mlp_linear_gelu", mlp, [2, 6], seed: 1234);
        }

        // 2. Conv2D + BatchNorm2D (eval after warmup) + ReLU + MaxPool2D
        using (var bn = new BatchNorm2D(6, eps: 1e-5f, momentum: 0.1f))
        using (var warmupIn = TensorFloatExtensions.RandomUniform([2, 3, 8, 8], -1f, 1f, seed: 77))
        using (var cnn = new Sequential(
            new Conv2D(3, 6, kernelSize: 3, stride: 1, padding: 1, seed: 201),
            bn,
            new ReLU(),
            new MaxPool2D(kernelSize: 2, stride: 2)))
        {
            using (var _ = cnn.Forward(warmupIn)) { }
            bn.Training = false;
            ExportCase(exportRoot, "cnn_conv_bn_relu_pool", cnn, [2, 3, 8, 8], seed: 1234);
        }

        // 3. MultiHeadAttention
        using (var mha = new MultiHeadAttention(embedDim: 8, numHeads: 2, bias: true, isCausal: false, seed: 301))
        {
            ExportCase(exportRoot, "mha", mha, [2, 4, 8], seed: 1234);
        }

        // 4. MultiHeadAttention (causal)
        using (var mhaCausal = new MultiHeadAttention(embedDim: 8, numHeads: 2, bias: true, isCausal: true, seed: 302))
        {
            ExportCase(exportRoot, "mha_causal", mhaCausal, [2, 4, 8], seed: 1234);
        }

        // 5. LSTM (1-layer, batchFirst=true)
        using (var lstm = new LSTM(inputSize: 5, hiddenSize: 4, numLayers: 1, bias: true, batchFirst: true, seed: 401))
        {
            ExportCase(exportRoot, "lstm", lstm, [2, 3, 5], seed: 1234);
        }

        // 6. GRU (1-layer, batchFirst=true) + LayerNorm
        using (var gruNet = new Sequential(
            new GRU(inputSize: 5, hiddenSize: 4, numLayers: 1, bias: true, batchFirst: true, seed: 501),
            new LayerNorm(4)))
        {
            ExportCase(exportRoot, "gru_layernorm", gruNet, [2, 3, 5], seed: 1234);
        }
    }

    private static void ExportCase(string exportRoot, string caseName, ILayer model, int[] inputShape, int seed)
    {
        string caseDir = Path.Combine(exportRoot, caseName);
        Directory.CreateDirectory(caseDir);

        using var input = TensorFloatExtensions.RandomNormal(inputShape, mean: 0f, std: 1f, seed: seed);
        using var output = model.Forward(input);
        using var outContig = (output.IsContiguous && output.ElementOffset == 0) ? null : output.Contiguous();
        var outSrc = outContig ?? output;

        string onnxPath = Path.Combine(caseDir, "model.onnx");
        OnnxGraphExporter.Export(model, inputShape, onnxPath, modelName: caseName);
        Assert.True(File.Exists(onnxPath));
        Assert.True(new FileInfo(onnxPath).Length > 0);

        File.WriteAllBytes(Path.Combine(caseDir, "input.bin"), MemoryMarshal.AsBytes(input.AsSpan()).ToArray());
        File.WriteAllBytes(Path.Combine(caseDir, "expected_output.bin"), MemoryMarshal.AsBytes(outSrc.AsSpan()).ToArray());

        string manifestPath = Path.Combine(caseDir, "manifest.json");
        using var fs = new FileStream(manifestPath, FileMode.Create, FileAccess.Write, FileShare.None);
        using var writer = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });
        writer.WriteStartObject();
        writer.WriteString("model_name", caseName);
        writer.WriteString("dtype", "float32");
        writer.WriteString("input_name", "input");
        writer.WriteStartArray("input_shape");
        foreach (int d in inputShape) writer.WriteNumberValue(d);
        writer.WriteEndArray();
        writer.WriteStartArray("output_shape");
        for (int i = 0; i < outSrc.Shape.Rank; i++) writer.WriteNumberValue(outSrc.Shape[i]);
        writer.WriteEndArray();
        writer.WriteNumber("seed", seed);
        writer.WriteEndObject();
    }

    private static string ResolveFixturesExportDir()
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir))
        {
            string candidate = Path.Combine(dir, "tests", "Glacier.Tensor.Tests", "Fixtures");
            if (Directory.Exists(candidate) || File.Exists(Path.Combine(dir, "Glacier.Tensor.slnx")))
            {
                return Path.Combine(dir, "tests", "Glacier.Tensor.Tests", "Fixtures", "export");
            }
            string nestedCandidate = Path.Combine(dir, "Glacier.Tensor", "tests", "Glacier.Tensor.Tests");
            if (Directory.Exists(nestedCandidate))
            {
                return Path.Combine(nestedCandidate, "Fixtures", "export");
            }
            dir = Path.GetDirectoryName(dir);
        }
        return Path.Combine(AppContext.BaseDirectory, "Fixtures", "export");
    }
}
