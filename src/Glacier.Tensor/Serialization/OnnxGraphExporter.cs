using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

namespace Glacier.Tensor.Serialization;

/// <summary>
/// ONNX TensorProto.DataType wire constants.
/// </summary>
public enum OnnxTensorDataType
{
    Float = 1,
    UInt8 = 2,
    Int8 = 3,
    Int32 = 6,
    Int64 = 7,
    Bool = 9,
    Float16 = 10,
    Double = 11,
    BFloat16 = 16
}

/// <summary>
/// Pure C# Native AOT-compatible binary ONNX Protobuf graph exporter for <see cref="Glacier.Tensor"/> layers and models.
/// Emits valid ONNX IR v8 / Opset 18 <c>.onnx</c> files without external protobuf dependencies.
/// </summary>
public static class OnnxGraphExporter
{
    private const long IrVersion = 8;
    private const long DefaultOpsetVersion = 18;

    public static void Export(
        ILayer model,
        ReadOnlySpan<int> inputShape,
        string filePath,
        string modelName = "glacier_model",
        OnnxTensorDataType inputDataType = OnnxTensorDataType.Float,
        long opsetVersion = DefaultOpsetVersion)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        byte[] bytes = ExportToBytes(model, inputShape, modelName, inputDataType, opsetVersion);
        File.WriteAllBytes(filePath, bytes);
    }

    public static byte[] ExportToBytes(
        ILayer model,
        ReadOnlySpan<int> inputShape,
        string modelName = "glacier_model",
        OnnxTensorDataType inputDataType = OnnxTensorDataType.Float,
        long opsetVersion = DefaultOpsetVersion)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (inputShape.Length == 0 || inputShape.Length > 8)
            throw new ArgumentException("Input shape rank must be in [1, 8].", nameof(inputShape));

        var builder = new OnnxGraphBuilder(modelName);
        var inShape = new Shape8(inputShape);
        string inputName = "input";
        builder.AddGraphInput(inputName, inShape, inputDataType);

        var (outName, outShape, outType) = builder.EmitLayer(model, inputName, inShape, inputDataType, "l0");
        builder.AddGraphOutput(outName, outShape, outType);

        return builder.BuildModelBytes(opsetVersion);
    }

    private sealed class OnnxGraphBuilder
    {
        private readonly string _graphName;
        private readonly List<(string Name, Shape8 Shape, OnnxTensorDataType Type)> _inputs = new();
        private readonly List<(string Name, Shape8 Shape, OnnxTensorDataType Type)> _outputs = new();
        private readonly List<byte[]> _initializers = new();
        private readonly List<byte[]> _nodes = new();
        private int _counter;

        public OnnxGraphBuilder(string graphName)
        {
            _graphName = string.IsNullOrWhiteSpace(graphName) ? "glacier_graph" : graphName;
        }

        private string NextTensor(string hint) => $"{hint}_{_counter++}";

        public void AddGraphInput(string name, Shape8 shape, OnnxTensorDataType type)
            => _inputs.Add((name, shape, type));

        public void AddGraphOutput(string name, Shape8 shape, OnnxTensorDataType type)
            => _outputs.Add((name, shape, type));

        public (string OutName, Shape8 OutShape, OnnxTensorDataType OutType) EmitLayer(
            ILayer layer,
            string inputName,
            Shape8 inputShape,
            OnnxTensorDataType inputType,
            string prefix)
        {
            switch (layer)
            {
                case Sequential seq:
                {
                    if (seq.Layers.Count == 0)
                        return (inputName, inputShape, inputType);

                    string curName = inputName;
                    Shape8 curShape = inputShape;
                    OnnxTensorDataType curType = inputType;
                    for (int i = 0; i < seq.Layers.Count; i++)
                    {
                        (curName, curShape, curType) = EmitLayer(seq.Layers[i], curName, curShape, curType, $"{prefix}_{i}");
                    }
                    return (curName, curShape, curType);
                }

                case Linear lin:
                    return EmitLinear(lin.Weight, lin.Bias, inputName, inputShape, prefix);

                case LoraLinear lora:
                    return EmitLoraLinear(lora, inputName, inputShape, prefix);

                case LayerNorm ln:
                    return EmitLayerNorm(ln, inputName, inputShape, prefix);

                case Conv1D c1:
                    return EmitConv1D(c1, inputName, inputShape, prefix);

                case Conv2D c2:
                    return EmitConv2D(c2, inputName, inputShape, prefix);

                case DepthwiseConv2D dw:
                    return EmitDepthwiseConv2D(dw, inputName, inputShape, prefix);

                case ConvTranspose2D ct:
                    return EmitConvTranspose2D(ct, inputName, inputShape, prefix);

                case MaxPool2D mp:
                    return EmitMaxPool2D(mp, inputName, inputShape, prefix);

                case AvgPool2D ap:
                    return EmitAvgPool2D(ap, inputName, inputShape, prefix);

                case BatchNorm1D bn1:
                    return EmitBatchNorm(bn1.Weight, bn1.Bias, bn1.RunningMean, bn1.RunningVar, bn1.Eps, bn1.Momentum, bn1.NumFeatures, inputName, inputShape, prefix);

                case BatchNorm2D bn2:
                    return EmitBatchNorm(bn2.Weight, bn2.Bias, bn2.RunningMean, bn2.RunningVar, bn2.Eps, bn2.Momentum, bn2.NumFeatures, inputName, inputShape, prefix);

                case GroupNorm gn:
                    return EmitGroupNorm(gn, inputName, inputShape, prefix);

                case Embedding emb:
                    return EmitEmbedding(emb, inputName, inputShape, prefix);

                case MultiHeadAttention mha:
                    return EmitMultiHeadAttention(mha, inputName, inputShape, prefix);

                case LSTM lstm:
                    return EmitLstm(lstm, inputName, inputShape, prefix);

                case GRU gru:
                    return EmitGru(gru, inputName, inputShape, prefix);

                case ReLU:
                {
                    string outName = NextTensor($"{prefix}_relu");
                    AddNode("Relu", $"{prefix}_relu", new[] { inputName }, new[] { outName });
                    return (outName, inputShape, OnnxTensorDataType.Float);
                }

                case Sigmoid:
                {
                    string outName = NextTensor($"{prefix}_sigmoid");
                    AddNode("Sigmoid", $"{prefix}_sigmoid", new[] { inputName }, new[] { outName });
                    return (outName, inputShape, OnnxTensorDataType.Float);
                }

                case SiLU:
                {
                    string sigOut = NextTensor($"{prefix}_silu_sig");
                    string outName = NextTensor($"{prefix}_silu");
                    AddNode("Sigmoid", $"{prefix}_silu_sig", new[] { inputName }, new[] { sigOut });
                    AddNode("Mul", $"{prefix}_silu_mul", new[] { inputName, sigOut }, new[] { outName });
                    return (outName, inputShape, OnnxTensorDataType.Float);
                }

                case GELU:
                    return EmitGelu(inputName, inputShape, prefix);

                default:
                    throw new NotSupportedException($"Layer type '{layer.GetType().Name}' is not supported by OnnxGraphExporter.");
            }
        }

        private (string, Shape8, OnnxTensorDataType) EmitGelu(
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            using var cCoeff = Tensor<float>.FromArray([0.044715f], 1);
            using var cSqrt2Pi = Tensor<float>.FromArray([0.7978845608f], 1);
            using var cOne = Tensor<float>.FromArray([1.0f], 1);
            using var cHalf = Tensor<float>.FromArray([0.5f], 1);

            string coeffName = AddFloatInitializer($"{prefix}.gelu_coeff", cCoeff);
            string s2pName = AddFloatInitializer($"{prefix}.gelu_s2p", cSqrt2Pi);
            string oneName = AddFloatInitializer($"{prefix}.gelu_one", cOne);
            string halfName = AddFloatInitializer($"{prefix}.gelu_half", cHalf);

            string x2 = NextTensor($"{prefix}_x2");
            string x3 = NextTensor($"{prefix}_x3");
            string cx3 = NextTensor($"{prefix}_cx3");
            string inner = NextTensor($"{prefix}_inner");
            string u = NextTensor($"{prefix}_u");
            string th = NextTensor($"{prefix}_tanh");
            string onePlusT = NextTensor($"{prefix}_1pt");
            string halfX = NextTensor($"{prefix}_hx");
            string outName = NextTensor($"{prefix}_gelu");

            AddNode("Mul", $"{prefix}_x2", new[] { inputName, inputName }, new[] { x2 });
            AddNode("Mul", $"{prefix}_x3", new[] { x2, inputName }, new[] { x3 });
            AddNode("Mul", $"{prefix}_cx3", new[] { x3, coeffName }, new[] { cx3 });
            AddNode("Add", $"{prefix}_inner", new[] { inputName, cx3 }, new[] { inner });
            AddNode("Mul", $"{prefix}_u", new[] { inner, s2pName }, new[] { u });
            AddNode("Tanh", $"{prefix}_tanh", new[] { u }, new[] { th });
            AddNode("Add", $"{prefix}_1pt", new[] { oneName, th }, new[] { onePlusT });
            AddNode("Mul", $"{prefix}_hx", new[] { inputName, halfName }, new[] { halfX });
            AddNode("Mul", $"{prefix}_gelu", new[] { halfX, onePlusT }, new[] { outName });

            return (outName, inputShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitLinear(
            Tensor<float> weight,
            Tensor<float>? bias,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string wName = AddFloatInitializer($"{prefix}.weight", weight);
            string mmOut = NextTensor($"{prefix}_mm");
            Span<int> outDims = stackalloc int[inputShape.Rank];
            inputShape.CopyTo(outDims);
            outDims[inputShape.Rank - 1] = weight.Shape[1];
            var outShape = new Shape8(outDims);

            AddNode("MatMul", $"{prefix}_matmul", new[] { inputName, wName }, new[] { mmOut });

            if (bias != null)
            {
                string bName = AddFloatInitializer($"{prefix}.bias", bias);
                string addOut = NextTensor($"{prefix}_add");
                AddNode("Add", $"{prefix}_add", new[] { mmOut, bName }, new[] { addOut });
                return (addOut, outShape, OnnxTensorDataType.Float);
            }

            return (mmOut, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitLoraLinear(
            LoraLinear lora,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string w0Name = AddFloatInitializer($"{prefix}.base_weight", lora.BaseWeight);
            string aName = AddFloatInitializer($"{prefix}.adapter_a", lora.AdapterA);
            string bName = AddFloatInitializer($"{prefix}.adapter_b", lora.AdapterB);
            using var scaleTensor = Tensor<float>.FromArray([lora.Scaling], 1);
            string scaleName = AddFloatInitializer($"{prefix}.scaling", scaleTensor);

            Span<int> outDims = stackalloc int[inputShape.Rank];
            inputShape.CopyTo(outDims);
            outDims[inputShape.Rank - 1] = lora.OutFeatures;
            var outShape = new Shape8(outDims);

            string baseOut = NextTensor($"{prefix}_base");
            string xa = NextTensor($"{prefix}_xa");
            string scaled = NextTensor($"{prefix}_scaled");
            string delta = NextTensor($"{prefix}_delta");
            string sumOut = NextTensor($"{prefix}_sum");

            AddNode("MatMul", $"{prefix}_mm_base", new[] { inputName, w0Name }, new[] { baseOut });
            AddNode("MatMul", $"{prefix}_mm_a", new[] { inputName, aName }, new[] { xa });
            AddNode("Mul", $"{prefix}_mul_scale", new[] { xa, scaleName }, new[] { scaled });
            AddNode("MatMul", $"{prefix}_mm_b", new[] { scaled, bName }, new[] { delta });
            AddNode("Add", $"{prefix}_add", new[] { baseOut, delta }, new[] { sumOut });

            if (lora.BaseBias != null)
            {
                string biasName = AddFloatInitializer($"{prefix}.base_bias", lora.BaseBias);
                string finalOut = NextTensor($"{prefix}_bias_add");
                AddNode("Add", $"{prefix}_add_bias", new[] { sumOut, biasName }, new[] { finalOut });
                return (finalOut, outShape, OnnxTensorDataType.Float);
            }

            return (sumOut, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitLayerNorm(
            LayerNorm ln,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string gName = AddFloatInitializer($"{prefix}.gamma", ln.Gamma);
            string bName = AddFloatInitializer($"{prefix}.beta", ln.Beta);
            string outName = NextTensor($"{prefix}_ln");

            AddNode("LayerNormalization", $"{prefix}_ln",
                new[] { inputName, gName, bName },
                new[] { outName },
                AttrInt("axis", -1),
                AttrFloat("epsilon", 1e-5f));

            return (outName, inputShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitConv1D(
            Conv1D c1,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string wName = AddFloatInitializer($"{prefix}.weight", c1.Weight);
            var inputs = c1.Bias != null
                ? new[] { inputName, wName, AddFloatInitializer($"{prefix}.bias", c1.Bias) }
                : new[] { inputName, wName };
            string outName = NextTensor($"{prefix}_conv1d");

            int outLen = ConvKernels.ComputeConvOutDim(inputShape[2], c1.KernelSize, c1.Stride, c1.Padding, c1.Dilation);
            var outShape = new Shape8([inputShape[0], c1.OutChannels, outLen]);

            AddNode("Conv", $"{prefix}_conv1d", inputs, new[] { outName },
                AttrInts("kernel_shape", c1.KernelSize),
                AttrInts("strides", c1.Stride),
                AttrInts("pads", c1.Padding, c1.Padding),
                AttrInts("dilations", c1.Dilation),
                AttrInt("group", c1.Groups));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitConv2D(
            Conv2D c2,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string wName = AddFloatInitializer($"{prefix}.weight", c2.Weight);
            var inputs = c2.Bias != null
                ? new[] { inputName, wName, AddFloatInitializer($"{prefix}.bias", c2.Bias) }
                : new[] { inputName, wName };
            string outName = NextTensor($"{prefix}_conv2d");

            int outH = ConvKernels.ComputeConvOutDim(inputShape[2], c2.KernelH, c2.StrideH, c2.PaddingH, c2.DilationH);
            int outW = ConvKernels.ComputeConvOutDim(inputShape[3], c2.KernelW, c2.StrideW, c2.PaddingW, c2.DilationW);
            var outShape = new Shape8([inputShape[0], c2.OutChannels, outH, outW]);

            AddNode("Conv", $"{prefix}_conv2d", inputs, new[] { outName },
                AttrInts("kernel_shape", c2.KernelH, c2.KernelW),
                AttrInts("strides", c2.StrideH, c2.StrideW),
                AttrInts("pads", c2.PaddingH, c2.PaddingW, c2.PaddingH, c2.PaddingW),
                AttrInts("dilations", c2.DilationH, c2.DilationW),
                AttrInt("group", c2.Groups));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitDepthwiseConv2D(
            DepthwiseConv2D dw,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string wName = AddFloatInitializer($"{prefix}.weight", dw.Weight);
            var inputs = dw.Bias != null
                ? new[] { inputName, wName, AddFloatInitializer($"{prefix}.bias", dw.Bias) }
                : new[] { inputName, wName };
            string outName = NextTensor($"{prefix}_dwconv2d");

            int outH = ConvKernels.ComputeConvOutDim(inputShape[2], dw.KernelH, dw.StrideH, dw.PaddingH, dw.DilationH);
            int outW = ConvKernels.ComputeConvOutDim(inputShape[3], dw.KernelW, dw.StrideW, dw.PaddingW, dw.DilationW);
            var outShape = new Shape8([inputShape[0], dw.OutChannels, outH, outW]);

            AddNode("Conv", $"{prefix}_dwconv2d", inputs, new[] { outName },
                AttrInts("kernel_shape", dw.KernelH, dw.KernelW),
                AttrInts("strides", dw.StrideH, dw.StrideW),
                AttrInts("pads", dw.PaddingH, dw.PaddingW, dw.PaddingH, dw.PaddingW),
                AttrInts("dilations", dw.DilationH, dw.DilationW),
                AttrInt("group", dw.InChannels));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitConvTranspose2D(
            ConvTranspose2D ct,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string wName = AddFloatInitializer($"{prefix}.weight", ct.Weight);
            var inputs = ct.Bias != null
                ? new[] { inputName, wName, AddFloatInitializer($"{prefix}.bias", ct.Bias) }
                : new[] { inputName, wName };
            string outName = NextTensor($"{prefix}_convT2d");

            int outH = ConvKernels.ComputeConvTransposeOutDim(inputShape[2], ct.KernelH, ct.StrideH, ct.PaddingH, ct.OutputPaddingH, ct.DilationH);
            int outW = ConvKernels.ComputeConvTransposeOutDim(inputShape[3], ct.KernelW, ct.StrideW, ct.PaddingW, ct.OutputPaddingW, ct.DilationW);
            var outShape = new Shape8([inputShape[0], ct.OutChannels, outH, outW]);

            AddNode("ConvTranspose", $"{prefix}_convT2d", inputs, new[] { outName },
                AttrInts("kernel_shape", ct.KernelH, ct.KernelW),
                AttrInts("strides", ct.StrideH, ct.StrideW),
                AttrInts("pads", ct.PaddingH, ct.PaddingW, ct.PaddingH, ct.PaddingW),
                AttrInts("output_padding", ct.OutputPaddingH, ct.OutputPaddingW),
                AttrInts("dilations", ct.DilationH, ct.DilationW),
                AttrInt("group", ct.Groups));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitMaxPool2D(
            MaxPool2D mp,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string outName = NextTensor($"{prefix}_maxpool");
            int outH = ConvKernels.ComputeConvOutDim(inputShape[2], mp.KernelH, mp.StrideH, mp.PaddingH, mp.DilationH);
            int outW = ConvKernels.ComputeConvOutDim(inputShape[3], mp.KernelW, mp.StrideW, mp.PaddingW, mp.DilationW);
            var outShape = new Shape8([inputShape[0], inputShape[1], outH, outW]);

            AddNode("MaxPool", $"{prefix}_maxpool", new[] { inputName }, new[] { outName },
                AttrInts("kernel_shape", mp.KernelH, mp.KernelW),
                AttrInts("strides", mp.StrideH, mp.StrideW),
                AttrInts("pads", mp.PaddingH, mp.PaddingW, mp.PaddingH, mp.PaddingW),
                AttrInts("dilations", mp.DilationH, mp.DilationW));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitAvgPool2D(
            AvgPool2D ap,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string outName = NextTensor($"{prefix}_avgpool");
            int outH = ConvKernels.ComputeConvOutDim(inputShape[2], ap.KernelH, ap.StrideH, ap.PaddingH, 1);
            int outW = ConvKernels.ComputeConvOutDim(inputShape[3], ap.KernelW, ap.StrideW, ap.PaddingW, 1);
            var outShape = new Shape8([inputShape[0], inputShape[1], outH, outW]);

            AddNode("AveragePool", $"{prefix}_avgpool", new[] { inputName }, new[] { outName },
                AttrInts("kernel_shape", ap.KernelH, ap.KernelW),
                AttrInts("strides", ap.StrideH, ap.StrideW),
                AttrInts("pads", ap.PaddingH, ap.PaddingW, ap.PaddingH, ap.PaddingW),
                AttrInt("count_include_pad", ap.CountIncludePad ? 1 : 0));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitBatchNorm(
            Tensor<float>? weight,
            Tensor<float>? bias,
            Tensor<float>? runningMean,
            Tensor<float>? runningVar,
            float eps,
            float momentum,
            int numFeatures,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            using var fallbackOnes = weight == null ? TensorFloatExtensions.Ones(numFeatures) : null;
            using var fallbackZeros = bias == null ? Tensor<float>.Zeros(numFeatures) : null;
            using var fallbackMean = runningMean == null ? Tensor<float>.Zeros(numFeatures) : null;
            using var fallbackVar = runningVar == null ? TensorFloatExtensions.Ones(numFeatures) : null;

            string scaleName = AddFloatInitializer($"{prefix}.scale", weight ?? fallbackOnes!);
            string biasName = AddFloatInitializer($"{prefix}.bias", bias ?? fallbackZeros!);
            string meanName = AddFloatInitializer($"{prefix}.running_mean", runningMean ?? fallbackMean!);
            string varName = AddFloatInitializer($"{prefix}.running_var", runningVar ?? fallbackVar!);
            string outName = NextTensor($"{prefix}_bn");

            AddNode("BatchNormalization", $"{prefix}_bn",
                new[] { inputName, scaleName, biasName, meanName, varName },
                new[] { outName },
                AttrFloat("epsilon", eps),
                AttrFloat("momentum", 1.0f - momentum));

            return (outName, inputShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitGroupNorm(
            GroupNorm gn,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            using var fallbackOnes = gn.Weight == null ? TensorFloatExtensions.Ones(gn.NumChannels) : null;
            using var fallbackZeros = gn.Bias == null ? Tensor<float>.Zeros(gn.NumChannels) : null;

            string scaleName = AddFloatInitializer($"{prefix}.weight", gn.Weight ?? fallbackOnes!);
            string biasName = AddFloatInitializer($"{prefix}.bias", gn.Bias ?? fallbackZeros!);
            string outName = NextTensor($"{prefix}_gn");

            AddNode("GroupNormalization", $"{prefix}_gn",
                new[] { inputName, scaleName, biasName },
                new[] { outName },
                AttrInt("num_groups", gn.NumGroups),
                AttrFloat("epsilon", gn.Eps));

            return (outName, inputShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitEmbedding(
            Embedding emb,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            string wName = AddFloatInitializer($"{prefix}.weight", emb.Weight);
            string outName = NextTensor($"{prefix}_emb");

            Span<int> outDims = stackalloc int[inputShape.Rank + 1];
            inputShape.CopyTo(outDims);
            outDims[inputShape.Rank] = emb.EmbeddingDim;
            var outShape = new Shape8(outDims);

            AddNode("Gather", $"{prefix}_gather", new[] { wName, inputName }, new[] { outName },
                AttrInt("axis", 0));

            return (outName, outShape, OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitMultiHeadAttention(
            MultiHeadAttention mha,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            if (inputShape.Rank != 3)
                throw new ArgumentException($"ONNX MultiHeadAttention export expects 3D [B, S, E] input, got {inputShape}.");

            int batch = inputShape[0];
            int seqLen = inputShape[1];
            int embedDim = mha.EmbedDim;
            int numHeads = mha.NumHeads;
            int headDim = mha.HeadDim;

            var (qProj, _, _) = EmitLinear(mha.WQuery, mha.BQuery, inputName, inputShape, $"{prefix}.q");
            var (kProj, _, _) = EmitLinear(mha.WKey, mha.BKey, inputName, inputShape, $"{prefix}.k");
            var (vProj, _, _) = EmitLinear(mha.WValue, mha.BValue, inputName, inputShape, $"{prefix}.v");

            string shape4dName = AddInt64Initializer($"{prefix}.shape4d", new long[] { batch, seqLen, numHeads, headDim });
            string shape3dName = AddInt64Initializer($"{prefix}.shape3d", new long[] { batch, seqLen, embedDim });
            using var scaleT = Tensor<float>.FromArray([1.0f / MathF.Sqrt(headDim)], 1);
            string scaleName = AddFloatInitializer($"{prefix}.scale", scaleT);

            string q4 = NextTensor($"{prefix}_q4");
            string k4 = NextTensor($"{prefix}_k4");
            string v4 = NextTensor($"{prefix}_v4");
            AddNode("Reshape", $"{prefix}_q_reshape", new[] { qProj, shape4dName }, new[] { q4 });
            AddNode("Reshape", $"{prefix}_k_reshape", new[] { kProj, shape4dName }, new[] { k4 });
            AddNode("Reshape", $"{prefix}_v_reshape", new[] { vProj, shape4dName }, new[] { v4 });

            string qH = NextTensor($"{prefix}_qh");
            string kHT = NextTensor($"{prefix}_kht");
            string vH = NextTensor($"{prefix}_vh");
            AddNode("Transpose", $"{prefix}_q_tr", new[] { q4 }, new[] { qH }, AttrInts("perm", 0, 2, 1, 3));
            AddNode("Transpose", $"{prefix}_k_tr", new[] { k4 }, new[] { kHT }, AttrInts("perm", 0, 2, 3, 1));
            AddNode("Transpose", $"{prefix}_v_tr", new[] { v4 }, new[] { vH }, AttrInts("perm", 0, 2, 1, 3));

            string rawScores = NextTensor($"{prefix}_scores");
            string scaledScores = NextTensor($"{prefix}_scaled");
            string scoresForSoftmax = scaledScores;
            string probs = NextTensor($"{prefix}_probs");
            string ctx = NextTensor($"{prefix}_ctx");
            string ctxTr = NextTensor($"{prefix}_ctx_tr");
            string ctx3 = NextTensor($"{prefix}_ctx3");

            AddNode("MatMul", $"{prefix}_qk", new[] { qH, kHT }, new[] { rawScores });
            AddNode("Mul", $"{prefix}_scale_scores", new[] { rawScores, scaleName }, new[] { scaledScores });

            if (mha.IsCausal)
            {
                using var maskT = new Tensor<float>(1, 1, seqLen, seqLen);
                var maskSpan = maskT.AsSpan();
                for (int qi = 0; qi < seqLen; qi++)
                {
                    for (int ki = 0; ki < seqLen; ki++)
                    {
                        maskSpan[qi * seqLen + ki] = ki > qi ? -1e9f : 0.0f;
                    }
                }
                string maskName = AddFloatInitializer($"{prefix}.causal_mask", maskT);
                scoresForSoftmax = NextTensor($"{prefix}_masked");
                AddNode("Add", $"{prefix}_causal_add", new[] { scaledScores, maskName }, new[] { scoresForSoftmax });
            }

            AddNode("Softmax", $"{prefix}_softmax", new[] { scoresForSoftmax }, new[] { probs }, AttrInt("axis", -1));
            AddNode("MatMul", $"{prefix}_pv", new[] { probs, vH }, new[] { ctx });
            AddNode("Transpose", $"{prefix}_ctx_tr", new[] { ctx }, new[] { ctxTr }, AttrInts("perm", 0, 2, 1, 3));
            AddNode("Reshape", $"{prefix}_ctx_merge", new[] { ctxTr, shape3dName }, new[] { ctx3 });

            return EmitLinear(mha.WOut, mha.BOut, ctx3, inputShape, $"{prefix}.out");
        }

        private (string, Shape8, OnnxTensorDataType) EmitLstm(
            LSTM lstm,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            if (inputShape.Rank != 3)
                throw new ArgumentException($"ONNX LSTM export expects 3D input, got {inputShape}.");

            int batch = lstm.BatchFirst ? inputShape[0] : inputShape[1];
            int seqLen = lstm.BatchFirst ? inputShape[1] : inputShape[0];
            int hDim = lstm.HiddenSize;

            string cur = inputName;
            if (lstm.BatchFirst)
            {
                string tr = NextTensor($"{prefix}_in_sbd");
                AddNode("Transpose", $"{prefix}_in_tr", new[] { cur }, new[] { tr }, AttrInts("perm", 1, 0, 2));
                cur = tr;
            }

            for (int l = 0; l < lstm.NumLayers; l++)
            {
                int inDim = l == 0 ? lstm.InputSize : hDim;
                // Reorder [i, f, g, o] -> ONNX [i, o, f, c] and transpose [inDim, 4*H] -> [1, 4*H, inDim]
                using var wOnnx = ConvertRecurrentWeight(lstm.WeightIh[l], inDim, hDim, 4, isLstm: true);
                using var rOnnx = ConvertRecurrentWeight(lstm.WeightHh[l], hDim, hDim, 4, isLstm: true);
                using var bOnnx = ConvertRecurrentBias(lstm.BiasIh[l], lstm.BiasHh[l], hDim, 4, isLstm: true);

                string wName = AddFloatInitializer($"{prefix}.l{l}.W", wOnnx);
                string rName = AddFloatInitializer($"{prefix}.l{l}.R", rOnnx);
                string bName = AddFloatInitializer($"{prefix}.l{l}.B", bOnnx);

                string yRaw = NextTensor($"{prefix}_l{l}_Y");
                AddNode("LSTM", $"{prefix}_l{l}",
                    new[] { cur, wName, rName, bName },
                    new[] { yRaw },
                    AttrInt("hidden_size", hDim));

                // ONNX LSTM Y output has shape [S, 1, B, H] -> Squeeze axis 1 -> [S, B, H]
                string axesName = AddInt64Initializer($"{prefix}.l{l}.sq_axes", new long[] { 1 });
                string ySqueezed = NextTensor($"{prefix}_l{l}_Ys");
                AddNode("Squeeze", $"{prefix}_l{l}_sq", new[] { yRaw, axesName }, new[] { ySqueezed });
                cur = ySqueezed;
            }

            if (lstm.BatchFirst)
            {
                string outBsd = NextTensor($"{prefix}_out_bsd");
                AddNode("Transpose", $"{prefix}_out_tr", new[] { cur }, new[] { outBsd }, AttrInts("perm", 1, 0, 2));
                return (outBsd, new Shape8([batch, seqLen, hDim]), OnnxTensorDataType.Float);
            }

            return (cur, new Shape8([seqLen, batch, hDim]), OnnxTensorDataType.Float);
        }

        private (string, Shape8, OnnxTensorDataType) EmitGru(
            GRU gru,
            string inputName,
            Shape8 inputShape,
            string prefix)
        {
            if (inputShape.Rank != 3)
                throw new ArgumentException($"ONNX GRU export expects 3D input, got {inputShape}.");

            int batch = gru.BatchFirst ? inputShape[0] : inputShape[1];
            int seqLen = gru.BatchFirst ? inputShape[1] : inputShape[0];
            int hDim = gru.HiddenSize;

            string cur = inputName;
            if (gru.BatchFirst)
            {
                string tr = NextTensor($"{prefix}_in_sbd");
                AddNode("Transpose", $"{prefix}_in_tr", new[] { cur }, new[] { tr }, AttrInts("perm", 1, 0, 2));
                cur = tr;
            }

            for (int l = 0; l < gru.NumLayers; l++)
            {
                int inDim = l == 0 ? gru.InputSize : hDim;
                // Reorder [r, z, n] -> ONNX [z, r, h] and transpose [inDim, 3*H] -> [1, 3*H, inDim]
                using var wOnnx = ConvertRecurrentWeight(gru.WeightIh[l], inDim, hDim, 3, isLstm: false);
                using var rOnnx = ConvertRecurrentWeight(gru.WeightHh[l], hDim, hDim, 3, isLstm: false);
                using var bOnnx = ConvertRecurrentBias(gru.BiasIh[l], gru.BiasHh[l], hDim, 3, isLstm: false);

                string wName = AddFloatInitializer($"{prefix}.l{l}.W", wOnnx);
                string rName = AddFloatInitializer($"{prefix}.l{l}.R", rOnnx);
                string bName = AddFloatInitializer($"{prefix}.l{l}.B", bOnnx);

                string yRaw = NextTensor($"{prefix}_l{l}_Y");
                AddNode("GRU", $"{prefix}_l{l}",
                    new[] { cur, wName, rName, bName },
                    new[] { yRaw },
                    AttrInt("hidden_size", hDim),
                    AttrInt("linear_before_reset", 1));

                string axesName = AddInt64Initializer($"{prefix}.l{l}.sq_axes", new long[] { 1 });
                string ySqueezed = NextTensor($"{prefix}_l{l}_Ys");
                AddNode("Squeeze", $"{prefix}_l{l}_sq", new[] { yRaw, axesName }, new[] { ySqueezed });
                cur = ySqueezed;
            }

            if (gru.BatchFirst)
            {
                string outBsd = NextTensor($"{prefix}_out_bsd");
                AddNode("Transpose", $"{prefix}_out_tr", new[] { cur }, new[] { outBsd }, AttrInts("perm", 1, 0, 2));
                return (outBsd, new Shape8([batch, seqLen, hDim]), OnnxTensorDataType.Float);
            }

            return (cur, new Shape8([seqLen, batch, hDim]), OnnxTensorDataType.Float);
        }

        private static Tensor<float> ConvertRecurrentWeight(Tensor<float> w, int inDim, int hDim, int numGates, bool isLstm)
        {
            var dst = new Tensor<float>(1, numGates * hDim, inDim);
            var srcSpan = w.AsSpan();
            var dstSpan = dst.AsSpan();
            // Source: [inDim, numGates * hDim]
            // LSTM gate map: src [i=0, f=1, g=2, o=3] -> ONNX [i=0, o=1, f=2, c=3]
            // GRU gate map:  src [r=0, z=1, n=2]      -> ONNX [z=0, r=1, h=2]
            ReadOnlySpan<int> map = isLstm ? new[] { 0, 3, 1, 2 } : new[] { 1, 0, 2 };

            for (int dstGate = 0; dstGate < numGates; dstGate++)
            {
                int srcGate = map[dstGate];
                for (int h = 0; h < hDim; h++)
                {
                    int dstRow = dstGate * hDim + h;
                    int srcCol = srcGate * hDim + h;
                    for (int i = 0; i < inDim; i++)
                    {
                        dstSpan[dstRow * inDim + i] = srcSpan[i * (numGates * hDim) + srcCol];
                    }
                }
            }
            return dst;
        }

        private static Tensor<float> ConvertRecurrentBias(Tensor<float>? bIh, Tensor<float>? bHh, int hDim, int numGates, bool isLstm)
        {
            int gateSize = numGates * hDim;
            var dst = new Tensor<float>(1, 2 * gateSize);
            var dstSpan = dst.AsSpan();
            ReadOnlySpan<int> map = isLstm ? new[] { 0, 3, 1, 2 } : new[] { 1, 0, 2 };

            if (bIh != null)
            {
                var src = bIh.AsSpan();
                for (int dstGate = 0; dstGate < numGates; dstGate++)
                {
                    int srcGate = map[dstGate];
                    src.Slice(srcGate * hDim, hDim).CopyTo(dstSpan.Slice(dstGate * hDim, hDim));
                }
            }
            if (bHh != null)
            {
                var src = bHh.AsSpan();
                for (int dstGate = 0; dstGate < numGates; dstGate++)
                {
                    int srcGate = map[dstGate];
                    src.Slice(srcGate * hDim, hDim).CopyTo(dstSpan.Slice(gateSize + dstGate * hDim, hDim));
                }
            }
            return dst;
        }

        private string AddFloatInitializer(string name, Tensor<float> tensor)
        {
            using var contig = (tensor.IsContiguous && tensor.ElementOffset == 0) ? null : tensor.Contiguous();
            var src = contig ?? tensor;
            var rawBytes = MemoryMarshal.AsBytes(src.AsSpan());

            var pb = new ProtoWriter();
            for (int d = 0; d < src.Shape.Rank; d++) pb.WriteVarintField(1, (ulong)src.Shape[d]);
            pb.WriteVarintField(2, (ulong)OnnxTensorDataType.Float);
            pb.WriteStringField(8, name);
            pb.WriteBytesField(9, rawBytes);
            _initializers.Add(pb.ToArray());
            return name;
        }

        private string AddInt64Initializer(string name, ReadOnlySpan<long> values)
        {
            var rawBytes = MemoryMarshal.AsBytes(values);
            var pb = new ProtoWriter();
            pb.WriteVarintField(1, (ulong)values.Length);
            pb.WriteVarintField(2, (ulong)OnnxTensorDataType.Int64);
            pb.WriteStringField(8, name);
            pb.WriteBytesField(9, rawBytes);
            _initializers.Add(pb.ToArray());
            return name;
        }

        private void AddNode(string opType, string name, string[] inputs, string[] outputs, params byte[][] attributes)
        {
            var pb = new ProtoWriter();
            foreach (var inp in inputs) pb.WriteStringField(1, inp);
            foreach (var outp in outputs) pb.WriteStringField(2, outp);
            pb.WriteStringField(3, name);
            pb.WriteStringField(4, opType);
            foreach (var attr in attributes) pb.WriteBytesField(5, attr);
            _nodes.Add(pb.ToArray());
        }

        private static byte[] AttrFloat(string name, float value)
        {
            var pb = new ProtoWriter();
            pb.WriteStringField(1, name);
            pb.WriteFixed32Field(2, value);
            pb.WriteVarintField(20, 1); // AttributeType.FLOAT
            return pb.ToArray();
        }

        private static byte[] AttrInt(string name, long value)
        {
            var pb = new ProtoWriter();
            pb.WriteStringField(1, name);
            pb.WriteVarintField(3, unchecked((ulong)value));
            pb.WriteVarintField(20, 2); // AttributeType.INT
            return pb.ToArray();
        }

        private static byte[] AttrInts(string name, params long[] values)
        {
            var pb = new ProtoWriter();
            pb.WriteStringField(1, name);
            foreach (long v in values) pb.WriteVarintField(8, unchecked((ulong)v));
            pb.WriteVarintField(20, 7); // AttributeType.INTS
            return pb.ToArray();
        }

        private static byte[] BuildValueInfo(string name, Shape8 shape, OnnxTensorDataType dataType)
        {
            var shapePb = new ProtoWriter();
            for (int d = 0; d < shape.Rank; d++)
            {
                var dimPb = new ProtoWriter();
                dimPb.WriteVarintField(1, (ulong)shape[d]);
                shapePb.WriteBytesField(1, dimPb.WrittenSpan);
            }

            var tensorTypePb = new ProtoWriter();
            tensorTypePb.WriteVarintField(1, (ulong)dataType);
            tensorTypePb.WriteBytesField(2, shapePb.WrittenSpan);

            var typePb = new ProtoWriter();
            typePb.WriteBytesField(1, tensorTypePb.WrittenSpan);

            var viPb = new ProtoWriter();
            viPb.WriteStringField(1, name);
            viPb.WriteBytesField(2, typePb.WrittenSpan);
            return viPb.ToArray();
        }

        public byte[] BuildModelBytes(long opsetVersion)
        {
            var graphPb = new ProtoWriter();
            foreach (var node in _nodes) graphPb.WriteBytesField(1, node);
            graphPb.WriteStringField(2, _graphName);
            foreach (var init in _initializers) graphPb.WriteBytesField(5, init);
            foreach (var (name, shape, dt) in _inputs) graphPb.WriteBytesField(11, BuildValueInfo(name, shape, dt));
            foreach (var (name, shape, dt) in _outputs) graphPb.WriteBytesField(12, BuildValueInfo(name, shape, dt));

            var opsetPb = new ProtoWriter();
            opsetPb.WriteStringField(1, string.Empty);
            opsetPb.WriteVarintField(2, (ulong)opsetVersion);

            var modelPb = new ProtoWriter();
            modelPb.WriteVarintField(1, (ulong)IrVersion);
            modelPb.WriteStringField(2, "Glacier.Tensor");
            modelPb.WriteStringField(3, "1.3.0");
            modelPb.WriteVarintField(5, 1);
            modelPb.WriteBytesField(7, graphPb.WrittenSpan);
            modelPb.WriteBytesField(8, opsetPb.WrittenSpan);
            return modelPb.ToArray();
        }
    }

    private sealed class ProtoWriter
    {
        private readonly ArrayBufferWriter<byte> _buf = new(256);

        public ReadOnlySpan<byte> WrittenSpan => _buf.WrittenSpan;
        public byte[] ToArray() => _buf.WrittenSpan.ToArray();

        public void WriteVarintField(int fieldNumber, ulong value)
        {
            WriteTag(fieldNumber, 0);
            WriteVarint(value);
        }

        public void WriteFixed32Field(int fieldNumber, float value)
        {
            WriteTag(fieldNumber, 5);
            var span = _buf.GetSpan(4);
            BinaryPrimitives.WriteSingleLittleEndian(span, value);
            _buf.Advance(4);
        }

        public void WriteStringField(int fieldNumber, string value)
        {
            int byteCount = Encoding.UTF8.GetByteCount(value);
            WriteTag(fieldNumber, 2);
            WriteVarint((ulong)byteCount);
            if (byteCount > 0)
            {
                var span = _buf.GetSpan(byteCount);
                Encoding.UTF8.GetBytes(value, span);
                _buf.Advance(byteCount);
            }
        }

        public void WriteBytesField(int fieldNumber, ReadOnlySpan<byte> bytes)
        {
            WriteTag(fieldNumber, 2);
            WriteVarint((ulong)bytes.Length);
            if (bytes.Length > 0)
            {
                var span = _buf.GetSpan(bytes.Length);
                bytes.CopyTo(span);
                _buf.Advance(bytes.Length);
            }
        }

        private void WriteTag(int fieldNumber, int wireType)
        {
            WriteVarint(((ulong)fieldNumber << 3) | (uint)wireType);
        }

        private void WriteVarint(ulong value)
        {
            var span = _buf.GetSpan(10);
            int idx = 0;
            while (value >= 0x80UL)
            {
                span[idx++] = (byte)((value & 0x7FUL) | 0x80UL);
                value >>= 7;
            }
            span[idx++] = (byte)value;
            _buf.Advance(idx);
        }
    }
}
