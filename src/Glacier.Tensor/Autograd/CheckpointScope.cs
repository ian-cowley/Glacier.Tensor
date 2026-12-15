// <copyright file="CheckpointScope.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tensor.Autograd;

using System;
using System.Collections.Generic;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

internal sealed record CheckpointTapeContext(
    Func<IReadOnlyList<Tensor<float>>, Tensor<float>> RecomputeFn,
    Tensor<float>[] Inputs,
    int Seed);

/// <summary>
/// Gradient checkpointing utilities for memory-bounded reverse-mode automatic differentiation.
/// Runs the forward segment without retaining intermediate activations on the outer <see cref="AutogradTape"/>,
/// then deterministically recomputes the segment during <see cref="AutogradTape.Backward"/>.
/// </summary>
public sealed class CheckpointScope : IDisposable
{
    [ThreadStatic]
    private static int t_recomputeDepth;

    [ThreadStatic]
    private static Random? t_activeRng;

    private readonly Random? _prevRng;
    private readonly bool _enteredRecompute;
    private bool _disposed;

    /// <summary>
    /// Gets a value indicating whether the current thread is re-executing a checkpointed forward segment
    /// inside <see cref="AutogradTape.Backward"/>. Stateful layers such as BatchNorm skip running-stat updates while recomputing.
    /// </summary>
    public static bool IsRecomputing => t_recomputeDepth > 0;

    internal static Random? ActiveRng => t_activeRng;

    internal CheckpointScope(int seed, bool isRecompute)
    {
        _prevRng = t_activeRng;
        _enteredRecompute = isRecompute;
        t_activeRng = new Random(seed);
        if (isRecompute)
        {
            t_recomputeDepth++;
        }
    }

    internal static Random? ResolveDropoutRng(Random? explicitRng)
        => explicitRng ?? t_activeRng;

    /// <summary>
    /// Executes <paramref name="fn"/> with gradient checkpointing over a single input tensor.
    /// </summary>
    public static Tensor<float> Run(Func<Tensor<float>, Tensor<float>> fn, Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(fn);
        ArgumentNullException.ThrowIfNull(input);

        return RunCore(
            inputs => fn(inputs[0]),
            [input]);
    }

    /// <summary>
    /// Executes <paramref name="fn"/> with gradient checkpointing over two input tensors.
    /// </summary>
    public static Tensor<float> Run(Func<Tensor<float>, Tensor<float>, Tensor<float>> fn, Tensor<float> input0, Tensor<float> input1)
    {
        ArgumentNullException.ThrowIfNull(fn);
        ArgumentNullException.ThrowIfNull(input0);
        ArgumentNullException.ThrowIfNull(input1);

        return RunCore(
            inputs => fn(inputs[0], inputs[1]),
            [input0, input1]);
    }

    /// <summary>
    /// Executes <paramref name="fn"/> with gradient checkpointing over an arbitrary array of input tensors.
    /// </summary>
    public static Tensor<float> Run(Func<IReadOnlyList<Tensor<float>>, Tensor<float>> fn, params Tensor<float>[] inputs)
    {
        ArgumentNullException.ThrowIfNull(fn);
        ArgumentNullException.ThrowIfNull(inputs);
        for (int i = 0; i < inputs.Length; i++)
        {
            ArgumentNullException.ThrowIfNull(inputs[i], nameof(inputs));
        }

        var copy = new Tensor<float>[inputs.Length];
        Array.Copy(inputs, copy, inputs.Length);
        return RunCore(fn, copy);
    }

    /// <summary>
    /// Executes <paramref name="layer"/>.<see cref="ILayer.Forward"/> with gradient checkpointing.
    /// </summary>
    public static Tensor<float> Run(ILayer layer, Tensor<float> input)
    {
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentNullException.ThrowIfNull(input);

        return RunCore(
            inputs => layer.Forward(inputs[0]),
            [input]);
    }

    private static Tensor<float> RunCore(Func<IReadOnlyList<Tensor<float>>, Tensor<float>> fn, Tensor<float>[] inputs)
    {
        var outerTape = AutogradTape.Current;
        if (outerTape is not { IsExecutingBackward: false } || IsRecomputing)
        {
            return fn(inputs);
        }

        int seed = Random.Shared.Next();
        Tensor<float> output;
        using (new CheckpointScope(seed, isRecompute: false))
        using (AutogradTape.SuppressRecordingScope())
        {
            output = fn(inputs);
        }

        output.RequiresGrad = true;
        var ctx = new CheckpointTapeContext(fn, inputs, seed);
        outerTape.Record(new TapeEntry(
            AutogradOp.Checkpoint,
            output,
            inputs.Length > 0 ? inputs[0] : null,
            inputs.Length > 1 ? inputs[1] : null,
            0f,
            inputs.Length > 2 ? inputs[2] : null,
            0, 0, 0,
            ctx));

        return output;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            if (_enteredRecompute && t_recomputeDepth > 0)
            {
                t_recomputeDepth--;
            }
            t_activeRng = _prevRng;
        }
    }
}
