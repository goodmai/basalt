import Foundation
import MLX
import MLXLMCommon
import MLXNN

let deepseekCompiledClippedSiluProduct: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { gate, up in
    clip(gate * sigmoid(gate), min: -100, max: 100) * up
}

let deepseekCompiledWeightedSumWithShared: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { outputs, weights, shared in
    (outputs * MLX.expandedDimensions(weights, axis: -1)).sum(axis: -2).asType(outputs.dtype) + shared
}

private enum FusedLinearPayload {
    case dense(weightT: MLXArray, splitDim: Int)
    case quantized(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode,
        splitDim: Int
    )

    func materialize() {
        switch self {
        case .dense(let weightT, _):
            eval(weightT)
        case .quantized(let weight, let scales, let biases, _, _, _, _):
            if let biases {
                eval(weight, scales, biases)
            } else {
                eval(weight, scales)
            }
        }
    }
}

final class DeepseekFusedLinearPair: CompiledTraceInvalidating {
    private var prepared = false
    private var materialized = false
    private var payload: FusedLinearPayload?

    func invalidate() {
        prepared = false
        materialized = false
        payload = nil
    }

    func prepare(first: Linear, second: Linear, training: Bool) {
        guard !training, !DeepseekV3MoEGateKernel.isDisabled else { return }
        if !prepared {
            payload = Self.build(first: first, second: second)
            prepared = true
        }
        if !materialized {
            payload?.materialize()
            materialized = true
        }
    }

    func project(_ x: MLXArray, first: Linear, second: Linear, training: Bool) -> (MLXArray, MLXArray)? {
        guard !training, !DeepseekV3MoEGateKernel.isDisabled else { return nil }
        if !prepared {
            payload = Self.build(first: first, second: second)
            prepared = true
        }
        guard let payload else { return nil }
        switch payload {
        case .dense(let weightT, let splitDim):
            let parts = split(matmul(x, weightT), indices: [splitDim], axis: -1)
            return (parts[0], parts[1])
        case .quantized(let weight, let scales, let biases, let groupSize, let bits, let mode, let splitDim):
            guard x.ndim > 0, x.size == x.dim(-1), x.size > 0 else { return nil }
            let combined = quantizedMM(
                x, weight, scales: scales, biases: biases,
                transpose: true, groupSize: groupSize, bits: bits, mode: mode
            )
            let parts = split(combined, indices: [splitDim], axis: -1)
            return (parts[0], parts[1])
        }
    }

    private static func build(first: Linear, second: Linear) -> FusedLinearPayload? {
        guard first.bias == nil, second.bias == nil else { return nil }
        if ObjectIdentifier(type(of: first)) == ObjectIdentifier(QuantizedLinear.self),
           ObjectIdentifier(type(of: second)) == ObjectIdentifier(QuantizedLinear.self),
           let q1 = first as? QuantizedLinear,
           let q2 = second as? QuantizedLinear,
           q1.globalScale == nil, q2.globalScale == nil,
           q1.groupSize == q2.groupSize, q1.bits == q2.bits, q1.mode == q2.mode,
           q1.weight.dim(1) == q2.weight.dim(1),
           q1.scales.dtype == q2.scales.dtype, q1.biases?.dtype == q2.biases?.dtype
        {
            let b: MLXArray? = if let b1 = q1.biases, let b2 = q2.biases {
                concatenated([b1, b2], axis: 0)
            } else {
                nil
            }
            return .quantized(
                weight: concatenated([q1.weight, q2.weight], axis: 0),
                scales: concatenated([q1.scales, q2.scales], axis: 0),
                biases: b,
                groupSize: q1.groupSize,
                bits: q1.bits,
                mode: q1.mode,
                splitDim: q1.weight.dim(0)
            )
        }
        if ObjectIdentifier(type(of: first)) == ObjectIdentifier(Linear.self),
           ObjectIdentifier(type(of: second)) == ObjectIdentifier(Linear.self),
           first.weight.dtype == second.weight.dtype, first.weight.dim(1) == second.weight.dim(1)
        {
            return .dense(weightT: concatenated([first.weight, second.weight], axis: 0).transposed(), splitDim: first.weight.dim(0))
        }
        return nil
    }
}
