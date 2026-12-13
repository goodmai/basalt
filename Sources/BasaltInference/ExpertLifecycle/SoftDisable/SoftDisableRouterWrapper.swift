import Foundation
import MLX
import MLXNN
import BasaltCore

package struct SoftDisableRouterConfig: Sendable, Equatable {
    package let layerIndex: Int
    package let numExperts: Int
    package let topK: Int
    package let disabledExperts: [Int]
    package let mode: RouterInterventionMode
    package let trainedScalePolicy: TrainedScalePolicy

    package init(spec: SoftDisableLayerSpec) {
        self.layerIndex = spec.layerIndex
        self.numExperts = spec.numExperts
        self.topK = spec.topK
        self.disabledExperts = spec.disabledExperts
        self.mode = spec.mode
        self.trainedScalePolicy = spec.trainedScalePolicy
    }

    package var perExpertBiasSummary: [Float] {
        var summary = Array(repeating: Float(0), count: numExperts)
        let floorVal = MaskFloorMode.fp32SafeFloor
        for expert in disabledExperts where summary.indices.contains(expert) {
            summary[expert] = floorVal
        }
        switch mode {
        case .hardMask(let floor):
            let resolved = floor.resolvedFloor(isFP16: false)
            for expert in disabledExperts where summary.indices.contains(expert) {
                summary[expert] = resolved
            }
        case .softScale(let scales, let floor):
            let resolved = floor.resolvedFloor(isFP16: false)
            for (expert, scale) in scales where summary.indices.contains(expert) {
                summary[expert] = scale == 0 ? resolved : Float(log(Double(scale)))
            }
        case .steerMoE(let deactivate, let activate, let marginEps):
            for expert in deactivate where summary.indices.contains(expert) { summary[expert] = -marginEps }
            for expert in activate where summary.indices.contains(expert) { summary[expert] = marginEps }
        case .expertForcing(let targets, let penalty):
            for expert in targets where summary.indices.contains(expert) { summary[expert] = -abs(penalty) }
        case .gripGentle(let grip):
            for (expert, bias) in grip.expertBiases where summary.indices.contains(expert) {
                summary[expert] = bias
            }
            for expert in grip.projectedDirections.keys where summary.indices.contains(expert) {
                summary[expert] -= grip.strength
            }
            let resolved = grip.floor.resolvedFloor(isFP16: false)
            for expert in grip.hardMaskExperts where summary.indices.contains(expert) {
                summary[expert] = resolved
            }
        case .moteConditional(let rule):
            for expert in rule.targetExperts where summary.indices.contains(expert) {
                summary[expert] = -rule.gate.suppressionStrength
            }
        }
        return summary
    }
}

package final class SoftDisableRouterLinear: Linear {
    package let routerConfig: SoftDisableRouterConfig

    package init(wrapping original: Linear, config: SoftDisableRouterConfig) {
        self.routerConfig = config
        super.init(weight: original.weight, bias: original.bias)
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let raw = super.callAsFunction(x)
        return SoftDisableLogitTransform.apply(rawLogits: raw, hidden: x, config: routerConfig)
    }
}

package enum SoftDisableLogitTransform {
    package static func apply(
        rawLogits: MLXArray,
        hidden: MLXArray,
        config: SoftDisableRouterConfig
    ) -> MLXArray {
        let isFP16 = rawLogits.dtype == .float16
        let logitsF32 = rawLogits.asType(.float32)
        let transformed: MLXArray
        switch config.mode {
        case .hardMask(let floor):
            transformed = applyHardMask(
                logitsF32,
                disabled: config.disabledExperts,
                numExperts: config.numExperts,
                floor: floor.resolvedFloor(isFP16: isFP16)
            )
        case .softScale(let scales, let floor):
            transformed = applySoftScale(
                logitsF32,
                disabled: config.disabledExperts,
                scales: scales,
                numExperts: config.numExperts,
                floor: floor.resolvedFloor(isFP16: isFP16)
            )
        case .steerMoE(let deactivate, let activate, let marginEps):
            transformed = applySteerMoE(
                logitsF32,
                deactivate: Array(Set(deactivate).union(config.disabledExperts)),
                activate: activate,
                marginEps: marginEps,
                numExperts: config.numExperts
            )
        case .expertForcing(let targets, let penalty):
            let combined = Array(Set(targets).union(config.disabledExperts))
            let floorVal = MaskFloorMode.finiteFloor(-abs(penalty)).resolvedFloor(isFP16: isFP16)
            transformed = applyHardMask(logitsF32, disabled: combined, numExperts: config.numExperts, floor: floorVal)
        case .gripGentle(let grip):
            transformed = applyGRIP(
                logitsF32,
                hidden: hidden,
                grip: grip,
                extraDisabled: config.disabledExperts,
                numExperts: config.numExperts,
                isFP16: isFP16
            )
        case .moteConditional(let rule):
            transformed = applyMoTE(
                logitsF32,
                hidden: hidden,
                rule: rule,
                numExperts: config.numExperts,
                isFP16: isFP16
            )
        }
        return transformed.asType(rawLogits.dtype)
    }

    private static func applyHardMask(
        _ logits: MLXArray,
        disabled: [Int],
        numExperts: Int,
        floor: Float
    ) -> MLXArray {
        guard !disabled.isEmpty else { return logits }
        let disabledSet = Set(disabled)
        let keepFlags = (0 ..< numExperts).map { !disabledSet.contains($0) }
        return MLX.where(MLXArray(keepFlags), logits, MLXArray(floor))
    }

    private static func applySoftScale(
        _ logits: MLXArray,
        disabled: [Int],
        scales: [Int: Float],
        numExperts: Int,
        floor: Float
    ) -> MLXArray {
        var keepFlags = Array(repeating: true, count: numExperts)
        var shifts = Array(repeating: Float(0), count: numExperts)
        for expert in disabled where keepFlags.indices.contains(expert) {
            keepFlags[expert] = false
        }
        for (expert, scale) in scales where keepFlags.indices.contains(expert) {
            if scale <= 0 {
                keepFlags[expert] = false
            } else {
                shifts[expert] = Float(log(Double(scale)))
            }
        }
        let shifted = logits + MLXArray(shifts)
        return MLX.where(MLXArray(keepFlags), shifted, MLXArray(floor))
    }

    private static func applySteerMoE(
        _ logits: MLXArray,
        deactivate: [Int],
        activate: [Int],
        marginEps: Float,
        numExperts: Int
    ) -> MLXArray {
        let sMin = logits.min(axis: -1, keepDims: true)
        let sMax = logits.max(axis: -1, keepDims: true)
        var result = logits
        if !deactivate.isEmpty {
            let deactSet = Set(deactivate)
            let mask = MLXArray((0 ..< numExperts).map { deactSet.contains($0) })
            result = MLX.where(mask, sMin - marginEps, result)
        }
        if !activate.isEmpty {
            let actSet = Set(activate)
            let mask = MLXArray((0 ..< numExperts).map { actSet.contains($0) })
            result = MLX.where(mask, sMax + marginEps, result)
        }
        return result
    }

    private static func applyGRIP(
        _ logits: MLXArray,
        hidden: MLXArray,
        grip: GRIPRouterOverlay,
        extraDisabled: [Int],
        numExperts: Int,
        isFP16: Bool
    ) -> MLXArray {
        let dim = grip.hiddenDim
        var flatDirections = Array(repeating: Float(0), count: numExperts * dim)
        for (expert, vector) in grip.projectedDirections where (0 ..< numExperts).contains(expert) && vector.count == dim {
            let offset = expert * dim
            for i in 0 ..< dim { flatDirections[offset + i] = vector[i] }
        }
        var biases = Array(repeating: Float(0), count: numExperts)
        for (expert, bias) in grip.expertBiases where biases.indices.contains(expert) {
            biases[expert] = bias
        }
        let dirMatrix = MLXArray(flatDirections, [numExperts, dim])
        let proj = matmul(hidden.asType(.float32), dirMatrix.transposed())
        let gentlePenalty = -grip.strength * maximum(proj, MLXArray(Float(0)))
        var adjusted = logits + gentlePenalty + MLXArray(biases)
        let hardSet = Array(Set(grip.hardMaskExperts).union(extraDisabled))
        if !hardSet.isEmpty {
            adjusted = applyHardMask(
                adjusted,
                disabled: hardSet,
                numExperts: numExperts,
                floor: grip.floor.resolvedFloor(isFP16: isFP16)
            )
        }
        return adjusted
    }

    private static func applyMoTE(
        _ logits: MLXArray,
        hidden: MLXArray,
        rule: MoTEConditionalRoutingMask,
        numExperts: Int,
        isFP16: Bool
    ) -> MLXArray {
        guard !rule.targetExperts.isEmpty else { return logits }
        let dir = MLXArray(rule.triggerDirection)
        let alignment = matmul(hidden.asType(.float32), dir).expandedDimensions(axis: -1)
        let gate: MLXArray
        if rule.gate.sharpness > 0 {
            gate = sigmoid(rule.gate.sharpness * (alignment - rule.gate.threshold))
        } else {
            gate = (alignment .> rule.gate.threshold).asType(.float32)
        }
        let targetSet = Set(rule.targetExperts)
        if rule.gate.hardMaskWhenTriggered {
            let targetFlags = MLXArray((0 ..< numExperts).map { targetSet.contains($0) })
            let triggerMask = (gate .> Float(0.5)) .&& targetFlags
            let floorVal = rule.gate.floor.resolvedFloor(isFP16: isFP16)
            return MLX.where(triggerMask, MLXArray(floorVal), logits)
        }
        let targetWeights = MLXArray((0 ..< numExperts).map { targetSet.contains($0) ? rule.gate.suppressionStrength : Float(0) })
        return logits - gate * targetWeights
    }
}

package final class SoftDisableQuantizedRouterLinear: QuantizedLinear {
    package let routerConfig: SoftDisableRouterConfig

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let raw = super.callAsFunction(x)
        return SoftDisableLogitTransform.apply(rawLogits: raw, hidden: x, config: routerConfig)
    }

    package init(wrapping original: QuantizedLinear, config: SoftDisableRouterConfig) {
        self.routerConfig = config
        super.init(
            weight: original.weight, bias: original.bias, scales: original.scales, biases: original.biases,
            groupSize: original.groupSize, bits: original.bits, mode: original.mode, globalScale: original.globalScale
        )
        train(original.training)
    }
}
