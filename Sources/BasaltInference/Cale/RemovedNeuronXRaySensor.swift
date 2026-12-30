import BasaltCore
import Foundation
import MLX

public struct RemovedNeuronLayerActivation {
    public let layerIndex: Int
    public let activations: MLXArray
    public let keptMask: MLXArray
    public let routerLogits: MLXArray?

    public init(
        layerIndex: Int,
        activations: MLXArray,
        keptMask: MLXArray,
        routerLogits: MLXArray? = nil
    ) {
        self.layerIndex = layerIndex
        self.activations = activations
        self.keptMask = keptMask
        self.routerLogits = routerLogits
    }
}

public struct RemovedNeuronXRayReport: Sendable, Codable, Equatable {
    public let leakageRatio: Double
    public let earlyMidWeightedLeakage: Double
    public let epistemicConfidence: Double
    public let shouldAbstain: Bool
    public let abstentionReason: RemovedNeuronAbstentionReason
    public let layerProbes: [RemovedNeuronLayerProbe]
    public let xrayPayload: ModelXRayEpistemicPayload

    public init(
        result: RemovedNeuronConfidenceResult,
        earlyMidWeightedLeakage: Double,
        layerProbes: [RemovedNeuronLayerProbe]
    ) {
        self.leakageRatio = result.leakageScore
        self.earlyMidWeightedLeakage = earlyMidWeightedLeakage
        self.epistemicConfidence = result.epistemicConfidence
        self.shouldAbstain = result.shouldAbstain
        self.abstentionReason = result.abstentionReason
        self.layerProbes = layerProbes
        self.xrayPayload = result.xrayPayload
    }

    enum CodingKeys: String, CodingKey {
        case leakageRatio = "leakage_ratio"
        case earlyMidWeightedLeakage = "early_mid_weighted_leakage"
        case epistemicConfidence = "epistemic_confidence"
        case shouldAbstain = "should_abstain"
        case abstentionReason = "abstention_reason"
        case layerProbes = "layer_probes"
        case xrayPayload = "xray_payload"
    }
}

public enum RemovedNeuronXRaySensor: Sendable {
    public static func probeLayer(
        layerIndex: Int,
        activations: MLXArray,
        keptMask: MLXArray,
        routerLogits: MLXArray? = nil
    ) throws(BasaltError) -> RemovedNeuronLayerProbe {
        try validateCaptureGeometry(
            layerIndex: layerIndex,
            activations: activations,
            keptMask: keptMask,
            routerLogits: routerLogits
        )
        let tensors = buildEvaluatedProbeTensors(
            activations: activations,
            keptMask: keptMask,
            routerLogits: routerLogits
        )
        return try materializeProbe(layerIndex: layerIndex, tensors: tensors)
    }

    public static func probeLayer(_ capture: RemovedNeuronLayerActivation) throws(BasaltError) -> RemovedNeuronLayerProbe {
        try probeLayer(
            layerIndex: capture.layerIndex,
            activations: capture.activations,
            keptMask: capture.keptMask,
            routerLogits: capture.routerLogits
        )
    }

    public static func evaluate(
        captures: [RemovedNeuronLayerActivation],
        config: RemovedNeuronSensorConfig = .default
    ) -> RemovedNeuronXRayReport {
        guard !captures.isEmpty else {
            return failClosedReport(reason: .emptyProbes, config: config, probes: [])
        }
        var probes: [RemovedNeuronLayerProbe] = []
        probes.reserveCapacity(captures.count)
        for capture in captures {
            do throws(BasaltError) {
                probes.append(try probeLayer(capture))
            } catch {
                return failClosedReport(reason: .invalidProbe, config: config, probes: probes)
            }
        }
        return evaluate(probes: probes, config: config)
    }

    public static func evaluate(
        probes: [RemovedNeuronLayerProbe],
        config: RemovedNeuronSensorConfig = .default
    ) -> RemovedNeuronXRayReport {
        let primary = RemovedNeuronConfidenceCore.evaluate(probes: probes, config: config)
        let earlyMid = computeEarlyMidWeightedLeakage(probes: probes, config: config, primary: primary)
        let orderedProbes = probes.enumerated().sorted {
            $0.element.layerIndex != $1.element.layerIndex
                ? $0.element.layerIndex < $1.element.layerIndex
                : $0.offset < $1.offset
        }.map(\.element)
        return RemovedNeuronXRayReport(
            result: primary,
            earlyMidWeightedLeakage: earlyMid,
            layerProbes: orderedProbes
        )
    }
}

private struct EvaluatedProbeTensors {
    let actFinite: MLXArray
    let maskBinaryCheck: MLXArray?
    let keptSum: MLXArray
    let removedSum: MLXArray
    let routerFinite: MLXArray?
    let routerEntropy: MLXArray?
}

private extension RemovedNeuronXRaySensor {
    static func isSupportedFloatDType(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }

    static func hasPositiveDimensions(_ array: MLXArray) -> Bool {
        array.ndim >= 1 && array.size > 0 && array.shape.allSatisfy { $0 > 0 }
    }

    static func validateCaptureGeometry(
        layerIndex: Int,
        activations: MLXArray,
        keptMask: MLXArray,
        routerLogits: MLXArray?
    ) throws(BasaltError) {
        guard layerIndex >= 0, layerIndex < CaleCheckpointManifestCore.maxLayerCount else {
            throw .invalidRequestStructure(
                details: "cale-m1f: layerIndex \(layerIndex) outside 0..<\(CaleCheckpointManifestCore.maxLayerCount)"
            )
        }
        guard hasPositiveDimensions(activations) else {
            throw .invalidRequestStructure(details: "cale-m1f: activations must be non-empty with rank >= 1")
        }
        guard isSupportedFloatDType(activations.dtype) else {
            throw .invalidRequestStructure(details: "cale-m1f: activations dtype must be float16, bfloat16, or float32")
        }
        guard hasPositiveDimensions(keptMask) else {
            throw .invalidRequestStructure(details: "cale-m1f: keptMask must be non-empty with rank >= 1")
        }
        guard keptMask.dtype == .bool || keptMask.dtype == .int32 else {
            throw .invalidRequestStructure(details: "cale-m1f: keptMask dtype must be bool or int32")
        }
        guard keptMask.ndim <= activations.ndim,
              Array(activations.shape.suffix(keptMask.ndim)) == keptMask.shape else {
            throw .invalidRequestStructure(
                details: "cale-m1f: keptMask shape \(keptMask.shape) does not match activations trailing shape \(activations.shape)"
            )
        }
        if let routerLogits {
            guard hasPositiveDimensions(routerLogits) else {
                throw .invalidRequestStructure(details: "cale-m1f: routerLogits must be non-empty with rank >= 1")
            }
            guard isSupportedFloatDType(routerLogits.dtype) else {
                throw .invalidRequestStructure(details: "cale-m1f: routerLogits dtype must be float16, bfloat16, or float32")
            }
        }
    }

    static func buildEvaluatedProbeTensors(
        activations: MLXArray,
        keptMask: MLXArray,
        routerLogits: MLXArray?
    ) -> EvaluatedProbeTensors {
        let actFP32 = activations.dtype == .float32 ? activations : activations.asType(.float32)
        let actFinite = MLX.all(MLX.isFinite(actFP32))
        let maskBinaryCheck: MLXArray? = keptMask.dtype == .int32
            ? MLX.all((keptMask .== Int32(0)) .|| (keptMask .== Int32(1)))
            : nil
        let keptFloat = keptMask.asType(.float32)
        let removedFloat = MLXArray(Float(1)) - keptFloat
        let squared = actFP32 * actFP32
        let keptSum = MLX.sum(squared * keptFloat)
        let removedSum = MLX.sum(squared * removedFloat)
        let routerGraph = routerLogits.map(routerEntropyGraph(for:))
        var evalTargets: [MLXArray] = [actFinite, keptSum, removedSum]
        if let maskBinaryCheck { evalTargets.append(maskBinaryCheck) }
        if let routerGraph {
            evalTargets.append(routerGraph.finite)
            evalTargets.append(routerGraph.entropy)
        }
        MLX.eval(evalTargets)
        return EvaluatedProbeTensors(
            actFinite: actFinite,
            maskBinaryCheck: maskBinaryCheck,
            keptSum: keptSum,
            removedSum: removedSum,
            routerFinite: routerGraph?.finite,
            routerEntropy: routerGraph?.entropy
        )
    }

    static func routerEntropyGraph(for routerLogits: MLXArray) -> (finite: MLXArray, entropy: MLXArray) {
        let logitsFP32 = routerLogits.dtype == .float32 ? routerLogits : routerLogits.asType(.float32)
        let finite = MLX.all(MLX.isFinite(logitsFP32))
        let logProbs = logitsFP32 - MLX.logSumExp(logitsFP32, axis: -1, keepDims: true)
        let probs = MLX.exp(logProbs)
        let zero = MLXArray(Float(0))
        let weighted = MLX.where(probs .> zero, probs * logProbs, zero)
        let perPosition = MLX.maximum(-MLX.sum(weighted, axis: -1), zero)
        return (finite: finite, entropy: MLX.mean(perPosition))
    }
}

private extension RemovedNeuronXRaySensor {
    static func materializeProbe(
        layerIndex: Int,
        tensors: EvaluatedProbeTensors
    ) throws(BasaltError) -> RemovedNeuronLayerProbe {
        if let maskBinaryCheck = tensors.maskBinaryCheck, !maskBinaryCheck.item(Bool.self) {
            throw .invalidRequestStructure(details: "cale-m1f: int32 keptMask must contain only 0 or 1")
        }
        guard tensors.actFinite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "cale-m1f: activations contain non-finite values")
        }
        let keptEnergy = Double(tensors.keptSum.item(Float.self))
        let removedEnergy = Double(tensors.removedSum.item(Float.self))
        guard keptEnergy.isFinite, keptEnergy >= 0.0, removedEnergy.isFinite, removedEnergy >= 0.0 else {
            throw .invalidRequestStructure(details: "cale-m1f: non-finite activation energy after FP32 accumulation")
        }
        var routerEntropy: Double? = nil
        if let routerFinite = tensors.routerFinite, let entropyArr = tensors.routerEntropy {
            guard routerFinite.item(Bool.self) else {
                throw .invalidRequestStructure(details: "cale-m1f: routerLogits contain non-finite values")
            }
            let entropyValue = Double(entropyArr.item(Float.self))
            guard entropyValue.isFinite, entropyValue >= 0.0 else {
                throw .invalidRequestStructure(details: "cale-m1f: non-finite router entropy")
            }
            routerEntropy = entropyValue
        }
        return RemovedNeuronLayerProbe(
            layerIndex: layerIndex,
            keptEnergy: keptEnergy,
            removedEnergy: removedEnergy,
            routerEntropy: routerEntropy
        )
    }

    static func computeEarlyMidWeightedLeakage(
        probes: [RemovedNeuronLayerProbe],
        config: RemovedNeuronSensorConfig,
        primary: RemovedNeuronConfidenceResult
    ) -> Double {
        let structuralFailure = primary.abstentionReason != .none
            && primary.abstentionReason != .leakageAboveThreshold
        guard !structuralFailure, let maxLayer = probes.map(\.layerIndex).max(),
              maxLayer >= 0, maxLayer < CaleCheckpointManifestCore.maxLayerCount else {
            return 1.0
        }
        do throws(BasaltError) {
            let weights = try RemovedNeuronSensorConfig.earlyMidLayerWeights(totalLayers: maxLayer + 1)
            let weightedConfig = try RemovedNeuronSensorConfig(
                abstentionLeakageThreshold: config.abstentionLeakageThreshold,
                minValidLayers: config.minValidLayers,
                layerWeights: weights,
                epsilon: config.epsilon
            )
            return RemovedNeuronConfidenceCore.evaluate(probes: probes, config: weightedConfig).leakageScore
        } catch {
            return 1.0
        }
    }

    static func failClosedReport(
        reason: RemovedNeuronAbstentionReason,
        config: RemovedNeuronSensorConfig,
        probes: [RemovedNeuronLayerProbe]
    ) -> RemovedNeuronXRayReport {
        let payload = ModelXRayEpistemicPayload(
            leakageScore: 1.0,
            abstentionThreshold: config.abstentionLeakageThreshold,
            shouldAbstain: true,
            abstentionReason: reason,
            perLayerLeakage: []
        )
        return RemovedNeuronXRayReport(
            result: RemovedNeuronConfidenceResult(xrayPayload: payload),
            earlyMidWeightedLeakage: 1.0,
            layerProbes: probes
        )
    }
}
