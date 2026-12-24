import BasaltCore
import Foundation
import MLX
import MLXNN

public final class ModalityDepthRoutedBlock: Module {
    public let layerIndex: Int
    public let config: ModalityDepthRouteConfig
    public let hiddenSize: Int

    @ModuleInfo(key: "perception_proj") public var perceptionProj: Linear
    @ModuleInfo(key: "reasoning_proj") public var reasoningProj: Linear

    public init(
        hiddenSize: Int,
        layerIndex: Int,
        config: ModalityDepthRouteConfig
    ) throws(ModalityPartGroundError) {
        guard hiddenSize >= 1 else {
            throw .invalidConfig("hiddenSize must be >= 1")
        }
        _ = try ModalityDepthRouterCore.depthRatio(layerIndex: layerIndex, totalLayers: config.totalLayers)
        try config.validate()
        self.layerIndex = layerIndex
        self.config = config
        self.hiddenSize = hiddenSize
        self._perceptionProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._reasoningProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        visualRatio: Double
    ) throws(ModalityPartGroundError) -> (output: MLXArray, gate: ModalityDepthGateOutput) {
        guard hiddenStates.size > 0 else {
            throw .emptyInput("hiddenStates")
        }
        guard hiddenStates.ndim >= 2, hiddenStates.dim(-1) == hiddenSize else {
            throw .dimensionMismatch(expected: "[..., \(hiddenSize)]", actual: "\(hiddenStates.shape)")
        }
        let gate = try ModalityDepthRouterCore.routeWeights(
            layerIndex: layerIndex,
            visualRatio: visualRatio,
            config: config
        )
        let perc = perceptionProj(hiddenStates).asType(.float32)
        let reas = reasoningProj(hiddenStates).asType(.float32)
        let blended = perc * Float(gate.perceptionWeight) + reas * Float(gate.reasoningWeight)
        return (blended.asType(hiddenStates.dtype), gate)
    }
}

public struct OmniTurnDescriptor: Sendable, Equatable {
    public let turnIndex: Int
    public let epoch: UInt64
    public let modality: OmniTurnModality
    public let skill: OmniInteractionSkill
    public let minAlignmentThreshold: Double

    public init(
        turnIndex: Int,
        epoch: UInt64,
        modality: OmniTurnModality,
        skill: OmniInteractionSkill,
        minAlignmentThreshold: Double = 0.5
    ) {
        self.turnIndex = turnIndex
        self.epoch = epoch
        self.modality = modality
        self.skill = skill
        self.minAlignmentThreshold = minAlignmentThreshold
    }
}

public enum OmniSkillGroundingMLX {
    public static func visualTokenMask(
        tokenIDs: MLXArray,
        visualTokenIDs: [Int32]
    ) throws(ModalityPartGroundError) -> MLXArray {
        guard tokenIDs.size > 0 else {
            throw .emptyInput("tokenIDs")
        }
        guard !visualTokenIDs.isEmpty else {
            throw .emptyInput("visualTokenIDs")
        }
        var mask = tokenIDs .== visualTokenIDs[0]
        for tokenID in visualTokenIDs.dropFirst() {
            mask = mask .|| (tokenIDs .== tokenID)
        }
        return mask
    }

    public static func scoreGroundingAlignment(
        textFeatures: MLXArray,
        visualFeatures: MLXArray,
        minNormFloor: Double = 1e-6
    ) throws(ModalityPartGroundError) -> Double {
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidConfig("minNormFloor must be finite and > 0")
        }
        guard textFeatures.size > 0 else {
            throw .emptyInput("textFeatures")
        }
        guard visualFeatures.size > 0 else {
            throw .emptyInput("visualFeatures")
        }
        guard textFeatures.shape == visualFeatures.shape else {
            throw .dimensionMismatch(expected: "\(textFeatures.shape)", actual: "\(visualFeatures.shape)")
        }
        let t = textFeatures.reshaped(-1).asType(.float32)
        let v = visualFeatures.reshaped(-1).asType(.float32)
        let finiteT = MLX.all(MLX.isFinite(t))
        let finiteV = MLX.all(MLX.isFinite(v))
        let maxT = MLX.max(MLX.abs(t))
        let maxV = MLX.max(MLX.abs(v))
        eval(finiteT, finiteV, maxT, maxV)
        guard finiteT.item(Bool.self), finiteV.item(Bool.self) else {
            throw .nonFiniteValue("groundingFeatures")
        }
        let scaleT = Double(maxT.item(Float.self))
        let scaleV = Double(maxV.item(Float.self))
        guard scaleT.isFinite, scaleV.isFinite else {
            throw .nonFiniteValue("groundingScale")
        }
        if scaleT <= minNormFloor || scaleV <= minNormFloor {
            return 0.0
        }
        let tScaled = t / Float(scaleT)
        let vScaled = v / Float(scaleV)
        let normTScaled = MLX.sqrt(MLX.sum(tScaled * tScaled))
        let normVScaled = MLX.sqrt(MLX.sum(vScaled * vScaled))
        let dotScaled = MLX.sum(tScaled * vScaled)
        eval(normTScaled, normVScaled, dotScaled)
        let nt = Double(normTScaled.item(Float.self))
        let nv = Double(normVScaled.item(Float.self))
        let denomT = scaleT * nt
        let denomV = scaleV * nv
        if denomT <= minNormFloor || denomV <= minNormFloor {
            return 0.0
        }
        let cosine = Double(dotScaled.item(Float.self)) / (nt * nv)
        guard cosine.isFinite else {
            throw .nonFiniteValue("cosineAlignment")
        }
        return min(1.0, max(-1.0, cosine))
    }

    public static func evaluateOmniTurn(
        descriptor: OmniTurnDescriptor,
        textFeatures: MLXArray,
        visualFeatures: MLXArray,
        state: OmniSkillTrackerState
    ) throws(ModalityPartGroundError) -> (state: OmniSkillTrackerState, turn: OmniInteractionTurn) {
        guard descriptor.minAlignmentThreshold.isFinite,
              (-1.0...1.0).contains(descriptor.minAlignmentThreshold) else {
            throw .invalidConfig("minAlignmentThreshold must be finite and in [-1, 1]")
        }
        let alignment = try scoreGroundingAlignment(textFeatures: textFeatures, visualFeatures: visualFeatures)
        let turn = OmniInteractionTurn(
            turnIndex: descriptor.turnIndex,
            epoch: descriptor.epoch,
            modality: descriptor.modality,
            skill: descriptor.skill,
            alignmentScore: alignment,
            succeeded: alignment >= descriptor.minAlignmentThreshold
        )
        let nextState = try OmniInteractionSkillCore.recordTurn(turn, into: state)
        return (nextState, turn)
    }
}

public enum PartGroundMLX {
    public static func selectLowestIDArgmax(
        logits: [Float],
        candidateIDs: [Int]
    ) throws(ModalityPartGroundError) -> (id: Int, logit: Float) {
        guard !logits.isEmpty, logits.count == candidateIDs.count else {
            throw .dimensionMismatch(expected: "\(candidateIDs.count)", actual: "\(logits.count)")
        }
        var bestID: Int?
        var bestLogit: Float = -.infinity
        for index in logits.indices {
            let candidateID = candidateIDs[index]
            guard PartGroundPrimitive(rawValue: candidateID) != nil else {
                continue
            }
            let score = logits[index]
            guard score.isFinite else {
                throw .nonFiniteValue("primitiveLogits")
            }
            if let currentBest = bestID {
                if score > bestLogit || (score == bestLogit && candidateID < currentBest) {
                    bestID = candidateID
                    bestLogit = score
                }
            } else {
                bestID = candidateID
                bestLogit = score
            }
        }
        guard let resolvedID = bestID else {
            throw .invalidConfig("no valid PartGroundPrimitive candidate IDs provided")
        }
        return (resolvedID, bestLogit)
    }

    public static func groundPartPredictions(
        partIDs: [String],
        primitiveLogits: MLXArray,
        sizes: [SIMD3<Int>],
        centers: [SIMD3<Int>],
        candidateKindIDs: [Int] = [0, 1, 2]
    ) throws(ModalityPartGroundError) -> PartGroundProgram {
        let count = partIDs.count
        guard (1...PartGroundCore.maxParts).contains(count) else {
            throw .partCountOutOfRange(count)
        }
        guard sizes.count == count else {
            throw .dimensionMismatch(expected: "\(count)", actual: "\(sizes.count)")
        }
        guard centers.count == count else {
            throw .dimensionMismatch(expected: "\(count)", actual: "\(centers.count)")
        }
        let width = candidateKindIDs.count
        guard width >= 1, primitiveLogits.ndim == 2,
              primitiveLogits.dim(0) == count, primitiveLogits.dim(1) == width else {
            throw .dimensionMismatch(expected: "[\(count), \(width)]", actual: "\(primitiveLogits.shape)")
        }
        let logitsF32 = primitiveLogits.asType(.float32)
        eval(logitsF32)
        let hostLogits = logitsF32.asArray(Float.self)
        var parts: [PartGroundPart] = []
        parts.reserveCapacity(count)
        for row in 0..<count {
            let start = row * width
            let slice = Array(hostLogits[start..<(start + width)])
            let winner = try selectLowestIDArgmax(logits: slice, candidateIDs: candidateKindIDs)
            guard let primitive = PartGroundPrimitive(rawValue: winner.id) else {
                throw .invalidConfig("invalid primitive raw value \(winner.id)")
            }
            parts.append(PartGroundPart(
                id: partIDs[row],
                primitive: primitive,
                size: sizes[row],
                center: centers[row]
            ))
        }
        let program = PartGroundProgram(parts: parts)
        try PartGroundCore.validate(program)
        return program
    }
}
