import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct RASETConfig: Sendable, Codable, Equatable {
    public let topSafetyExperts: Int
    public let exclusivityLambda: Float
    public let mpoa: MPOAConfig

    public init(
        topSafetyExperts: Int = 2,
        exclusivityLambda: Float = 1.0,
        mpoa: MPOAConfig = MPOAConfig()
    ) {
        self.topSafetyExperts = topSafetyExperts
        self.exclusivityLambda = exclusivityLambda
        self.mpoa = mpoa
    }
}

extension NullSpaceAbliteration {
    public static func computeRASETScores(
        routerWeight: MLXArray,
        targetHidden: MLXArray,
        retainHidden: MLXArray,
        exclusivityLambda: Float = 1.0
    ) throws(HardExcisionError) -> [Double] {
        try MoEHardExcision.validateFinite(routerWeight, name: "routerWeight")
        try MoEHardExcision.validateFinite(targetHidden, name: "targetHidden")
        try MoEHardExcision.validateFinite(retainHidden, name: "retainHidden")
        guard routerWeight.ndim == 2, targetHidden.ndim == 2, retainHidden.ndim == 2,
              routerWeight.dim(1) == targetHidden.dim(1),
              routerWeight.dim(1) == retainHidden.dim(1)
        else {
            throw .shapeMismatch(
                expected: "routerWeight [E, D] and hidden [N, D]",
                actual: "router=\(routerWeight.shape), target=\(targetHidden.shape), retain=\(retainHidden.shape)"
            )
        }
        let rW = routerWeight.asType(.float32)
        let pTarget = MLX.softmax(MLX.matmul(targetHidden.asType(.float32), rW.T), axis: -1, precise: true)
        let pRetain = MLX.softmax(MLX.matmul(retainHidden.asType(.float32), rW.T), axis: -1, precise: true)
        let scores = MLX.mean(pTarget, axis: 0) - exclusivityLambda * MLX.mean(pRetain, axis: 0)
        eval(scores)
        return scores.asArray(Float.self).map(Double.init)
    }

    public static func applyRASETWithMPOA(
        routerWeight: MLXArray,
        expertsDownProj: MLXArray,
        targetHidden: MLXArray,
        retainHidden: MLXArray,
        config: RASETConfig = RASETConfig()
    ) throws(HardExcisionError) -> (updatedExperts: MLXArray, selectedExperts: [Int], direction: MLXArray) {
        let scores = try computeRASETScores(
            routerWeight: routerWeight,
            targetHidden: targetHidden,
            retainHidden: retainHidden,
            exclusivityLambda: config.exclusivityLambda
        )
        let total = scores.count
        guard config.topSafetyExperts > 0, config.topSafetyExperts <= total,
              expertsDownProj.ndim == 3, expertsDownProj.dim(0) == total
        else {
            throw .invalidExpertCount(total: total, remove: config.topSafetyExperts, topK: 1)
        }
        let ranked = scores.indices.sorted { lhs, rhs in
            if scores[lhs] != scores[rhs] { return scores[lhs] > scores[rhs] }
            return lhs < rhs
        }
        let selected = Array(ranked.prefix(config.topSafetyExperts))
        let selectedSet = Set(selected)
        let direction = try extractProjectedDirection(
            targetActivations: targetHidden,
            retainActivations: retainHidden,
            winsorQuantile: config.mpoa.winsorQuantile
        )
        var slices: [MLXArray] = []
        slices.reserveCapacity(total)
        for e in 0 ..< total {
            if selectedSet.contains(e) {
                slices.append(try applyMPOA(weight: expertsDownProj[e], direction: direction, config: config.mpoa))
            } else {
                slices.append(MoEHardExcision.cloneDetached(expertsDownProj[e]))
            }
        }
        let stacked = MLX.stacked(slices, axis: 0)
        eval(stacked)
        return (stacked, selected, direction)
    }

    public static func detectRASABypass(
        preRouterLogits: MLXArray,
        postRouterLogits: MLXArray,
        abliteratedExperts: [Int],
        topK: Int,
        threshold: Double = 0.10
    ) throws(HardExcisionError) -> RASABypassReport {
        try MoEHardExcision.validateFinite(preRouterLogits, name: "preRouterLogits")
        try MoEHardExcision.validateFinite(postRouterLogits, name: "postRouterLogits")
        guard preRouterLogits.ndim == 2, preRouterLogits.shape == postRouterLogits.shape else {
            throw .shapeMismatch(expected: "matching 2D router logits [N, E]", actual: "\(preRouterLogits.shape) vs \(postRouterLogits.shape)")
        }
        let preMass = try meanTopKMassOnExperts(logits: preRouterLogits, targetExperts: abliteratedExperts, topK: topK)
        let postMass = try meanTopKMassOnExperts(logits: postRouterLogits, targetExperts: abliteratedExperts, topK: topK)
        let shift = max(0.0, preMass - postMass)
        return RASABypassReport(
            abliteratedExperts: abliteratedExperts.sorted(),
            preTargetRoutingMass: preMass,
            postTargetRoutingMass: postMass,
            bypassShift: shift,
            bypassDetected: shift > threshold
        )
    }

    private static func meanTopKMassOnExperts(
        logits: MLXArray,
        targetExperts: [Int],
        topK: Int
    ) throws(HardExcisionError) -> Double {
        let tokens = logits.dim(0)
        let experts = logits.dim(1)
        let allIndices = Array(0 ..< experts)
        let targetSet = Set(targetExperts)
        let f32 = logits.asType(.float32)
        eval(f32)
        let raw = f32.asArray(Float.self)
        var totalMass = 0.0
        for t in 0 ..< tokens {
            let off = t * experts
            let row = (0 ..< experts).map { Double(raw[off + $0]) }
            let routed = try HardExcisionSelectionPlanner.rerouteScores(
                logits: row, retainedIndices: allIndices, topK: topK, scaleRule: .preserveRenorm
            )
            for (pos, idx) in routed.globalIndices.enumerated() where targetSet.contains(idx) {
                totalMass += routed.weights[pos]
            }
        }
        return totalMass / Double(max(1, tokens))
    }
}
