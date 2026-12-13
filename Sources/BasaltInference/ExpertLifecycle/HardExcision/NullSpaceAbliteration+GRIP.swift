import BasaltCore
import Foundation
import MLX

extension NullSpaceAbliteration {
    public static func buildGRIPRouterProjectors(
        retainHidden: MLXArray,
        routerWeight: MLXArray,
        topK: Int,
        eigenThreshold: Float = 1e-2
    ) throws(HardExcisionError) -> [MLXArray] {
        try MoEHardExcision.validateFinite(retainHidden, name: "retainHidden")
        try MoEHardExcision.validateFinite(routerWeight, name: "routerWeight")
        guard retainHidden.ndim == 2, routerWeight.ndim == 2, retainHidden.dim(1) == routerWeight.dim(1) else {
            throw .shapeMismatch(expected: "retainHidden [N, D] and routerWeight [E, D]", actual: "\(retainHidden.shape) vs \(routerWeight.shape)")
        }
        let tokens = retainHidden.dim(0)
        let dModel = retainHidden.dim(1)
        let experts = routerWeight.dim(0)
        guard topK > 0, topK <= experts else {
            throw .invalidExpertCount(total: experts, remove: 0, topK: topK)
        }
        let scores = MLX.matmul(retainHidden.asType(.float32), routerWeight.asType(.float32).T)
        eval(scores)
        let vals = scores.asArray(Float.self)
        var tokenBuckets = Array(repeating: [Int32](), count: experts)
        for t in 0 ..< tokens {
            let off = t * experts
            let ranked = (0 ..< experts).sorted { lhs, rhs in
                let a = vals[off + lhs]
                let b = vals[off + rhs]
                if a != b { return a > b }
                return lhs < rhs
            }
            for e in ranked.prefix(topK) {
                tokenBuckets[e].append(Int32(t))
            }
        }
        return try (0 ..< experts).map { e throws(HardExcisionError) -> MLXArray in
            if tokenBuckets[e].isEmpty { return MLXArray.eye(dModel, dtype: .float32) }
            return try computeNullSpaceProjector(retainedKeys: retainHidden[MLXArray(tokenBuckets[e])].T, eigenThreshold: eigenThreshold)
        }
    }

    public static func projectGRIPRouterGradients(
        routerGrad: MLXArray,
        projectors: [MLXArray]
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(routerGrad, name: "routerGrad")
        guard routerGrad.ndim == 2, routerGrad.dim(0) == projectors.count else {
            throw .shapeMismatch(expected: "routerGrad [\(projectors.count), D]", actual: "\(routerGrad.shape)")
        }
        let dModel = routerGrad.dim(1)
        let g32 = routerGrad.asType(.float32)
        let projectedRows = (0 ..< projectors.count).map { j -> MLXArray in
            MLX.matmul(projectors[j], g32[j].reshaped([dModel, 1])).reshaped([dModel])
        }
        let stacked = MLX.stacked(projectedRows, axis: 0).asType(routerGrad.dtype)
        eval(stacked)
        return stacked
    }
}
