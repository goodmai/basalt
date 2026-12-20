import BasaltCore
import MLX
import MLXNN

public final class BahdanauAdditiveAttention: Module {
    public let config: AdditiveAttentionConfiguration

    @ModuleInfo(key: "query_proj") public var queryProj: Linear
    @ModuleInfo(key: "key_proj") public var keyProj: Linear
    @ModuleInfo(key: "score_proj") public var scoreProj: Linear

    public init(config: AdditiveAttentionConfiguration) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        self._queryProj.wrappedValue = Linear(valid.queryDim, valid.attentionDim, bias: false)
        self._keyProj.wrappedValue = Linear(valid.keyDim, valid.attentionDim, bias: false)
        self._scoreProj.wrappedValue = Linear(valid.attentionDim, 1, bias: false)
        super.init()
    }

    public func precomputeKeys(_ keys: MLXArray) -> MLXArray {
        precondition(keys.ndim == 3, "BahdanauAdditiveAttention keys must be 3D [B, Tk, Dk], got \(keys.shape)")
        precondition(
            keys.dim(-1) == config.keyDim,
            "BahdanauAdditiveAttention keyDim mismatch: expected \(config.keyDim), got \(keys.dim(-1))"
        )
        return keyProj(keys)
    }

    public func callAsFunction(
        queries: MLXArray,
        keys: MLXArray? = nil,
        values: MLXArray,
        keyMask: MLXArray? = nil,
        precomputedKeys: MLXArray? = nil
    ) -> (context: MLXArray, weights: MLXArray) {
        let projectedKeys = resolveProjectedKeys(keys: keys, precomputedKeys: precomputedKeys)
        validateForwardShapes(queries: queries, projectedKeys: projectedKeys, values: values)

        let projectedQueries = queryProj(queries)
        let combined = projectedQueries.expandedDimensions(axis: 2)
            + projectedKeys.expandedDimensions(axis: 1)
        let energy = MLX.tanh(combined)
        let scores = scoreProj(energy).squeezed(axis: -1).asType(.float32)

        let weightsF32 = maskedSoftmax(scores: scores, keyMask: keyMask)
        let outDType = values.dtype
        let weights = weightsF32.asType(outDType)
        let context = matmul(weights, values)
        return (context: context, weights: weights)
    }
}

extension BahdanauAdditiveAttention {
    private func resolveProjectedKeys(keys: MLXArray?, precomputedKeys: MLXArray?) -> MLXArray {
        if let cached = precomputedKeys {
            return cached
        }
        guard let keys else {
            preconditionFailure("BahdanauAdditiveAttention requires either keys or precomputedKeys")
        }
        return precomputeKeys(keys)
    }

    private func validateForwardShapes(
        queries: MLXArray,
        projectedKeys: MLXArray,
        values: MLXArray
    ) {
        precondition(queries.ndim == 3, "BahdanauAdditiveAttention queries must be 3D [B, Tq, Dq], got \(queries.shape)")
        precondition(
            queries.dim(-1) == config.queryDim,
            "BahdanauAdditiveAttention queryDim mismatch: expected \(config.queryDim), got \(queries.dim(-1))"
        )
        precondition(
            projectedKeys.ndim == 3,
            "BahdanauAdditiveAttention precomputedKeys must be 3D [B, Tk, Da], got \(projectedKeys.shape)"
        )
        precondition(
            projectedKeys.dim(0) == queries.dim(0) && projectedKeys.dim(2) == config.attentionDim,
            "BahdanauAdditiveAttention precomputedKeys shape \(projectedKeys.shape) incompatible with batch \(queries.dim(0)) and attentionDim \(config.attentionDim)"
        )
        precondition(
            values.ndim == 3 && values.dim(0) == queries.dim(0) && values.dim(1) == projectedKeys.dim(1),
            "BahdanauAdditiveAttention values shape \(values.shape) incompatible with [\(queries.dim(0)), \(projectedKeys.dim(1)), Dv]"
        )
    }

    private func maskedSoftmax(scores: MLXArray, keyMask: MLXArray?) -> MLXArray {
        guard let keyMask else {
            return softmax(scores, axis: -1, precise: true)
        }
        let allowed = normalizedKeyMask(
            keyMask,
            batch: scores.dim(0),
            queryLength: scores.dim(1),
            keyLength: scores.dim(2)
        )
        let anyAllowed = allowed.any(axis: -1, keepDims: true)
        let negInf = MLXArray(-Float.infinity, dtype: .float32)
        let zero = MLXArray(Float(0), dtype: .float32)
        let maskedScores = MLX.which(allowed, scores, negInf)
        let safeScores = MLX.which(anyAllowed, maskedScores, zero)
        let rawWeights = softmax(safeScores, axis: -1, precise: true)
        return MLX.which(allowed, rawWeights, zero)
    }

    private func normalizedKeyMask(
        _ keyMask: MLXArray,
        batch: Int,
        queryLength: Int,
        keyLength: Int
    ) -> MLXArray {
        let boolMask = keyMask.dtype == .bool ? keyMask : keyMask.asType(.bool)
        if boolMask.ndim == 2 {
            precondition(
                boolMask.dim(0) == batch && boolMask.dim(1) == keyLength,
                "BahdanauAdditiveAttention keyMask shape \(boolMask.shape) expected [\(batch), \(keyLength)]"
            )
            return boolMask.expandedDimensions(axis: 1)
        }
        precondition(
            boolMask.ndim == 3
                && boolMask.dim(0) == batch
                && (boolMask.dim(1) == 1 || boolMask.dim(1) == queryLength)
                && boolMask.dim(2) == keyLength,
            "BahdanauAdditiveAttention keyMask shape \(boolMask.shape) expected [\(batch), \(keyLength)] or [\(batch), \(queryLength), \(keyLength)]"
        )
        return boolMask
    }
}
