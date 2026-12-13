import BasaltCore
import Foundation
import MLX

public struct PyramidSparseAttentionResult {
    public let output: MLXArray
    public let plan: PyramidRoutePlan

    public init(output: MLXArray, plan: PyramidRoutePlan) {
        self.output = output
        self.plan = plan
    }
}

public enum PyramidSparseAttentionMLX {
    public static func forward(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        causal: Bool = true,
        config: PyramidSparseAttentionConfig = PyramidSparseAttentionConfig()
    ) -> PyramidSparseAttentionResult {
        let keyLen = keys.dim(2)
        let scores = estimateBlockImportance(queries: queries, keys: keys, blockSize: config.blockSize)
        let plan = PyramidSparseAttentionPlanner.plan(
            keyLength: keyLen,
            blockImportanceScores: scores,
            config: config
        )
        if plan.isDenseExact {
            let dense = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: keys,
                values: values,
                scale: scale,
                mask: causal ? .causal : .none
            )
            return PyramidSparseAttentionResult(output: dense, plan: plan)
        }
        let assembled = assemblePyramidKV(keys: keys, values: values, plan: plan)
        let qLen = queries.dim(2)
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode
        if causal, qLen > 1 {
            let mask = buildCausalPositionMask(
                queryLength: qLen,
                keyLength: keyLen,
                selectedKeyPositions: assembled.positions,
                dtype: queries.dtype
            )
            maskMode = .array(mask)
        } else {
            maskMode = .none
        }
        let out = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: assembled.keys,
            values: assembled.values,
            scale: scale,
            mask: maskMode
        )
        return PyramidSparseAttentionResult(output: out, plan: plan)
    }

    private static func estimateBlockImportance(
        queries: MLXArray,
        keys: MLXArray,
        blockSize: Int
    ) -> [Float] {
        let keyLen = keys.dim(2)
        guard keyLen > 0, blockSize > 0 else { return [] }
        let lastQ = queries[0..., 0..., (queries.dim(2) - 1) ..< queries.dim(2), 0...].asType(.float32)
        let k32 = alignKeyHeads(keys.asType(.float32), targetHeads: lastQ.dim(1))
        let rawScores = MLX.matmul(lastQ, k32.transposed(0, 1, 3, 2)).mean(axes: [0, 1, 2])
        eval(rawScores)
        let tokenScores = rawScores.asArray(Float.self)
        var blockScores: [Float] = []
        var start = 0
        while start < tokenScores.count {
            let end = min(tokenScores.count, start + blockSize)
            var peak = -Float.greatestFiniteMagnitude
            for idx in start ..< end {
                let s = tokenScores[idx]
                if s.isFinite { peak = max(peak, s) }
            }
            blockScores.append(peak)
            start = end
        }
        return blockScores
    }

    private static func alignKeyHeads(_ tensor: MLXArray, targetHeads: Int) -> MLXArray {
        let kvHeads = tensor.dim(1)
        guard kvHeads > 0, targetHeads != kvHeads, targetHeads.isMultiple(of: kvHeads) else {
            return tensor
        }
        let repeatFactor = targetHeads / kvHeads
        return repeated(tensor, count: repeatFactor, axis: 1)
    }

    private static func assemblePyramidKV(
        keys: MLXArray,
        values: MLXArray,
        plan: PyramidRoutePlan
    ) -> (keys: MLXArray, values: MLXArray, positions: [Int]) {
        var keyParts: [MLXArray] = []
        var valueParts: [MLXArray] = []
        var positions: [Int] = []
        for comp in plan.compressedPyramidBlocks {
            let stride = max(1, comp.compressionFactor)
            var cursor = comp.range.lowerBound
            while cursor < comp.range.upperBound {
                let end = min(comp.range.upperBound, cursor + stride)
                keyParts.append(keys[0..., 0..., cursor ..< end, 0...].mean(axis: 2, keepDims: true))
                valueParts.append(values[0..., 0..., cursor ..< end, 0...].mean(axis: 2, keepDims: true))
                positions.append(end - 1)
                cursor = end
            }
        }
        for fine in plan.selectedFineBlocks {
            keyParts.append(keys[0..., 0..., fine.lowerBound ..< fine.upperBound, 0...])
            valueParts.append(values[0..., 0..., fine.lowerBound ..< fine.upperBound, 0...])
            for pos in fine { positions.append(pos) }
        }
        return (
            concatenated(keyParts, axis: 2),
            concatenated(valueParts, axis: 2),
            positions
        )
    }

    private static func buildCausalPositionMask(
        queryLength: Int,
        keyLength: Int,
        selectedKeyPositions: [Int],
        dtype: DType
    ) -> MLXArray {
        let qOffset = max(0, keyLength - queryLength)
        let kCount = selectedKeyPositions.count
        var mask = Array(repeating: Float(0), count: queryLength * kCount)
        for qi in 0 ..< queryLength {
            let qPos = qOffset + qi
            for ki in 0 ..< kCount where selectedKeyPositions[ki] > qPos {
                mask[qi * kCount + ki] = -1e9
            }
        }
        return MLXArray(mask, [1, 1, queryLength, kCount]).asType(dtype)
    }
}

public struct MiniMeshSSRBuffer {
    public private(set) var journal: MiniMeshSSRJournal
    private var states: [MLXArray]

    public init(initialGenerationID: UInt64 = 1) {
        self.journal = MiniMeshSSRJournal(initialGenerationID: initialGenerationID)
        self.states = []
    }

    public mutating func record(state: MLXArray, tokenID: Int32) -> MiniMeshSSRSnapshotMeta {
        let detached = stopGradient(state) + MLXArray(0, dtype: state.dtype)
        eval(detached)
        states.append(detached)
        return journal.recordSnapshot(tokenID: tokenID, byteSize: detached.nbytes)
    }

    public mutating func rollback(keepingAcceptedCount acceptedCount: Int) throws(MiniMeshSSRError) -> MLXArray? {
        _ = try journal.rollback(keepingAcceptedCount: acceptedCount)
        if acceptedCount < states.count {
            states.removeSubrange(acceptedCount ..< states.count)
        }
        return states.last
    }
}

public enum SealKVMLX {
    public static func seal(
        tensor: MLXArray,
        header: SealKVBlockHeader,
        keyBytes: Data
    ) throws(SealKVError) -> SealKVBlock {
        let f32 = tensor.asType(.float32).reshaped([-1])
        eval(f32)
        return try SealKVSealer.seal(values: f32.asArray(Float.self), header: header, keyBytes: keyBytes)
    }

    public static func unseal(
        _ block: SealKVBlock,
        keyBytes: Data,
        dtype: DType = .float32
    ) throws(SealKVError) -> MLXArray {
        let values = try SealKVSealer.unseal(block, keyBytes: keyBytes)
        return MLXArray(values, [block.header.tokenCount, block.header.channelDim]).asType(dtype)
    }
}

public struct SpancastNullKeyResult {
    public let output: MLXArray
    public let positionZeroWeight: MLXArray
    public let nullKeyWeight: MLXArray

    public init(output: MLXArray, positionZeroWeight: MLXArray, nullKeyWeight: MLXArray) {
        self.output = output
        self.positionZeroWeight = positionZeroWeight
        self.nullKeyWeight = nullKeyWeight
    }
}

public enum SpancastNullKeyAttentionMLX {
    public static func forward(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        nullKey: MLXArray,
        scale: Float
    ) -> SpancastNullKeyResult {
        let q32 = queries.asType(.float32)
        let k32 = keys.asType(.float32)
        let v32 = values.asType(.float32)
        let nk32 = nullKey.asType(.float32)
        let zeroV = MLXArray.zeros([v32.dim(0), v32.dim(1), 1, v32.dim(3)], dtype: .float32)
        let allK = concatenated([nk32, k32], axis: 2)
        let allV = concatenated([zeroV, v32], axis: 2)
        let logits = MLX.matmul(q32, allK.transposed(0, 1, 3, 2)) * scale
        let probs = softmax(logits, axis: -1)
        let out = MLX.matmul(probs, allV).asType(queries.dtype)
        let nullWeight = probs[0..., 0..., 0..., 0]
        let pos0Weight = probs[0..., 0..., 0..., 1]
        return SpancastNullKeyResult(output: out, positionZeroWeight: pos0Weight, nullKeyWeight: nullWeight)
    }
}
