import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct PhaseMoEMLXResult {
    public let allowedExperts: MLXArray
    public let indices: MLXArray
    public let weights: MLXArray
    public let blockScores: MLXArray

    public init(allowedExperts: MLXArray, indices: MLXArray, weights: MLXArray, blockScores: MLXArray) {
        self.allowedExperts = allowedExperts
        self.indices = indices
        self.weights = weights
        self.blockScores = blockScores
    }
}

public enum PhaseMoEMLX {
    public static func applyBlockCap(
        logits: MLXArray,
        config: PhaseMoEConfig
    ) throws(MoEActivationAndStreamingError) -> PhaseMoEMLXResult {
        try config.validate()
        guard logits.ndim == 2 || logits.ndim == 3 else { throw .raggedLogits }
        let numExperts = logits.dim(-1)
        guard logits.size > 0, numExperts > 0 else { throw .emptyLogits }

        let f32 = logits.asType(.float32)
        guard logits.dtype == .float16 || logits.dtype == .bfloat16 || logits.dtype == .float32 else {
            throw .nonFiniteValue
        }
        let finiteCheck = MLX.all(MLX.isFinite(f32))
        eval(finiteCheck)
        guard finiteCheck.item(Bool.self) else { throw .nonFiniteValue }

        let cap = min(config.maxBlockExperts, numExperts)
        let effectiveTopK = min(config.topK, cap)
        let flatLogits = f32.reshaped(-1, numExperts)
        let rawProbs = softmax(flatLogits, axis: -1)
        let blockScores = rawProbs.sum(axis: 0)
        let allowedExperts = stopGradient(argSort(-blockScores, axis: 0)[..<cap]).asType(.int32)

        let allowedLogits = flatLogits.take(allowedExperts, axis: -1)
        let maskedProbs = softmax(allowedLogits, axis: -1)
        let localIdx = stopGradient(argSort(-maskedProbs, axis: -1)[0..., ..<effectiveTopK]).asType(.int32)
        let globalIdx = allowedExperts.take(localIdx.reshaped(-1), axis: 0)
        var weights = takeAlong(maskedProbs, localIdx, axis: -1)
        if config.normalizeTopK {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + Float(1e-20))
        }
        if config.routedScalingFactor != 1.0 {
            weights = weights * config.routedScalingFactor
        }

        let outShape = Array(logits.shape.dropLast()) + [effectiveTopK]
        return PhaseMoEMLXResult(
            allowedExperts: allowedExperts,
            indices: globalIdx.reshaped(outShape),
            weights: weights.reshaped(outShape),
            blockScores: blockScores
        )
    }
}

public struct EmbedKVMLXEncoded: Sendable, Equatable {
    public let stream: EmbedKVEncodedStream
    public let originalShape: [Int]
    public let originalDType: DType
    public let seed: UInt64

    public init(
        stream: EmbedKVEncodedStream,
        originalShape: [Int],
        originalDType: DType,
        seed: UInt64
    ) {
        self.stream = stream
        self.originalShape = originalShape
        self.originalDType = originalDType
        self.seed = seed
    }
}

public enum EmbedKVMLX {
    public static let defaultSeed: UInt64 = 0xE3BE_D000_0001

    public static func encode(
        _ x: MLXArray,
        config: EmbedKVConfig,
        seed: UInt64 = defaultSeed
    ) throws(EmbedKVAndStrideKVError) -> EmbedKVMLXEncoded {
        try config.validate()
        guard x.ndim >= 1, x.dim(-1) == config.headDim else { throw .shapeMismatch }
        let origType = x.dtype
        guard origType == .float16 || origType == .bfloat16 || origType == .float32 else {
            throw .nonFiniteValue
        }
        guard x.size > 0 else {
            let emptyStream = try EmbedKVCodecCore.encodeHost(rows: [], config: config)
            return EmbedKVMLXEncoded(stream: emptyStream, originalShape: x.shape, originalDType: origType, seed: seed)
        }
        let buffers = try makeBuffers(blockSize: config.blockSize, seed: seed)
        let f32 = x.asType(.float32)
        let finiteCheck = MLX.all(MLX.isFinite(f32))
        eval(finiteCheck)
        guard finiteCheck.item(Bool.self) else { throw .nonFiniteValue }

        let rotated = FusedKroneckerRHT.forward(
            f32.reshaped(-1, config.blockSize),
            buffers: buffers,
            outputDType: .float32
        ).reshaped(-1, config.headDim)
        eval(rotated)
        let stream = try EmbedKVCodecCore.encodeHost(rows: rotated.asArray(Float.self), config: config)
        return EmbedKVMLXEncoded(stream: stream, originalShape: x.shape, originalDType: origType, seed: seed)
    }

    public static func decodePrefix(
        _ encoded: EmbedKVMLXEncoded,
        targetBPE: Double
    ) throws(EmbedKVAndStrideKVError) -> MLXArray {
        let config = encoded.stream.config
        let decodedFlat = try EmbedKVCodecCore.decodeHostPrefix(stream: encoded.stream, targetBPE: targetBPE)
        guard encoded.stream.rowCount > 0, targetBPE > 0.0 else {
            return MLXArray.zeros(encoded.originalShape, dtype: encoded.originalDType)
        }
        var shapeProduct = 1
        for dim in encoded.originalShape {
            guard dim >= 0 else { throw .shapeMismatch }
            let (next, ov) = shapeProduct.multipliedReportingOverflow(by: dim)
            guard !ov else { throw .shapeMismatch }
            shapeProduct = next
        }
        let (expectedElems, eOv) = encoded.stream.rowCount.multipliedReportingOverflow(by: config.headDim)
        guard !eOv, shapeProduct == expectedElems else { throw .shapeMismatch }
        let buffers = try makeBuffers(blockSize: config.blockSize, seed: encoded.seed)
        let blocksPerRow = config.headDim / config.blockSize
        let rotated = MLXArray(decodedFlat, [encoded.stream.rowCount * blocksPerRow, config.blockSize])
        let restored = FusedKroneckerRHT.inverse(
            rotated,
            buffers: buffers,
            outputDType: encoded.originalDType
        )
        return restored.reshaped(encoded.originalShape)
    }

    package static func rotateForward(
        _ x: MLXArray,
        blockSize: Int,
        seed: UInt64 = defaultSeed
    ) throws(EmbedKVAndStrideKVError) -> (rotated: MLXArray, signs: [Float]) {
        guard x.ndim >= 1, blockSize >= 2, (blockSize & (blockSize - 1)) == 0, x.dim(-1).isMultiple(of: blockSize) else {
            throw .invalidBlockSize
        }
        let buffers = try makeBuffers(blockSize: blockSize, seed: seed)
        let rotated = FusedKroneckerRHT.forward(
            x.asType(.float32).reshaped(-1, blockSize),
            buffers: buffers,
            outputDType: .float32
        ).reshaped(x.shape)
        return (rotated, buffers.spec.signsValues)
    }

    private static func makeBuffers(
        blockSize: Int,
        seed: UInt64
    ) throws(EmbedKVAndStrideKVError) -> FusedKroneckerRHT.Buffers {
        guard blockSize >= 2,
              blockSize <= FusedKroneckerRHT.maxMetalHadamardWidth,
              (blockSize & (blockSize - 1)) == 0,
              let spec = FusedKroneckerRHT.Spec(dimension: blockSize, seed: seed)
        else {
            throw .invalidBlockSize
        }
        return FusedKroneckerRHT.Buffers(spec: spec)
    }
}

public struct StrideKVAttentionInput {
    public let queries: MLXArray
    public let keys: MLXArray
    public let values: MLXArray
    public let scale: Float
    public let stepIndex: Int
    public let config: StrideKVConfig
    public var mask: MLXFast.ScaledDotProductAttentionMaskMode

    public init(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        stepIndex: Int,
        config: StrideKVConfig = StrideKVConfig()
    ) {
        self.queries = queries
        self.keys = keys
        self.values = values
        self.scale = scale
        self.stepIndex = stepIndex
        self.config = config
        self.mask = .none
    }

    public func withMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Self {
        var copy = self
        copy.mask = mask
        return copy
    }
}

public enum StrideKVMLX {
    public static func attendStep(
        _ input: StrideKVAttentionInput,
        state: inout StrideKVSequenceState
    ) throws(EmbedKVAndStrideKVError) -> (output: MLXArray, plan: StrideKVStepPlan) {
        let dims = try validateShapes(input)
        try input.config.validate()
        guard input.stepIndex >= 0 else { throw .invalidStepIndex }
        let isUnmasked: Bool
        if case .none = input.mask { isUnmasked = true } else { isUnmasked = false }
        if dims.qLen != 1 || !isUnmasked {
            let invalidated = dims.seqLen < state.lastSeqLen || state.cachedMiddleBlocks != nil
            state.lastSeqLen = dims.seqLen
            state.cachedMiddleBlocks = nil
            state.lastRefreshStep = nil
            state.cachedBatch = nil
            state.cachedKVHeads = nil
            let dense = denseAttend(input)
            let plan = StrideKVStepPlan(middleRange: 0 ..< 0, shouldRefresh: false, useDenseBypass: true, sinkAndRecentOnly: false, invalidatedCache: invalidated, selectedMiddleBlocks: nil)
            return (dense, plan)
        }
        var plan = try StrideKVReusePlanner.plan(seqLen: dims.seqLen, stepIndex: input.stepIndex, config: input.config, state: &state)
        if plan.useDenseBypass { return (denseAttend(input), plan) }
        if plan.sinkAndRecentOnly { return (attendFixedOnly(input, dims: dims), plan) }
        let (chosen, updatedPlan) = resolveMiddleBlocks(input, dims: dims, plan: plan, state: &state)
        plan = updatedPlan
        let rows = try buildSparseRows(chosen: chosen, dims: dims, config: input.config, windowStart: plan.middleRange.upperBound * input.config.blockTokens)
        return (attendIndices(input, dims: dims, rows: rows), plan)
    }

    private static func denseAttend(_ input: StrideKVAttentionInput) -> MLXArray {
        MLXFast.scaledDotProductAttention(queries: input.queries, keys: input.keys, values: input.values, scale: input.scale, mask: input.mask)
    }

    private static func attendFixedOnly(_ input: StrideKVAttentionInput, dims: AttentionDims) -> MLXArray {
        let fixed = fixedSinkRecentIndices(seqLen: dims.seqLen, config: input.config, tailStart: dims.seqLen - input.config.recentTokens)
        guard !fixed.isEmpty else {
            return MLXArray.zeros([dims.batch, input.queries.dim(1), dims.qLen, dims.headDim], dtype: input.queries.dtype)
        }
        return attendIndices(input, dims: dims, rows: makeFixedRows(fixed, batch: dims.batch, kvHeads: dims.kvHeads))
    }

    private static func resolveMiddleBlocks(
        _ input: StrideKVAttentionInput,
        dims: AttentionDims,
        plan: StrideKVStepPlan,
        state: inout StrideKVSequenceState
    ) -> (MLXArray, StrideKVStepPlan) {
        let expectedCount = dims.batch * dims.kvHeads * input.config.topK
        let shapeMatch = state.cachedBatch == dims.batch && state.cachedKVHeads == dims.kvHeads
        if plan.shouldRefresh || !shapeMatch || plan.selectedMiddleBlocks?.count != expectedCount {
            let chosen = refreshTopBlocks(input, dims: dims, middle: plan.middleRange)
            eval(chosen)
            StrideKVReusePlanner.recordRefresh(blocks: chosen.asArray(Int32.self), seqLen: dims.seqLen, stepIndex: input.stepIndex, state: &state)
            state.cachedBatch = dims.batch
            state.cachedKVHeads = dims.kvHeads
            let refreshed = StrideKVStepPlan(middleRange: plan.middleRange, shouldRefresh: true, useDenseBypass: false, sinkAndRecentOnly: false, invalidatedCache: plan.invalidatedCache, selectedMiddleBlocks: nil)
            return (chosen, refreshed)
        }
        let cached = plan.selectedMiddleBlocks ?? []
        return (MLXArray(cached, [dims.batch, dims.kvHeads, input.config.topK]).asType(.int32), plan)
    }

    private static func buildSparseRows(
        chosen: MLXArray,
        dims: AttentionDims,
        config: StrideKVConfig,
        windowStart: Int
    ) throws(EmbedKVAndStrideKVError) -> MLXArray {
        guard let blockTok32 = Int32(exactly: config.blockTokens) else { throw .invalidBlockSize }
        let blockSteps = MLXArray(Int32(0) ..< blockTok32).reshaped(1, 1, 1, -1)
        let blockRows = (chosen.expandedDimensions(axis: -1) * blockTok32 + blockSteps)
            .reshaped(dims.batch, dims.kvHeads, -1)
        let fixed = fixedSinkRecentIndices(seqLen: dims.seqLen, config: config, tailStart: windowStart)
        if fixed.isEmpty {
            return blockRows.expandedDimensions(axis: -1)
        }
        return concatenated([makeFixedRows(fixed, batch: dims.batch, kvHeads: dims.kvHeads), blockRows], axis: -1)
            .expandedDimensions(axis: -1)
    }

    private struct AttentionDims {
        let batch: Int
        let kvHeads: Int
        let qLen: Int
        let seqLen: Int
        let headDim: Int
    }

    private static func validateShapes(_ input: StrideKVAttentionInput) throws(EmbedKVAndStrideKVError) -> AttentionDims {
        guard input.queries.ndim == 4, input.keys.ndim == 4, input.values.ndim == 4 else { throw .shapeMismatch }
        guard input.keys.shape == input.values.shape else { throw .shapeMismatch }
        let (batch, hQ, qLen, headDim) = (input.queries.dim(0), input.queries.dim(1), input.queries.dim(2), input.queries.dim(3))
        let (kBatch, hKV, seqLen, kDim) = (input.keys.dim(0), input.keys.dim(1), input.keys.dim(2), input.keys.dim(3))
        guard batch > 0, hQ > 0, qLen > 0, headDim > 0,
              kBatch == batch, hKV > 0, seqLen > 0, kDim == headDim,
              hQ.isMultiple(of: hKV)
        else {
            throw .shapeMismatch
        }
        guard input.scale.isFinite, input.scale > 0 else { throw .nonFiniteValue }
        for arr in [input.queries, input.keys, input.values] {
            guard arr.dtype == .float16 || arr.dtype == .bfloat16 || arr.dtype == .float32 else { throw .nonFiniteValue }
        }
        return AttentionDims(batch: batch, kvHeads: hKV, qLen: qLen, seqLen: seqLen, headDim: headDim)
    }

    private static func refreshTopBlocks(
        _ input: StrideKVAttentionInput,
        dims: AttentionDims,
        middle: Range<Int>
    ) -> MLXArray {
        let blockTokens = input.config.blockTokens
        let complete = dims.seqLen / blockTokens
        let blocks = input.keys[.ellipsis, 0 ..< (complete * blockTokens), 0...]
            .reshaped(dims.batch, dims.kvHeads, complete, blockTokens, dims.headDim)
        let upper = blocks.max(axis: 3)
        let lower = blocks.min(axis: 3)
        return QuestKVCache.topBlocks(
            input.queries,
            upper: upper,
            lower: lower,
            middle: middle,
            topK: input.config.topK
        )
    }

    private static func fixedSinkRecentIndices(seqLen: Int, config: StrideKVConfig, tailStart: Int) -> [Int32] {
        let sinkEnd = min(config.sinkTokens, seqLen)
        let clampedTail = min(seqLen, max(sinkEnd, tailStart))
        var list: [Int32] = []
        list.reserveCapacity(sinkEnd + (seqLen - clampedTail))
        for idx in 0 ..< sinkEnd { list.append(Int32(idx)) }
        for idx in clampedTail ..< seqLen { list.append(Int32(idx)) }
        return list
    }

    private static func makeFixedRows(_ fixed: [Int32], batch: Int, kvHeads: Int) -> MLXArray {
        broadcast(MLXArray(fixed).reshaped(1, 1, -1), to: [batch, kvHeads, fixed.count])
    }

    private static func attendIndices(
        _ input: StrideKVAttentionInput,
        dims: AttentionDims,
        rows: MLXArray
    ) -> MLXArray {
        let idx = rows.ndim == 3 ? rows.expandedDimensions(axis: -1) : rows
        let targetShape = [dims.batch, dims.kvHeads, idx.dim(2), dims.headDim]
        let gatheredK = takeAlong(input.keys, broadcast(idx, to: targetShape), axis: 2)
        let gatheredV = takeAlong(input.values, broadcast(idx, to: targetShape), axis: 2)
        return MLXFast.scaledDotProductAttention(
            queries: input.queries,
            keys: gatheredK,
            values: gatheredV,
            scale: input.scale,
            mask: .none
        )
    }
}
