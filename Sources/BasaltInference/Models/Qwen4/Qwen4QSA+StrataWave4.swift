import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4QSACompactTailSnapshot {
    public let compressedKeys: MLXArray?
    public let tailKeys: MLXArray?
    public let offset: Int
    public let compressRatio: Int
}

extension Qwen4QSACache {
    public func compactTailSnapshot() -> Qwen4QSACompactTailSnapshot {
        let maxTailRows = max(0, compressRatio - 1)
        let keptTail: MLXArray? = tailKeys.flatMap { tk in
            guard maxTailRows > 0, tk.dim(1) > 0 else { return nil }
            let count = min(tk.dim(1), maxTailRows)
            let sliced = contiguous(tk[0..., (tk.dim(1) - count)..., 0...])
            return Qwen4StateScrubber.scrub(sliced)
        }
        let cleanCompressed = compressedKeys.map { Qwen4StateScrubber.scrub($0) }
        return Qwen4QSACompactTailSnapshot(
            compressedKeys: cleanCompressed,
            tailKeys: keptTail,
            offset: offset,
            compressRatio: compressRatio
        )
    }

    package func restoreCompactTailSnapshot(
        _ snapshot: Qwen4QSACompactTailSnapshot,
        rotaryEmb: Qwen4RotaryEmbedding,
        kvArrays: [MLXArray],
        dtype: DType
    ) {
        var restored: [MLXArray] = []
        if kvArrays.count >= 2 {
            restored.append(Qwen4StateScrubber.scrub(kvArrays[0]))
            restored.append(Qwen4StateScrubber.scrub(kvArrays[1]))
        }
        if let comp = snapshot.compressedKeys {
            restored.append(Qwen4StateScrubber.scrub(comp))
        }
        if let tk = snapshot.tailKeys, tk.dim(1) > 0 {
            let tailCount = tk.dim(1)
            let start = max(0, snapshot.offset - tailCount)
            let pos = MLXArray(Int32(start) ..< Int32(start + tailCount)).reshaped(1, tailCount)
            let (tCos, tSin) = rotaryEmb.cosSin(positions: pos, dtype: dtype)
            restored.append(Qwen4StateScrubber.scrub(tk))
            restored.append(tCos)
            restored.append(tSin)
        }
        self.state = restored
        self.offset = snapshot.offset
    }
}

public struct Qwen4QSAQueryOnlyRequest {
    public let hiddenStates: MLXArray
    public let cos: MLXArray
    public let sin: MLXArray
    public let cache: KVCache?
    public var sharedMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil
    public var layerIdx: Int = 0
    public var probe: (any ForwardProbe)? = nil

    public init(
        hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?,
        sharedMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil
    ) {
        self.hiddenStates = hiddenStates
        self.cos = cos
        self.sin = sin
        self.cache = cache
        self.sharedMask = sharedMask
    }
}

extension Qwen4Attention {
    package func callAsFunctionQueryOnly(_ request: Qwen4QSAQueryOnlyRequest) -> MLXArray {
        let hiddenStates = request.hiddenStates
        let b = hiddenStates.dim(0)
        let s = hiddenStates.dim(1)
        let qOut = qProj(hiddenStates)
        let qGate = qOut.reshaped(b, s, numHeads, headDim * 2)
        let qNormed = qNorm(qGate[0..., 0..., 0..., ..<headDim]).transposed(0, 2, 1, 3)
        let gate = qGate[0..., 0..., 0..., headDim...].reshaped(b, s, numHeads * headDim)
        let qRot = Qwen4RotaryEmbedding.apply(to: qNormed, cos: request.cos, sin: request.sin, unsqueezeAxis: 1)
        let kvPair = resolvedQueryOnlyKV(from: request.cache, outDType: qRot.dtype)
        guard let (keys, values) = kvPair else {
            return callAsFunction(
                hiddenStates,
                cos: request.cos,
                sin: request.sin,
                cache: request.cache,
                layerIdx: request.layerIdx,
                probe: request.probe
            )
        }
        let kvLen = keys.dim(2)
        let pastOffset = max(0, (request.cache?.offset ?? kvLen) - s)
        let qsaMask = request.sharedMask ?? indexer?.selectMaskReadOnly(
            hiddenStates: hiddenStates,
            cos: request.cos,
            sin: request.sin,
            pastOffset: pastOffset,
            kvLength: kvLen,
            cache: request.cache as? Qwen4QSACache
        ) ?? (s == 1 ? .none : .causal)
        return finishQueryAttention(qRot: qRot, keys: keys, values: values, gate: gate, mask: qsaMask)
    }

    package func callAsFunctionCapturingMask(_ request: Qwen4QSAQueryOnlyRequest) -> (output: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode) {
        let hiddenStates = request.hiddenStates
        let b = hiddenStates.dim(0)
        let s = hiddenStates.dim(1)
        let qOut = qProj(hiddenStates)
        let kOut = kProj(hiddenStates)
        let vOut = vProj(hiddenStates)
        let qGate = qOut.reshaped(b, s, numHeads, headDim * 2)
        let qNormed = qNorm(qGate[0..., 0..., 0..., ..<headDim]).transposed(0, 2, 1, 3)
        let gate = qGate[0..., 0..., 0..., headDim...].reshaped(b, s, numHeads * headDim)
        let kNormed = kNorm(kOut.reshaped(b, s, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vOut.reshaped(b, s, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let qRot = Qwen4RotaryEmbedding.apply(to: qNormed, cos: request.cos, sin: request.sin, unsqueezeAxis: 1)
        let kRot = Qwen4RotaryEmbedding.apply(to: kNormed, cos: request.cos, sin: request.sin, unsqueezeAxis: 1)
        let pastOffset = request.cache?.offset ?? 0
        if let qsaCache = request.cache as? Qwen4QSACache {
            qsaCache.prepareStepCheckpoints(tokenCount: s, pastOffset: pastOffset)
        }
        let (keys, values) = request.cache?.update(keys: kRot, values: v) ?? (kRot, v)
        let qsaMask = indexer?.selectMask(
            hiddenStates: hiddenStates,
            cos: request.cos,
            sin: request.sin,
            pastOffset: pastOffset,
            kvLength: keys.dim(2),
            cache: request.cache as? Qwen4QSACache
        ) ?? (s == 1 ? .none : .causal)
        let out = finishQueryAttention(qRot: qRot, keys: keys, values: values, gate: gate, mask: qsaMask)
        return (out, qsaMask)
    }

    package func callAsFunctionUsingSharedMask(_ request: Qwen4QSAQueryOnlyRequest) -> MLXArray {
        let hiddenStates = request.hiddenStates
        let b = hiddenStates.dim(0)
        let s = hiddenStates.dim(1)
        let qOut = qProj(hiddenStates)
        let kOut = kProj(hiddenStates)
        let vOut = vProj(hiddenStates)
        let qGate = qOut.reshaped(b, s, numHeads, headDim * 2)
        let qNormed = qNorm(qGate[0..., 0..., 0..., ..<headDim]).transposed(0, 2, 1, 3)
        let gate = qGate[0..., 0..., 0..., headDim...].reshaped(b, s, numHeads * headDim)
        let kNormed = kNorm(kOut.reshaped(b, s, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vOut.reshaped(b, s, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let qRot = Qwen4RotaryEmbedding.apply(to: qNormed, cos: request.cos, sin: request.sin, unsqueezeAxis: 1)
        let kRot = Qwen4RotaryEmbedding.apply(to: kNormed, cos: request.cos, sin: request.sin, unsqueezeAxis: 1)
        let pastOffset = request.cache?.offset ?? 0
        if let qsaCache = request.cache as? Qwen4QSACache {
            qsaCache.prepareStepCheckpoints(tokenCount: s, pastOffset: pastOffset)
        }
        let (keys, values) = request.cache?.update(keys: kRot, values: v) ?? (kRot, v)
        let qsaMask = request.sharedMask ?? indexer?.selectMask(
            hiddenStates: hiddenStates,
            cos: request.cos,
            sin: request.sin,
            pastOffset: pastOffset,
            kvLength: keys.dim(2),
            cache: request.cache as? Qwen4QSACache
        ) ?? (s == 1 ? .none : .causal)
        return finishQueryAttention(qRot: qRot, keys: keys, values: values, gate: gate, mask: qsaMask)
    }

    private func finishQueryAttention(
        qRot: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gate: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let attended = MLXFast.scaledDotProductAttention(
            queries: qRot,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask
        )
        let b = qRot.dim(0)
        let s = qRot.dim(2)
        let out = attended.transposed(0, 2, 1, 3).reshaped(b, s, numHeads * headDim)
        let gated = training ? (out * sigmoid(gate)) : compiledQwen4MulSigmoid(out, gate)
        return oProj(gated)
    }

    package func updateStateOnly(
        _ hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?
    ) {
        let b = hiddenStates.dim(0)
        let s = hiddenStates.dim(1)
        let kOut = kProj(hiddenStates)
        let vOut = vProj(hiddenStates)
        let kNormed = kNorm(kOut.reshaped(b, s, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vOut.reshaped(b, s, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let kRot = Qwen4RotaryEmbedding.apply(to: kNormed, cos: cos, sin: sin, unsqueezeAxis: 1)
        _ = cache?.update(keys: kRot, values: v)
        if let qsaCache = cache as? Qwen4QSACache, let indexer {
            let qk = indexer.projectQK(hiddenStates)
            let qDim = indexer.nHeads * indexer.headDim
            let kRaw = qk[0..., 0..., qDim...]
            _ = qsaCache.appendIndexerStates(keys: kRaw, cos: cos, sin: sin) { blocks, gCos, gSin in
                indexer.compressGroupTensor(blocks, groupCos: gCos, groupSin: gSin)
            }
        }
    }

    private func resolvedQueryOnlyKV(from cache: KVCache?, outDType: DType) -> (MLXArray, MLXArray)? {
        if let qsaCache = cache as? Qwen4QSACache, qsaCache.kvQuantMode != .fp16 {
            return qsaCache.dequantizedKV(outDType: outDType)
        }
        let state = cache?.state ?? []
        guard state.count >= 2 else { return nil }
        return (state[0], state[1])
    }
}

extension Qwen4QSAIndexer {

    package func selectMaskReadOnly(
        hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        pastOffset: Int,
        kvLength: Int,
        cache: Qwen4QSACache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let qk = projectQK(hiddenStates)
        let b = qk.dim(0)
        let s = qk.dim(1)
        let qDim = nHeads * headDim
        let compressed = cache?.compressedKeys
        let totalPositions = pastOffset + s
        guard totalPositions > tokenBudget + compressRatio - 1, let compressed else {
            return s == 1 ? .none : .causal
        }
        let qRaw = qk[0..., 0..., ..<qDim].reshaped(b, s, nHeads, headDim)
        let qRot = Qwen4RotaryEmbedding.apply(to: qLayerNorm(qRaw), cos: cos, sin: sin, unsqueezeAxis: 2)
        return .array(readOnlySparseMask(
            queries: qRot,
            compressedKeys: compressed,
            pastOffset: pastOffset,
            kvLength: kvLength
        ))
    }

    private func readOnlySparseMask(
        queries: MLXArray,
        compressedKeys: MLXArray,
        pastOffset: Int,
        kvLength: Int
    ) -> MLXArray {
        let b = queries.dim(0)
        let s = queries.dim(1)
        let gTotal = compressedKeys.dim(1)
        let scale = 1.0 / Float(headDim).squareRoot()
        let rawScores = matmul(
            queries.asType(.float32),
            compressedKeys.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 1)
        )
        let scores = maximum(rawScores, 0).sum(axis: -2) * scale
        let linds = MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s, 1)
        let queryCounts = linds + 1
        let completeGroups = MLX.floorDivide(queryCounts, Int32(compressRatio))
        let groupIds = MLXArray(Int32(0) ..< Int32(gTotal)).reshaped(1, 1, gTotal)
        let validGroups = broadcast(groupIds .< completeGroups, to: [b, s, gTotal])
        let maskedScores = MLX.where(validGroups, scores, MLXArray(-Float.infinity))
        let groupBudget = min(max(1, tokenBudget / compressRatio), gTotal)
        let topIdx = argSort(-maskedScores, axis: -1)[0..., 0..., ..<groupBudget]
        let validSelected = takeAlong(validGroups, topIdx, axis: -1)
        let selectedGroups = putAlong(
            MLXArray.zeros([b, s, gTotal], dtype: .bool),
            topIdx,
            values: validSelected,
            axis: -1
        )
        let expandedBlocks = repeated(selectedGroups, count: compressRatio, axis: -1)
        let blockCover = gTotal * compressRatio
        let paddedBlocks: MLXArray
        if blockCover < kvLength {
            let tailPad = MLXArray.zeros([b, s, kvLength - blockCover], dtype: .bool)
            paddedBlocks = concatenated([expandedBlocks, tailPad], axis: -1)
        } else {
            paddedBlocks = expandedBlocks[0..., 0..., ..<kvLength]
        }
        let kPos = MLXArray(Int32(0) ..< Int32(kvLength)).reshaped(1, 1, kvLength)
        let tailStart = completeGroups * Int32(compressRatio)
        let tailMask = (kPos .>= tailStart) & (kPos .< queryCounts)
        return (paddedBlocks | tailMask).expandedDimensions(axis: 1)
    }
}

public enum Qwen4QSAPrefillPlanner {
    public static func planSlices(
        store: Qwen4MFlashKVStore,
        pos0: Int,
        tokenCount: Int,
        selectedIds: [Int32],
        budget: Int
    ) -> [Range<Int>] {
        let req = MFlashPrefillSliceRequest(
            pos0: pos0,
            totalTokens: tokenCount,
            selectedIds: selectedIds,
            budget: budget,
            geometry: MFlashPrefillGeometry(
                blockCells: store.config.blockCells,
                maxBatchBlocks: store.config.maxBatchBlocks,
                logicalBlockCount: store.config.logicalBlockCount
            )
        )
        return MFlashPrefillSlicePlanner.partitionSlices(request: req)
    }
}
