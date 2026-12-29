import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct HYV4FlashDFlyVerificationResult: Sendable, Equatable {
    public let acceptedTokens: [Int32]
    public let acceptedCount: Int
    public let rollbackTokens: Int

    public init(acceptedTokens: [Int32], acceptedCount: Int, rollbackTokens: Int) {
        self.acceptedTokens = acceptedTokens
        self.acceptedCount = acceptedCount
        self.rollbackTokens = rollbackTokens
    }
}

public enum HYV4FlashDFlyVerifierCore {
    public static func verifyGreedy(
        draftTokens: [Int32],
        targetGreedyTokens: [Int32]
    ) -> HYV4FlashDFlyVerificationResult {
        let comparable = min(draftTokens.count, targetGreedyTokens.count)
        var acceptedTokens: [Int32] = []
        acceptedTokens.reserveCapacity(comparable + 1)
        var acceptedCount = 0

        for index in 0 ..< comparable {
            let targetToken = targetGreedyTokens[index]
            if draftTokens[index] == targetToken {
                acceptedTokens.append(targetToken)
                acceptedCount += 1
            } else {
                acceptedTokens.append(targetToken)
                return HYV4FlashDFlyVerificationResult(
                    acceptedTokens: acceptedTokens,
                    acceptedCount: acceptedCount,
                    rollbackTokens: draftTokens.count - acceptedCount
                )
            }
        }

        if targetGreedyTokens.count > comparable {
            acceptedTokens.append(targetGreedyTokens[comparable])
        }
        return HYV4FlashDFlyVerificationResult(
            acceptedTokens: acceptedTokens,
            acceptedCount: acceptedCount,
            rollbackTokens: draftTokens.count - acceptedCount
        )
    }

    public static func verifyRejectionSampling(
        draftTokens: [Int32],
        draftProbs: [[Float]],
        targetProbs: [[Float]],
        uniformDraws: [Float],
        fallbackDraws: [Float]
    ) -> HYV4FlashDFlyVerificationResult {
        let comparable = min(draftTokens.count, min(draftProbs.count, targetProbs.count))
        var acceptedTokens: [Int32] = []
        acceptedTokens.reserveCapacity(comparable + 1)
        var acceptedCount = 0

        for index in 0 ..< comparable {
            let targetDist = normalizedDistribution(targetProbs[index], fallbackUniform: true)
            let draftDist = normalizedDistribution(draftProbs[index], fallbackUniform: false)
            let token = Int(draftTokens[index])
            let rawDraw = index < uniformDraws.count ? uniformDraws[index] : 1.0
            if shouldAccept(token: token, targetDist: targetDist, draftDist: draftDist, uniformDraw: rawDraw) {
                acceptedTokens.append(draftTokens[index])
                acceptedCount += 1
            } else {
                let residual = residualDistribution(target: targetDist, draft: draftDist)
                let fallback = drawValue(at: index, in: fallbackDraws)
                acceptedTokens.append(sampleCategorical(probabilities: residual, draw: fallback))
                return HYV4FlashDFlyVerificationResult(
                    acceptedTokens: acceptedTokens,
                    acceptedCount: acceptedCount,
                    rollbackTokens: draftTokens.count - acceptedCount
                )
            }
        }

        if comparable < targetProbs.count {
            let bonusDist = normalizedDistribution(targetProbs[comparable], fallbackUniform: true)
            let bonusDraw = drawValue(at: comparable, in: fallbackDraws)
            acceptedTokens.append(sampleCategorical(probabilities: bonusDist, draw: bonusDraw))
        }
        return HYV4FlashDFlyVerificationResult(
            acceptedTokens: acceptedTokens,
            acceptedCount: acceptedCount,
            rollbackTokens: draftTokens.count - acceptedCount
        )
    }

    package static func residualDistribution(target: [Double], draft: [Double]) -> [Double] {
        let count = target.count
        guard count > 0 else { return [] }
        var residual = [Double](repeating: 0.0, count: count)
        var sum = 0.0
        for index in 0 ..< count {
            let qVal = index < draft.count ? draft[index] : 0.0
            let diff = max(0.0, target[index] - qVal)
            residual[index] = diff
            sum += diff
        }
        if sum > 1e-15, sum.isFinite {
            let inv = 1.0 / sum
            for index in 0 ..< count {
                residual[index] *= inv
            }
            return residual
        }
        return target
    }
}

private extension HYV4FlashDFlyVerifierCore {
    static func normalizedDistribution(_ raw: [Float], fallbackUniform: Bool) -> [Double] {
        guard !raw.isEmpty else { return [] }
        var cleaned = [Double](repeating: 0.0, count: raw.count)
        var sum = 0.0
        for (index, value) in raw.enumerated() where value.isFinite && value > 0 {
            let d = Double(value)
            cleaned[index] = d
            sum += d
        }
        if sum > 0.0, sum.isFinite {
            let inv = 1.0 / sum
            for index in 0 ..< cleaned.count {
                cleaned[index] *= inv
            }
            return cleaned
        }
        guard fallbackUniform else { return cleaned }
        let uniform = 1.0 / Double(raw.count)
        return [Double](repeating: uniform, count: raw.count)
    }

    static func shouldAccept(
        token: Int,
        targetDist: [Double],
        draftDist: [Double],
        uniformDraw: Float
    ) -> Bool {
        guard uniformDraw.isFinite,
              token >= 0,
              token < targetDist.count,
              token < draftDist.count
        else {
            return false
        }
        let pVal = targetDist[token]
        let qVal = draftDist[token]
        let u = max(0.0, Double(uniformDraw))
        return qVal > 0.0 && u < 1.0 && u * qVal < pVal
    }

    static func drawValue(at index: Int, in draws: [Float]) -> Float {
        if index < draws.count {
            return draws[index]
        }
        return draws.last ?? 0.5
    }

    static func sampleCategorical(probabilities: [Double], draw: Float) -> Int32 {
        guard !probabilities.isEmpty else { return 0 }
        let clamped = draw.isFinite ? min(max(Double(draw), 0.0), 1.0 - 1e-15) : 0.0
        var cumulative = 0.0
        var lastPositive = 0
        for (index, prob) in probabilities.enumerated() where prob.isFinite && prob > 0.0 {
            lastPositive = index
            cumulative += prob
            if clamped < cumulative {
                return Int32(index)
            }
        }
        return Int32(lastPositive)
    }
}

package final class HYV4FlashDFlyFusion: Module {
    @ModuleInfo(key: "enorm") package var enorm: RMSNorm
    @ModuleInfo(key: "hnorm") package var hnorm: RMSNorm
    @ModuleInfo(key: "eh_proj") package var ehProj: Linear
    @ParameterInfo(key: "gate") package var gate: MLXArray
    @ParameterInfo(key: "gate1") package var gate1: MLXArray
    @ParameterInfo(key: "gate2") package var gate2: MLXArray

    package init(hiddenSize: Int, rmsNormEps: Float = 1e-5) {
        let dim = max(1, hiddenSize)
        self._enorm.wrappedValue = RMSNorm(dimensions: dim, eps: rmsNormEps)
        self._hnorm.wrappedValue = RMSNorm(dimensions: dim, eps: rmsNormEps)
        self._ehProj.wrappedValue = Linear(dim * 2, dim, bias: false)
        self._gate.wrappedValue = MLXArray.ones([dim], dtype: .float32)
        self._gate1.wrappedValue = MLXArray.zeros([dim], dtype: .float32)
        self._gate2.wrappedValue = MLXArray.zeros([dim], dtype: .float32)
    }
}

extension HYV4FlashDFlyFusion {
    package func callAsFunction(hiddenStates: MLXArray, tokenEmbeddings: MLXArray) -> MLXArray {
        let computeDType = hiddenStates.dtype
        let normedEmb = enorm(tokenEmbeddings)
        let normedHid = hnorm(hiddenStates)
        let projected = ehProj(concatenated([normedEmb, normedHid], axis: -1))
        let fused = gate.asType(.float32) * projected.asType(.float32)
            + gate1.asType(.float32) * normedEmb.asType(.float32)
            + gate2.asType(.float32) * normedHid.asType(.float32)
        return fused.asType(computeDType)
    }
}

package final class HYV4FlashDFlyLogitCorrection: Module {
    package let hiddenSize: Int
    package let vocabSize: Int
    package let rank: Int
    package let numSlots: Int

    @ModuleInfo(key: "down_projs") package var downProjs: [Linear]
    @ModuleInfo(key: "up_projs") package var upProjs: [Linear]
    @ParameterInfo(key: "slot_scale") package var slotScale: MLXArray

    package init(hiddenSize: Int, vocabSize: Int, rank: Int = 128, numSlots: Int = 7) {
        let safeHidden = max(1, hiddenSize)
        let safeVocab = max(1, vocabSize)
        let activeSlots = (rank > 0 && numSlots > 0) ? numSlots : 0
        let activeRank = activeSlots > 0 ? rank : 0
        self.hiddenSize = safeHidden
        self.vocabSize = safeVocab
        self.rank = activeRank
        self.numSlots = activeSlots
        self._downProjs.wrappedValue = (0 ..< activeSlots).map { _ in Linear(safeHidden, activeRank, bias: false) }
        self._upProjs.wrappedValue = (0 ..< activeSlots).map { _ in Linear(activeRank, safeVocab, bias: false) }
        self._slotScale.wrappedValue = activeSlots > 0
            ? MLXArray.ones([activeSlots], dtype: .float32)
            : MLXArray.zeros([0], dtype: .float32)
    }
}

extension HYV4FlashDFlyLogitCorrection {
    package func clampedSlotIndex(_ slotIndex: Int) -> Int {
        let count = min(downProjs.count, upProjs.count)
        guard count > 0 else { return 0 }
        return min(max(0, slotIndex), count - 1)
    }

    package func callAsFunction(
        baseLogits: MLXArray,
        hiddenStates: MLXArray,
        slotIndex: Int
    ) -> MLXArray {
        let count = min(downProjs.count, upProjs.count)
        guard count > 0 else { return baseLogits }
        let idx = clampedSlotIndex(slotIndex)
        let bottleneck = downProjs[idx](hiddenStates)
        let delta = upProjs[idx](bottleneck)
        let scale: MLXArray
        if slotScale.ndim > 0, slotScale.dim(0) > 0 {
            let scaleIdx = min(idx, slotScale.dim(0) - 1)
            scale = slotScale[scaleIdx].asType(.float32)
        } else {
            scale = MLXArray(Float(1.0))
        }
        let corrected = baseLogits.asType(.float32) + delta.asType(.float32) * scale
        return corrected.asType(baseLogits.dtype)
    }
}

private final class HYV4FlashDFlyCombinedCache: KVCache {
    private let targetCache: (any KVCache)?
    private let draftCache: (any KVCache)?

    init(targetCache: (any KVCache)?, draftCache: (any KVCache)?) {
        self.targetCache = targetCache
        self.draftCache = draftCache
    }

    var offset: Int {
        (targetCache?.offset ?? 0) + (draftCache?.offset ?? 0)
    }

    var maxSize: Int? {
        draftCache?.maxSize ?? targetCache?.maxSize
    }

    var isTrimmable: Bool {
        draftCache?.isTrimmable ?? false
    }

    func innerState() -> [MLXArray] {
        (targetCache?.innerState() ?? []) + (draftCache?.innerState() ?? [])
    }

    var state: [MLXArray] {
        get { draftCache?.state ?? [] }
        set { draftCache?.state = newValue }
    }

    var metaState: [String] {
        get { draftCache?.metaState ?? [] }
        set { draftCache?.metaState = newValue }
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let draftPair = draftCache?.update(keys: keys, values: values) ?? (keys, values)
        guard let targetCache,
              targetCache.offset > 0,
              let targetPair = Self.chronologicalTargetKV(from: targetCache),
              Self.isCompatible(target: targetPair, draft: draftPair)
        else {
            return draftPair
        }
        let mergedKeys = concatenated([targetPair.keys.asType(draftPair.0.dtype), draftPair.0], axis: 2)
        let mergedValues = concatenated([targetPair.values.asType(draftPair.1.dtype), draftPair.1], axis: 2)
        return (mergedKeys, mergedValues)
    }

    @discardableResult
    func trim(_ n: Int) -> Int {
        draftCache?.trim(n) ?? 0
    }

    func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        draftCache?.makeMask(n: n, windowSize: windowSize, returnArray: returnArray) ?? (n > 1 ? .causal : .none)
    }

    func copy() -> any KVCache {
        HYV4FlashDFlyCombinedCache(targetCache: targetCache?.copy(), draftCache: draftCache?.copy())
    }

    private static func isCompatible(
        target: (keys: MLXArray, values: MLXArray),
        draft: (MLXArray, MLXArray)
    ) -> Bool {
        let tk = target.keys.shape
        let dk = draft.0.shape
        let tv = target.values.shape
        let dv = draft.1.shape
        return [tk[0], tk[1], tk[3]] == [dk[0], dk[1], dk[3]]
            && [tv[0], tv[1], tv[3]] == [dv[0], dv[1], dv[3]]
    }

    private static func chronologicalTargetKV(from targetCache: any KVCache) -> (keys: MLXArray, values: MLXArray)? {
        let raw = targetCache.state
        guard raw.count >= 2 else { return nil }
        let keys = raw[0]
        let values = raw[1]
        guard keys.ndim == 4, values.ndim == 4, keys.dim(2) > 0, keys.dim(2) == values.dim(2) else {
            return nil
        }
        let unwrapped = (targetCache as? HYV4FlashEngramKVCache)?.base ?? targetCache
        guard unwrapped is RotatingKVCache else {
            return (keys, values)
        }
        let meta = unwrapped.metaState
        guard meta.count >= 7,
              meta[6] == "true",
              let keep = Int(meta[0]),
              let idx = Int(meta[4]),
              keep >= 0,
              idx > keep,
              idx < keys.dim(2)
        else {
            return (keys, values)
        }
        return (reorderRing(keys, keep: keep, idx: idx), reorderRing(values, keep: keep, idx: idx))
    }

    private static func reorderRing(_ array: MLXArray, keep: Int, idx: Int) -> MLXArray {
        if keep == 0 {
            return concatenated([array[0..., 0..., idx..., 0...], array[0..., 0..., ..<idx, 0...]], axis: 2)
        }
        return concatenated(
            [
                array[0..., 0..., ..<keep, 0...],
                array[0..., 0..., idx..., 0...],
                array[0..., 0..., keep ..< idx, 0...],
            ],
            axis: 2
        )
    }
}

package final class HYV4FlashDFlyDecoderLayer: Module {
    package let layerIndex: Int
    package let targetKVLayerIndex: Int
    package let attnCausal: Bool

    @ModuleInfo(key: "input_layernorm") package var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "self_attn") package var selfAttn: HYV4FlashAttention
    @ModuleInfo(key: "post_attention_layernorm") package var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "mlp") package var mlp: HYV4FlashDenseMLP

    package init(
        config: HYV4FlashConfiguration,
        layerIndex: Int,
        targetKVLayerIndex: Int,
        intermediateSize: Int,
        attnCausal: Bool = true
    ) {
        self.layerIndex = layerIndex
        self.targetKVLayerIndex = targetKVLayerIndex
        self.attnCausal = attnCausal
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = HYV4FlashAttention(config: config, layerIndex: targetKVLayerIndex)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = HYV4FlashDenseMLP(
            hiddenSize: config.hiddenSize,
            intermediateSize: max(1, intermediateSize),
            swigluLimit: config.swigluLimit,
            sandwichNorm: config.sandwichNorm,
            rmsNormEps: config.rmsNormEps
        )
    }
}

extension HYV4FlashDFlyDecoderLayer {
    package func makeCache() -> any KVCache {
        selfAttn.makeCache()
    }

    package func callAsFunction(
        _ x: MLXArray,
        targetCache: (any KVCache)?,
        draftCache: (any KVCache)?
    ) -> MLXArray {
        let combinedCache: (any KVCache)? = if targetCache != nil || draftCache != nil {
            HYV4FlashDFlyCombinedCache(targetCache: targetCache, draftCache: draftCache)
        } else {
            nil
        }
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = attnCausal ? .causal : .none
        let attnOut = selfAttn(inputLayerNorm(x), mask: mask, cache: combinedCache)
        let residual = x + attnOut
        return residual + mlp(postAttentionLayerNorm(residual))
    }
}

package final class HYV4FlashDFly21Drafter: Module {
    package let config: HYV4FlashConfiguration
    package let dflyConfig: HYV4FlashDFlyConfig
    package let targetKVLayers: [Int]

    @ModuleInfo(key: "mtp_fusion") package var mtpFusion: HYV4FlashDFlyFusion
    @ModuleInfo(key: "dfly_layers") package var dflyLayers: [HYV4FlashDFlyDecoderLayer]
    @ModuleInfo(key: "final_norm") package var finalNorm: RMSNorm
    @ModuleInfo(key: "confidence_head") package var confidenceHead: Linear
    @ModuleInfo(key: "logit_correction") package var logitCorrection: HYV4FlashDFlyLogitCorrection

    package init(config: HYV4FlashConfiguration) {
        let resolvedDFly = config.dflyConfig ?? HYV4FlashDFlyConfig()
        let layerCount = max(1, resolvedDFly.numLayers)
        let maxLayerIndex = max(0, config.numHiddenLayers - 1)
        let resolvedTargetLayers = (0 ..< layerCount).map { idx -> Int in
            if idx < resolvedDFly.targetKVLayers.count {
                return resolvedDFly.targetKVLayers[idx]
            }
            return min(idx, maxLayerIndex)
        }

        self.config = config
        self.dflyConfig = resolvedDFly
        self.targetKVLayers = resolvedTargetLayers
        self._mtpFusion.wrappedValue = HYV4FlashDFlyFusion(
            hiddenSize: config.hiddenSize,
            rmsNormEps: config.rmsNormEps
        )
        self._dflyLayers.wrappedValue = (0 ..< layerCount).map { idx in
            HYV4FlashDFlyDecoderLayer(
                config: config,
                layerIndex: idx,
                targetKVLayerIndex: resolvedTargetLayers[idx],
                intermediateSize: max(1, resolvedDFly.intermediateSize),
                attnCausal: resolvedDFly.attnCausal
            )
        }
        self._finalNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._confidenceHead.wrappedValue = Linear(config.hiddenSize, 1, bias: false)
        self._logitCorrection.wrappedValue = HYV4FlashDFlyLogitCorrection(
            hiddenSize: config.hiddenSize,
            vocabSize: config.vocabSize,
            rank: resolvedDFly.logitCorrectionRank,
            numSlots: resolvedDFly.logitCorrectionNumSlots
        )
    }
}

extension HYV4FlashDFly21Drafter {
    package func makeDraftCaches() -> [any KVCache] {
        dflyLayers.map { $0.makeCache() }
    }

    package func draftStep(
        hiddenStates: MLXArray,
        tokenEmbeddings: MLXArray,
        targetCaches: [any KVCache],
        draftCaches: [any KVCache]
    ) -> (hidden: MLXArray, confidence: MLXArray) {
        var state = mtpFusion(hiddenStates: hiddenStates, tokenEmbeddings: tokenEmbeddings)
        for (index, layer) in dflyLayers.enumerated() {
            let targetIdx = layer.targetKVLayerIndex
            let targetCache: (any KVCache)? = targetIdx >= 0 && targetIdx < targetCaches.count
                ? targetCaches[targetIdx]
                : nil
            let draftCache: (any KVCache)? = index < draftCaches.count ? draftCaches[index] : nil
            state = layer(state, targetCache: targetCache, draftCache: draftCache)
        }
        let normed = finalNorm(state)
        let confidence = sigmoid(confidenceHead(normed).asType(.float32))
        return (hidden: normed, confidence: confidence)
    }

    package func applyLogitCorrection(
        baseLogits: MLXArray,
        hiddenStates: MLXArray,
        slotIndex: Int
    ) -> MLXArray {
        logitCorrection(baseLogits: baseLogits, hiddenStates: hiddenStates, slotIndex: slotIndex)
    }

    package static func requiresSnapshotRollback(caches: [any KVCache], pendingTokens: Int) -> Bool {
        let count = max(0, pendingTokens)
        return caches.contains { !$0.isTrimmable(after: count) }
    }

    package static func rollbackCaches(
        targetCaches: inout [any KVCache],
        draftCaches: [any KVCache],
        rollbackTokens: Int,
        targetSnapshot: [any KVCache]? = nil
    ) -> Bool {
        guard rollbackTokens > 0 else { return false }
        for draftCache in draftCaches {
            _ = draftCache.trim(rollbackTokens)
        }
        if let targetSnapshot {
            targetCaches = targetSnapshot.map { $0.copy() }
            return true
        }
        for targetCache in targetCaches {
            _ = targetCache.trim(rollbackTokens)
        }
        return false
    }
}
