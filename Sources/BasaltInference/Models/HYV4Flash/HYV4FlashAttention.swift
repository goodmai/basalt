import BasaltCore
import MLX
import MLXLMCommon
import MLXNN

package final class HYV4FlashAttention: Module {
    package let layerIndex: Int
    package let tier: HYV4FlashAttentionTier
    package let hiddenSize: Int
    package let numHeads: Int
    package let qLoraRank: Int
    package let kvLoraRank: Int
    package let qkNopeHeadDim: Int
    package let qkRopeHeadDim: Int
    package let qkHeadDim: Int
    package let vHeadDim: Int
    package let ropeTheta: Float
    package let slidingWindow: Int?
    package let mropeSection: [Int]
    package let scale: Float
    package let candidateTopK: Int?

    @ModuleInfo(key: "q_a_proj") package var qAProj: Linear
    @ModuleInfo(key: "q_a_layernorm") package var qALayerNorm: RMSNorm
    @ModuleInfo(key: "q_b_proj") package var qBProj: Linear
    @ModuleInfo(key: "kv_a_proj_with_mqa") package var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") package var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "kv_b_proj") package var kvBProj: Linear
    @ModuleInfo(key: "o_proj") package var oProj: Linear
    @ModuleInfo(key: "linear_gate") package var linearGate: Linear?
    @ModuleInfo(key: "post_proj_norm") package var postProjNorm: RMSNorm?
    @ParameterInfo(key: "learnable_sink_param") package var learnableSinkParam: MLXArray?
    @ModuleInfo(key: "compressed_indexer") package var compressedIndexer: HYV4FlashCompressedIndexer?

    package init(config: HYV4FlashConfiguration, layerIndex: Int) {
        let resolvedTier = config.attentionTier(forLayer: layerIndex)
        let resolvedHeads = config.headsForLayer(layerIndex)
        let resolvedTheta = config.ropeThetaForLayer(layerIndex)
        let resolvedWindow = resolvedTier == .slidingWindowAttention ? max(1, config.slidingWindow) : nil
        let headDim = config.qkNopeHeadDim + config.qkRopeHeadDim

        self.layerIndex = layerIndex
        self.tier = resolvedTier
        self.hiddenSize = config.hiddenSize
        self.numHeads = resolvedHeads
        self.qLoraRank = config.qLoraRank
        self.kvLoraRank = config.kvLoraRank
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.qkHeadDim = headDim
        self.vHeadDim = config.vHeadDim
        self.ropeTheta = resolvedTheta
        self.slidingWindow = resolvedWindow
        self.mropeSection = config.mropeSection
        self.scale = 1.0 / Float(max(1, headDim)).squareRoot()
        self.candidateTopK = resolvedTier == .deepseekSparseAttention ? config.compressedIndexer?.candidateTopK : nil

        self._qAProj.wrappedValue = Linear(config.hiddenSize, config.qLoraRank, bias: false)
        self._qALayerNorm.wrappedValue = RMSNorm(dimensions: config.qLoraRank, eps: config.rmsNormEps)
        self._qBProj.wrappedValue = Linear(config.qLoraRank, resolvedHeads * headDim, bias: false)
        self._kvAProjWithMqa.wrappedValue = Linear(config.hiddenSize, config.kvLoraRank + config.qkRopeHeadDim, bias: false)
        self._kvALayerNorm.wrappedValue = RMSNorm(dimensions: config.kvLoraRank, eps: config.rmsNormEps)
        self._kvBProj.wrappedValue = Linear(config.kvLoraRank, resolvedHeads * (config.qkNopeHeadDim + config.vHeadDim), bias: false)
        self._oProj.wrappedValue = Linear(resolvedHeads * config.vHeadDim, config.hiddenSize, bias: false)
        self._linearGate.wrappedValue = config.gatedMLA
            ? Linear(config.hiddenSize, resolvedHeads * config.vHeadDim, bias: false)
            : nil
        self._postProjNorm.wrappedValue = config.sandwichNorm
            ? RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            : nil
        self._learnableSinkParam.wrappedValue = config.learnableSink
            ? MLXArray.zeros([resolvedHeads], dtype: .float32)
            : nil
        self._compressedIndexer.wrappedValue = Self.makeIndexer(
            config: config,
            tier: resolvedTier,
            ropeTheta: resolvedTheta
        )
    }
}

extension HYV4FlashAttention {
    package func makeCache() -> any KVCache {
        if let slidingWindow {
            return RotatingKVCache(maxSize: slidingWindow, keep: 0)
        }
        return KVCacheSimple()
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?,
        positions: MLXArray? = nil
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        guard batch > 0, length > 0 else {
            return MLXArray.zeros([batch, length, hiddenSize], dtype: x.dtype)
        }
        let prevOffset = cache?.offset ?? 0
        let resolvedPositions = positions ?? HYV4FlashMRoPE.defaultPositions(
            batchSize: batch,
            seqLen: length,
            offset: prevOffset
        )
        let rotatingSingleMask = preUpdateRotatingMask(length: length, cache: cache)
        let queries = projectQueries(x, batch: batch, length: length, positions: resolvedPositions)
        let (keys, values) = projectKV(x, batch: batch, length: length, positions: resolvedPositions)
        let (cachedKeys, cachedValues) = cache?.update(keys: keys, values: values) ?? (keys, values)
        let context = AttendContext(
            x: x,
            queries: queries,
            keys: cachedKeys,
            values: cachedValues,
            mask: mask,
            rotatingSingleMask: rotatingSingleMask,
            prevOffset: prevOffset,
            positions: resolvedPositions
        )
        let attended = attend(context)
        return finalizeOutput(attended, input: x, batch: batch, length: length)
    }

    private static func makeIndexer(
        config: HYV4FlashConfiguration,
        tier: HYV4FlashAttentionTier,
        ropeTheta: Float
    ) -> HYV4FlashCompressedIndexer? {
        guard tier == .deepseekSparseAttention, let indexerConfig = config.compressedIndexer else {
            return nil
        }
        return HYV4FlashCompressedIndexer(
            hiddenSize: config.hiddenSize,
            config: indexerConfig,
            ropeTheta: ropeTheta,
            mropeSection: config.mropeSection,
            rmsNormEps: config.rmsNormEps
        )
    }

    private struct AttendContext {
        let x: MLXArray
        let queries: MLXArray
        let keys: MLXArray
        let values: MLXArray
        let mask: MLXFast.ScaledDotProductAttentionMaskMode
        let rotatingSingleMask: MLXFast.ScaledDotProductAttentionMaskMode?
        let prevOffset: Int
        let positions: MLXArray
    }
}

extension HYV4FlashAttention {

    private func projectQueries(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        positions: MLXArray
    ) -> MLXArray {
        let compressed = qALayerNorm(qAProj(x))
        let raw = qBProj(compressed)
            .reshaped(batch, length, numHeads, qkHeadDim)
            .transposed(0, 2, 1, 3)
        guard qkRopeHeadDim > 0 else { return raw }
        if qkNopeHeadDim == 0 {
            return HYV4FlashMRoPE.apply(
                raw,
                positions: positions,
                mropeSection: mropeSection,
                theta: ropeTheta
            ).asType(raw.dtype)
        }
        let parts = split(raw, indices: [qkNopeHeadDim], axis: -1)
        let qPe = HYV4FlashMRoPE.apply(
            parts[1],
            positions: positions,
            mropeSection: mropeSection,
            theta: ropeTheta
        ).asType(raw.dtype)
        return concatenated([parts[0], qPe], axis: -1)
    }

    private func projectKV(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        positions: MLXArray
    ) -> (keys: MLXArray, values: MLXArray) {
        let compressed = kvAProjWithMqa(x)
        let kvLatent: MLXArray
        let kPeRaw: MLXArray?
        if qkRopeHeadDim > 0 {
            let parts = split(compressed, indices: [kvLoraRank], axis: -1)
            kvLatent = kvALayerNorm(parts[0])
            kPeRaw = parts[1].reshaped(batch, length, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        } else {
            kvLatent = kvALayerNorm(compressed)
            kPeRaw = nil
        }
        let expanded = kvBProj(kvLatent)
            .reshaped(batch, length, numHeads, qkNopeHeadDim + vHeadDim)
            .transposed(0, 2, 1, 3)
        let kNope: MLXArray?
        let values: MLXArray
        if qkNopeHeadDim > 0 {
            let expandedParts = split(expanded, indices: [qkNopeHeadDim], axis: -1)
            kNope = expandedParts[0]
            values = expandedParts[1]
        } else {
            kNope = nil
            values = expanded
        }
        let keys = assembleKeys(
            kNope: kNope,
            kPeRaw: kPeRaw,
            batch: batch,
            length: length,
            positions: positions
        )
        return (keys, values)
    }

    private func assembleKeys(
        kNope: MLXArray?,
        kPeRaw: MLXArray?,
        batch: Int,
        length: Int,
        positions: MLXArray
    ) -> MLXArray {
        if let kPeRaw {
            let targetDType = kNope?.dtype ?? kPeRaw.dtype
            let kPeRotated = HYV4FlashMRoPE.apply(
                kPeRaw,
                positions: positions,
                mropeSection: mropeSection,
                theta: ropeTheta
            ).asType(targetDType)
            let kPe = broadcast(kPeRotated, to: [batch, numHeads, length, qkRopeHeadDim])
            if let kNope {
                return concatenated([kNope, kPe], axis: -1)
            }
            return kPe
        }
        guard let kNope else {
            preconditionFailure("HYV4FlashAttention requires positive qkNopeHeadDim or qkRopeHeadDim")
        }
        return kNope
    }
}

extension HYV4FlashAttention {
    private func finalizeOutput(
        _ attended: MLXArray,
        input x: MLXArray,
        batch: Int,
        length: Int
    ) -> MLXArray {
        var merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, numHeads * vHeadDim)
        if let linearGate {
            let gate = sigmoid(linearGate(x).asType(.float32)).asType(merged.dtype)
            merged = merged * gate
        }
        var output = oProj(merged)
        if let postProjNorm {
            output = postProjNorm(output)
        }
        return output
    }

    private func preUpdateRotatingMask(
        length: Int,
        cache: (any KVCache)?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode? {
        guard length == 1,
              let window = slidingWindow,
              let rotating = (cache as? RotatingKVCache) ?? ((cache as? HYV4FlashEngramKVCache)?.base as? RotatingKVCache),
              let maxSize = rotating.maxSize,
              maxSize > window
        else {
            return nil
        }
        return rotating.makeMask(n: 1, windowSize: window, returnArray: false)
    }

    private func attend(_ context: AttendContext) -> MLXArray {
        let batch = context.queries.dim(0)
        let length = context.queries.dim(2)
        let totalK = context.keys.dim(2)
        guard totalK > 0 else {
            return MLXArray.zeros([batch, numHeads, length, vHeadDim], dtype: context.queries.dtype)
        }
        let qF = context.queries.asType(.float32)
        let kF = context.keys.asType(.float32)
        let vF = context.values.asType(.float32)
        var scores = matmul(qF, kF.swappedAxes(-1, -2)) * scale
        scores = applyCallerMask(scores, mask: context.mask, length: length, totalK: totalK)
        scores = applyTierMask(scores, context: context, length: length, totalK: totalK)
        let probs = computeProbabilities(scores, batch: batch, length: length, totalK: totalK)
        return matmul(probs, vF).asType(context.queries.dtype)
    }

    private func applyTierMask(
        _ scores: MLXArray,
        context: AttendContext,
        length: Int,
        totalK: Int
    ) -> MLXArray {
        if let window = slidingWindow {
            if let rotatingSingleMask = context.rotatingSingleMask {
                return applyCallerMask(scores, mask: rotatingSingleMask, length: length, totalK: totalK)
            }
            guard length > 1 || totalK > window else { return scores }
            let qStart = max(0, totalK - length)
            let qPos = MLXArray(Int32(qStart) ..< Int32(qStart + length)).reshaped(1, 1, length, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(totalK)).reshaped(1, 1, 1, totalK)
            let inWindow = (kPos .<= qPos) .&& (kPos .>= (qPos - Int32(window - 1)))
            return MLX.where(inWindow, scores, MLXArray(-Float.infinity))
        }
        if let compressedIndexer,
           let candidateTopK,
           totalK > candidateTopK,
           length == totalK {
            let indexerOut = compressedIndexer.selectCandidates(
                queriesHidden: context.x,
                keysHidden: context.x,
                queryOffset: context.prevOffset,
                positions: context.positions
            )
            return scores + indexerOut.candidateMask.asType(.float32)
        }
        return scores
    }

    private func computeProbabilities(
        _ scores: MLXArray,
        batch: Int,
        length: Int,
        totalK: Int
    ) -> MLXArray {
        if let sink = learnableSinkParam {
            let sinkCol = broadcast(
                sink.asType(.float32).reshaped(1, numHeads, 1, 1),
                to: [batch, numHeads, length, 1]
            )
            let logits = concatenated([scores, sinkCol], axis: -1)
            return softmax(logits, axis: -1, precise: true)[0..., 0..., 0..., 0 ..< totalK]
        }
        let valid = scores .> MLXArray(-Float.infinity)
        let anyValid = valid.any(axis: -1, keepDims: true)
        let safeScores = MLX.where(anyValid, scores, MLXArray(Float(0)))
        return MLX.where(anyValid, softmax(safeScores, axis: -1, precise: true), MLXArray(Float(0)))
    }

    private func applyCallerMask(
        _ scores: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        length: Int,
        totalK: Int
    ) -> MLXArray {
        switch mask {
        case .none:
            return scores
        case .causal:
            guard length > 1 else { return scores }
            let qStart = max(0, totalK - length)
            let qPos = MLXArray(Int32(qStart) ..< Int32(qStart + length)).reshaped(1, 1, length, 1)
            let kPos = MLXArray(Int32(0) ..< Int32(totalK)).reshaped(1, 1, 1, totalK)
            return MLX.where(kPos .<= qPos, scores, MLXArray(-Float.infinity))
        case .array(let maskArray):
            return applyMaskArray(scores, maskArray: maskArray)
        case .arrays(let maskArrays):
            guard let first = maskArrays.first else { return scores }
            return applyMaskArray(scores, maskArray: first)
        }
    }

    private func applyMaskArray(_ scores: MLXArray, maskArray: MLXArray) -> MLXArray {
        let expanded: MLXArray
        switch maskArray.ndim {
        case 1:
            expanded = maskArray.reshaped(1, 1, 1, maskArray.dim(0))
        case 2:
            expanded = maskArray.reshaped(1, 1, maskArray.dim(0), maskArray.dim(1))
        case 3:
            expanded = maskArray.reshaped(maskArray.dim(0), 1, maskArray.dim(1), maskArray.dim(2))
        default:
            expanded = maskArray
        }
        if expanded.dtype == .bool {
            return MLX.where(expanded, scores, MLXArray(-Float.infinity))
        }
        return scores + expanded.asType(.float32)
    }
}
