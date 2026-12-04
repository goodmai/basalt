import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

package struct CoDesignAttentionLayer {
    package let index: Int
    package let prefix: String
    package let inputNorm: UnaryLayer
    package let postNorm: UnaryLayer
    package let q: UnaryLayer
    package let k: UnaryLayer
    package let v: UnaryLayer
    package let o: UnaryLayer
    package let qNorm: UnaryLayer?
    package let kNorm: UnaryLayer?
    package let mlp: UnaryLayer
    package let mlpGate: UnaryLayer?
    package let mlpUp: UnaryLayer?
    package let mlpDown: UnaryLayer?
    package let rope: any RoPELayer
    package let attentionHeads: Int
    package let kvHeads: Int
    package let headDim: Int

    package func causalLayerAttention(
        hidden: MLXArray,
        prefixKeys: MLXArray?,
        prefixValues: MLXArray?,
        offset: Int,
        sparseGroupSize: Int? = nil
    ) -> (hiddenOut: MLXArray, layerKeys: MLXArray, layerValues: MLXArray) {
        let batch = hidden.dim(0)
        let seqLen = hidden.dim(1)
        let xNorm = inputNorm(hidden)
        var queries = q(xNorm).reshaped(batch, seqLen, attentionHeads, headDim)
        var keys = k(xNorm).reshaped(batch, seqLen, kvHeads, headDim)
        var values = v(xNorm).reshaped(batch, seqLen, kvHeads, headDim)
        if let qNorm { queries = qNorm(queries) }
        if let kNorm { keys = kNorm(keys) }
        queries = rope(queries.transposed(0, 2, 1, 3), offset: offset)
        keys = rope(keys.transposed(0, 2, 1, 3), offset: offset)
        values = values.transposed(0, 2, 1, 3)
        let allKeys = prefixKeys.map { concatenated([$0, keys], axis: 2) } ?? keys
        let allValues = prefixValues.map { concatenated([$0, values], axis: 2) } ?? values
        let scale = pow(Float(headDim), -0.5)
        let attended: MLXArray
        if let sparseGroupSize, prefixKeys == nil {
            attended = ShiftedSparseAttention.attend(
                queries: queries, keys: allKeys, values: allValues, scale: scale, groupSize: sparseGroupSize)
        } else {
            let mask: MLXFast.ScaledDotProductAttentionMaskMode = seqLen == 1 ? .none : .causal
            attended = MLXFast.scaledDotProductAttention(
                queries: queries, keys: allKeys, values: allValues, scale: scale, mask: mask)
        }
        let projected = o(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
        let mid = hidden + projected
        let out = mid + mlp(postNorm(mid))
        return (out, keys, values)
    }

    package func prefillSnapshot(hidden: MLXArray, seqLen: Int) -> CoDesignLayerPrefillStep {
        let xNorm = inputNorm(hidden)
        let preNormK = k(xNorm).reshaped(1, seqLen, kvHeads, headDim).transposed(0, 2, 1, 3)
        var rotK = preNormK
        if let kNorm { rotK = kNorm(rotK.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3) }
        rotK = rope(rotK, offset: 0)
        let values = v(xNorm).reshaped(1, seqLen, kvHeads, headDim).transposed(0, 2, 1, 3)
        var queries = q(xNorm).reshaped(1, seqLen, attentionHeads, headDim)
        if let qNorm { queries = qNorm(queries) }
        queries = rope(queries.transposed(0, 2, 1, 3), offset: 0)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = seqLen == 1 ? .none : .causal
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: rotK, values: values, scale: pow(Float(headDim), -0.5), mask: mask)
        let mid = hidden + o(attended.transposed(0, 2, 1, 3).reshaped(1, seqLen, -1))
        let postNormH = postNorm(mid)
        let hiddenOut = mid + mlp(postNormH)
        return CoDesignLayerPrefillStep(
            hiddenOut: hiddenOut, xNorm: xNorm, preNormK: preNormK, values: values, postNormH: postNormH)
    }
}

package struct CoDesignLayerPrefillStep {
    package let hiddenOut: MLXArray
    package let xNorm: MLXArray
    package let preNormK: MLXArray
    package let values: MLXArray
    package let postNormH: MLXArray
}

package struct CoDesignModelGraph {
    package let embed: Embedding
    package let layers: [CoDesignAttentionLayer]
    package let norm: UnaryLayer
    package let lmHead: UnaryLayer?
    package let hiddenDim: Int

    package init?(_ model: any LanguageModel) {
        guard let heads = (model as? KVCacheDimensionProvider)?.kvHeads, !heads.isEmpty else { return nil }
        let modules = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        guard let embed = modules["model.embed_tokens"] as? Embedding,
              let norm = modules["model.norm"] as? UnaryLayer else {
            return nil
        }
        let hiddenProbe = embed(MLXArray([Int32(0)], [1, 1]))
        let hiddenDim = hiddenProbe.dim(2)
        var extracted: [CoDesignAttentionLayer] = []
        for idx in heads.indices {
            guard let layer = Self.buildLayer(modules: modules, index: idx, kvHeads: heads[idx], hiddenProbe: hiddenProbe) else {
                return nil
            }
            extracted.append(layer)
        }
        self.embed = embed
        self.layers = extracted
        self.norm = norm
        self.lmHead = modules["lm_head"] as? UnaryLayer
        self.hiddenDim = hiddenDim
    }

    private static func buildLayer(
        modules: [String: Module], index: Int, kvHeads: Int, hiddenProbe: MLXArray
    ) -> CoDesignAttentionLayer? {
        let prefix = "model.layers.\(index)"
        func unary(_ suffix: String) -> UnaryLayer? { modules["\(prefix).\(suffix)"] as? UnaryLayer }
        guard kvHeads > 0,
              let inputNorm = unary("input_layernorm"), let postNorm = unary("post_attention_layernorm"),
              let q = unary("self_attn.q_proj"), let k = unary("self_attn.k_proj"),
              let v = unary("self_attn.v_proj"), let o = unary("self_attn.o_proj"),
              let mlp = unary("mlp"), let rope = modules["\(prefix).self_attn.rope"] as? any RoPELayer else {
            return nil
        }
        let kOutDim = k(hiddenProbe).dim(-1)
        let qOutDim = q(hiddenProbe).dim(-1)
        let headDim = kOutDim / kvHeads
        guard headDim > 0, qOutDim % headDim == 0 else { return nil }
        return CoDesignAttentionLayer(
            index: index,
            prefix: prefix,
            inputNorm: inputNorm,
            postNorm: postNorm,
            q: q,
            k: k,
            v: v,
            o: o,
            qNorm: unary("self_attn.q_norm"),
            kNorm: unary("self_attn.k_norm"),
            mlp: mlp,
            mlpGate: unary("mlp.gate_proj"),
            mlpUp: unary("mlp.up_proj"),
            mlpDown: unary("mlp.down_proj"),
            rope: rope,
            attentionHeads: qOutDim / headDim,
            kvHeads: kvHeads,
            headDim: headDim
        )
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        let normalized = norm(hidden)
        return lmHead?(normalized) ?? embed.asLinear(normalized)
    }
}

public enum ShiftedSparseAttention {
    public static func shiftHalfHeads(_ tensor: MLXArray, groupSize: Int) -> MLXArray {
        let headCount = tensor.dim(1)
        let seqLen = tensor.dim(2)
        guard groupSize >= 2, headCount >= 2, seqLen > groupSize else { return tensor }
        let halfH = headCount / 2
        let shift = max(1, (groupSize / 2) % seqLen)
        let unshifted = tensor[0..., ..<halfH, 0..., 0...]
        let tail = tensor[0..., halfH..., 0..., 0...]
        let shifted = concatenated([tail[0..., 0..., shift..., 0...], tail[0..., 0..., ..<shift, 0...]], axis: 2)
        return concatenated([unshifted, shifted], axis: 1)
    }

    public static func expandKVHeads(_ tensor: MLXArray, attentionHeads: Int) -> MLXArray {
        let kvHeads = tensor.dim(1)
        guard kvHeads != attentionHeads, kvHeads > 0, attentionHeads % kvHeads == 0 else { return tensor }
        let batch = tensor.dim(0)
        let seqLen = tensor.dim(2)
        let headDim = tensor.dim(3)
        let repeats = attentionHeads / kvHeads
        return broadcast(
            tensor.expandedDimensions(axis: 2),
            to: [batch, kvHeads, repeats, seqLen, headDim]
        ).reshaped(batch, attentionHeads, seqLen, headDim)
    }

    public static func attend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, groupSize: Int
    ) -> MLXArray {
        let headCount = queries.dim(1)
        let seqLen = queries.dim(2)
        let fullKeys = expandKVHeads(keys, attentionHeads: headCount)
        let fullValues = expandKVHeads(values, attentionHeads: headCount)
        guard groupSize >= 2, headCount >= 2, seqLen > groupSize else {
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: fullKeys, values: fullValues, scale: scale, mask: .causal)
        }
        let halfH = headCount / 2
        let shift = max(1, groupSize / 2)
        let unshiftedOut = localGroupCausalAttention(
            queries: queries[0..., ..<halfH, 0..., 0...],
            keys: fullKeys[0..., ..<halfH, 0..., 0...],
            values: fullValues[0..., ..<halfH, 0..., 0...],
            spec: GroupWindowSpec(padLeft: 0, seqLen: seqLen, groupSize: groupSize, scale: scale))
        let shiftedOut = localGroupCausalAttention(
            queries: queries[0..., halfH..., 0..., 0...],
            keys: fullKeys[0..., halfH..., 0..., 0...],
            values: fullValues[0..., halfH..., 0..., 0...],
            spec: GroupWindowSpec(padLeft: groupSize - shift, seqLen: seqLen, groupSize: groupSize, scale: scale))
        return concatenated([unshiftedOut, shiftedOut], axis: 1)
    }

    private struct GroupWindowSpec {
        let padLeft: Int
        let seqLen: Int
        let groupSize: Int
        let scale: Float
    }

    private static func localGroupCausalAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, spec: GroupWindowSpec
    ) -> MLXArray {
        let batch = queries.dim(0)
        let heads = queries.dim(1)
        let headDim = queries.dim(3)
        let tail = (spec.padLeft + spec.seqLen) % spec.groupSize
        let padRight = tail == 0 ? 0 : (spec.groupSize - tail)
        let totalLen = spec.padLeft + spec.seqLen + padRight
        let groups = totalLen / spec.groupSize
        let paddedQ = padSequence(queries, padLeft: spec.padLeft, padRight: padRight)
        let paddedK = padSequence(keys, padLeft: spec.padLeft, padRight: padRight)
        let paddedV = padSequence(values, padLeft: spec.padLeft, padRight: padRight)
        let groupedQ = paddedQ.reshaped(batch, heads, groups, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch * groups, heads, spec.groupSize, headDim)
        let groupedK = paddedK.reshaped(batch, heads, groups, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch * groups, heads, spec.groupSize, headDim)
        let groupedV = paddedV.reshaped(batch, heads, groups, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch * groups, heads, spec.groupSize, headDim)
        let mask = groupMask(batch: batch, groups: groups, spec: spec, dtype: queries.dtype)
        let out = MLXFast.scaledDotProductAttention(queries: groupedQ, keys: groupedK, values: groupedV, scale: spec.scale, mask: .array(mask))
        let restored = out.reshaped(batch, groups, heads, spec.groupSize, headDim).transposed(0, 2, 1, 3, 4).reshaped(batch, heads, totalLen, headDim)
        return restored[0..., 0..., spec.padLeft ..< (spec.padLeft + spec.seqLen), 0...]
    }

    private static func padSequence(_ x: MLXArray, padLeft: Int, padRight: Int) -> MLXArray {
        guard padLeft > 0 || padRight > 0 else { return x }
        return padded(x, widths: [.init(0), .init(0), .init((padLeft, padRight)), .init(0)])
    }

    private static func groupMask(
        batch: Int, groups: Int, spec: GroupWindowSpec, dtype: DType
    ) -> MLXArray {
        let local = MLXArray(Int32(0) ..< Int32(spec.groupSize))
        let rowLocal = local.expandedDimensions(axis: 1)
        let colLocal = local.expandedDimensions(axis: 0)
        let groupBase = (MLXArray(Int32(0) ..< Int32(groups)) * Int32(spec.groupSize)).reshaped(groups, 1, 1)
        let keyGlobal = groupBase + colLocal.expandedDimensions(axis: 0)
        let keyValid = (keyGlobal .>= Int32(spec.padLeft)) .&& (keyGlobal .< Int32(spec.padLeft + spec.seqLen))
        let diagonal = (rowLocal .== colLocal).expandedDimensions(axis: 0)
        let strictCausal = (rowLocal .> colLocal).expandedDimensions(axis: 0)
        let allow = diagonal .|| (strictCausal .&& keyValid)
        let additive = MLX.where(allow, MLXArray(Float(0)), MLXArray(Float(-1e9))).asType(dtype).expandedDimensions(axis: 1)
        guard batch > 1 else { return additive }
        return broadcast(additive.expandedDimensions(axis: 0), to: [batch, groups, 1, spec.groupSize, spec.groupSize])
            .reshaped(batch * groups, 1, spec.groupSize, spec.groupSize)
    }
}

public struct LongLoRATrainingOutcome: Sendable, Equatable {
    public let losses: [Float]
    public let normParamsUnfrozen: Int
    public let embeddingParamsUnfrozen: Int
    public let loraParams: Int
}

public enum LongLoRATrainer {
    public static func configureTrainableParameters(in model: Module, config: LongLoRAConfig) -> LongLoRAParameterBudget {
        var totalParams = 0
        for (_, array) in model.parameters().flattened() {
            totalParams += array.size
        }
        var loraParams = 0
        var normParams = 0
        var embeddingParams = 0
        for (_, module) in model.namedModules() {
            if module is LoRALayer {
                for (_, param) in module.trainableParameters().flattened() { loraParams += param.size }
            }
            if module is RMSNorm || module is LayerNorm {
                for (_, param) in module.parameters().flattened() { normParams += param.size }
                if config.unfreezeNorms { module.unfreeze(recursive: false) }
            }
            if module is Embedding {
                for (_, param) in module.parameters().flattened() { embeddingParams += param.size }
                if config.unfreezeEmbeddings { module.unfreeze(recursive: false) }
            }
        }
        model.invalidateCompiledTraces()
        return config.parameterBudget(
            totalParams: totalParams, loraParams: loraParams, normParams: normParams, embeddingParams: embeddingParams)
    }

    public static func forward(model: any LanguageModel, tokens: MLXArray, groupSize: Int?) -> MLXArray {
        guard let graph = CoDesignModelGraph(model) else { return model(tokens, cache: nil) }
        var hidden = graph.embed(tokens)
        for layer in graph.layers {
            hidden = layer.causalLayerAttention(
                hidden: hidden, prefixKeys: nil, prefixValues: nil, offset: 0, sparseGroupSize: groupSize).hiddenOut
        }
        return graph.projectLogits(hidden)
    }

    public static func train(
        model: any LanguageModel,
        sequences: [MLXArray],
        config: LongLoRAConfig,
        learningRate: Float = 1e-3,
        steps: Int = 6
    ) throws(BasaltError) -> LongLoRATrainingOutcome {
        try config.validate(prefix: "longlora")
        let module: Module = model
        guard !sequences.isEmpty, steps > 0 else {
            throw .invalidRequestStructure(details: "longlora: sequences and steps must be non-empty")
        }
        let budget = configureTrainableParameters(in: module, config: config)
        let optimizer = AdamW(learningRate: learningRate)
        let lossAndGrad = valueAndGrad(model: module) { _, arrays -> [MLXArray] in
            let input = arrays[0]
            let logits = forward(model: model, tokens: input[0..., ..<(input.dim(1) - 1)], groupSize: config.groupSize).asType(.float32)
            let targets = input[0..., 1...]
            return [crossEntropy(logits: logits, targets: targets).mean()]
        }
        var losses: [Float] = []
        for step in 0 ..< steps {
            let seq = sequences[step % sequences.count]
            guard seq.dim(1) >= 2 else { continue }
            let (values, grads) = lossAndGrad(module, [seq])
            optimizer.update(model: module, gradients: grads)
            let loss = values[0]
            eval(module, optimizer, loss)
            losses.append(loss.item(Float.self))
        }
        return LongLoRATrainingOutcome(
            losses: losses,
            normParamsUnfrozen: budget.trainableNormParams,
            embeddingParamsUnfrozen: budget.trainableEmbeddingParams,
            loraParams: budget.trainableLoRAParams
        )
    }
}
