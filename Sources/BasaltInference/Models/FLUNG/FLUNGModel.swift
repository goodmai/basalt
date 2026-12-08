import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

final class FLUNGTimestepEmbedder: Module {
    let frequencyDim: Int
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(frequencyDim: Int, hiddenSize: Int) {
        let evenDim = max(2, frequencyDim - (frequencyDim % 2))
        self.frequencyDim = evenDim
        self._fc1.wrappedValue = Linear(evenDim, hiddenSize, bias: true)
        self._fc2.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
    }

    func callAsFunction(timestep: Float, dtype: DType) -> MLXArray {
        let half = frequencyDim / 2
        let logBase = Foundation.log(10_000.0)
        let scaled = Double(timestep) * 1_000.0
        var features = [Float](repeating: 0, count: frequencyDim)
        for idx in 0 ..< half {
            let freq = Foundation.exp(-Double(idx) * logBase / Double(max(1, half - 1)))
            let angle = scaled * freq
            features[idx] = Float(Foundation.cos(angle))
            features[half + idx] = Float(Foundation.sin(angle))
        }
        let emb = MLXArray(features, [1, 1, frequencyDim]).asType(dtype)
        return fc2(silu(fc1(emb)))
    }
}

final class FLUNGAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    init(_ config: FLUNGConfiguration) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.rope = RoPE(dimensions: config.headDim, traditional: config.ropeTraditional, base: config.ropeTheta)
        self._wq.wrappedValue = Linear(config.hiddenSize, config.queryDim, bias: config.attentionBias)
        self._wk.wrappedValue = Linear(config.hiddenSize, config.kvDim, bias: config.attentionBias)
        self._wv.wrappedValue = Linear(config.hiddenSize, config.kvDim, bias: config.attentionBias)
        self._wo.wrappedValue = Linear(config.queryDim, config.hiddenSize, bias: config.attentionBias)
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        commitToCache: Bool
    ) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let offset = cache?.ropeOffset
        let queries = applyRotaryPosition(
            rope,
            to: wq(x).reshaped(b, l, numHeads, headDim).transposed(0, 2, 1, 3),
            offset: offset
        )
        let keys = applyRotaryPosition(
            rope,
            to: wk(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3),
            offset: offset
        )
        let values = wv(x).reshaped(b, l, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let output: MLXArray
        if commitToCache || cache == nil {
            output = attentionWithCacheUpdate(
                queries: queries,
                keys: keys,
                values: values,
                cache: cache,
                scale: scale,
                mask: mask
            )
        } else {
            let (allKeys, allValues) = Self.mergedReadOnlyPrefix(keys: keys, values: values, cache: cache)
            output = MLXFast.scaledDotProductAttention(
                queries: queries,
                keys: allKeys,
                values: allValues,
                scale: scale,
                mask: mask
            )
        }
        return wo(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }

    private static func mergedReadOnlyPrefix(
        keys: MLXArray,
        values: MLXArray,
        cache: KVCache?
    ) -> (MLXArray, MLXArray) {
        guard let cache, cache.offset > 0 else { return (keys, values) }
        if let qCache = cache as? any QuantizedKVCacheProtocol, let (qk, qv) = qCache.getQuantizedState() {
            let kPre = dequantized(qk.0, scales: qk.1, biases: qk.2, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode).asType(keys.dtype)
            let vPre = dequantized(qv.0, scales: qv.1, biases: qv.2, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode).asType(values.dtype)
            return (concatenated([kPre, keys], axis: 2), concatenated([vPre, values], axis: 2))
        }
        let state = cache.state
        guard state.count >= 2, state[0].ndim == 4, state[1].ndim == 4, state[0].dtype != .uint32 else {
            return (keys, values)
        }
        let prefixK = state[0].dtype == keys.dtype ? state[0] : state[0].asType(keys.dtype)
        let prefixV = state[1].dtype == values.dtype ? state[1] : state[1].asType(values.dtype)
        return (concatenated([prefixK, keys], axis: 2), concatenated([prefixV, values], axis: 2))
    }
}

final class FLUNGMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(_ config: FLUNGConfiguration) {
        self._gate.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._up.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._down.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

final class FLUNGBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: FLUNGAttention
    @ModuleInfo(key: "mlp") var mlp: FLUNGMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "adaln_proj") var adaLNProj: Linear

    init(_ config: FLUNGConfiguration) {
        self._selfAttn.wrappedValue = FLUNGAttention(config)
        self._mlp.wrappedValue = FLUNGMLP(config)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._adaLNProj.wrappedValue = Linear(config.hiddenSize, 6 * config.hiddenSize, bias: true)
    }

    func callAsFunction(
        _ x: MLXArray,
        tCond: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        commitToCache: Bool
    ) -> MLXArray {
        let mod = adaLNProj(tCond).split(parts: 6, axis: -1)
        let one = MLXArray(Float(1), dtype: mod[1].dtype)
        let attnIn = inputLayerNorm(x) * (one + mod[1]) + mod[0]
        let h = x + mod[2] * selfAttn(attnIn, mask: mask, cache: cache, commitToCache: commitToCache)
        let mlpIn = postAttentionLayerNorm(h) * (one + mod[4]) + mod[3]
        return h + mod[5] * mlp(mlpIn)
    }
}

public final class FLUNGInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "t_embed") var tEmbed: FLUNGTimestepEmbedder
    @ModuleInfo(key: "layers") var layers: [FLUNGBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: FLUNGConfiguration) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._tEmbed.wrappedValue = FLUNGTimestepEmbedder(frequencyDim: config.timeEmbedDim, hiddenSize: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in FLUNGBlock(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func forward(
        inputsEmbeds: MLXArray,
        timestep: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode?,
        cache: [KVCache]?,
        commitToCache: Bool
    ) -> MLXArray {
        var h = inputsEmbeds
        let tCond = silu(tEmbed(timestep: timestep, dtype: h.dtype))
        let resolvedMask = mask ?? createAttentionMask(h: h, cache: cache?.first)
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            h = layer(h, tCond: tCond, mask: resolvedMask, cache: layerCache, commitToCache: commitToCache)
        }
        return norm(h)
    }

    func softEmbed(_ probabilities: MLXArray) -> MLXArray {
        if embedTokens is QuantizedEmbedding {
            let dense = TokenRowSurgery.dequantizedRows(of: embedTokens)
            return matmul(probabilities.asType(dense.dtype), dense)
        }
        return matmul(probabilities.asType(embedTokens.weight.dtype), embedTokens.weight)
    }
}

public final class FLUNGModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = FLUNGConfiguration.modelType
    public static let supportedModelTypes = FLUNGConfiguration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: FLUNGConfiguration

    @ModuleInfo(key: "model") public var model: FLUNGInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: FLUNGConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self._model.wrappedValue = FLUNGInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(FLUNGConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.layers }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let batch = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let hidden = model.forward(
            inputsEmbeds: model.embedTokens(batch),
            timestep: 1.0,
            mask: nil,
            cache: cache,
            commitToCache: true
        )
        return projectLogits(hidden)
    }

    public func projectLogits(_ hidden: MLXArray) -> MLXArray {
        lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = FLUNGCheckpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension FLUNGModel: FLUNGBlockFlowPredictor {
    public var blockSize: Int { configuration.blockSize }

    public func newFlowCache() throws -> [any KVCache] {
        try newCache(parameters: nil)
    }

    public static func makeBlockBidirectionalMask(
        promptLength: Int,
        blockSize: Int,
        totalLength: Int
    ) -> MLXArray {
        guard totalLength > 0 else { return MLXArray.zeros([0, 0], type: Bool.self) }
        let clampedPrompt = min(max(0, promptLength), totalLength)
        let safeBlock = max(1, blockSize)
        var limits = [Int32](repeating: 0, count: totalLength)
        for row in 0 ..< totalLength {
            if row < clampedPrompt {
                limits[row] = Int32(row + 1)
            } else {
                let blockIdx = (row - clampedPrompt) / safeBlock
                limits[row] = Int32(min(totalLength, clampedPrompt + (blockIdx + 1) * safeBlock))
            }
        }
        let cols = MLXArray(Int32(0) ..< Int32(totalLength))[.newAxis, 0...]
        let rowLimits = MLXArray(limits)[0..., .newAxis]
        return cols .< rowLimits
    }

    public func prefillPrefix(tokens: MLXArray, cache: [any KVCache]) {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(1) > 0 else { return }
        _ = model.forward(
            inputsEmbeds: model.embedTokens(batch),
            timestep: 1.0,
            mask: nil,
            cache: cache,
            commitToCache: true
        )
        if !cache.isEmpty { eval(cache) }
    }

    public func commitBlock(tokens: MLXArray, cache: [any KVCache]) {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        guard batch.dim(1) > 0 else { return }
        _ = model.forward(
            inputsEmbeds: model.embedTokens(batch),
            timestep: 1.0,
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache,
            commitToCache: true
        )
        if !cache.isEmpty { eval(cache) }
    }

    public func predictBlockLogits(
        probabilities: MLXArray,
        timestep: Float,
        cache: [any KVCache]?
    ) -> MLXArray {
        let probs = probabilities.ndim == 2 ? probabilities.expandedDimensions(axis: 0) : probabilities
        let hidden = model.forward(
            inputsEmbeds: model.softEmbed(probs),
            timestep: timestep,
            mask: MLXFast.ScaledDotProductAttentionMaskMode.none,
            cache: cache,
            commitToCache: false
        )
        return projectLogits(hidden)
    }

    public func forwardFullSequence(
        tokens: MLXArray,
        promptLength: Int,
        timestep: Float = 1.0,
        blockSize: Int? = nil
    ) -> MLXArray {
        let batch = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let maskArray = Self.makeBlockBidirectionalMask(
            promptLength: promptLength,
            blockSize: blockSize ?? configuration.blockSize,
            totalLength: batch.dim(1)
        )
        let hidden = model.forward(
            inputsEmbeds: model.embedTokens(batch),
            timestep: timestep,
            mask: .array(maskArray),
            cache: nil,
            commitToCache: false
        )
        return projectLogits(hidden)
    }
}

enum FLUNGCheckpoint {
    private static let topLevelPrefixes: [(String, String)] = [
        ("transformer.wte.", "model.embed_tokens."),
        ("model.embeddings.", "model.embed_tokens."),
        ("transformer.ln_f.", "model.norm."),
        ("model.ln_f.", "model.norm."),
        ("model.lm_head.", "lm_head."),
        ("t_embed.", "model.t_embed."),
        ("time_embed.", "model.t_embed."),
        ("timestep_embed.", "model.t_embed."),
        ("flow_time_embed.", "model.t_embed."),
        ("model.time_embed.", "model.t_embed."),
        ("model.timestep_embed.", "model.t_embed."),
        ("model.flow_time_embed.", "model.t_embed."),
        ("transformer.h.", "model.layers."),
        ("model.blocks.", "model.layers."),
        ("blocks.", "model.layers."),
    ]

    private static let innerReplacements: [(String, String)] = [
        (".t_embed.linear_1.", ".t_embed.fc1."),
        (".t_embed.linear_2.", ".t_embed.fc2."),
        (".t_embed.mlp.0.", ".t_embed.fc1."),
        (".t_embed.mlp.2.", ".t_embed.fc2."),
        (".attn.", ".self_attn."),
        (".self_attn.attn_out.", ".self_attn.o_proj."),
        (".self_attn.out_proj.", ".self_attn.o_proj."),
        (".attn_norm.", ".input_layernorm."),
        (".norm_1.", ".input_layernorm."),
        (".norm1.", ".input_layernorm."),
        (".ff_norm.", ".post_attention_layernorm."),
        (".mlp_norm.", ".post_attention_layernorm."),
        (".norm_2.", ".post_attention_layernorm."),
        (".norm2.", ".post_attention_layernorm."),
        (".mlp.ff_proj.", ".mlp.gate_proj."),
        (".mlp.w1.", ".mlp.gate_proj."),
        (".mlp.w3.", ".mlp.up_proj."),
        (".mlp.ff_out.", ".mlp.down_proj."),
        (".mlp.w2.", ".mlp.down_proj."),
        (".adaLN_modulation.1.", ".adaln_proj."),
        (".adaLN_modulation.", ".adaln_proj."),
        (".adaln.", ".adaln_proj."),
        (".t_proj.", ".adaln_proj."),
        (".time_proj.", ".adaln_proj."),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: FLUNGConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (rawKey, rawValue) in weights {
            let key = canonicalKey(rawKey)
            guard !shouldDrop(key, config: config) else { continue }
            out[key] = rawValue
        }
        return out
    }

    private static func canonicalKey(_ raw: String) -> String {
        var key = raw.hasPrefix("language_model.") ? String(raw.dropFirst("language_model.".count)) : raw
        for (from, to) in topLevelPrefixes where key.hasPrefix(from) {
            key = to + key.dropFirst(from.count)
            break
        }
        for (from, to) in innerReplacements {
            key = key.replacingOccurrences(of: from, with: to)
        }
        return key
    }

    private static func shouldDrop(_ key: String, config: FLUNGConfiguration) -> Bool {
        if config.tieWordEmbeddings && (key == "lm_head" || key.hasPrefix("lm_head.")) { return true }
        if key.contains("rotary_emb.inv_freq") || key.hasSuffix(".rotary_emb") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers",
           let idx = Int(parts[2]), idx >= config.numHiddenLayers {
            return true
        }
        return false
    }
}

extension MLXInferenceEngine {
    static func registerFLUNGAliases() async {
        for type in FLUNGModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try FLUNGModel(configurationData: data)
            }
        }
    }
}
