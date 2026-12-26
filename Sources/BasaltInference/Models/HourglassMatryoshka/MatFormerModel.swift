import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class MatFormerMLP: Module {
    @ModuleInfo(key: "gate_proj") public var gate: Linear
    @ModuleInfo(key: "up_proj") public var up: Linear
    @ModuleInfo(key: "down_proj") public var down: Linear

    public init(hiddenSize: Int, intermediateSize: Int, bias: Bool = false) {
        _gate.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        _up.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        _down.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray, slice: MatryoshkaSliceSpec) -> MLXArray {
        MatryoshkaDynamicSlicer.applySwiGLUMLP(
            gate: gate,
            up: up,
            down: down,
            input: x,
            width: slice.width,
            intermediateWidth: slice.intermediateWidth
        )
    }
}

public final class MatFormerDecoderLayer: Module {
    @ModuleInfo(key: "input_layernorm") public var inputNorm: RMSNorm
    @ModuleInfo(key: "self_attn") public var attention: MatryoshkaAttention
    @ModuleInfo(key: "post_attention_layernorm") public var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "mlp") public var mlp: MatFormerMLP

    public init(_ config: MatFormerConfiguration) {
        let dims = config.dimensions
        _inputNorm.wrappedValue = RMSNorm(dimensions: dims.hiddenSize, eps: config.rmsNormEps)
        _attention.wrappedValue = MatryoshkaAttention(
            dimensions: dims,
            ropeTheta: config.ropeTheta,
            bias: config.attentionBias
        )
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: dims.hiddenSize, eps: config.rmsNormEps)
        _mlp.wrappedValue = MatFormerMLP(
            hiddenSize: dims.hiddenSize,
            intermediateSize: dims.intermediateSize,
            bias: config.mlpBias
        )
    }

    public func callAsFunction(
        _ x: MLXArray,
        slice: MatryoshkaSliceSpec,
        cache: KVCache? = nil
    ) -> MLXArray {
        let normed = MatryoshkaDynamicSlicer.applyRMSNorm(inputNorm, input: x, width: slice.width)
        let h = x + attention(normed, slice: slice, cache: cache)
        let mlpInput = MatryoshkaDynamicSlicer.applyRMSNorm(postAttentionNorm, input: h, width: slice.width)
        return h + mlp(mlpInput, slice: slice)
    }
}

public final class MatFormerModelInner: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") public var layers: [MatFormerDecoderLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm

    public init(_ config: MatFormerConfiguration) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in MatFormerDecoderLayer(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    public func callAsFunction(
        _ tokens: MLXArray,
        slice: MatryoshkaSliceSpec,
        cache: [KVCache]? = nil
    ) -> MLXArray {
        var h = MatryoshkaDynamicSlicer.applyEmbedding(embedTokens, tokens: tokens, width: slice.width)
        for index in 0 ..< slice.depth {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            h = layers[index](h, slice: slice, cache: layerCache)
        }
        return MatryoshkaDynamicSlicer.applyRMSNorm(norm, input: h, width: slice.width)
    }
}

public struct MatFormerSelfSpeculativeResult: Equatable, Sendable {
    public let tokens: [Int32]
    public let totalDraftTokens: Int
    public let totalAcceptedTokens: Int
    public let verifySteps: Int

    public init(
        tokens: [Int32],
        totalDraftTokens: Int,
        totalAcceptedTokens: Int,
        verifySteps: Int
    ) {
        self.tokens = tokens
        self.totalDraftTokens = totalDraftTokens
        self.totalAcceptedTokens = totalAcceptedTokens
        self.verifySteps = verifySteps
    }

    public var acceptanceRate: Double {
        guard totalDraftTokens > 0 else { return 0.0 }
        return Double(totalAcceptedTokens) / Double(totalDraftTokens)
    }
}

public final class MatFormerModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = "matformer"
    public static let modelTypes = ["matformer", "elastic", "matryoshka", "hourglass_matryoshka"]

    public let configuration: MatFormerConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var activeGranularity: MatFormerGranularity

    @ModuleInfo(key: "model") public var model: MatFormerModelInner
    @ModuleInfo(key: "lm_head") public var lmHead: Linear?

    public init(_ config: MatFormerConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Array(repeating: config.numKeyValueHeads, count: config.numHiddenLayers)
        self.activeGranularity = config.defaultGranularity
        _model.wrappedValue = MatFormerModelInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        } else {
            _lmHead.wrappedValue = nil
        }
    }

    public var loraLayers: [Module] { model.layers }

    public var activeGroupSize: Int {
        guard let first = model.layers.first?.attention.wq else { return 0 }
        if let ql = first as? QuantizedLinear { return ql.groupSize }
        if let nf4 = first as? NF4Linear { return nf4.groupSize }
        return 0
    }

    public var fullSliceSpec: MatryoshkaSliceSpec {
        MatryoshkaSliceSpec(
            width: configuration.hiddenSize,
            heads: configuration.numAttentionHeads,
            kvHeads: configuration.numKeyValueHeads,
            intermediateWidth: configuration.intermediateSize,
            depth: configuration.numHiddenLayers
        )
    }

    public func resolvedSlice(for granularity: MatFormerGranularity? = nil) throws(BasaltError) -> MatryoshkaSliceSpec {
        try configuration.resolveSlice(for: granularity ?? activeGranularity, groupSize: activeGroupSize)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let slice = (try? resolvedSlice(for: activeGranularity)) ?? fullSliceSpec
        return forwardUnchecked(inputs, slice: slice, cache: cache)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let logits = callAsFunction(input.tokens, cache: cache)
        return LMOutput(logits: logits, state: state)
    }

    public func forward(
        _ inputs: MLXArray,
        granularity: MatFormerGranularity,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        let slice = try resolvedSlice(for: granularity)
        return forwardUnchecked(inputs, slice: slice, cache: cache)
    }

    public func forward(
        _ inputs: MLXArray,
        slice: MatryoshkaSliceSpec,
        cache: [KVCache]? = nil
    ) throws(BasaltError) -> MLXArray {
        do {
            _ = try slice.validated(against: configuration.dimensions)
        } catch {
            throw .modelConfigurationInvalid(path: "matformer", reason: "Invalid slice: \(error)")
        }
        return forwardUnchecked(inputs, slice: slice, cache: cache)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try (0 ..< configuration.numHiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(weights.count)
        for (rawKey, tensor) in weights {
            if configuration.tieWordEmbeddings, rawKey.hasPrefix("lm_head.") {
                continue
            }
            mapped[Self.canonicalWeightKey(rawKey)] = tensor
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func forwardUnchecked(
        _ inputs: MLXArray,
        slice: MatryoshkaSliceSpec,
        cache: [KVCache]?
    ) -> MLXArray {
        let batchTokens = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let hidden = model(batchTokens, slice: slice, cache: cache)
        if let lmHead {
            return MatryoshkaDynamicSlicer.applyLinear(lmHead, input: hidden, inWidth: slice.width, outWidth: vocabularySize)
        }
        return MatryoshkaDynamicSlicer.applyEmbeddingAsLinear(model.embedTokens, input: hidden, width: slice.width)
    }

    static func canonicalWeightKey(_ key: String) -> String {
        if key.hasPrefix("model.") || key.hasPrefix("lm_head.") {
            return key
        }
        if key.hasPrefix("embed_tokens.") || key.hasPrefix("norm.") {
            return "model." + key
        }
        if key.hasPrefix("layers.") {
            var rewritten = "model." + key
            for proj in ["q_proj.", "k_proj.", "v_proj.", "o_proj."] {
                if !rewritten.contains(".self_attn."), let range = rewritten.range(of: "." + proj) {
                    rewritten.replaceSubrange(range, with: ".self_attn." + proj)
                    return rewritten
                }
            }
            for proj in ["gate_proj.", "up_proj.", "down_proj."] {
                if !rewritten.contains(".mlp."), let range = rewritten.range(of: "." + proj) {
                    rewritten.replaceSubrange(range, with: ".mlp." + proj)
                    return rewritten
                }
            }
            return rewritten
        }
        return key
    }
    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(MatFormerConfiguration.self, from: data).validated()
        self.init(config)
    }
}

private struct SpeculativeRunContext {
    let maxNewTokens: Int
    let draftLength: Int
    let targetSlice: MatryoshkaSliceSpec
    let draftSlice: MatryoshkaSliceSpec
    let targetCache: [KVCache]
    let draftCache: [KVCache]
}

extension MatFormerModel {
    public func decodeGreedy(
        promptTokens: [Int32],
        maxNewTokens: Int,
        granularity: MatFormerGranularity? = nil
    ) throws(BasaltError) -> [Int32] {
        guard !promptTokens.isEmpty else {
            throw .invalidRequestStructure(details: "promptTokens cannot be empty.")
        }
        guard maxNewTokens >= 0 else {
            throw .invalidRequestStructure(details: "maxNewTokens must be non-negative.")
        }
        if maxNewTokens == 0 { return [] }
        let slice = try resolvedSlice(for: granularity)
        let cache: [KVCache] = (0 ..< slice.depth).map { _ in KVCacheSimple() }
        let prefillLogits = forwardUnchecked(MLXArray(promptTokens)[.newAxis, 0...], slice: slice, cache: cache)
        var lastToken = Self.argMaxToken(prefillLogits[0, -1, 0...])
        var generated: [Int32] = [lastToken]
        generated.reserveCapacity(maxNewTokens)
        while generated.count < maxNewTokens {
            let stepLogits = forwardUnchecked(MLXArray([lastToken])[.newAxis, 0...], slice: slice, cache: cache)
            lastToken = Self.argMaxToken(stepLogits[0, -1, 0...])
            generated.append(lastToken)
        }
        return generated
    }

    public func decodeSelfSpeculative(
        promptTokens: [Int32],
        maxNewTokens: Int,
        draftGranularity: MatFormerGranularity = .small,
        draftLength: Int = 4,
        targetGranularity: MatFormerGranularity? = nil
    ) throws(BasaltError) -> MatFormerSelfSpeculativeResult {
        guard !promptTokens.isEmpty else {
            throw .invalidRequestStructure(details: "promptTokens cannot be empty.")
        }
        guard maxNewTokens >= 0, draftLength >= 1 else {
            throw .invalidRequestStructure(details: "maxNewTokens must be >= 0 and draftLength >= 1.")
        }
        if maxNewTokens == 0 {
            return MatFormerSelfSpeculativeResult(tokens: [], totalDraftTokens: 0, totalAcceptedTokens: 0, verifySteps: 0)
        }
        let targetSlice = try resolvedSlice(for: targetGranularity)
        let draftSlice = try resolvedSlice(for: draftGranularity)
        let targetCache: [KVCache] = (0 ..< targetSlice.depth).map { _ in KVCacheSimple() }
        let draftCache: [KVCache] = (0 ..< draftSlice.depth).map { _ in KVCacheSimple() }
        let promptArray = MLXArray(promptTokens)[.newAxis, 0...]
        let targetPrefill = forwardUnchecked(promptArray, slice: targetSlice, cache: targetCache)
        _ = forwardUnchecked(promptArray, slice: draftSlice, cache: draftCache)
        eval(targetPrefill)
        let firstToken = Self.argMaxToken(targetPrefill[0, -1, 0...])
        let context = SpeculativeRunContext(
            maxNewTokens: maxNewTokens,
            draftLength: draftLength,
            targetSlice: targetSlice,
            draftSlice: draftSlice,
            targetCache: targetCache,
            draftCache: draftCache
        )
        return try runSpeculativeLoop(firstToken: firstToken, context: context)
    }

    private func runSpeculativeLoop(
        firstToken: Int32,
        context: SpeculativeRunContext
    ) throws(BasaltError) -> MatFormerSelfSpeculativeResult {
        var lastToken = firstToken
        var generated: [Int32] = [firstToken]
        generated.reserveCapacity(context.maxNewTokens)
        var totalDraft = 0
        var totalAccepted = 0
        var verifySteps = 0
        while generated.count < context.maxNewTokens {
            let k = min(context.draftLength, context.maxNewTokens - generated.count)
            let draftTokens = proposeDraftTokens(
                startToken: lastToken,
                count: k,
                slice: context.draftSlice,
                cache: context.draftCache
            )
            let verifyInput = MLXArray([lastToken] + draftTokens)[.newAxis, 0...]
            let targetLogits = forwardUnchecked(verifyInput, slice: context.targetSlice, cache: context.targetCache)
            let targetPreds = argMax(targetLogits[0, 0..., 0...], axis: -1).asArray(Int32.self)
            let outcome = try MatFormerSpeculativeCore.verifyGreedy(
                draftTokens: draftTokens,
                targetArgMaxTokens: targetPreds
            )
            totalDraft += outcome.draftCount
            totalAccepted += outcome.acceptedCount
            verifySteps += 1
            Self.trimCaches(context.targetCache, by: outcome.targetTrimCount)
            if outcome.needsDraftCatchup, let lastDraft = draftTokens.last {
                let catchup = forwardUnchecked(
                    MLXArray([lastDraft])[.newAxis, 0...],
                    slice: context.draftSlice,
                    cache: context.draftCache
                )
                eval(catchup)
            } else {
                Self.trimCaches(context.draftCache, by: outcome.draftTrimCount)
            }
            generated.append(contentsOf: outcome.emittedTokens)
            lastToken = outcome.bonusToken
        }
        return MatFormerSelfSpeculativeResult(
            tokens: Array(generated.prefix(context.maxNewTokens)),
            totalDraftTokens: totalDraft,
            totalAcceptedTokens: totalAccepted,
            verifySteps: verifySteps
        )
    }

    private func proposeDraftTokens(
        startToken: Int32,
        count: Int,
        slice: MatryoshkaSliceSpec,
        cache: [KVCache]
    ) -> [Int32] {
        var proposals: [Int32] = []
        proposals.reserveCapacity(count)
        var current = startToken
        for _ in 0 ..< count {
            let logits = forwardUnchecked(MLXArray([current])[.newAxis, 0...], slice: slice, cache: cache)
            current = Self.argMaxToken(logits[0, -1, 0...])
            proposals.append(current)
        }
        return proposals
    }

    private static func argMaxToken(_ vector: MLXArray) -> Int32 {
        let idx = argMax(vector, axis: -1)
        eval(idx)
        return idx.item(Int32.self)
    }

    private static func trimCaches(_ caches: [KVCache], by count: Int) {
        guard count > 0 else { return }
        for cache in caches {
            _ = cache.trim(count)
        }
    }
}

extension MatFormerModel {
    public static func extractSubmodelWeights(
        _ weights: [String: MLXArray],
        config: MatFormerConfiguration,
        granularity: MatFormerGranularity
    ) throws(BasaltError) -> (weights: [String: MLXArray], config: MatFormerConfiguration) {
        try MatFormerWeightSlicer.extractSubmodelWeights(weights, config: config, granularity: granularity)
    }
}

private enum MatFormerWeightSlicer {
    static func extractSubmodelWeights(
        _ weights: [String: MLXArray],
        config: MatFormerConfiguration,
        granularity: MatFormerGranularity
    ) throws(BasaltError) -> (weights: [String: MLXArray], config: MatFormerConfiguration) {
        let checked = try config.validated()
        let detectedGroupSize = detectQuantizedGroupSize(in: weights, config: checked)
        let slice = try checked.resolveSlice(for: granularity, groupSize: detectedGroupSize)
        let subConfig = try checked.submodelConfiguration(for: slice)
        let headDim = checked.resolvedHeadDim
        var extracted: [String: MLXArray] = [:]
        extracted.reserveCapacity(weights.count)
        var consumed: Set<String> = []

        for key in weights.keys.sorted() where !consumed.contains(key) {
            if let layerIndex = parseLayerIndex(from: key), layerIndex >= slice.depth {
                consumed.insert(key)
                continue
            }
            if let rule = sliceRule(for: key, config: checked, slice: slice, headDim: headDim) {
                try applySliceRule(
                    rule,
                    prefix: tensorPrefix(for: key),
                    weights: weights,
                    into: &extracted,
                    consumed: &consumed
                )
            } else if key.hasSuffix(".weight"), isRMSNormKey(key) {
                extracted[key] = stopGradient(weights[key]![0 ..< slice.width])
                consumed.insert(key)
            } else {
                extracted[key] = stopGradient(weights[key]!)
                consumed.insert(key)
            }
        }
        return (extracted, subConfig)
    }

    private struct LinearSliceRule {
        let fullIn: Int
        let fullOut: Int
        let inWidth: Int
        let outWidth: Int
    }

    private static func sliceRule(
        for key: String,
        config: MatFormerConfiguration,
        slice: MatryoshkaSliceSpec,
        headDim: Int
    ) -> LinearSliceRule? {
        let prefix = tensorPrefix(for: key)
        let qFull = config.numAttentionHeads * headDim
        let kvFull = config.numKeyValueHeads * headDim
        let qOut = slice.heads * headDim
        let kvOut = slice.kvHeads * headDim
        if prefix == "model.embed_tokens" || prefix == "embed_tokens" || prefix == "lm_head" {
            return LinearSliceRule(fullIn: config.hiddenSize, fullOut: config.vocabSize, inWidth: slice.width, outWidth: config.vocabSize)
        }
        if prefix.hasSuffix(".q_proj") {
            return LinearSliceRule(fullIn: config.hiddenSize, fullOut: qFull, inWidth: slice.width, outWidth: qOut)
        }
        if prefix.hasSuffix(".k_proj") || prefix.hasSuffix(".v_proj") {
            return LinearSliceRule(fullIn: config.hiddenSize, fullOut: kvFull, inWidth: slice.width, outWidth: kvOut)
        }
        if prefix.hasSuffix(".o_proj") {
            return LinearSliceRule(fullIn: qFull, fullOut: config.hiddenSize, inWidth: qOut, outWidth: slice.width)
        }
        if prefix.hasSuffix(".gate_proj") || prefix.hasSuffix(".up_proj") {
            return LinearSliceRule(fullIn: config.hiddenSize, fullOut: config.intermediateSize, inWidth: slice.width, outWidth: slice.intermediateWidth)
        }
        if prefix.hasSuffix(".down_proj") {
            return LinearSliceRule(fullIn: config.intermediateSize, fullOut: config.hiddenSize, inWidth: slice.intermediateWidth, outWidth: slice.width)
        }
        return nil
    }

    private static func applySliceRule(
        _ rule: LinearSliceRule,
        prefix: String,
        weights: [String: MLXArray],
        into extracted: inout [String: MLXArray],
        consumed: inout Set<String>
    ) throws(BasaltError) {
        let wKey = prefix + ".weight"
        let sKey = prefix + ".scales"
        let bKey = prefix + ".biases"
        let biasKey = prefix + ".bias"
        let gsKey = prefix + ".global_scale"
        for k in [wKey, sKey, bKey, biasKey, gsKey] where weights[k] != nil {
            consumed.insert(k)
        }
        if let w = weights[wKey], let s = weights[sKey] {
            guard w.dtype == .uint32, w.ndim == 2, s.ndim == 2,
                  w.dim(0) == rule.fullOut, s.dim(0) == rule.fullOut,
                  s.dim(1) > 0, rule.fullIn % s.dim(1) == 0, (w.dim(1) * 32) % rule.fullIn == 0
            else {
                throw .modelConfigurationInvalid(path: prefix, reason: "Unsupported packed quantization tensor layout for \(prefix).")
            }
            let groupSize = rule.fullIn / s.dim(1)
            let bits = (w.dim(1) * 32) / rule.fullIn
            guard [2, 3, 4, 5, 6, 8].contains(bits),
                  groupSize > 0, rule.inWidth % groupSize == 0, (rule.inWidth * bits) % 32 == 0,
                  weights[bKey].map({ $0.shape == s.shape }) ?? true
            else {
                throw .modelConfigurationInvalid(path: prefix, reason: "Quantized slice width \(rule.inWidth) is incompatible with bits=\(bits), groupSize=\(groupSize).")
            }
            let packedIn = (rule.inWidth * bits) / 32
            let groups = rule.inWidth / groupSize
            extracted[wKey] = stopGradient(w[0 ..< rule.outWidth, 0 ..< packedIn])
            extracted[sKey] = stopGradient(s[0 ..< rule.outWidth, 0 ..< groups])
            if let b = weights[bKey] { extracted[bKey] = stopGradient(b[0 ..< rule.outWidth, 0 ..< groups]) }
        } else if let w = weights[wKey] {
            extracted[wKey] = stopGradient(w[0 ..< rule.outWidth, 0 ..< rule.inWidth])
        }
        if let bias = weights[biasKey] {
            extracted[biasKey] = stopGradient(bias[0 ..< rule.outWidth])
        }
        if let gs = weights[gsKey] {
            if UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: rule.fullOut) {
                extracted[gsKey] = stopGradient(gs[0 ..< rule.outWidth])
            } else {
                extracted[gsKey] = stopGradient(gs)
            }
        }
    }

    private static func detectQuantizedGroupSize(in weights: [String: MLXArray], config: MatFormerConfiguration) -> Int {
        var resolved = 0
        for (key, scales) in weights where key.hasSuffix(".scales") && scales.ndim == 2 && scales.dim(1) > 0 {
            let p = String(key.dropLast(".scales".count))
            let fullIn: Int? = p.hasSuffix(".down_proj") ? config.intermediateSize
                : p.hasSuffix(".o_proj") ? (config.numAttentionHeads * config.resolvedHeadDim)
                : (p.hasSuffix(".q_proj") || p.hasSuffix(".k_proj") || p.hasSuffix(".v_proj") || p.hasSuffix(".gate_proj") || p.hasSuffix(".up_proj") || p.hasSuffix("embed_tokens") || p == "lm_head") ? config.hiddenSize
                : nil
            if let fullIn, fullIn % scales.dim(1) == 0 {
                let gs = fullIn / scales.dim(1)
                resolved = resolved == 0 ? gs : lcm(resolved, gs)
            }
        }
        return resolved
    }

    private static func lcm(_ a: Int, _ b: Int) -> Int {
        var x = abs(a), y = abs(b)
        while y != 0 { (x, y) = (y, x % y) }
        return x == 0 ? 0 : (a / x) * b
    }

    private static func tensorPrefix(for key: String) -> String {
        for suffix in [".weight", ".scales", ".biases", ".bias", ".global_scale"] {
            if key.hasSuffix(suffix) {
                return String(key.dropLast(suffix.count))
            }
        }
        return key
    }

    private static func parseLayerIndex(from key: String) -> Int? {
        let marker = "layers."
        guard let range = key.range(of: marker) else { return nil }
        let rest = key[range.upperBound...]
        guard let dot = rest.firstIndex(of: ".") else { return nil }
        return Int(rest[..<dot])
    }

    private static func isRMSNormKey(_ key: String) -> Bool {
        key == "model.norm.weight"
            || key == "norm.weight"
            || key.hasSuffix(".input_layernorm.weight")
            || key.hasSuffix(".post_attention_layernorm.weight")
    }
}
