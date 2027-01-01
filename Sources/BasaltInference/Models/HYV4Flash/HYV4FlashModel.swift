import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package struct HYV4FlashLayerContext {
    let mask: MLXFast.ScaledDotProductAttentionMaskMode
    let cache: (any KVCache)?
    let positions: MLXArray?
    let tokenIds: MLXArray?
    let probe: (any ForwardProbe)?
}

package final class HYV4FlashDecoderLayer: Module {
    let layerIndex: Int
    let isSlidingWindow: Bool
    let enableIHC: Bool

    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: HYV4FlashAttention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: UnaryLayer
    @ModuleInfo(key: "hc_attn_layer") var hcAttnLayer: HYV4FlashIHCLayer?
    @ModuleInfo(key: "hc_mlp_layer") var hcMLPLayer: HYV4FlashIHCLayer?
    @ModuleInfo(key: "engram_layer") var engramLayer: HYV4FlashEngramLayer?

    package init(config: HYV4FlashConfiguration, layerIndex: Int, engramRowStore: NGramRowStore? = nil) {
        self.layerIndex = layerIndex
        self.isSlidingWindow = config.attentionTier(forLayer: layerIndex) == .slidingWindowAttention
        self.enableIHC = config.enableIHC
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = HYV4FlashAttention(config: config, layerIndex: layerIndex)
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = config.isMoELayer(layerIndex)
            ? HYV4FlashLatentMoE(config: config)
            : HYV4FlashDenseMLP(config: config)
        if config.enableIHC {
            self._hcAttnLayer.wrappedValue = HYV4FlashIHCLayer(
                hiddenSize: config.hiddenSize, hcMult: config.hcMult,
                hcMagnitude: config.hcMagnitude, hcEps: config.hcEps, rmsNormEps: config.rmsNormEps
            )
            self._hcMLPLayer.wrappedValue = HYV4FlashIHCLayer(
                hiddenSize: config.hiddenSize, hcMult: config.hcMult,
                hcMagnitude: config.hcMagnitude, hcEps: config.hcEps, rmsNormEps: config.rmsNormEps
            )
        }
        if config.hasEngram(atLayer: layerIndex), var engramConfig = config.engram {
            if !config.enableIHC { engramConfig.hcMult = 1 }
            self._engramLayer.wrappedValue = HYV4FlashEngramLayer(
                hiddenSize: config.hiddenSize, engram: engramConfig,
                layerZeroBasedIndex: layerIndex, rmsNormEps: config.rmsNormEps, rowStore: engramRowStore
            )
        }
        super.init()
    }

    package func callAsFunction(_ state: MLXArray, context: HYV4FlashLayerContext) -> MLXArray {
        var current = applyEngram(state, tokenIds: context.tokenIds, cache: context.cache)
        if let hcAttnLayer {
            current = hcAttnLayer.apply(current) { branchIn in
                selfAttn(
                    inputLayernorm(branchIn), mask: context.mask,
                    cache: context.cache, positions: context.positions
                )
            }
        } else {
            current = current + selfAttn(
                inputLayernorm(current), mask: context.mask,
                cache: context.cache, positions: context.positions
            )
        }
        if let hcMLPLayer {
            return hcMLPLayer.apply(current) { runMLP(postAttentionLayernorm($0), probe: context.probe) }
        }
        return current + runMLP(postAttentionLayernorm(current), probe: context.probe)
    }

    private func runMLP(_ normed: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        if let moe = mlp as? HYV4FlashLatentMoE {
            return moe.forward(normed, layerIdx: layerIndex, probe: probe)
        }
        return mlp(normed)
    }

    private func applyEngram(_ state: MLXArray, tokenIds: MLXArray?, cache: (any KVCache)?) -> MLXArray {
        guard let engramLayer, let tokenIds else { return state }
        if enableIHC { return engramLayer(tokenIds: tokenIds, streams: state, cache: cache) }
        return engramLayer(
            tokenIds: tokenIds,
            streams: state.expandedDimensions(axis: -2),
            cache: cache
        ).squeezed(axis: -2)
    }
}

package final class HYV4FlashInnerModel: Module {
    let config: HYV4FlashConfiguration
    let firstDSAIndex: Int?
    let firstSWAIndex: Int?

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [HYV4FlashDecoderLayer]
    @ModuleInfo(key: "hc_head") var hcHead: HYV4FlashIHCHead?
    @ModuleInfo(key: "norm") var norm: RMSNorm

    package init(config: HYV4FlashConfiguration, engramRowStores: [Int: NGramRowStore] = [:]) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let built = (0 ..< config.numHiddenLayers).map { idx in
            HYV4FlashDecoderLayer(config: config, layerIndex: idx, engramRowStore: engramRowStores[idx])
        }
        self._layers.wrappedValue = built
        if config.enableIHC {
            self._hcHead.wrappedValue = HYV4FlashIHCHead(
                hiddenSize: config.hiddenSize, hcMult: config.hcMult,
                hcMagnitude: config.hcMagnitude, hcEps: config.hcEps, rmsNormEps: config.rmsNormEps
            )
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.firstDSAIndex = built.firstIndex { !$0.isSlidingWindow }
        self.firstSWAIndex = built.firstIndex { $0.isSlidingWindow }
        super.init()
    }

    package func callAsFunction(
        _ inputIds: MLXArray,
        cache: [any KVCache]? = nil,
        positions: MLXArray? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        forwardHidden(embedTokens(inputIds), tokenIds: inputIds, cache: cache, positions: positions, probe: probe)
    }

    package func forwardHidden(
        _ embedded: MLXArray,
        tokenIds: MLXArray? = nil,
        cache: [any KVCache]? = nil,
        positions: MLXArray? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let computeDType = embedded.dtype
        let seqLen = embedded.dim(1)
        let dsaMask = firstDSAIndex.map { idx in
            makeAttentionMask(n: seqLen, cache: cache.flatMap { idx < $0.count ? $0[idx] : nil }, windowSize: nil)
        }
        let swaMask = firstSWAIndex.map { idx in
            makeAttentionMask(
                n: seqLen, cache: cache.flatMap { idx < $0.count ? $0[idx] : nil }, windowSize: config.slidingWindow
            )
        }
        var state = config.enableIHC ? HYV4FlashIHCLayer.expandStreams(embedded, hcMult: config.hcMult) : embedded
        for (idx, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            let layerMask = (layer.isSlidingWindow ? swaMask : dsaMask) ?? .causal
            state = layer(
                state,
                context: HYV4FlashLayerContext(
                    mask: layerMask, cache: layerCache, positions: positions, tokenIds: tokenIds, probe: probe
                )
            )
            if let probe {
                state = applyResidualProbe(probe, layer: idx, state: state, computeDType: computeDType)
            }
        }
        return norm(collapseStreams(state, computeDType: computeDType))
    }

    private func collapseStreams(_ state: MLXArray, computeDType: DType) -> MLXArray {
        if let hcHead { return hcHead(state).asType(computeDType) }
        if config.enableIHC { return HyperConnectionSublayer.collapseStreams(state, mode: .mean).asType(computeDType) }
        return state
    }

    private func applyResidualProbe(
        _ probe: any ForwardProbe, layer: Int, state: MLXArray, computeDType: DType
    ) -> MLXArray {
        guard config.enableIHC else { return probe.residual(layer: layer, state) }
        let collapsed = HyperConnectionSublayer.collapseStreams(state, mode: .mean).asType(computeDType)
        let edited = probe.residual(layer: layer, collapsed)
        return HyperConnectionSublayer.distributeProbeDelta(
            streams: state, collapsed: collapsed, edited: edited, mode: .mean
        ).asType(state.dtype)
    }
}

public final class HYV4FlashModel: Module, LLMModel, VLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = "hy_v4_flash"
    public static let supportedModelTypes = ["hy_v4_flash", "hy-v4-flash", "hunyuan_v4_flash", "hy4_flash", "hy4.1_flash"]

    public let config: HYV4FlashConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "model") package var model: HYV4FlashInnerModel
    @ModuleInfo(key: "lm_head") package var lmHead: Linear?
    @ModuleInfo(key: "vit") package var vit: HYV4FlashVisionTower?
    @ModuleInfo(key: "dfly") package var dfly: HYV4FlashDFly21Drafter?

    public var loraLayers: [Module] { model.layers }

    public convenience init(_ configuration: HYV4FlashConfiguration) {
        self.init(configuration, engramRowStores: [:])
    }

    public init(_ configuration: HYV4FlashConfiguration, engramRowStores: [Int: NGramRowStore]) {
        self.config = configuration
        self.vocabularySize = configuration.vocabSize
        self.kvHeads = (0 ..< configuration.numHiddenLayers).map { configuration.headsForLayer($0) }
        self._model.wrappedValue = HYV4FlashInnerModel(config: configuration, engramRowStores: engramRowStores)
        if !configuration.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(configuration.hiddenSize, configuration.vocabSize, bias: false)
        }
        if let visionConfig = configuration.visionConfig {
            self._vit.wrappedValue = HYV4FlashVisionTower(
                visionConfig: visionConfig, textHiddenSize: configuration.hiddenSize
            )
        }
        if configuration.dflyConfig != nil {
            self._dfly.wrappedValue = HYV4FlashDFly21Drafter(config: configuration)
        }
        super.init()
    }

    public convenience init(configurationData: Data) throws {
        self.init(try HYV4FlashConfiguration.decodeFlexible(from: configurationData))
    }

    public func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        model.layers.map { layer in
            let base = layer.selfAttn.makeCache()
            return layer.engramLayer != nil ? HYV4FlashEngramKVCache(base: base) : base
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [any KVCache]?, state: LMOutput.State?) -> LMOutput {
        LMOutput(logits: forwardWithProbe(input.tokens, cache: cache, probe: currentBasaltForwardProbe), state: state)
    }

    public func callAsFunction(_ input: LMInput, cache: [any KVCache]?, state: LMOutput.State?) -> LMOutput {
        guard let image = input.image, image.pixels.size > 0 else {
            return callAsFunction(input.text, cache: cache, state: state)
        }
        return LMOutput(logits: callWithVision(input.text.tokens, pixelValues: image.pixels, cache: cache), state: state)
    }

    package func forwardWithProbe(
        _ inputs: MLXArray, cache: [any KVCache]?, probe: (any ForwardProbe)?
    ) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let activeProbe = probe ?? currentBasaltForwardProbe
        return withBasaltForwardProbe(activeProbe) {
            projectLogits(model(ids, cache: cache, probe: activeProbe))
        }
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            guard config.enableLMHeadFP32 else { return lmHead(hidden) }
            if type(of: lmHead) == Linear.self {
                let weight = lmHead.weight.dtype == .float32 ? lmHead.weight : lmHead.weight.asType(.float32)
                let projected = matmul(hidden.asType(.float32), weight.T)
                return lmHead.bias.map { projected + $0.asType(.float32) } ?? projected
            }
            return lmHead(hidden).asType(.float32)
        }
        let tied = model.embedTokens.asLinear(hidden)
        return config.enableLMHeadFP32 ? tied.asType(.float32) : tied
    }
}

extension HYV4FlashModel {
    public func callWithVision(
        _ tokenIds: MLXArray, pixelValues: MLXArray?, cache: [any KVCache]?
    ) -> MLXArray {
        let ids = tokenIds.ndim == 1 ? tokenIds[.newAxis] : tokenIds
        guard let pixelValues, pixelValues.size > 0, let vit, let visionConfig = config.visionConfig else {
            return forwardWithProbe(ids, cache: cache, probe: currentBasaltForwardProbe)
        }
        let visionFeatures = vit(pixelValues).reshaped(-1, config.hiddenSize)
        let merged = mergeVisionEmbeddings(ids: ids, visionFeatures: visionFeatures, visionConfig: visionConfig)
        let activeProbe = currentBasaltForwardProbe
        return withBasaltForwardProbe(activeProbe) {
            projectLogits(model.forwardHidden(merged, tokenIds: ids, cache: cache, probe: activeProbe))
        }
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard let image = input.image, image.pixels.size > 0 else {
            return .tokens(try BasaltChunkedPrefill.prefillAllButTail(
                model: self, input: input, cache: cache, state: state, prefill: prefill
            ))
        }
        guard let vit, let visionConfig = config.visionConfig else {
            throw BasaltError.invalidRequestStructure(details: "hy_v4_flash model has no vit vision tower configured")
        }
        guard (cache.first?.offset ?? 0) == 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "hy_v4_flash reads image inputs only at the start of a prompt"
            )
        }
        let ids = input.text.tokens.ndim == 1 ? input.text.tokens[.newAxis] : input.text.tokens
        let gridTHW = image.frames?.map { ($0.t, $0.h, $0.w) }
        let visionFeatures = vit(image.pixels, gridTHW: gridTHW).reshaped(-1, config.hiddenSize)
        let merged = try validatedVisionEmbeddings(ids: ids, visionFeatures: visionFeatures, visionConfig: visionConfig)
        return try prefillMergedEmbeddings(merged: merged, ids: ids, cache: cache, state: state, prefill: prefill)
    }

    public func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws -> PrepareResult {
        try prepare(input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: windowSize ?? 512))
    }

    private func prefillMergedEmbeddings(
        merged: MLXArray, ids: MLXArray, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let total = merged.dim(1)
        guard total > 0 else {
            throw BasaltError.invalidRequestStructure(details: "hy_v4_flash input prompt is empty")
        }
        let processed = try prefill.forEachChunk(total: total) { range in
            _ = model.forwardHidden(merged[0..., range], tokenIds: ids[0..., range], cache: cache, probe: nil)
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let activeProbe = currentBasaltForwardProbe
        let hidden = withBasaltForwardProbe(activeProbe) {
            model.forwardHidden(merged[0..., processed...], tokenIds: ids[0..., processed...], cache: cache, probe: activeProbe)
        }
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: projectLogits(hidden[0..., (hidden.dim(1) - 1)...]), state: state))
    }

    private func validatedVisionEmbeddings(
        ids: MLXArray, visionFeatures: MLXArray, visionConfig: HYV4FlashVisionConfig
    ) throws -> MLXArray {
        let (imageMask, combinedMask, imageCount, combinedCount) = visionMasks(ids: ids, visionConfig: visionConfig)
        let featureCount = visionFeatures.dim(0)
        guard imageCount == featureCount || combinedCount == featureCount else {
            throw BasaltError.invalidRequestStructure(
                details: "hy_v4_flash image placeholder count (\(imageCount)/\(combinedCount)) != vision tokens (\(featureCount))"
            )
        }
        return spliceEmbeddings(ids: ids, mask: imageCount == featureCount ? imageMask : combinedMask, visionFeatures: visionFeatures)
    }

    private func mergeVisionEmbeddings(
        ids: MLXArray, visionFeatures: MLXArray, visionConfig: HYV4FlashVisionConfig
    ) -> MLXArray {
        let (imageMask, combinedMask, imageCount, combinedCount) = visionMasks(ids: ids, visionConfig: visionConfig)
        let featureCount = visionFeatures.dim(0)
        let mask = (imageCount != featureCount && combinedCount == featureCount) ? combinedMask : imageMask
        return spliceEmbeddings(ids: ids, mask: mask, visionFeatures: visionFeatures)
    }

    private func visionMasks(
        ids: MLXArray, visionConfig: HYV4FlashVisionConfig
    ) -> (image: MLXArray, combined: MLXArray, imageCount: Int, combinedCount: Int) {
        let imageMask = ids .== Int32(visionConfig.imageTokenId)
        let combinedMask = imageMask .|| (ids .== Int32(visionConfig.imageNewlineTokenId))
        return (
            imageMask,
            combinedMask,
            imageMask.asType(.int32).sum().item(Int.self),
            combinedMask.asType(.int32).sum().item(Int.self)
        )
    }

    private func spliceEmbeddings(ids: MLXArray, mask: MLXArray, visionFeatures: MLXArray) -> MLXArray {
        let inBounds = (ids .>= Int32(0)) .&& (ids .< Int32(config.vocabSize))
        let safeIds = MLX.where(inBounds .&& (.!mask), ids, Int32(0))
        let textEmbeds = model.embedTokens(safeIds)
        let featureCount = visionFeatures.dim(0)
        guard mask.asType(.int32).sum().item(Int.self) > 0, featureCount > 0 else { return textEmbeds }
        let rawIndex = cumsum(mask.reshaped(-1).asType(.int32), axis: 0) - Int32(1)
        let clipped = MLX.clip(rawIndex, min: Int32(0), max: Int32(featureCount - 1)).reshaped(mask.shape)
        let active = mask .&& (rawIndex.reshaped(mask.shape) .< Int32(featureCount))
        return MLX.where(active[.ellipsis, .newAxis], visionFeatures.take(clipped, axis: 0).asType(textEmbeds.dtype), textEmbeds)
    }
}

extension HYV4FlashModel {
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = HYV4FlashCheckpoint.sanitize(weights, config: config)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    public static func isProtectedFromQuantization(_ path: String) -> Bool {
        if path == "lm_head" || path.hasPrefix("lm_head.") || path.hasPrefix("vit.")
            || path.contains(".hc_attn_layer") || path.contains(".hc_mlp_layer") || path.contains(".hc_head")
            || path.contains(".engram_layer.") || path.contains(".compressed_indexer.")
            || path.hasSuffix(".learnable_sink_param") {
            return true
        }
        return !WeightConverter.isLinearPath(path + ".weight")
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try HYV4FlashModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try HYV4FlashModel(configurationData: data)
            }
        }
    }
}

enum HYV4FlashCheckpoint {
    private static let dflyPrefixRemaps: [(from: String, to: String)] = [
        ("model.dfly_layers.mtp_fusion.", "dfly.mtp_fusion."),
        ("model.dfly_layers.logit_correction.", "dfly.logit_correction."),
        ("model.dfly_layers.confidence_head.", "dfly.confidence_head."),
        ("model.dfly_layers.final_norm.", "dfly.final_norm."),
        ("model.dfly_layers.lm_head.", "dfly.lm_head."),
        ("model.dfly_layers.", "dfly.dfly_layers."),
        ("model.mtp_fusion.", "dfly.mtp_fusion."),
        ("model.logit_correction.", "dfly.logit_correction."),
        ("model.confidence_head.", "dfly.confidence_head."),
        ("model.dfly_final_norm.", "dfly.final_norm."),
    ]

    static func sanitize(_ weights: [String: MLXArray], config: HYV4FlashConfiguration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        var duplicates = Set<String>()
        out.reserveCapacity(weights.count)
        for (rawKey, value) in weights where !isIgnoredRawKey(rawKey) {
            let key = canonicalizeKey(rawKey)
            guard !shouldDropCanonical(key, config: config) else { continue }
            if out.updateValue(value, forKey: key) != nil { duplicates.insert(key) }
        }
        stackEngramHCScales(&out, config: config)
        for idx in 0 ..< config.numHiddenLayers where config.isMoELayer(idx) {
            let prefix = "model.layers.\(idx).mlp"
            remapRouter(&out, prefix: prefix, duplicates: duplicates, raw: weights)
            out = HYV4FlashLatentMoE.splitStackedExpertWeights(out, prefix: prefix)
        }
        if let visionConfig = config.visionConfig {
            let expectedPatchShape = [visionConfig.hiddenSize, visionConfig.patchSize, visionConfig.patchSize, 3]
            out = HYV4FlashVisionTower.sanitizeVisionWeights(out, expectedPatchShape: expectedPatchShape)
        }
        if config.enableLMHeadFP32 { preserveFP32LMHead(&out) }
        return out
    }

    private static func remapRouter(
        _ weights: inout [String: MLXArray], prefix: String, duplicates: Set<String>, raw: [String: MLXArray]
    ) {
        let aliases = [("weight", "gate.weight"), ("e_score_correction_bias", "e_score_correction_bias")]
        for (source, target) in aliases {
            let from = "\(prefix).gate.\(source)"
            let to = "\(prefix).router.\(target)"
            if duplicates.contains(from) || duplicates.contains(to) {
                for key in [from, to] where duplicates.contains(key) {
                    weights[key] = raw[key]
                    let wrapped = "language_model." + key
                    let short = "language_model." + key.dropFirst("model.".count)
                    weights[wrapped] = raw[wrapped]
                    weights[short] = raw[short]
                }
                continue
            }
            guard weights[to] == nil, let value = weights.removeValue(forKey: from) else { continue }
            weights[to] = value
        }
    }

    private static func isIgnoredRawKey(_ key: String) -> Bool {
        key.contains("rotary_emb.inv_freq") || key == "position_ids" || key.hasSuffix(".position_ids")
    }

    static func canonicalizeKey(_ rawKey: String) -> String {
        var key = stripLanguageModelPrefix(rawKey)
        if key.hasPrefix("model.vit.") { key = "vit." + key.dropFirst("model.vit.".count) }
        if key.hasPrefix("dfly_layers.") { key = "model." + key }
        for entry in dflyPrefixRemaps where key.hasPrefix(entry.from) {
            key = entry.to + key.dropFirst(entry.from.count)
            break
        }
        return key.replacingOccurrences(
            of: ".engram_layer.multi_head_embedding.embedding.",
            with: ".engram_layer.multi_head_embedding."
        )
    }

    private static func stripLanguageModelPrefix(_ rawKey: String) -> String {
        guard rawKey.hasPrefix("language_model.") else { return rawKey }
        let rest = String(rawKey.dropFirst("language_model.".count))
        if rest.hasPrefix("lm_head.") || rest.hasPrefix("model.") || rest.hasPrefix("vit.") || rest.hasPrefix("dfly.") {
            return rest
        }
        return "model." + rest
    }

    private static func shouldDropCanonical(_ key: String, config: HYV4FlashConfiguration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if config.visionConfig == nil && key.hasPrefix("vit.") { return true }
        if config.dflyConfig == nil && key.hasPrefix("dfly.") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers", let idx = Int(parts[2]) {
            return idx >= config.numHiddenLayers
        }
        return false
    }

    private static func stackEngramHCScales(_ out: inout [String: MLXArray], config: HYV4FlashConfiguration) {
        let count = config.enableIHC ? config.hcMult : 1
        guard count > 0 else { return }
        for idx in 0 ..< config.numHiddenLayers where config.hasEngram(atLayer: idx) {
            let base = "model.layers.\(idx).engram_layer.unified_per_hc_scales"
            guard out[base] == nil else { continue }
            let keys = (0 ..< count).map { "\(base).\($0)" }
            guard keys.allSatisfy({ out[$0] != nil }) else { continue }
            out[base] = MLX.stacked(keys.compactMap { out.removeValue(forKey: $0) }, axis: 0)
        }
    }

    private static func preserveFP32LMHead(_ out: inout [String: MLXArray]) {
        for key in ["lm_head.weight", "lm_head.bias"] {
            if let tensor = out[key], tensor.dtype.isFloatingPoint, tensor.dtype != .float32 {
                out[key] = tensor.asType(.float32)
            }
        }
    }
}
