import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package final class Qwen4DecoderLayer: Module {
    let layerIdx: Int
    let isLinear: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4GatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4Attention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4MLP
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4GatedResidual

    package init(_ config: Qwen4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.isLinear = config.isLinearLayer(layerIdx)
        if isLinear {
            self._linearAttn.wrappedValue = Qwen4GatedDeltaNet(config)
        } else {
            self._selfAttn.wrappedValue = Qwen4Attention(config)
        }
        self._mlp.wrappedValue = Qwen4MLP(config)
        self._attnHyperConnection.wrappedValue = Qwen4GatedResidual(config)
        self._mlpHyperConnection.wrappedValue = Qwen4GatedResidual(config)
        super.init()
    }

    package func callAsFunction(
        _ hyperStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?,
        useKernel: Bool? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let attnMix = attnHyperConnection.mix(hyperStates)
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(attnMix.mixed, cache: cache, useKernel: useKernel, layerIdx: layerIdx, probe: probe)
        } else if let selfAttn {
            attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: probe)
        } else {
            preconditionFailure("Qwen4DecoderLayer missing attention module")
        }
        let afterAttn = Qwen4GatedResidual.combine(
            hyperInput: hyperStates,
            sublayerOutput: attnOut,
            injectionWeights: attnMix.injectionWeights!
        )
        let mlpMix = mlpHyperConnection.mix(afterAttn)
        let mlpOut = mlp(mlpMix.mixed)
        return Qwen4GatedResidual.combine(
            hyperInput: afterAttn,
            sublayerOutput: mlpOut,
            injectionWeights: mlpMix.injectionWeights!
        )
    }
}

public final class Qwen4TextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen4DecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4GatedResidual

    let configuration: Qwen4Configuration
    let rotaryEmb: Qwen4RotaryEmbedding
    let hcCount: Int
    private let firstIndexedIndex: Int?

    public init(_ config: Qwen4Configuration) {
        self.configuration = config
        self.hcCount = config.hcCount
        self.rotaryEmb = Qwen4RotaryEmbedding(config)
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: config.hiddenSize
        )
        let built = (0 ..< config.numHiddenLayers).map { Qwen4DecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = built
        self._hyperConnectionMixer.wrappedValue = Qwen4GatedResidual(config, useCombine: false)
        self.firstIndexedIndex = built.firstIndex { !$0.isLinear }
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray? = nil,
        inputsEmbeds: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil,
        useKernel: Bool? = nil
    ) -> MLXArray {
        let embeds: MLXArray
        if let inputsEmbeds {
            embeds = inputsEmbeds
        } else if let inputs {
            embeds = embedTokens(inputs)
        } else {
            preconditionFailure("Qwen4TextModel requires inputs or inputsEmbeds")
        }

        let b = embeds.dim(0)
        let s = embeds.dim(1)
        let pastOffset = firstIndexedIndex.flatMap { idx in
            cache.flatMap { idx < $0.count ? $0[idx].offset : nil }
        } ?? 0
        let pos = positionIds ?? broadcast(
            MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s),
            to: [b, s]
        )
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: embeds.dtype)

        let useFastExpand = !(useKernel == false)
        var hyper = (useFastExpand ? Qwen4FusedGatedOpsKernel.gatedResidualExpand(embeds, hcCount: hcCount) : nil)
            ?? MLX.tiled(embeds, repetitions: [1, 1, hcCount])
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hyper = layer(hyper, cos: cos, sin: sin, cache: layerCache, useKernel: useKernel, probe: probe)
            if let probe {
                hyper = probe.residual(layer: index, hyper)
            }
        }
        return hyperConnectionMixer.mix(hyper).mixed
    }
}

public final class Qwen4Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = "qwen4"
    public static let textModelType = "qwen4_text"
    public static let supportedModelTypes = [modelType, textModelType]

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4Configuration
    package var dflashTargetLayerIds: [Int]? = nil

    @ModuleInfo(key: "model") public var model: Qwen4TextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Qwen4Configuration) {
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = (0 ..< config.numHiddenLayers).map { index in
            config.isLinearLayer(index) ? config.linearNumValueHeads : config.numKeyValueHeads
        }
        self._model.wrappedValue = Qwen4TextModel(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    package func forward(_ inputs: MLXArray, cache: [KVCache]?, useKernel: Bool) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: nil, useKernel: useKernel))
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let ids = input.tokens.ndim == 1 ? input.tokens[.newAxis] : input.tokens
        let emitMTP = state?[mtpEmitFlagKey] ?? false
        let targetIds = emitMTP ? (dflashTargetLayerIds ?? []) : []
        let auxProbe = targetIds.isEmpty ? nil : DFlash2AuxHiddenProbe(targetLayerIds: targetIds, targetHiddenSize: configuration.hiddenSize)
        let activeProbe: (any ForwardProbe)? = auxProbe ?? currentBasaltForwardProbe
        let hidden = model(ids, cache: cache, probe: activeProbe)
        let logits = projectLogits(hidden)
        guard emitMTP else { return LMOutput(logits: logits, state: state) }
        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = auxProbe?.fusedAuxHidden(
            fallbackHiddenSize: configuration.hiddenSize, batch: ids.dim(0), seqLen: ids.dim(-1)
        ) ?? hidden
        outState[mtpSharedKVStatesKey] = [:]
        outState[mtpSharedKVOffsetsKey] = [:]
        outState[mtpSharedKVSourceIndicesKey] = [:]
        return LMOutput(logits: logits, state: outState)
    }

    package func projectLogits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        let kvQuantMode = Self.resolvedQSAKVQuantMode(for: parameters)
        return model.layers.map { layer in
            if layer.isLinear {
                return dflashTargetLayerIds == nil ? MambaCache() : Qwen4GDNCache()
            }
            return Qwen4QSACache(compressRatio: configuration.indexerCompressRatio, kvQuantMode: kvQuantMode)
        }
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        try Self.prepareTextInput(model: self, input: input, cache: cache, state: state, prefill: prefill)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = Qwen4Checkpoint.sanitizeText(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }
}

extension Qwen4Model {
    private static let qsaSchemeModes: [String: Qwen4QSAKVQuantMode] = [
        "k8v4": .k8v4, "k8v4h": .k8v4, "turbo8v4": .k8v4, "q8_4": .k8v4,
        "k8v8": .k8v8, "affine8": .k8v8, "q8": .k8v8, "q8_0": .k8v8,
        "fwhtk4v4": .fwhtK4V4, "k4v4": .fwhtK4V4, "affine4": .fwhtK4V4, "turbo4": .fwhtK4V4, "q4": .fwhtK4V4,
        "fp16": .fp16, "f16": .fp16, "none": .fp16,
    ]

    package static func resolvedQSAKVQuantMode(for parameters: GenerateParameters?) -> Qwen4QSAKVQuantMode {
        guard let parameters else { return .fp16 }
        if let rawScheme = parameters.kvScheme {
            let key = rawScheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if let mode = qsaSchemeModes[key] { return mode }
        }
        guard let bits = parameters.kvBits else { return .fp16 }
        switch bits {
        case 8: return .k8v8
        case 5 ... 7: return .k8v4
        case 1 ... 4: return .fwhtK4V4
        default: return .fp16
        }
    }

    package static func prepareTextInput(
        model: any LanguageModel,
        input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize()
        let y = input.text
        let singleRow = y.tokens.ndim <= 1 || (y.tokens.ndim == 2 && y.tokens.dim(0) == 1)
        let flatTokens = y.tokens.ndim == 2 && singleRow ? y.tokens[0] : y.tokens
        let flatMask = y.mask.map { $0.ndim >= 2 && singleRow ? $0[0] : $0 }
        let total = flatTokens.ndim == 0 ? 0 : flatTokens.dim(-1)
        guard total > stepSize else {
            return .tokens(LMInput.Text(tokens: flatTokens, mask: flatMask))
        }
        var activeState = state
        let reserved = prefill.chunking == .remainder ? stepSize : 1
        let activeCache = cache.isEmpty ? nil : cache
        let processed = try withPreparedCache(cache, lengths: y.sequenceLengths) {
            try prefill.forEachChunk(total: total, reserving: reserved) { range in
                let chunk = slicedTextInput(tokens: flatTokens, mask: flatMask, singleRow: singleRow, range: range).batchedForForward
                activeState = model(chunk, cache: activeCache, state: activeState).state ?? activeState
                asyncEval(cache)
            }
        }
        if processed > 0 { eval(cache) }
        return .tokens(slicedTextSuffix(tokens: flatTokens, mask: flatMask, singleRow: singleRow, from: processed))
    }

    package static func withPrefillGDNMode<T>(_ cache: [any KVCache], _ body: () throws -> T) rethrows -> T {
        var saved: [(Qwen4GDNCache, Bool)] = []
        for layer in cache {
            if let gdn = layer as? Qwen4GDNCache {
                saved.append((gdn, gdn.suppressMultiStepCheckpoints))
                gdn.suppressMultiStepCheckpoints = true
            }
        }
        defer {
            for (gdn, prev) in saved { gdn.suppressMultiStepCheckpoints = prev }
        }
        return try body()
    }

    package static func slicedTextInput(
        tokens: MLXArray, mask: MLXArray?, singleRow: Bool, range: Range<Int>
    ) -> LMInput.Text {
        LMInput.Text(
            tokens: singleRow ? tokens[range] : tokens[0..., range],
            mask: mask.map { singleRow ? $0[range] : $0[0..., range] }
        )
    }

    package static func slicedTextSuffix(
        tokens: MLXArray, mask: MLXArray?, singleRow: Bool, from offset: Int
    ) -> LMInput.Text {
        LMInput.Text(
            tokens: singleRow ? tokens[offset...] : tokens[0..., offset...],
            mask: mask.map { singleRow ? $0[offset...] : $0[0..., offset...] }
        )
    }
}

extension MLXInferenceEngine {
    private static let registerQwen4ProcessorResolver: Void = {
        VLMProcessorLoadingRegistry.shared.register(Qwen4ProcessorLoadingResolver())
    }()

    static func registerQwen4Aliases() async {
        _ = registerQwen4ProcessorResolver
        for type in Qwen4Model.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try Qwen4Model(configurationData: data)
            }
        }
        for type in Qwen4ExpModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try Qwen4ExpModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                let config = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated()
                if type == Qwen4ExpModel.moeModelType, config.base.visionConfig != nil, !config.languageModelOnly {
                    return Qwen4MoeVLModel(config)
                }
                return Qwen4ExpModel(config)
            }
        }
        await VLMTypeRegistry.shared.registerModelType(Qwen4Model.modelType) { data in
            let config = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: data).validated()
            return config.visionConfig != nil ? Qwen4VLModel(config) : Qwen4Model(config)
        }
    }
}

extension Qwen4Model: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int {
        dflashTargetLayerIds == nil ? 0 : min(Qwen4GDNCache.maximumRewind, Qwen4QSACache.maximumRewind)
    }
}
