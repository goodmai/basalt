import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let topK: Int
    let normTopkProb: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen4MLP?
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear?

    package init(_ config: Qwen4ExpConfiguration) {
        let hidden = config.base.hiddenSize
        self.topK = config.numExpertsPerToken
        self.normTopkProb = config.normTopkProb
        self._gate.wrappedValue = Linear(hidden, config.numExperts, bias: false)
        self._switchMLP.wrappedValue = SwitchGLU(
            inputDims: hidden,
            hiddenDims: config.moeIntermediateSize,
            numExperts: config.numExperts
        )
        if config.sharedExpertIntermediateSize > 0 {
            self._sharedExpert.wrappedValue = Qwen4MLP(
                hiddenSize: hidden,
                intermediateSize: config.sharedExpertIntermediateSize
            )
            self._sharedExpertGate.wrappedValue = Linear(hidden, 1, bias: false)
        } else {
            self._sharedExpert.wrappedValue = nil
            self._sharedExpertGate.wrappedValue = nil
        }
        super.init()
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let routed = LatentMoEReduction.routeSoftmax(logits: gate(x), topK: topK, normTopkProb: normTopkProb)
        let expertOut = switchMLP(x, routed.indices)
        let out = (expertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        return LatentMoEReduction.addSharedExpert(
            x,
            to: out,
            sharedExpert: sharedExpert,
            sharedExpertGate: sharedExpertGate
        )
    }
}

package final class Qwen4ExpDecoderLayer: Module {
    let isLinear: Bool
    let hcCount: Int

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4GatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4Attention?
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "attn_hyper_connection") var attnHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyperConnection: Qwen4GatedResidual
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLEBlock?

    package init(_ config: Qwen4ExpConfiguration, layerIdx: Int) {
        self.isLinear = config.base.isLinearLayer(layerIdx)
        self.hcCount = config.base.hcCount
        if isLinear {
            self._linearAttn.wrappedValue = Qwen4GatedDeltaNet(config.base)
        } else {
            self._selfAttn.wrappedValue = Qwen4Attention(config.base)
        }
        if config.isMoELayer(layerIdx) {
            if let latentSize = config.latentSize {
                self._mlp.wrappedValue = GroupLatentMoEMixer(
                    config: GroupLatentMoEConfig(
                        dimensions: .init(
                            hiddenSize: config.base.hiddenSize,
                            latentSize: latentSize,
                            moeIntermediateSize: config.moeIntermediateSize,
                            sharedExpertIntermediateSize: config.sharedExpertIntermediateSize
                        ),
                        routing: .init(
                            numExperts: config.numExperts,
                            numGroups: config.latentGroups,
                            topK: config.numExpertsPerToken,
                            normTopkProb: config.normTopkProb
                        )
                    ),
                    expertLabels: config.expertLabels
                )
            } else {
                self._mlp.wrappedValue = Qwen4ExpSparseMoeBlock(config)
            }
        } else {
            self._mlp.wrappedValue = Qwen4MLP(config.base)
        }
        self._attnHyperConnection.wrappedValue = Qwen4GatedResidual(config.base)
        self._mlpHyperConnection.wrappedValue = Qwen4GatedResidual(config.base)
        self._ple.wrappedValue = config.hasPLE(at: layerIdx) ? Qwen4ExpPLEBlock(config) : nil
        super.init()
    }

    package func callAsFunction(
        _ hyperStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        tokenIds: MLXArray?,
        dtype: DType,
        cache: KVCache?
    ) -> MLXArray {
        var current = hyperStates
        if let ple, let tokenIds {
            let previousTokens = (cache as? any Qwen4PLEHistoryCache)?.pleHistory.rows ?? []
            let pleOut = ple(tokenIds, previousTokens: previousTokens, dtype: dtype)
            current = current + MLX.tiled(pleOut, repetitions: [1, 1, hcCount])
        }
        let attnMix = attnHyperConnection.mix(current)
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(attnMix.mixed, cache: cache)
        } else if let selfAttn {
            attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache)
        } else {
            preconditionFailure("Qwen4ExpDecoderLayer missing attention module")
        }
        let afterAttn = Qwen4GatedResidual.combine(
            hyperInput: current,
            sublayerOutput: attnOut,
            injectionWeights: attnMix.injectionWeights!
        )
        let mlpMix = mlpHyperConnection.mix(afterAttn)
        let mlpOut = (mlp as? UnaryLayer)?(mlpMix.mixed) ?? mlpMix.mixed
        return Qwen4GatedResidual.combine(
            hyperInput: afterAttn,
            sublayerOutput: mlpOut,
            injectionWeights: mlpMix.injectionWeights!
        )
    }
}

public final class Qwen4ExpTextModel: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4GatedResidual

    let configuration: Qwen4ExpConfiguration
    let rotaryEmb: Qwen4RotaryEmbedding
    let hcCount: Int
    private let firstIndexedIndex: Int?

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.hcCount = config.base.hcCount
        self.rotaryEmb = Qwen4RotaryEmbedding(config.base)
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.base.vocabSize,
            dimensions: config.base.hiddenSize
        )
        let built = (0 ..< config.base.numHiddenLayers).map { Qwen4ExpDecoderLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = built
        self._hyperConnectionMixer.wrappedValue = Qwen4GatedResidual(config.base, useCombine: false)
        self.firstIndexedIndex = built.firstIndex { !$0.isLinear }
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normalized = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let pleIndex = configuration.pleLayerIdx
        let hasPLE = configuration.hasPLE(at: pleIndex) && pleIndex < layers.count
        let pleCache = hasPLE ? (cache.flatMap { pleIndex < $0.count ? $0[pleIndex] : nil } as? any Qwen4PLEHistoryCache) : nil
        let previousTokens = pleCache?.pleHistory.rows ?? []
        if hasPLE {
            layers[pleIndex].ple?.beginStepPrefetch(tokenIds: normalized, previousTokens: previousTokens)
        }
        let embeds = embedTokens(normalized)
        let b = embeds.dim(0)
        let s = embeds.dim(1)
        let pastOffset = firstIndexedIndex.flatMap { idx in
            cache.flatMap { idx < $0.count ? $0[idx].offset : nil }
        } ?? 0
        let pos = broadcast(
            MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s),
            to: [b, s]
        )
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: embeds.dtype)

        var hyper = MLX.tiled(embeds, repetitions: [1, 1, hcCount])
        for (index, layer) in layers.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hyper = layer(hyper, cos: cos, sin: sin, tokenIds: normalized, dtype: embeds.dtype, cache: layerCache)
            if let probe {
                hyper = probe.residual(layer: index, hyper)
            }
        }
        if hasPLE, configuration.pleNGramSize > 1, let pleCache {
            let limit = configuration.pleNGramSize - 1 + Qwen4GDNCache.maximumRewind
            pleCache.pleHistory.append(normalized, limit: limit)
        }
        return hyperConnectionMixer.mix(hyper).mixed
    }
}

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, BasaltProbableModel {
    public static let modelType = "qwen4_exp"
    public static let latentModelType = "qwen4_exp_latent"
    public static let edgeModelType = "qwen4_edge"
    public static let supportedModelTypes = [modelType, latentModelType, edgeModelType]

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Qwen4ExpConfiguration

    @ModuleInfo(key: "model") public var model: Qwen4ExpTextModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Qwen4ExpConfiguration) {
        self.configuration = config
        self.vocabularySize = config.base.vocabSize
        self.kvHeads = (0 ..< config.base.numHiddenLayers).map { index in
            config.base.isLinearLayer(index) ? config.base.linearNumValueHeads : config.base.numKeyValueHeads
        }
        self._model.wrappedValue = Qwen4ExpTextModel(config)
        if !config.base.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.base.hiddenSize, config.base.vocabSize, bias: false)
        }
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let config = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: data).validated()
        self.init(config)
    }

    public var loraLayers: [Module] { model.layers }

    package func attachNGramRowStore(_ store: NGramRowStore?) {
        let layerIdx = configuration.pleLayerIdx
        guard layerIdx >= 0, layerIdx < model.layers.count else { return }
        model.layers[layerIdx].ple?.attachRowStore(store)
    }

    package func prefetchPLE(tokenIds: MLXArray, previousToken: Int32 = 0, cache: [KVCache]? = nil) {
        let layerIdx = configuration.pleLayerIdx
        guard layerIdx >= 0, layerIdx < model.layers.count else { return }
        let prev = (cache.flatMap { layerIdx < $0.count ? $0[layerIdx] : nil } as? any Qwen4PLEHistoryCache)?.pleHistory.rows ?? []
        model.layers[layerIdx].ple?.beginStepPrefetch(tokenIds: tokenIds, previousToken: previousToken, previousTokens: prev)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithProbe(inputs, cache: cache, probe: currentBasaltForwardProbe)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let hidden = model(input.tokens, cache: cache, probe: currentBasaltForwardProbe)
        let logits = projectLogits(hidden)
        guard state?[mtpEmitFlagKey] ?? false else { return LMOutput(logits: logits) }
        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hidden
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

    package func forwardWithProbe(_ inputs: MLXArray, cache: [KVCache]?, probe: (any ForwardProbe)?) -> MLXArray {
        projectLogits(model(inputs, cache: cache, probe: probe ?? currentBasaltForwardProbe))
    }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        model.layers.map { layer in
            if layer.isLinear {
                return Qwen4GDNCache()
            }
            return Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped = Qwen4Checkpoint.sanitizeText(weights, config: configuration.base)
        stackUnmergedExpertsIfPresent(&mapped)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func stackUnmergedExpertsIfPresent(_ out: inout [String: MLXArray]) {
        let count = configuration.numExperts
        guard count > 0 else { return }
        for layerIdx in 0 ..< configuration.base.numHiddenLayers where configuration.isMoELayer(layerIdx) {
            let prefix = "model.layers.\(layerIdx)"
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    guard out["\(prefix).mlp.experts.0.\(proj).\(suffix)"] != nil else { continue }
                    var slices: [MLXArray] = []
                    slices.reserveCapacity(count)
                    for expertIdx in 0 ..< count {
                        guard let tensor = out.removeValue(forKey: "\(prefix).mlp.experts.\(expertIdx).\(proj).\(suffix)") else {
                            break
                        }
                        slices.append(tensor)
                    }
                    if slices.count == count {
                        out["\(prefix).mlp.switch_mlp.\(proj).\(suffix)"] = MLX.stacked(slices)
                    }
                }
            }
        }
    }
}

extension Qwen4ExpModel: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int {
        min(Qwen4GDNCache.maximumRewind, Qwen4QSACache.maximumRewind)
    }
}
