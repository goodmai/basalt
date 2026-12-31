import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Dory2DecoderLayer: Module {
    let layerIndex: Int
    let layerKind: Dory2LayerKind

    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "mixer") var mixer: Module
    @ModuleInfo(key: "loop_conditioning") var loopConditioning: Dory2LoopConditioning?

    package init(_ config: Dory2Configuration, layerIndex: Int) {
        self.layerIndex = layerIndex
        self.layerKind = config.layerTypes[layerIndex]
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        switch layerKind {
        case .linearAttention:
            self._mixer.wrappedValue = Dory2LinearAttention(config)
        case .fullAttention:
            self._mixer.wrappedValue = Dory2FullAttention(config)
        case .mlp:
            self._mixer.wrappedValue = Dory2Relu2MLP(config)
        }
        if config.hasLoopConditioning(at: layerIndex) {
            self._loopConditioning.wrappedValue = Dory2LoopConditioning(config)
        }
    }

    package func callAsFunction(_ x: MLXArray, cond: MLXArray?, cache: (any KVCache)?) -> MLXArray {
        let residual = x
        var hidden = norm(x)
        var gate: MLXArray? = nil
        if let cond, let loopConditioning {
            (hidden, gate) = loopConditioning.modulate(hidden, cond: cond)
        }
        let mixed: MLXArray
        if let linear = mixer as? Dory2LinearAttention {
            mixed = linear(hidden, cache: cache as? ArraysCache)
        } else if let full = mixer as? Dory2FullAttention {
            mixed = full(hidden, cache: cache)
        } else if let mlp = mixer as? Dory2Relu2MLP {
            mixed = mlp(hidden)
        } else {
            preconditionFailure("Unexpected mixer module in Dory2DecoderLayer")
        }
        let gated = gate.map { mixed * $0 } ?? mixed
        return residual + gated
    }
}

public final class Dory2ModelInner: Module {
    let config: Dory2Configuration

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Dory2DecoderLayer]
    @ModuleInfo(key: "norm_f") var normF: RMSNorm
    @ModuleInfo(key: "loop_conditioner") var loopConditioner: Dory2LoopConditioner
    @ModuleInfo(key: "loop_seam") var loopSeam: Dory2LoopSeam
    @ModuleInfo(key: "state_update") var stateUpdate: Dory2StateUpdate

    init(_ config: Dory2Configuration) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { Dory2DecoderLayer(config, layerIndex: $0) }
        self._normF.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._loopConditioner.wrappedValue = Dory2LoopConditioner(condDim: config.loopConditioningHiddenSize)
        self._loopSeam.wrappedValue = Dory2LoopSeam(config)
        self._stateUpdate.wrappedValue = Dory2StateUpdate(config)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?, plan: Dory2CachePlan) -> MLXArray {
        let loops = plan.recurrentLayerSlots.count
        let steps = inputs.dim(1)
        var h = embedTokens(inputs)
        for index in 0 ..< config.nInputLayers {
            h = layers[index](h, cond: nil, cache: Self.slotCache(cache, plan.inputLayerSlots[index]))
        }
        let inputH = h
        var state = inputH
        let conds = loopConditioner.conditions(numLoops: loops, maxLoops: config.loopConditioningMaxLoops)
        for loop in 0 ..< loops {
            let cond = conds[loop ..< (loop + 1)]
            let entry = state + inputH
            var x = loop == 0 ? entry : loopSeam.entry(loopInput: entry, inputH: inputH, cond: cond)
            x = runRecurrentLoop(x, loop: loop, steps: steps, cond: cond, cache: cache, plan: plan)
            let updated = stateUpdate(state: state, newState: x, loopInput: entry)
            state = loopSeam.exit(state: state, newState: updated, cond: cond, loop: loop)
        }
        var out = state
        let outputCond = conds[loops ..< (loops + 1)]
        let outStart = config.nInputLayers + config.nRecurrentLayers
        for local in 0 ..< config.nOutputLayers {
            let layerCache = Self.slotCache(cache, plan.outputLayerSlots[local])
            out = layers[outStart + local](out, cond: outputCond, cache: layerCache)
        }
        return normF(out)
    }

    private func runRecurrentLoop(
        _ initial: MLXArray,
        loop: Int,
        steps: Int,
        cond: MLXArray,
        cache: [any KVCache]?,
        plan: Dory2CachePlan
    ) -> MLXArray {
        var x = initial
        let slotRow = plan.recurrentLayerSlots[loop]
        for local in 0 ..< config.nRecurrentLayers {
            let layerIndex = config.nInputLayers + local
            let layer = layers[layerIndex]
            let layerCache = Self.slotCache(cache, slotRow[local])
            if config.recurrentKvCacheMode == .lastLoop,
               loop > 0,
               layer.layerKind == .fullAttention,
               let layerCache {
                _ = layerCache.trim(steps)
            }
            x = layer(x, cond: cond, cache: layerCache)
        }
        return x
    }

    private static func slotCache(_ cache: [any KVCache]?, _ slot: Int?) -> (any KVCache)? {
        guard let cache, let slot, slot >= 0, slot < cache.count else { return nil }
        return cache[slot]
    }
}

public final class Dory2Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public static let modelType = Dory2Configuration.defaultModelType
    public static let modelTypes = Dory2Configuration.supportedModelTypes
    public static let supportedModelTypes = Dory2Configuration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: Dory2Configuration
    public let cachePlan: Dory2CachePlan

    @ModuleInfo(key: "model") public var model: Dory2ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: Dory2Configuration) throws {
        let plan = try config.cachePlan()
        self.configuration = config
        self.cachePlan = plan
        self.vocabularySize = config.vocabSize
        self.kvHeads = plan.kvHeads
        self._model.wrappedValue = Dory2ModelInner(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
        }
    }

    public convenience init(configurationData data: Data) throws {
        try self.init(try Dory2Configuration.decodeFlexible(from: data))
    }

    public var loraLayers: [Module] { model.layers }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, plan: cachePlan)
    }

    public func forward(_ inputs: MLXArray, cache: [any KVCache]?, numLoops: Int?) throws(BasaltError) -> MLXArray {
        guard let numLoops, numLoops != configuration.nRecurrentLoops else {
            return self(inputs, cache: cache)
        }
        let plan = try configuration.cachePlan(numLoops: numLoops)
        return forward(inputs, cache: cache, plan: plan)
    }

    private func forward(_ inputs: MLXArray, cache: [any KVCache]?, plan: Dory2CachePlan) -> MLXArray {
        let ids = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let hidden = model(ids, cache: cache, plan: plan)
        return lmHead.map { $0(hidden) } ?? model.embedTokens.asLinear(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try makeCache(plan: cachePlan, parameters: parameters)
    }

    public func newCache(parameters: GenerateParameters?, numLoops: Int) throws -> [any KVCache] {
        let plan = try configuration.cachePlan(numLoops: numLoops)
        return try makeCache(plan: plan, parameters: parameters)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let mapped = Dory2Checkpoint.sanitize(weights, config: configuration)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    private func makeCache(plan: Dory2CachePlan, parameters: GenerateParameters?) throws -> [any KVCache] {
        try plan.slots.map { slot in
            switch slot {
            case .linearAttention:
                MambaCache()
            case .fullAttention:
                try makeAttentionKVCache(parameters: parameters)
            }
        }
    }
}

enum Dory2Checkpoint {
    static func sanitize(_ weights: [String: MLXArray], config: Dory2Configuration) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (key, value) in weights {
            guard !shouldDrop(key, config: config) else { continue }
            if key.hasSuffix(".mixer.conv1d.weight") {
                out[key] = normalizeConvWeight(value, kernelDim: config.linearConvKernelDim)
            } else if key.hasSuffix(".mixer.A_log") || key.hasSuffix(".mixer.dt_bias"),
                      value.size == config.linearNumValueHeads {
                out[key] = value.reshaped(config.linearNumValueHeads)
            } else {
                out[key] = value
            }
        }
        return out
    }

    private static func shouldDrop(_ key: String, config: Dory2Configuration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") {
            return true
        }
        if key.contains("rotary_emb.inv_freq") {
            return true
        }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers",
           let idx = Int(parts[2]), idx >= config.numHiddenLayers {
            return true
        }
        return false
    }

    private static func normalizeConvWeight(_ weight: MLXArray, kernelDim: Int) -> MLXArray {
        if weight.ndim == 2 && weight.dim(1) == kernelDim {
            return weight.expandedDimensions(axis: -1)
        }
        if weight.ndim == 3 && weight.dim(1) == 1 && weight.dim(2) == kernelDim && kernelDim != 1 {
            return weight.swappedAxes(1, 2)
        }
        return weight
    }
}
