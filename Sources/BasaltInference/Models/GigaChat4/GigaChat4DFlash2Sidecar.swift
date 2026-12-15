import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class GigaChat4GroupedDynamicCausalConv: Module {
    let kernelSize: Int
    let groupSize: Int
    let hiddenSize: Int
    let numGroups: Int

    @ParameterInfo(key: "base_kernel") var baseKernel: MLXArray
    @ModuleInfo(key: "kernel_projection") var kernelProjection: Linear

    init(hiddenSize: Int, kernelSize: Int, groupSize: Int) {
        let safeKernel = max(1, kernelSize)
        let safeGroup = max(1, hiddenSize % max(1, groupSize) == 0 ? groupSize : 1)
        let groups = hiddenSize / safeGroup
        self.kernelSize = safeKernel
        self.groupSize = safeGroup
        self.hiddenSize = hiddenSize
        self.numGroups = groups
        var host = [Float](repeating: 0, count: 2 * safeKernel * hiddenSize)
        for branch in 0 ..< 2 {
            let baseIdx = branch * safeKernel * hiddenSize
            for channel in 0 ..< hiddenSize { host[baseIdx + channel] = 1.0 }
        }
        self._baseKernel.wrappedValue = MLXArray(host, [2, safeKernel, hiddenSize])
        self._kernelProjection.wrappedValue = Linear(hiddenSize, 2 * safeKernel * groups, bias: false)
    }

    func kernels(for x: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let projected = kernelProjection(x)
            .reshaped(batch, length, 2, kernelSize, numGroups, 1)
        let broadcastShape = [batch, length, 2, kernelSize, numGroups, groupSize]
        let expanded = MLX.broadcast(projected, to: broadcastShape)
            .reshaped(batch, length, 2, kernelSize, hiddenSize)
        return baseKernel.asType(x.dtype).reshaped(1, 1, 2, kernelSize, hiddenSize) + expanded
    }

    func apply(_ x: MLXArray, branch: Int, kernels: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let branchKernels = kernels[0..., 0..., branch, 0..., 0...]
        var output = branchKernels[0..., 0..., 0, 0...] * x
        guard kernelSize > 1, length > 0 else { return output }
        for tap in 1 ..< kernelSize {
            let shifted: MLXArray = if length > tap {
                concatenated([
                    MLXArray.zeros([batch, tap, hiddenSize], dtype: x.dtype),
                    x[0..., ..<(length - tap), 0...],
                ], axis: 1)
            } else {
                MLXArray.zeros([batch, length, hiddenSize], dtype: x.dtype)
            }
            output = output + branchKernels[0..., 0..., tap, 0...] * shifted
        }
        return output
    }
}

final class GigaChat4DFlash2CandidateSelector: Module {
    let topK: Int
    let rank: Int

    @ParameterInfo(key: "predecessor_codebook") var predecessorCodebook: MLXArray
    @ParameterInfo(key: "successor_codebook") var successorCodebook: MLXArray
    @ModuleInfo(key: "hidden_projection") var hiddenProjection: Linear

    init(vocabSize: Int, hiddenSize: Int, rank: Int, topK: Int) {
        self.topK = max(1, min(topK, vocabSize))
        self.rank = max(1, rank)
        self._predecessorCodebook.wrappedValue = MLXArray.zeros([vocabSize, self.rank], dtype: .bfloat16)
        self._successorCodebook.wrappedValue = MLXArray.zeros([vocabSize, self.rank], dtype: .bfloat16)
        self._hiddenProjection.wrappedValue = Linear(hiddenSize, self.rank, bias: false)
    }

    func selectBlock(seedToken: MLXArray, hidden: MLXArray, unaryLogits: MLXArray) -> MLXArray {
        let batch = unaryLogits.dim(0)
        let count = unaryLogits.dim(1)
        let vocab = unaryLogits.dim(2)
        let k = min(topK, vocab)
        var predecessor = seedToken.reshaped(batch).asType(.int32)
        var chosen: [MLXArray] = []
        chosen.reserveCapacity(count)
        let projected = hiddenProjection(hidden)
        for step in 0 ..< count {
            let stepLogits = unaryLogits[0..., step, 0...].asType(.float32)
            let candidateIds: MLXArray
            if k < vocab {
                let rawTop = MLX.argPartition(-stepLogits, kth: k - 1, axis: -1)[0..., ..<k].asType(.int32)
                let rawScores = takeAlong(stepLogits, rawTop, axis: -1)
                let order = MLX.argSort(-rawScores, axis: -1)
                candidateIds = takeAlong(rawTop, order, axis: -1)
            } else {
                candidateIds = MLX.argSort(-stepLogits, axis: -1)[0..., ..<k].asType(.int32)
            }
            let candidateScores = takeAlong(stepLogits, candidateIds, axis: -1)
            let predVec = predecessorCodebook[predecessor].asType(.float32)
            let stepGate = projected[0..., step, 0...].asType(.float32)
            let query = (predVec * stepGate).reshaped(batch, 1, rank)
            let succVec = successorCodebook[candidateIds].asType(.float32)
            let bilinear = (query * succVec).sum(axis: -1)
            let bestLocal = MLX.argMax(candidateScores + bilinear, axis: -1)
            let picked = takeAlong(candidateIds, bestLocal.reshaped(batch, 1), axis: -1)
            chosen.append(picked)
            predecessor = picked.reshaped(batch)
        }
        return concatenated(chosen, axis: 1)
    }
}

final class GigaChat4DFlash2Layer: Module {
    let usePre: Bool
    @ModuleInfo(key: "self_attn") var selfAttn: GigaChat4MLAAttention
    @ModuleInfo(key: "attention_conv") var attentionConv: GigaChat4GroupedDynamicCausalConv?
    @ModuleInfo(key: "mlp") var mlp: GigaChat4MLP
    @ModuleInfo(key: "mlp_conv") var mlpConv: GigaChat4GroupedDynamicCausalConv?
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: GigaChat4Norm
    @ModuleInfo(key: "post_self_attn_layernorm") var postSelfAttnLayerNorm: GigaChat4Norm?
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: GigaChat4Norm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm: GigaChat4Norm?

    init(_ config: GigaChat4Configuration, dflash: GigaChat4DFlashConfig, layerIdx: Int) {
        self.usePre = config.usesPreNorm
        self._selfAttn.wrappedValue = GigaChat4MLAAttention(config, layerIdx: layerIdx)
        self._mlp.wrappedValue = GigaChat4MLP(hiddenSize: config.hiddenSize, intermediateSize: config.intermediateSize, swigluLimit: config.swigluLimit)
        self._inputLayerNorm.wrappedValue = GigaChat4Norm(dimensions: config.hiddenSize, config: config)
        self._postAttentionLayerNorm.wrappedValue = GigaChat4Norm(dimensions: config.hiddenSize, config: config)
        if config.usesPostNorm {
            self._postSelfAttnLayerNorm.wrappedValue = GigaChat4Norm(dimensions: config.hiddenSize, config: config)
            self._postFeedforwardLayerNorm.wrappedValue = GigaChat4Norm(dimensions: config.hiddenSize, config: config)
        }
        if let convKernel = dflash.convKernelSize, let convGroup = dflash.convGroupSize {
            self._attentionConv.wrappedValue = GigaChat4GroupedDynamicCausalConv(hiddenSize: config.hiddenSize, kernelSize: convKernel, groupSize: convGroup)
            self._mlpConv.wrappedValue = GigaChat4GroupedDynamicCausalConv(hiddenSize: config.hiddenSize, kernelSize: convKernel, groupSize: convGroup)
        }
    }

    func appendContext(_ context: MLXArray, cache: KVCache) {
        selfAttn.appendContextKV(context, cache: cache)
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache) -> MLXArray {
        let blockLength = x.dim(1)
        let preAttn = usePre ? inputLayerNorm(x) : x
        let dynAttn = attentionConv?.kernels(for: preAttn)
        let attnIn = dynAttn.flatMap { attentionConv?.apply(preAttn, branch: 0, kernels: $0) } ?? preAttn
        var attnOut = selfAttn(attnIn, mask: .none, cache: cache)
        _ = cache.trim(blockLength)
        if let dynAttn, let attentionConv { attnOut = attentionConv.apply(attnOut, branch: 1, kernels: dynAttn) }
        if let postSelfAttnLayerNorm { attnOut = postSelfAttnLayerNorm(attnOut) }
        var hidden = x + attnOut
        if !usePre { hidden = inputLayerNorm(hidden) }

        let preMLP = usePre ? postAttentionLayerNorm(hidden) : hidden
        let dynMLP = mlpConv?.kernels(for: preMLP)
        let mlpIn = dynMLP.flatMap { mlpConv?.apply(preMLP, branch: 0, kernels: $0) } ?? preMLP
        var mlpOut = mlp(mlpIn)
        if let dynMLP, let mlpConv { mlpOut = mlpConv.apply(mlpOut, branch: 1, kernels: dynMLP) }
        if let postFeedforwardLayerNorm { mlpOut = postFeedforwardLayerNorm(mlpOut) }
        var out = hidden + mlpOut
        if !usePre { out = postAttentionLayerNorm(out) }
        return out
    }
}

public final class GigaChat4DFlash2DraftModel: Module, StatefulMTPDrafterModel {
    public let configuration: GigaChat4Configuration
    public let dflashConfig: GigaChat4DFlashConfig
    public let softcap: Float?

    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "hidden_norm") var hiddenNorm: GigaChat4Norm
    @ModuleInfo(key: "layers") var layers: [GigaChat4DFlash2Layer]
    @ModuleInfo(key: "norm") var norm: GigaChat4Norm
    @ModuleInfo(key: "candidate_selector") var candidateSelector: GigaChat4DFlash2CandidateSelector?

    public init(draftConfig: GigaChat4Configuration, dflash: GigaChat4DFlashConfig, targetHiddenSize: Int) {
        self.configuration = draftConfig
        self.dflashConfig = dflash
        self.softcap = dflash.finalLogitSoftcapping ?? draftConfig.finalLogitSoftcapping
        let featureCount = max(1, dflash.targetLayerIds.count)
        self._fc.wrappedValue = Linear(targetHiddenSize * featureCount, draftConfig.hiddenSize, bias: false)
        self._hiddenNorm.wrappedValue = GigaChat4Norm(dimensions: draftConfig.hiddenSize, config: draftConfig)
        self._layers.wrappedValue = (0 ..< draftConfig.numHiddenLayers).map {
            GigaChat4DFlash2Layer(draftConfig, dflash: dflash, layerIdx: $0)
        }
        self._norm.wrappedValue = GigaChat4Norm(dimensions: draftConfig.hiddenSize, config: draftConfig)
        if let rank = dflash.selectorRank, rank > 0 {
            self._candidateSelector.wrappedValue = GigaChat4DFlash2CandidateSelector(
                vocabSize: draftConfig.vocabSize,
                hiddenSize: draftConfig.hiddenSize,
                rank: rank,
                topK: dflash.selectorTopK ?? 16
            )
        }
    }

    public var maximumBlockSize: Int? { max(2, dflashConfig.blockSize) }
    public var requiresSharedTargetKV: Bool { false }
    public var requiresPromptPrefill: Bool { true }
    public var requiresGreedySampling: Bool { candidateSelector != nil }
    public var draftWidthCost: Double? { 0.25 }

    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: layers.map { _ in KVCacheSimple() })
    }

    public func prepareDrafterState(target _: any LanguageModel, input: MTPPrefillInput, state: inout MTPDrafterState, sampler _: any LogitSampler) {
        appendContext(input.targetHidden, state: &state)
        state.carryHidden = input.targetHidden[0..., (-1)..., 0...]
    }

    public func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(target: target, input: input, state: &state, sampler: sampler)
    }

    public func draftBlock(target: any LanguageModel, input: MTPDraftInput, state: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        guard let targetG4 = target as? GigaChat4Model else {
            preconditionFailure("GigaChat4DFlash2DraftModel drafts only for a GigaChat4 target")
        }
        let drafts = max(1, min(dflashConfig.blockSize - 1, input.blockSize - 1))
        let seed = input.lastToken.ndim == 1 ? input.lastToken.reshaped(-1, 1) : input.lastToken
        let batch = seed.dim(0)
        let masks = MLXArray.full([batch, drafts], values: MLXArray(Int32(dflashConfig.maskTokenId)))
        let blockTokens = concatenated([seed.asType(.int32), masks], axis: 1)
        var hidden = targetG4.model.embedTokens(blockTokens)
        for (layer, cache) in zip(layers, state.cache) {
            hidden = layer(hidden, cache: cache)
        }
        let hiddenSlice = dflashConfig.shiftLabel ? hidden[0..., 0 ..< drafts, 0...] : hidden[0..., 1 ... drafts, 0...]
        let outHidden = norm(hiddenSlice)
        var unary = targetG4.projectLogits(outHidden)
        if targetG4.configuration.finalLogitSoftcapping == nil, let softcap, softcap > 0 {
            unary = (tanh(unary.asType(.float32) / softcap) * softcap).asType(unary.dtype)
        }
        if let candidateSelector {
            return candidateSelector.selectBlock(seedToken: seed, hidden: outHidden, unaryLogits: unary)
        }
        var picked: [MLXArray] = []
        picked.reserveCapacity(drafts)
        for step in 0 ..< drafts {
            picked.append(sampler.sample(logits: unary[0..., step, 0...]).reshaped(batch, 1))
        }
        return concatenated(picked, axis: 1)
    }

    public func commitDrafterState(target _: any LanguageModel, input: MTPCommitInput, state: inout MTPDrafterState, sampler _: any LogitSampler) {
        let committed = input.acceptedCount + 1
        guard input.targetHidden.dim(1) >= committed else { return }
        appendContext(input.targetHidden[0..., ..<committed, 0...], state: &state)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (raw, value) in weights {
            var key = raw.replacingOccurrences(of: ".self_attn.gate_proj.", with: ".self_attn.g_proj.")
            if key.hasPrefix("model.") { key = String(key.dropFirst("model.".count)) }
            out[key] = value
        }
        for idx in 0 ..< layers.count where out["layers.\(idx).self_attn.kv_b_proj.weight"] != nil {
            layers[idx].selfAttn.useCombinedProjection()
        }
        return out
    }

    private func appendContext(_ rawContext: MLXArray, state: inout MTPDrafterState) {
        let projected = hiddenNorm(fc(rawContext))
        for (layer, cache) in zip(layers, state.cache) {
            layer.appendContext(projected, cache: cache)
        }
        state.nextPosition += rawContext.dim(1)
    }
}

extension GigaChat4DFlash2DraftModel {
    static func loadFromSubdirectory(
        _ directory: URL,
        target: GigaChat4Model
    ) throws -> (drafter: any MTPDrafterModel, source: URL)? {
        let draftDir = directory.appending(component: "dflash_draft")
        let configURL = draftDir.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else { return nil }
        let shards = ModelFitAnalyzer.safetensorsShards(in: draftDir)
        guard let firstShard = shards.first else { return nil }
        let data = try Data(contentsOf: configURL)
        let draftConfig = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: data)
        guard let dflash = draftConfig.dflashConfig else {
            throw MTPSidecarError.malformed("dflash_draft/config.json is missing dflash_config")
        }
        let drafter = GigaChat4DFlash2DraftModel(
            draftConfig: draftConfig,
            dflash: dflash,
            targetHiddenSize: target.configuration.hiddenSize
        )
        var rawWeights: [String: MLXArray] = [:]
        for shard in shards {
            for (k, v) in try loadArrays(url: shard) { rawWeights[k] = v }
        }
        let weights = drafter.sanitize(weights: rawWeights)
        try MTPSidecar.validateQuantizedWeights(in: drafter, weights: weights)
        FlintModel.quantizeModulesMatchingPackedWeights(in: drafter, weights: weights)
        try drafter.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(drafter)
        target.dflashTargetLayerIds = dflash.targetLayerIds
        return (GreedyDraftingMTPDrafter(drafter), shards.count == 1 ? firstShard : draftDir)
    }
}
