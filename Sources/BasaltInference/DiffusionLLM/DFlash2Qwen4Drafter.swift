import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public enum DFlashTapStyle: String, Codable, Equatable, Sendable {
    case output
    case blockInput = "block-input"
}

public struct DFlash2Config: Codable, Equatable, Sendable {
    public var hiddenSize: Int
    public var targetHiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var intermediateSize: Int
    public var blockSize: Int
    public var maskTokenId: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var targetLayerIds: [Int]
    public var loadTimeQuantBits: Int?
    public var loadTimeQuantGroupSize: Int
    public var poolReleaseInterval: Int
    public var tapStyle: DFlashTapStyle = .output
    public var useDynamicConv: Bool = false
    public var convGroupSize: Int = 16
    public var causalWithinBlock: Bool = false
    public var attentionWindow: Int = 2048
    public var ringSize: Int = 2064
    public var useCandidateSelector: Bool = false
    public var selectorRank: Int = 256
    public var selectorTopK: Int = 16
    public var selectorVocabSize: Int = 0
    public var headDimOverride: Int? = nil
    public var layerTypes: [String]? = nil

    public init(
        hiddenSize: Int = 64,
        numHiddenLayers: Int = 2,
        numAttentionHeads: Int = 4,
        blockSize: Int = 8,
        maskTokenId: Int = 0,
        targetLayerIds: [Int] = [0, 1]
    ) {
        let heads = max(1, numAttentionHeads)
        let hidden = max(heads, hiddenSize)
        self.hiddenSize = hidden
        self.targetHiddenSize = hidden
        self.numHiddenLayers = max(1, numHiddenLayers)
        self.numAttentionHeads = heads
        self.numKeyValueHeads = heads.isMultiple(of: 2) ? max(1, heads / 2) : heads
        self.intermediateSize = hidden * 2
        self.blockSize = max(1, blockSize)
        self.maskTokenId = maskTokenId
        self.rmsNormEps = 1e-6
        self.ropeTheta = 10_000.0
        self.targetLayerIds = targetLayerIds.isEmpty ? [0] : targetLayerIds
        self.loadTimeQuantBits = nil
        self.loadTimeQuantGroupSize = 64
        self.poolReleaseInterval = 1
    }

    public static let qwen4_35B_A3B: DFlash2Config = {
        var cfg = DFlash2Config(
            hiddenSize: 2048,
            numHiddenLayers: 5,
            numAttentionHeads: 16,
            blockSize: 16,
            maskTokenId: 151_669,
            targetLayerIds: [19, 23, 27, 31, 35]
        )
        cfg.numKeyValueHeads = 4
        cfg.intermediateSize = 6144
        cfg.ropeTheta = 10_000_000.0
        cfg.loadTimeQuantBits = 4
        cfg.loadTimeQuantGroupSize = 64
        cfg.tapStyle = .blockInput
        cfg.attentionWindow = 2048
        cfg.ringSize = 2064
        return cfg
    }()

    public var auxFeatureCount: Int { max(1, targetLayerIds.count) }

    func toLayerConfig() -> DFlashConfig {
        var cfg = DFlashConfig(
            hiddenSize: hiddenSize,
            vocabularySize: 1,
            numHiddenLayers: numHiddenLayers,
            numAttentionHeads: numAttentionHeads,
            blockSize: blockSize,
            maskTokenId: maskTokenId
        )
        cfg.targetHiddenSize = targetHiddenSize
        cfg.numKeyValueHeads = numKeyValueHeads
        cfg.intermediateSize = intermediateSize
        cfg.rmsNormEps = rmsNormEps
        cfg.ropeTheta = ropeTheta
        cfg.useDynamicConv = useDynamicConv
        cfg.convGroupSize = convGroupSize
        cfg.causalWithinBlock = causalWithinBlock
        cfg.attentionWindow = attentionWindow
        cfg.ringSize = ringSize
        cfg.headDimOverride = headDimOverride
        cfg.layerTypes = layerTypes
        return cfg
    }
}

public protocol DFlashSharedTargetIO {
    func embedTokens(_ tokens: MLXArray) -> MLXArray
    func projectLogits(_ hidden: MLXArray) -> MLXArray
}

public struct Qwen4SharedTargetIO: DFlashSharedTargetIO {
    private let embedFn: (MLXArray) -> MLXArray
    private let projectFn: (MLXArray) -> MLXArray
    public let shortlist: DraftShortlistVocabulary?

    public init(_ model: Qwen4Model, shortlist: DraftShortlistVocabulary? = nil) {
        self.embedFn = { model.model.embedTokens($0) }
        self.projectFn = { model.projectLogits($0) }
        self.shortlist = shortlist
    }

    public init(_ model: Qwen4ExpModel, shortlist: DraftShortlistVocabulary? = nil) {
        self.embedFn = { model.model.embedTokens($0) }
        self.projectFn = { model.projectLogits($0) }
        self.shortlist = shortlist
    }

    public init(
        embed: @escaping (MLXArray) -> MLXArray,
        project: @escaping (MLXArray) -> MLXArray,
        shortlist: DraftShortlistVocabulary? = nil
    ) {
        self.embedFn = embed
        self.projectFn = project
        self.shortlist = shortlist
    }

    public func withShortlist(_ shortlist: DraftShortlistVocabulary?) -> Qwen4SharedTargetIO {
        Qwen4SharedTargetIO(embed: embedFn, project: projectFn, shortlist: shortlist)
    }

    public static func from(
        model: any LanguageModel,
        shortlist: DraftShortlistVocabulary? = nil,
        tiedHeadOverride: ((MLXArray) -> MLXArray)? = nil
    ) -> Qwen4SharedTargetIO? {
        let baseModel = (model as? DFlashAuxTargetModel)?.inner ?? model
        if let q4 = baseModel as? Qwen4Model { return Qwen4SharedTargetIO(q4, shortlist: shortlist) }
        if let q4Exp = baseModel as? Qwen4ExpModel { return Qwen4SharedTargetIO(q4Exp, shortlist: shortlist) }
        var foundEmbed: Embedding?
        var foundHead: Linear?
        for (name, module) in baseModel.namedModules() {
            if foundEmbed == nil, name.hasSuffix("embed_tokens") || name.hasSuffix("embeddings"), let emb = module as? Embedding {
                foundEmbed = emb
            } else if foundHead == nil, name.hasSuffix("lm_head"), let head = module as? Linear {
                foundHead = head
            }
        }
        guard let embed = foundEmbed else { return nil }
        return Qwen4SharedTargetIO(
            embed: { embed($0) },
            project: { hidden in
                if let foundHead { return foundHead(hidden) }
                if let tiedHeadOverride { return tiedHeadOverride(hidden) }
                return embed.asLinear(hidden)
            },
            shortlist: shortlist
        )
    }

    public func embedTokens(_ tokens: MLXArray) -> MLXArray { embedFn(tokens) }
    public func projectLogits(_ hidden: MLXArray) -> MLXArray { projectFn(hidden) }

    public func projectDraftLogits(_ hidden: MLXArray) -> (logits: MLXArray, shortlistToGlobal: MLXArray?) {
        if let shortlist {
            return (shortlist.shortlistLogits(hidden), shortlist.shortlistToGlobalArray)
        }
        return (projectFn(hidden), nil)
    }
}

public final class DFlash2AuxHiddenProbe: ForwardProbe {
    public typealias BlockInputTransform = (Int, MLXArray) -> MLXArray
    public let targetLayerIds: [Int]
    public let targetHiddenSize: Int
    public let tapStyle: DFlashTapStyle
    public let expectedLoopPasses: Int
    public let loopCoreRange: Range<Int>?
    private let blockInputTransform: BlockInputTransform?
    public private(set) var capturedByLayer: [Int: MLXArray] = [:]
    public private(set) var lastResidual: MLXArray?
    private var visitCounts: [Int: Int] = [:]
    private let targetSet: Set<Int>

    public init(
        targetLayerIds: [Int],
        targetHiddenSize: Int = 0,
        tapStyle: DFlashTapStyle = .output,
        expectedLoopPasses: Int = 1,
        loopCoreRange: Range<Int>? = nil,
        blockInputTransform: BlockInputTransform? = nil
    ) {
        self.targetLayerIds = targetLayerIds
        self.targetHiddenSize = max(0, targetHiddenSize)
        self.tapStyle = tapStyle
        self.expectedLoopPasses = max(1, expectedLoopPasses)
        self.loopCoreRange = loopCoreRange
        self.blockInputTransform = blockInputTransform
        self.targetSet = Set(targetLayerIds)
    }

    public func blockInput(layer: Int, _ mixed: MLXArray) {
        guard tapStyle == .blockInput else { return }
        let req = layer - 1
        guard targetSet.contains(req) else { return }
        if shouldGatePass(for: req) { return }
        capturedByLayer[req] = Self.copyTap(mixed, targetHiddenSize: targetHiddenSize)
    }

    public func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let collapsed = Self.collapseToHidden(hidden, targetHiddenSize: targetHiddenSize)
        lastResidual = collapsed
        guard targetSet.contains(layer) else { return hidden }
        visitCounts[layer, default: 0] += 1
        if shouldGatePass(for: layer) { return hidden }
        if tapStyle == .blockInput {
            if capturedByLayer[layer] == nil {
                let raw = blockInputTransform?(layer + 1, hidden) ?? collapsed
                capturedByLayer[layer] = Self.copyTap(raw, targetHiddenSize: targetHiddenSize)
            }
        } else {
            capturedByLayer[layer] = collapsed
        }
        return hidden
    }

    private func shouldGatePass(for layer: Int) -> Bool {
        guard expectedLoopPasses > 1 else { return false }
        if let loopCoreRange, !loopCoreRange.contains(layer) { return false }
        return (visitCounts[layer] ?? 0) < expectedLoopPasses
    }

    public func attentionWeights(layer _: Int, _: MLXArray) {}
    public func wantsAttention(layer _: Int) -> Bool { false }
    public func headMask(layer _: Int) -> MLXArray? { nil }
    public func routerLogits(layer _: Int, _: MLXArray) {}
    public func expertMask(layer _: Int) -> MLXArray? { nil }

    public func fusedAuxHidden(fallbackHiddenSize: Int, batch: Int, seqLen: Int) -> MLXArray {
        let fallback = lastResidual ?? MLXArray.zeros([batch, seqLen, fallbackHiddenSize], type: Float.self)
        let parts = targetLayerIds.map { capturedByLayer[$0] ?? fallback }
        guard parts.count > 1 else { return parts.first ?? fallback }
        return concatenated(parts, axis: -1)
    }

    private static func copyTap(_ tensor: MLXArray, targetHiddenSize: Int) -> MLXArray {
        let collapsed = collapseToHidden(tensor, targetHiddenSize: targetHiddenSize)
        return DFlash2MetalKernels.tapCopy(src: collapsed) ?? contiguous(collapsed)
    }

    private static func collapseToHidden(_ hidden: MLXArray, targetHiddenSize: Int) -> MLXArray {
        if hidden.ndim == 4 {
            return hidden.mean(axis: -2)
        }
        if hidden.ndim == 3, targetHiddenSize > 0, hidden.dim(-1) > targetHiddenSize,
           hidden.dim(-1).isMultiple(of: targetHiddenSize) {
            let hc = hidden.dim(-1) / targetHiddenSize
            return hidden.reshaped(hidden.dim(0), hidden.dim(1), hc, targetHiddenSize).mean(axis: -2)
        }
        return hidden
    }
}

public final class DFlash2DraftModel: Module {
    public let config: DFlash2Config

    @ModuleInfo(key: "fc") public var fc: Linear
    @ModuleInfo(key: "hidden_norm") public var hiddenNorm: RMSNorm
    @ModuleInfo(key: "layers") var layers: [DFlashLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "candidate_selector") public var candidateSelector: DFlash2CandidateSelector?
    package let planCache = DFlash2PerWidthPlanCache()
    package let compiledDraft = DFlash2CompiledDraftCache()
    package var mmaPack: DFlash2MMAPack? = nil
    public var draftMinConfidence: Float = 0.0
    private var isTracingPerWidthPlan = false

    public init(_ config: DFlash2Config) {
        self.config = config
        let layerCfg = config.toLayerConfig()
        self._fc.wrappedValue = Linear(config.targetHiddenSize * config.auxFeatureCount, config.hiddenSize, bias: false)
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        var builtLayers: [DFlashLayer] = []
        builtLayers.reserveCapacity(config.numHiddenLayers)
        for idx in 0 ..< config.numHiddenLayers {
            builtLayers.append(DFlashLayer(layerCfg, layerIndex: idx))
        }
        self._layers.wrappedValue = builtLayers
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if config.useCandidateSelector, config.selectorVocabSize > 0 {
            self._candidateSelector.wrappedValue = DFlash2CandidateSelector(
                vocabSize: config.selectorVocabSize,
                hiddenSize: config.hiddenSize,
                rank: config.selectorRank,
                topK: config.selectorTopK
            )
        } else {
            self._candidateSelector.wrappedValue = nil
        }
        super.init()
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        mmaPack = nil
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        mmaPack = nil
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    public func quantizeDraftLayersAtLoad(bits: Int? = nil, groupSize: Int? = nil) -> Int {
        let resolvedBits = bits ?? config.loadTimeQuantBits ?? 4
        let rawGroup = groupSize ?? config.loadTimeQuantGroupSize
        var quantizedCount = 0
        quantize(model: self, filter: { _, module in
            guard let linear = module as? Linear else { return nil }
            let inDim = linear.weight.dim(-1)
            let effGroup = AffineTensorOpsKVMetal.resolvedGroupSize(requested: rawGroup, headDim: inDim)
            guard inDim.isMultiple(of: effGroup), effGroup >= 32 else { return nil }
            quantizedCount += 1
            return (effGroup, resolvedBits, .affine)
        })
        if quantizedCount > 0 {
            mmaPack = nil
            invalidateCompiledTraces()
        }
        return quantizedCount
    }

    public func encodeDraftHidden(
        anchorTokens: MLXArray,
        auxHidden: MLXArray,
        targetIO: some DFlashSharedTargetIO,
        queryOffset: Int = 0,
        draftCount: Int? = nil
    ) -> MLXArray {
        let count = max(1, draftCount ?? max(1, config.blockSize - 1))
        let anchor = anchorTokens.ndim == 1 ? anchorTokens.reshaped(-1, 1) : anchorTokens
        if !training, !isTracingPerWidthPlan, queryOffset == 0,
           anchor.dim(0) == 1, auxHidden.ndim == 3, auxHidden.dim(0) == 1,
           mmaPack == nil
        {
            let planKey = DFlash2PlanKey(nNew: auxHidden.dim(1), ndraft: count, causalWithinBlock: config.causalWithinBlock)
            if planCache.hasPlan(for: planKey) {
                isTracingPerWidthPlan = true
                defer { isTracingPerWidthPlan = false }
                let compiled = planCache.plan(for: planKey, weights: []) { $0 }
                if let hidden = compiled([anchor, auxHidden]).first { return hidden }
            }
        }
        let maskCount = max(count, max(1, config.blockSize - 1))
        let masks = MLXArray.full([anchor.dim(0), maskCount], values: MLXArray(Int32(config.maskTokenId)))
        let blockInput = concatenated([anchor.asType(.int32), masks], axis: 1)

        var hidden = targetIO.embedTokens(blockInput)
        let context = hiddenNorm(fc(auxHidden.asType(hidden.dtype)))
        for layer in layers {
            hidden = layer(hidden, context: context, queryOffset: queryOffset)
        }
        return norm(hidden[0..., 1 ..< (1 + count), 0...])
    }

    public func propose(
        anchorToken: Int,
        auxHidden: MLXArray,
        targetIO: some DFlashSharedTargetIO,
        queryOffset: Int = 0,
        draftCount: Int? = nil
    ) -> DFlashProposal {
        let anchor = MLXArray([Int32(anchorToken)]).reshaped(1, 1)
        let draftHidden = encodeDraftHidden(
            anchorTokens: anchor,
            auxHidden: auxHidden,
            targetIO: targetIO,
            queryOffset: queryOffset,
            draftCount: draftCount
        )
        let proposal = selectProposal(anchor: anchor, draftHidden: draftHidden, targetIO: targetIO)
        guard draftMinConfidence > 0 else { return proposal }
        return MTPDraftConfidencePolicy(minConfidence: draftMinConfidence).trimProposal(proposal)
    }
}

public struct DFlash2TargetAdapter: DFlashTargetModel {
    public let model: any LanguageModel
    public let hiddenSize: Int
    public let targetLayerIds: [Int]
    public let tapStyle: DFlashTapStyle

    public init(
        _ model: any LanguageModel,
        hiddenSize: Int,
        targetLayerIds: [Int],
        tapStyle: DFlashTapStyle = .output
    ) {
        self.model = model
        self.hiddenSize = max(1, hiddenSize)
        self.targetLayerIds = targetLayerIds.isEmpty ? [0] : targetLayerIds
        self.tapStyle = tapStyle
    }

    public func newCache() throws -> [any KVCache] {
        try model.newCache(parameters: nil)
    }

    public func forwardWithHidden(tokens: MLXArray, cache: [any KVCache]?) -> (logits: MLXArray, hiddenStates: MLXArray) {
        let probe = makeProbe()
        let output = withBasaltForwardProbe(probe) {
            withBasaltForwardProbe(probe) {
                model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
            }
        }
        let fused = probe.fusedAuxHidden(
            fallbackHiddenSize: hiddenSize,
            batch: tokens.dim(0),
            seqLen: tokens.dim(-1)
        )
        return (output.logits, fused)
    }

    private func makeProbe() -> DFlash2AuxHiddenProbe {
        guard let qwen4Exp = model as? Qwen4ExpModel else {
            return DFlash2AuxHiddenProbe(
                targetLayerIds: targetLayerIds,
                targetHiddenSize: hiddenSize,
                tapStyle: tapStyle
            )
        }
        let bridge = qwen4Exp.model.loopBridge
        let layers = qwen4Exp.model.layers
        let transform: ((Int, MLXArray) -> MLXArray)? = tapStyle == .blockInput
            ? { nextLayer, hyper in
                guard nextLayer >= 0, nextLayer < layers.count else { return hyper }
                return layers[nextLayer].attnHyperConnection.mixRawInjection(hyper).mixed
            } : nil
        return DFlash2AuxHiddenProbe(
            targetLayerIds: targetLayerIds,
            targetHiddenSize: hiddenSize,
            tapStyle: tapStyle,
            expectedLoopPasses: bridge?.config.numPasses ?? 1,
            loopCoreRange: bridge.map { $0.config.coreStart ..< $0.config.coreEnd },
            blockInputTransform: transform
        )
    }

    public func trimCache(_ cache: [any KVCache], count: Int) {
        guard count > 0 else { return }
        if cache.allSatisfy({ $0.isTrimmable || $0.isTrimmable(after: count) }) {
            for entry in cache {
                _ = entry.trim(count)
            }
            return
        }
        _ = trimPromptCache(cache, numTokens: count)
    }
}

public struct DFlash2RunResult: Equatable, Sendable {
    public let tokens: [Int]
    public let generatedTokens: [Int]
    public let telemetry: SpeculativeDecodingTelemetry
    public let poolReleaseCount: Int
    public let reusedPrefixTokens: Int
}

public enum DFlash2SpeculativeRunner {
    public struct Request {
        public let promptTokens: [Int]
        public let maxNewTokens: Int
        public let eosTokenId: Int?
        public let initialCache: [any KVCache]?
        public let reusedPrefixTokens: Int
        public let logitProcessor: (any LogitProcessor)?

        public init(
            promptTokens: [Int],
            maxNewTokens: Int,
            eosTokenId: Int? = nil,
            initialCache: [any KVCache]? = nil,
            reusedPrefixTokens: Int = 0,
            logitProcessor: (any LogitProcessor)? = nil
        ) {
            self.promptTokens = promptTokens
            self.maxNewTokens = maxNewTokens
            self.eosTokenId = eosTokenId
            self.initialCache = initialCache
            self.reusedPrefixTokens = max(0, reusedPrefixTokens)
            self.logitProcessor = logitProcessor
        }
    }

    public static func generateGreedy(
        target: some DFlashTargetModel,
        drafter: DFlash2DraftModel,
        targetIO: some DFlashSharedTargetIO,
        request: Request
    ) throws -> DFlash2RunResult {
        guard !request.promptTokens.isEmpty, request.maxNewTokens > 0 else {
            return DFlash2RunResult(
                tokens: request.promptTokens,
                generatedTokens: [],
                telemetry: SpeculativeDecodingTelemetry(),
                poolReleaseCount: 0,
                reusedPrefixTokens: request.reusedPrefixTokens
            )
        }
        var state = try beginSession(target: target, request: request)
        if request.eosTokenId == state.anchor || state.generated.count >= request.maxNewTokens {
            return buildResult(promptTokens: request.promptTokens, reused: request.reusedPrefixTokens, state: state)
        }
        while state.generated.count < request.maxNewTokens {
            let stop = autoreleasepool {
                stepDraftCycle(
                    target: target,
                    drafter: drafter,
                    targetIO: targetIO,
                    state: &state,
                    maxNewTokens: request.maxNewTokens,
                    eosTokenId: request.eosTokenId
                )
            }
            if state.rounds.isMultiple(of: drafter.config.poolReleaseInterval) {
                state.poolReleases += 1
            }
            if stop { break }
        }
        return buildResult(promptTokens: request.promptTokens, reused: request.reusedPrefixTokens, state: state)
    }

    public static func soloGreedy(
        target: some DFlashTargetModel,
        request: Request
    ) throws -> [Int] {
        guard !request.promptTokens.isEmpty, request.maxNewTokens > 0 else { return request.promptTokens }
        let cache = try request.initialCache ?? target.newCache()
        let startIdx = min(request.reusedPrefixTokens, max(0, request.promptTokens.count - 1))
        let suffixTokens = Array(request.promptTokens[startIdx...])
        var processor = request.logitProcessor
        let promptTensor = MLXArray(suffixTokens.map { Int32($0) })[.newAxis, 0...]
        processor?.prompt(MLXArray(request.promptTokens.map { Int32($0) }))
        var (logits, _) = target.forwardWithHidden(tokens: promptTensor, cache: cache)
        var stepLogits = applyProcessor(logits[0, -1, 0...].reshaped(1, -1), processor: processor)
        var nextTensor = MLX.argMax(stepLogits[0], axis: -1)
        eval(cache.flatMap(\.state) + [nextTensor])

        var generated: [Int] = []
        generated.reserveCapacity(request.maxNewTokens)
        for index in 0 ..< request.maxNewTokens {
            let nextToken = Int(nextTensor.item(Int32.self))
            processor?.didSample(token: MLXArray(Int32(nextToken)))
            generated.append(nextToken)
            if request.eosTokenId == nextToken || index == request.maxNewTokens - 1 { break }
            let tokenTensor = MLXArray([Int32(nextToken)]).reshaped(1, 1)
            (logits, _) = target.forwardWithHidden(tokens: tokenTensor, cache: cache)
            stepLogits = applyProcessor(logits[0, -1, 0...].reshaped(1, -1), processor: processor)
            nextTensor = MLX.argMax(stepLogits[0], axis: -1)
            eval(cache.flatMap(\.state) + [nextTensor])
        }
        return request.promptTokens + generated
    }
}
