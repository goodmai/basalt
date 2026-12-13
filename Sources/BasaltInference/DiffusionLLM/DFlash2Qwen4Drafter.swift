import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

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
            targetLayerIds: [1, 10, 19, 28, 37]
        )
        cfg.numKeyValueHeads = 4
        cfg.intermediateSize = 6144
        cfg.ropeTheta = 10_000_000.0
        cfg.loadTimeQuantBits = 4
        cfg.loadTimeQuantGroupSize = 64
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

    public init(_ model: Qwen4Model) {
        self.embedFn = { model.model.embedTokens($0) }
        self.projectFn = { model.projectLogits($0) }
    }

    public init(_ model: Qwen4ExpModel) {
        self.embedFn = { model.model.embedTokens($0) }
        self.projectFn = { model.projectLogits($0) }
    }

    public init(embed: @escaping (MLXArray) -> MLXArray, project: @escaping (MLXArray) -> MLXArray) {
        self.embedFn = embed
        self.projectFn = project
    }

    public static func from(model: any LanguageModel) -> Qwen4SharedTargetIO? {
        if let q4 = model as? Qwen4Model { return Qwen4SharedTargetIO(q4) }
        if let q4Exp = model as? Qwen4ExpModel { return Qwen4SharedTargetIO(q4Exp) }
        var foundEmbed: Embedding?
        var foundHead: Linear?
        for (name, module) in model.namedModules() {
            if foundEmbed == nil, name.hasSuffix("embed_tokens"), let emb = module as? Embedding {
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
                return embed.asLinear(hidden)
            }
        )
    }

    public func embedTokens(_ tokens: MLXArray) -> MLXArray { embedFn(tokens) }
    public func projectLogits(_ hidden: MLXArray) -> MLXArray { projectFn(hidden) }
}

public final class DFlash2AuxHiddenProbe: ForwardProbe {
    public let targetLayerIds: [Int]
    public let targetHiddenSize: Int
    public private(set) var capturedByLayer: [Int: MLXArray] = [:]
    public private(set) var lastResidual: MLXArray?
    private let targetSet: Set<Int>

    public init(targetLayerIds: [Int], targetHiddenSize: Int = 0) {
        self.targetLayerIds = targetLayerIds
        self.targetHiddenSize = max(0, targetHiddenSize)
        self.targetSet = Set(targetLayerIds)
    }

    public func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        let collapsed = Self.collapseToHidden(hidden, targetHiddenSize: targetHiddenSize)
        lastResidual = collapsed
        if targetSet.contains(layer) {
            capturedByLayer[layer] = collapsed
        }
        return hidden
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

    public init(_ config: DFlash2Config) {
        self.config = config
        let layerCfg = config.toLayerConfig()
        self._fc.wrappedValue = Linear(config.targetHiddenSize * config.auxFeatureCount, config.hiddenSize, bias: false)
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        var builtLayers: [DFlashLayer] = []
        builtLayers.reserveCapacity(config.numHiddenLayers)
        for _ in 0 ..< config.numHiddenLayers {
            builtLayers.append(DFlashLayer(layerCfg))
        }
        self._layers.wrappedValue = builtLayers
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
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
        return quantizedCount
    }

    public func encodeDraftHidden(
        anchorTokens: MLXArray,
        auxHidden: MLXArray,
        targetIO: some DFlashSharedTargetIO,
        queryOffset: Int = 0,
        draftCount: Int? = nil
    ) -> MLXArray {
        let count = max(1, draftCount ?? config.blockSize)
        let anchor = anchorTokens.ndim == 1 ? anchorTokens.reshaped(-1, 1) : anchorTokens
        let masks = MLXArray.full([anchor.dim(0), count], values: MLXArray(Int32(config.maskTokenId)))
        let blockInput = concatenated([anchor.asType(.int32), masks], axis: 1)

        var hidden = targetIO.embedTokens(blockInput)
        let context = hiddenNorm(fc(auxHidden.asType(hidden.dtype)))
        for layer in layers {
            hidden = layer(hidden, context: context, queryOffset: queryOffset)
        }
        return norm(hidden[0..., 1..., 0...])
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
        let logits = targetIO.projectLogits(draftHidden)
        let greedy = MLX.argMax(logits[0], axis: -1)
        eval(logits, greedy)
        return DFlashProposal(tokens: greedy.asArray(Int32.self).map { Int($0) }, logits: logits)
    }
}

public struct DFlash2TargetAdapter: DFlashTargetModel {
    public let model: any LanguageModel
    public let hiddenSize: Int
    public let targetLayerIds: [Int]

    public init(_ model: any LanguageModel, hiddenSize: Int, targetLayerIds: [Int]) {
        self.model = model
        self.hiddenSize = max(1, hiddenSize)
        self.targetLayerIds = targetLayerIds.isEmpty ? [0] : targetLayerIds
    }

    public func newCache() throws -> [any KVCache] {
        try model.newCache(parameters: nil)
    }

    public func forwardWithHidden(tokens: MLXArray, cache: [any KVCache]?) -> (logits: MLXArray, hiddenStates: MLXArray) {
        let probe = DFlash2AuxHiddenProbe(targetLayerIds: targetLayerIds, targetHiddenSize: hiddenSize)
        let output = withForwardProbe(probe) {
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

    public func trimCache(_ cache: [any KVCache], count: Int) {
        guard count > 0 else { return }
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

extension DFlash2SpeculativeRunner {
    fileprivate struct SessionState {
        var cache: [any KVCache]
        var processor: (any LogitProcessor)?
        var anchor: Int
        var generated: [Int]
        var auxHidden: MLXArray
        var currentOffset: Int
        var rounds = 0
        var drafted = 0
        var accepted = 0
        var verified = 0
        var poolReleases = 0
    }

    private static func beginSession(
        target: some DFlashTargetModel,
        request: Request
    ) throws -> SessionState {
        let cache = try request.initialCache ?? target.newCache()
        let startIdx = min(request.reusedPrefixTokens, max(0, request.promptTokens.count - 1))
        let suffixTokens = Array(request.promptTokens[startIdx...])
        let promptTensor = MLXArray(suffixTokens.map { Int32($0) })[.newAxis, 0...]
        var processor = request.logitProcessor
        processor?.prompt(MLXArray(request.promptTokens.map { Int32($0) }))
        let (prefillLogits, prefillHidden) = target.forwardWithHidden(tokens: promptTensor, cache: cache)
        let firstRow = applyProcessor(prefillLogits[0, -1, 0...].reshaped(1, -1), processor: processor)
        let firstTensor = MLX.argMax(firstRow[0], axis: -1)
        eval(cache.flatMap(\.state) + [firstTensor, prefillHidden])
        let firstToken = Int(firstTensor.item(Int32.self))
        processor?.didSample(token: MLXArray(Int32(firstToken)))
        return SessionState(
            cache: cache,
            processor: processor,
            anchor: firstToken,
            generated: [firstToken],
            auxHidden: prefillHidden,
            currentOffset: request.promptTokens.count
        )
    }

    private static func stepDraftCycle(
        target: some DFlashTargetModel,
        drafter: DFlash2DraftModel,
        targetIO: some DFlashSharedTargetIO,
        state: inout SessionState,
        maxNewTokens: Int,
        eosTokenId: Int?
    ) -> Bool {
        let remaining = maxNewTokens - state.generated.count
        let blockLen = min(max(1, drafter.config.blockSize), remaining)
        let proposal = drafter.propose(
            anchorToken: state.anchor,
            auxHidden: state.auxHidden,
            targetIO: targetIO,
            queryOffset: state.currentOffset,
            draftCount: blockLen
        )
        let fed = [state.anchor] + proposal.tokens
        let fedTensor = MLXArray(fed.map { Int32($0) })[.newAxis, 0...]
        let needsSnapshotRollback = state.cache.contains { !$0.isTrimmable || $0.isSnapshotOnly }
        let checkpoint = needsSnapshotRollback ? state.cache.map { $0.copy() } : nil
        let (verifyLogits, verifyHidden) = target.forwardWithHidden(tokens: fedTensor, cache: state.cache)
        let (emitted, accepted, hitEOS) = verifyWithProcessor(
            draftTokens: proposal.tokens,
            targetLogits: verifyLogits,
            processor: &state.processor,
            remaining: remaining,
            eosTokenId: eosTokenId
        )
        let trimCount = max(0, proposal.tokens.count - accepted)
        if trimCount > 0 {
            if let checkpoint {
                state.cache = checkpoint
                let committed = Array(fed.prefix(accepted + 1))
                let replayTensor = MLXArray(committed.map { Int32($0) })[.newAxis, 0...]
                let (_, replayHidden) = target.forwardWithHidden(tokens: replayTensor, cache: state.cache)
                state.auxHidden = replayHidden
            } else {
                target.trimCache(state.cache, count: trimCount)
                state.auxHidden = verifyHidden[0..., 0 ... accepted, 0...]
            }
        } else {
            state.auxHidden = verifyHidden[0..., 0 ... accepted, 0...]
        }
        eval(state.cache.flatMap { $0.innerState() } + [state.auxHidden])
        state.currentOffset += accepted + 1
        state.generated.append(contentsOf: emitted)
        if let last = emitted.last { state.anchor = last }
        state.rounds += 1
        state.drafted += blockLen
        state.accepted += accepted
        state.verified += fed.count
        return hitEOS || state.generated.count >= maxNewTokens
    }
}

extension DFlash2SpeculativeRunner {
    fileprivate static func verifyWithProcessor(
        draftTokens: [Int],
        targetLogits: MLXArray,
        processor: inout (any LogitProcessor)?,
        remaining: Int,
        eosTokenId: Int?
    ) -> (emitted: [Int], accepted: Int, hitEOS: Bool) {
        let rows = targetLogits.ndim == 3 ? targetLogits[0] : targetLogits
        let limit = min(draftTokens.count, max(0, rows.dim(0) - 1))
        var emitted: [Int] = []
        emitted.reserveCapacity(min(remaining, limit + 1))
        var accepted = 0
        for index in 0 ..< limit {
            guard emitted.count < remaining else { return (emitted, accepted, false) }
            let row = applyProcessor(rows[index].reshaped(1, -1), processor: processor)
            let tokenTensor = MLX.argMax(row[0], axis: -1)
            eval(tokenTensor)
            let token = Int(tokenTensor.item(Int32.self))
            processor?.didSample(token: MLXArray(Int32(token)))
            emitted.append(token)
            if token == eosTokenId { return (emitted, accepted, true) }
            if token == draftTokens[index] {
                accepted += 1
            } else {
                return (emitted, accepted, false)
            }
        }
        if accepted == limit, limit < rows.dim(0), emitted.count < remaining {
            let bonusRow = applyProcessor(rows[limit].reshaped(1, -1), processor: processor)
            let bonusTensor = MLX.argMax(bonusRow[0], axis: -1)
            eval(bonusTensor)
            let bonus = Int(bonusTensor.item(Int32.self))
            processor?.didSample(token: MLXArray(Int32(bonus)))
            emitted.append(bonus)
            if bonus == eosTokenId { return (emitted, accepted, true) }
        }
        return (emitted, accepted, false)
    }

    fileprivate static func applyProcessor(_ logits: MLXArray, processor: (any LogitProcessor)?) -> MLXArray {
        guard let processor else { return logits }
        return processor.process(logits: logits)
    }

    fileprivate static func buildResult(
        promptTokens: [Int],
        reused: Int,
        state: SessionState
    ) -> DFlash2RunResult {
        DFlash2RunResult(
            tokens: promptTokens + state.generated,
            generatedTokens: state.generated,
            telemetry: SpeculativeDecodingTelemetry(
                roundCount: state.rounds,
                draftTokenCount: state.drafted,
                acceptedDraftTokenCount: state.accepted,
                targetModelCallCount: state.rounds,
                draftModelCallCount: state.rounds,
                targetVerifiedTokenCount: state.verified,
                emittedTokenCount: state.generated.count
            ),
            poolReleaseCount: state.poolReleases,
            reusedPrefixTokens: reused
        )
    }
}
