import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct PHOTONDecodeBoostTokenIterator: TokenIteratorProtocol {
    package var evaluatedModel: (any LanguageModel)? { model }
    private let model: PHOTONModel
    package private(set) var state: LMOutput.State?
    private(set) var cache: [KVCache]
    private var levelCaches: [PHOTONLevelCache]
    private var processor: (any LogitProcessor)?
    private let sampler: any LogitSampler
    package let maxTokens: Int?
    package var tokenCount = 0
    package var promptPrefillTime: TimeInterval = 0
    package private(set) var fusedTop2Calls = 0

    private let useShortlist: Bool
    private let useFusedTop2: Bool
    private let fusedTop2Bucket: LAMQVocabBucket?
    private let parallelMode: PHOTONParallelL0Mode
    private let isPlainGreedy: Bool
    private let decodingMode: PHOTONDecodingMode
    private let startParallelChunks: Int
    private let startParallelDrafted: Int
    private let startParallelAccepted: Int
    private let startParallelVerifyPasses: Int
    private var pendingTokenArray: MLXArray?
    private var queuedTokens: [Int] = []
    private var queuedIndex = 0
    private var finished = false

    package var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        guard let runtime = model.decodeBoostRuntime else { return nil }
        let rounds = runtime.parallelChunksAttempted - startParallelChunks
        guard rounds > 0 else { return nil }
        let drafted = Swift.max(0, runtime.parallelDraftedTokens - startParallelDrafted)
        let accepted = Swift.max(0, runtime.parallelAcceptedTokens - startParallelAccepted)
        let verifyPasses = Swift.max(0, runtime.parallelVerifyPasses - startParallelVerifyPasses)
        return SpeculativeDecodingTelemetry(
            roundCount: rounds,
            draftTokenCount: drafted,
            acceptedDraftTokenCount: accepted,
            targetModelCallCount: rounds + verifyPasses,
            draftModelCallCount: 0,
            targetVerifiedTokenCount: accepted,
            emittedTokenCount: tokenCount
        )
    }

    package init(
        input: LMInput,
        model: PHOTONModel,
        cache: [any KVCache]? = nil,
        parameters: GenerateParameters,
        components: GenerationComponents = GenerationComponents(),
        forwardProbe: (any ForwardProbe)? = nil
    ) throws {
        try components.validate(parameters: parameters)
        let decoding = DecodingSettings(
            processor: components.makeProcessor(parameters: parameters),
            parameters: parameters,
            forwardProbe: forwardProbe
        )
        try self.init(input: input, model: model, cache: cache, state: nil, decoding: decoding)
    }

    package init(
        input: LMInput,
        model: PHOTONModel,
        cache: [any KVCache]? = nil,
        state: LMOutput.State? = nil,
        decoding: DecodingSettings
    ) throws {
        let rawCache = try cache ?? model.newCache(parameters: nil)
        let typedCaches = model.resolveLevelCaches(rawCache)
        let promptIDs = input.text.tokens.reshaped(-1).asArray(Int32.self).map { Int($0) }
        let runtime = model.decodeBoostRuntime
        let plainGreedy = decoding.processor == nil && decoding.sampler is ArgMaxSampler
        let shortlistActive = runtime?.prepareRequest(
            promptTokens: promptIDs,
            hasLogitProcessor: decoding.processor != nil
        ) ?? false
        let fusedRequested = runtime?.options.useFusedTop2Argmax ?? false
        self.model = model
        self.cache = typedCaches
        self.levelCaches = typedCaches
        self.state = state
        self.processor = decoding.processor
        self.sampler = decoding.sampler
        self.maxTokens = decoding.maxTokens
        self.decodingMode = state?[PHOTONModel.decodingModeStateKey] ?? model.configuration.decodingMode
        self.isPlainGreedy = plainGreedy
        self.parallelMode = runtime?.options.parallelL0 ?? .off
        self.useShortlist = shortlistActive
        self.useFusedTop2 = fusedRequested
        self.fusedTop2Bucket = (plainGreedy && fusedRequested)
            ? Self.resolveFusedTop2Bucket(model: model, useShortlist: shortlistActive)
            : nil
        self.startParallelChunks = runtime?.parallelChunksAttempted ?? 0
        self.startParallelDrafted = runtime?.parallelDraftedTokens ?? 0
        self.startParallelAccepted = runtime?.parallelAcceptedTokens ?? 0
        self.startParallelVerifyPasses = runtime?.parallelVerifyPasses ?? 0

        let started = ContinuousClock.now
        try preparePrompt(input: input, prefill: decoding.prefill)
        self.promptPrefillTime = (ContinuousClock.now - started).inSeconds
    }

    package mutating func next() -> Int? {
        guard !finished else { return nil }
        if let maxTokens, tokenCount >= maxTokens {
            finished = true
            return nil
        }
        return autoreleasepool {
            if queuedIndex < queuedTokens.count {
                let token = queuedTokens[queuedIndex]
                queuedIndex += 1
                tokenCount += 1
                if tokenCount % 256 == 0 { Memory.clearCache() }
                return token
            }
            guard let currentArray = pendingTokenArray else {
                finished = true
                return nil
            }
            tokenCount += 1
            if let maxTokens, tokenCount >= maxTokens {
                let current = Int(currentArray.item(Int32.self))
                pendingTokenArray = nil
                finished = true
                if tokenCount % 256 == 0 { Memory.clearCache() }
                return current
            }
            let current = emitAndAdvance(currentArray)
            if tokenCount % 256 == 0 { Memory.clearCache() }
            return current
        }
    }
}

extension PHOTONDecodeBoostTokenIterator {
    private mutating func preparePrompt(input: LMInput, prefill: PrefillParameters) throws {
        processor?.prompt(input.text.tokens)
        let prepared = try model.prepare(input, cache: cache, state: state, prefill: prefill)
        switch prepared {
        case .tokens(let remaining):
            let batched = remaining.batchedForForward
            let logits = model.forward(batched.tokens, cache: cache, mode: decodingMode)
            let tokenArray = sampleFullVocabularyTokenArray(logits: logits)
            eval(tokenArray)
            pendingTokenArray = tokenArray
        case .logits(let result):
            state = result.state
            let tokenArray = sampleFullVocabularyTokenArray(logits: result.logits)
            eval(tokenArray)
            pendingTokenArray = tokenArray
        }
    }

    private mutating func sampleFullVocabularyTokenArray(logits: MLXArray) -> MLXArray {
        let last = logits[0..., -1, 0...]
        let processed = processor?.process(logits: last) ?? last
        let token = sampler.sample(logits: processed)
        processor?.didSample(token: token)
        return token
    }

    private mutating func sampleStepTokenArray(hidden: MLXArray) -> MLXArray {
        if isPlainGreedy,
           useFusedTop2,
           let bucket = fusedTop2Bucket
        {
            let lastHidden = hidden.ndim == 3 && hidden.dim(1) > 1
                ? hidden[0..., (hidden.dim(1) - 1) ..< hidden.dim(1), 0...]
                : hidden
            if LAMQFusedTop2ArgmaxKernel.isEligible(x: lastHidden, buckets: [bucket]) {
                fusedTop2Calls += 1
                let top2 = LAMQFusedTop2ArgmaxKernel.top2(lastHidden, buckets: [bucket], useMetal: true)
                return top2.top1Id.reshaped(1).asType(.int32)
            }
        }
        let logits = model.projectBoostedLogits(hidden, useShortlist: useShortlist)
        let last = logits[0..., -1, 0...]
        let processed = processor?.process(logits: last) ?? last
        let sampledLocal = sampler.sample(logits: processed)
        let globalToken = (useShortlist ? model.decodeBoostRuntime?.shortlist?.mapShortlistIDsToGlobal(sampledLocal) : nil) ?? sampledLocal
        processor?.didSample(token: globalToken)
        return globalToken
    }

    private mutating func emitAndAdvance(_ currentArray: MLXArray) -> Int {
        let chunkSize = Swift.max(1, model.configuration.chunkFactors.first ?? 1)
        let remainingBudget = maxTokens.map { $0 - tokenCount } ?? chunkSize
        let atChunkStart = chunkSize >= 2
            && remainingBudget >= (chunkSize - 1)
            && (levelCaches.first.map { $0.offset % chunkSize == 0 } ?? false)
        if atChunkStart && isPlainGreedy {
            if parallelMode == .verify {
                let emittedToken = Int(currentArray.item(Int32.self))
                let result = model.decodeParallelL0ChunkVerify(
                    token0: emittedToken, caches: levelCaches, mode: decodingMode, useShortlist: useShortlist
                )
                queuedTokens = result.emitted
                queuedIndex = 0
                pendingTokenArray = MLXArray([Int32(result.nextPendingToken)])
                return emittedToken
            }
            if parallelMode == .direct {
                let emittedToken = Int(currentArray.item(Int32.self))
                let result = model.decodeParallelL0ChunkDirect(
                    token0: emittedToken, caches: levelCaches, mode: decodingMode, useShortlist: useShortlist
                )
                queuedTokens = result.emitted
                queuedIndex = 0
                pendingTokenArray = MLXArray([Int32(result.nextPendingToken)])
                return emittedToken
            }
        }
        queuedTokens = []
        queuedIndex = 0
        let hidden = model.forwardSingleStepHidden(
            tokenArray: currentArray, caches: levelCaches, mode: decodingMode
        )
        let nextArray = sampleStepTokenArray(hidden: hidden)
        asyncEval(nextArray)
        pendingTokenArray = nextArray
        return Int(currentArray.item(Int32.self))
    }

    private static func resolveFusedTop2Bucket(model: PHOTONModel, useShortlist: Bool) -> LAMQVocabBucket? {
        if useShortlist, let shortlist = model.decodeBoostRuntime?.shortlist {
            let rowIDs = shortlist.isFullVocabulary ? nil : shortlist.shortlistToGlobalArray.asType(.uint32)
            return PHOTONUltraFastEvaluator.buildAffineVocabBucket(
                model: model,
                head: shortlist.draftHead,
                rowIDs: rowIDs
            )
        }
        return PHOTONUltraFastEvaluator.buildAffineVocabBucket(model: model, head: nil, rowIDs: nil)
    }
}
