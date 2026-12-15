import BasaltCore
import Foundation
import MLX
import MLXLMCommon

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

    private let useShortlist: Bool
    private let parallelMode: PHOTONParallelL0Mode
    private let isPlainGreedy: Bool
    private let decodingMode: PHOTONDecodingMode
    private var pendingTokenArray: MLXArray?
    private var queuedTokens: [Int] = []
    private var queuedIndex = 0
    private var finished = false

    package var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        guard let runtime = model.decodeBoostRuntime, runtime.parallelChunksAttempted > 0 else { return nil }
        return SpeculativeDecodingTelemetry(
            roundCount: runtime.parallelChunksAttempted,
            draftTokenCount: runtime.parallelDraftedTokens,
            acceptedDraftTokenCount: runtime.parallelAcceptedTokens,
            targetModelCallCount: runtime.parallelChunksAttempted + runtime.parallelVerifyPasses,
            draftModelCallCount: 0,
            targetVerifiedTokenCount: runtime.parallelAcceptedTokens,
            emittedTokenCount: tokenCount
        )
    }

    package init(
        input: LMInput,
        model: PHOTONModel,
        cache: [any KVCache]? = nil,
        parameters: GenerateParameters,
        components: GenerationComponents = .init(),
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
        let promptIDs = input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        self.model = model
        self.cache = typedCaches
        self.levelCaches = typedCaches
        self.state = state
        self.processor = decoding.processor
        self.sampler = decoding.sampler
        self.maxTokens = decoding.maxTokens
        self.decodingMode = state?[PHOTONModel.decodingModeStateKey] ?? model.configuration.decodingMode
        self.isPlainGreedy = decoding.processor == nil && decoding.sampler is ArgMaxSampler
        self.parallelMode = model.decodeBoostRuntime?.options.parallelL0 ?? .off
        self.useShortlist = model.decodeBoostRuntime?.prepareRequest(
            promptTokens: promptIDs,
            hasLogitProcessor: decoding.processor != nil
        ) ?? false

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
        let logits = model.projectBoostedLogits(hidden, useShortlist: useShortlist)
        let last = logits[0..., -1, 0...]
        let processed = processor?.process(logits: last) ?? last
        let sampledLocal = sampler.sample(logits: processed)
        let globalToken = (useShortlist ? model.decodeBoostRuntime?.shortlist?.mapShortlistIDsToGlobal(sampledLocal) : nil) ?? sampledLocal
        processor?.didSample(token: globalToken)
        return globalToken
    }

    private mutating func emitAndAdvance(_ currentArray: MLXArray) -> Int {
        let chunkSize = model.configuration.chunkFactors[0]
        let atChunkStart = (levelCaches.first?.offset ?? 0) % chunkSize == 0
        if chunkSize >= 2 && atChunkStart {
            if parallelMode == .verify && isPlainGreedy {
                let emittedToken = Int(currentArray.item(Int32.self))
                let result = model.decodeParallelL0ChunkVerify(
                    token0: emittedToken, caches: levelCaches, mode: decodingMode, useShortlist: useShortlist
                )
                queuedTokens = result.emitted
                queuedIndex = 0
                pendingTokenArray = MLXArray([Int32(result.nextPendingToken)])
                return emittedToken
            }
            if parallelMode == .direct && processor == nil {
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
}
