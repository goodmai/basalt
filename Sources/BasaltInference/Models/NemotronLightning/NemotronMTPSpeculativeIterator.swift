import Foundation
import MLX
import MLXLMCommon

package enum NemotronMTPError: Error, Equatable, Sendable {
    case invalidBlockSize(Int)
    case invalidEffectiveBlockSize(Int)
    case nonStageableCache
}

package struct NemotronMTPOptions {
    package var drafterState: MTPDrafterState?
    package var blockSize: Int
    package var components: GenerationComponents

    package init(
        drafterState: MTPDrafterState? = nil,
        blockSize: Int = 4,
        components: GenerationComponents = .init()
    ) {
        self.drafterState = drafterState
        self.blockSize = blockSize
        self.components = components
    }
}

package struct NemotronMTPSpeculativeIterator: TokenIteratorProtocol, MTPStatsCollecting {
    package static let maximumSafeBlockSize = 2

    public let maxTokens: Int?
    public private(set) var tokenCount: Int = 0
    public private(set) var promptPrefillTime: TimeInterval = 0
    public var state: LMOutput.State? { mainState }
    public var evaluatedModel: (any LanguageModel)? { mainModel }
    public private(set) var proposedCount: Int = 0
    public private(set) var acceptedCount: Int = 0
    public private(set) var passthroughReason: String?

    public var proposedDraftTokens: Int { proposedCount }
    public var acceptedDraftTokens: Int { acceptedCount }

    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        rounds == 0 ? nil : SpeculativeDecodingTelemetry(
            roundCount: rounds,
            draftTokenCount: proposedCount,
            acceptedDraftTokenCount: acceptedCount,
            targetModelCallCount: targetCalls,
            draftModelCallCount: draftCalls,
            targetVerifiedTokenCount: verifiedCount,
            emittedTokenCount: emittedCount
        )
    }

    let mainModel: any LanguageModel
    let drafter: any MTPDrafterModel
    let mainCache: [any KVCache]
    let mainCacheStorage: KVCacheStorage
    let sampler: any LogitSampler
    var processor: LogitProcessor?
    let blockSize: Int
    let temperature: Float

    var drafterState: MTPDrafterState?
    var y: LMInput.Text
    var mainState: LMOutput.State?
    var pendingTokens: [Int] = []
    var pendingIndex: Int = 0
    var committedPendingTokenCount: Int = 0
    var lastRoundAccepted: Int?
    var draftDepth: Int
    var fullRounds: Int = 0
    var passthrough: Bool = false
    var rounds: Int = 0
    var targetCalls: Int = 0
    var draftCalls: Int = 0
    var verifiedCount: Int = 0
    var emittedCount: Int = 0

    package init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCache: [any KVCache],
        parameters: GenerateParameters,
        options: NemotronMTPOptions = .init()
    ) throws {
        guard options.blockSize >= 2 else {
            throw NemotronMTPError.invalidBlockSize(options.blockSize)
        }
        let effectiveBlockSize = Swift.min(
            options.blockSize,
            drafter.maximumBlockSize ?? options.blockSize,
            Self.maximumSafeBlockSize
        )
        guard effectiveBlockSize >= 2 else {
            throw NemotronMTPError.invalidEffectiveBlockSize(effectiveBlockSize)
        }
        try options.components.validate(parameters: parameters)
        self.mainModel = mainModel
        self.drafter = drafter
        self.mainCache = mainCache
        self.mainCacheStorage = KVCacheStorage(mainCache)
        self.drafterState = options.drafterState ?? (drafter as? any StatefulMTPDrafterModel)?.makeState(parameters: parameters)
        self.sampler = parameters.sampler()
        self.processor = options.components.logitProcessor(parameters: parameters)
        self.maxTokens = parameters.maxTokens
        self.blockSize = effectiveBlockSize
        self.draftDepth = effectiveBlockSize - 1
        self.temperature = parameters.temperature
        self.y = input.text

        try probeCache(effectiveBlockSize: effectiveBlockSize)
        let started = Date.timeIntervalSinceReferenceDate
        try preparePrompt(input: input, prefill: parameters.prefill)
        self.promptPrefillTime = Date.timeIntervalSinceReferenceDate - started
        if drafter.requiresGreedySampling, temperature != 0 {
            switchToPassthrough(reason: "MTP drafter requires temperature == 0; generating without speculation")
        }
    }

    public mutating func discardGeneratedToken() {
        emittedCount = Swift.max(0, emittedCount - 1)
        finalize()
    }

    package mutating func finalize() {
        let consumed = Swift.min(pendingIndex, committedPendingTokenCount)
        let lookahead = Swift.max(0, committedPendingTokenCount - consumed)
        if lookahead > 0 {
            _ = mainCacheStorage.rewindLastRound(lookahead)
        }
        pendingTokens.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        NemotronLightningModel.disarmRewind(in: mainCache)
    }

    public mutating func next() -> Int? {
        if Task.isCancelled || maxTokens.map({ tokenCount >= $0 }) == true {
            finalize()
            return nil
        }
        if pendingIndex < pendingTokens.count {
            return popPendingToken()
        }
        if passthrough {
            return runPassthroughOrNil()
        }
        pendingTokens.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        autoreleasepool { speculateRound() }
        if pendingTokens.isEmpty {
            return passthrough ? runPassthroughOrNil() : nil
        }
        return popPendingToken()
    }

    private mutating func popPendingToken() -> Int {
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        tokenCount += 1
        emittedCount += 1
        if pendingIndex >= committedPendingTokenCount {
            NemotronLightningModel.disarmRewind(in: mainCache)
        }
        return token
    }

    private mutating func runPassthroughOrNil() -> Int? {
        NemotronLightningModel.disarmRewind(in: mainCache)
        guard let token = passthroughStep() else { return nil }
        tokenCount += 1
        emittedCount += 1
        return token
    }
}

extension NemotronMTPSpeculativeIterator {
    private static func sequenceLength(_ text: LMInput.Text) -> Int {
        text.tokens.ndim == 0 ? 0 : text.tokens.dim(-1)
    }

    private func probeCache(effectiveBlockSize: Int) throws {
        guard NemotronLightningModel.supportsSpeculativeRewind(in: mainCache) else {
            throw NemotronMTPError.nonStageableCache
        }
        NemotronLightningModel.armRewind(in: mainCache)
        guard let probe = mainCacheStorage.beginRound(maximumPositions: effectiveBlockSize) else {
            NemotronLightningModel.disarmRewind(in: mainCache)
            throw NemotronMTPError.nonStageableCache
        }
        _ = mainCacheStorage.rollback(probe)
        NemotronLightningModel.disarmRewind(in: mainCache)
    }

    private mutating func preparePrompt(input: LMInput, prefill: PrefillParameters) throws {
        NemotronLightningModel.disarmRewind(in: mainCache)
        processor?.prompt(input.text.tokens)
        let inputLength = Self.sequenceLength(input.text)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        if drafter.requiresPromptPrefill {
            let batched = input.text.tokens.ndim == 1 ? input.text[text: .newAxis] : input.text
            let result = mainModel(batched, cache: mainCache, state: emitState)
            mainCacheStorage.commitProcessedTokens(inputLength)
            let bonus = sampleToken(from: result.logits[0..., -1, 0...])
            pendingTokens.append(bonus.item(Int.self))
            y = .init(tokens: bonus)
            mainState = result.state
            prepareStatefulDrafter(promptTokens: input.text.tokens, firstBonus: bonus)
            return
        }

        var prefillForStateless = prefill
        prefillForStateless.lastRowLogitsOnly = false
        switch try mainModel.prepare(input, cache: mainCache, state: nil, prefill: prefillForStateless) {
        case .tokens(let tokens):
            let remaining = Self.sequenceLength(tokens)
            mainCacheStorage.commitProcessedTokens(inputLength - remaining)
            let result = mainModel(tokens[text: .newAxis], cache: mainCache, state: emitState)
            mainCacheStorage.commitProcessedTokens(remaining)
            let bonus = sampleToken(from: result.logits[0..., -1, 0...])
            pendingTokens.append(bonus.item(Int.self))
            y = .init(tokens: bonus)
            mainState = result.state
        case .logits(let result):
            mainCacheStorage.commitProcessedTokens(inputLength)
            let bonus = sampleToken(from: result.logits[0..., -1, 0...])
            pendingTokens.append(bonus.item(Int.self))
            y = .init(tokens: bonus)
            mainState = result.state
        }
    }

    private mutating func prepareStatefulDrafter(promptTokens: MLXArray, firstBonus: MLXArray) {
        guard let stateful = drafter as? any StatefulMTPDrafterModel,
              var current = drafterState,
              let hidden = mainState?[mtpLastHiddenStatesKey],
              hidden.dim(1) >= promptTokens.dim(-1) else {
            switchToPassthrough(reason: "target did not emit full prompt hidden states for MTP prefill")
            return
        }
        stateful.prepareDrafterState(
            target: mainModel,
            input: MTPPrefillInput(
                promptTokens: promptTokens,
                targetHidden: hidden,
                firstBonus: firstBonus,
                positionDeltas: mainState?[mtpPositionDeltasKey]
            ),
            state: &current,
            sampler: sampler
        )
        drafterState = current
    }

    private mutating func sampleToken(from rawLogits: MLXArray) -> MLXArray {
        let processed = processor?.process(logits: rawLogits) ?? rawLogits
        let token = sampler.sample(logits: processed)
        eval(token)
        processor?.didSample(token: token)
        return token
    }

    private mutating func passthroughStep() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        let result = mainModel(y[text: .newAxis], cache: mainCache, state: mainState)
        mainState = result.state
        mainCacheStorage.commitProcessedTokens(Self.sequenceLength(y))
        let token = sampleToken(from: result.logits[0..., -1, 0...])
        y = .init(tokens: token)
        return token.item(Int.self)
    }

    private mutating func switchToPassthrough(reason: String) {
        passthroughReason = passthroughReason ?? reason
        passthrough = true
        NemotronLightningModel.disarmRewind(in: mainCache)
        mainState?[mtpEmitFlagKey] = false
        mainState?[mtpLastHiddenStatesKey] = nil
    }
}

extension NemotronMTPSpeculativeIterator {
    private mutating func speculateRound() {
        guard !passthrough else { return }
        guard let numDraft = resolveDraftBudget() else { return }
        guard let state = mainState, let lastHidden = state[mtpLastHiddenStatesKey] else {
            switchToPassthrough(reason: "main model did not emit drafter state")
            return
        }
        NemotronLightningModel.armRewind(in: mainCache)
        guard let round = mainCacheStorage.beginRound(maximumPositions: numDraft + 1) else {
            switchToPassthrough(reason: "main KV cache cannot stage a speculative round")
            return
        }
        let bonusHidden = lastRoundAccepted.map { lastHidden[0..., $0 ..< ($0 + 1), 0...] } ?? lastHidden[0..., (-1)..., 0...]
        let draftTokens = proposeDrafts(bonusHidden: bonusHidden, state: state, numDraft: numDraft)
        let flatDraft = draftTokens.flattened()
        var verifyState = state
        verifyState[mtpEmitFlagKey] = true
        let verifyTokens = concatenated([y.tokens, flatDraft])
        let verifyResult = mainModel(LMInput.Text(tokens: verifyTokens)[text: .newAxis], cache: round.caches, state: verifyState)
        mainState = verifyResult.state
        let (accepted, finalToken) = verifyDraftTokens(logits: verifyResult.logits, flatDraft: flatDraft, numDraft: numDraft)
        commitRoundState(
            draftTokens: draftTokens,
            accepted: accepted,
            finalToken: finalToken,
            verifyHidden: verifyResult.state?[mtpLastHiddenStatesKey] ?? lastHidden
        )
        _ = mainCacheStorage.commit(round, retaining: accepted + 1)
        recordRoundMetrics(numDraft: numDraft, accepted: accepted, finalToken: finalToken)
    }

    private mutating func resolveDraftBudget() -> Int? {
        guard let maxTokens else { return draftDepth }
        let remaining = maxTokens - tokenCount
        guard remaining > 0 else { return nil }
        let budget = Swift.min(remaining - 1, draftDepth)
        guard budget > 0 else {
            NemotronLightningModel.disarmRewind(in: mainCache)
            if let token = passthroughStep() { pendingTokens.append(token) }
            return nil
        }
        return budget
    }

    private mutating func proposeDrafts(bonusHidden: MLXArray, state: LMOutput.State, numDraft: Int) -> MLXArray {
        let input = MTPDraftInput(
            lastToken: y.tokens,
            lastHidden: bonusHidden,
            sharedKV: state[mtpSharedKVStatesKey] ?? [:],
            positionDeltas: state[mtpPositionDeltasKey],
            queryOffset: mainCacheStorage.processedTokenCount,
            blockSize: numDraft + 1
        )
        if let stateful = drafter as? any StatefulMTPDrafterModel, var current = drafterState {
            let out = stateful.draftBlock(target: mainModel, input: input, state: &current, sampler: sampler)
            drafterState = current
            return out
        }
        return drafter.draftBlock(target: mainModel, input: input, sampler: sampler)
    }

    private mutating func verifyDraftTokens(logits: MLXArray, flatDraft: MLXArray, numDraft: Int) -> (Int, MLXArray) {
        let start = logits.dim(1) - (numDraft + 1)
        if processor == nil, sampler is ArgMaxSampler {
            let preds = argMax(logits[0..., start ..< (start + numDraft + 1), 0...], axis: -1).flattened()
            eval(flatDraft, preds)
            let draftList = flatDraft.asArray(Int.self)
            let targetList = preds.asArray(Int.self)
            var accepted = 0
            for idx in 0 ..< numDraft {
                pendingTokens.append(targetList[idx])
                guard targetList[idx] == draftList[idx] else { return (accepted, preds[idx ..< (idx + 1)]) }
                accepted += 1
            }
            pendingTokens.append(targetList[accepted])
            return (accepted, preds[accepted ..< (accepted + 1)])
        }
        eval(flatDraft)
        let draftList = flatDraft.asArray(Int.self)
        var accepted = 0
        for idx in 0 ..< numDraft {
            let tok = sampleToken(from: logits[0..., start + idx, 0...])
            let value = tok.item(Int.self)
            pendingTokens.append(value)
            guard value == draftList[idx] else { return (accepted, tok) }
            accepted += 1
        }
        let bonus = sampleToken(from: logits[0..., start + accepted, 0...])
        pendingTokens.append(bonus.item(Int.self))
        return (accepted, bonus)
    }

    private mutating func commitRoundState(
        draftTokens: MLXArray,
        accepted: Int,
        finalToken: MLXArray,
        verifyHidden: MLXArray
    ) {
        guard let stateful = drafter as? any StatefulMTPDrafterModel, var current = drafterState else { return }
        stateful.commitDrafterState(
            target: mainModel,
            input: MTPCommitInput(
                targetHidden: verifyHidden,
                draftTokens: draftTokens,
                acceptedCount: accepted,
                finalToken: finalToken,
                positionDeltas: mainState?[mtpPositionDeltasKey]
            ),
            state: &current,
            sampler: sampler
        )
        drafterState = current
    }

    private mutating func recordRoundMetrics(numDraft: Int, accepted: Int, finalToken: MLXArray) {
        rounds += 1
        proposedCount += numDraft
        acceptedCount += accepted
        targetCalls += 1
        draftCalls += 1
        verifiedCount += numDraft + 1
        committedPendingTokenCount = accepted
        lastRoundAccepted = accepted
        fullRounds = accepted == numDraft ? fullRounds + 1 : 0
        if accepted < numDraft {
            draftDepth = 1
        } else if fullRounds >= 4 {
            draftDepth = Swift.min(numDraft + 1, blockSize - 1)
            fullRounds = 0
        }
        y = .init(tokens: finalToken)
        if accepted == 0 {
            NemotronLightningModel.disarmRewind(in: mainCache)
        }
    }
}
