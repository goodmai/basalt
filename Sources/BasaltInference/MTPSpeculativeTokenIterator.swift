import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct MTPDraftConfidencePolicy: Sendable, Equatable {
    public let minConfidence: Float
    public let cumulative: Bool
    public let minDraftTokens: Int

    public init(minConfidence: Float, cumulative: Bool = true, minDraftTokens: Int = 1) {
        self.minConfidence = minConfidence.isFinite ? min(max(minConfidence, 0.0), 1.0) : 0.0
        self.cumulative = cumulative
        self.minDraftTokens = max(0, minDraftTokens)
    }

    public init(configuration: EngineConfiguration, cumulative: Bool = true, minDraftTokens: Int = 1) {
        self.init(minConfidence: configuration.mtpDraftMinP, cumulative: cumulative, minDraftTokens: minDraftTokens)
    }

    public var isEnabled: Bool { minConfidence > 0.0 }

    public func trimLength(stepProbabilities: [Float]) -> Int {
        guard isEnabled else { return stepProbabilities.count }
        var kept = 0
        var joint: Float = 1.0
        for raw in stepProbabilities {
            let p: Float = raw.isFinite ? min(max(raw, 0.0), 1.0) : 0.0
            joint *= p
            let score = cumulative ? joint : p
            if score < minConfidence { break }
            kept += 1
        }
        return min(stepProbabilities.count, max(minDraftTokens, kept))
    }

    public func trimTokens(_ tokens: [Int], stepProbabilities: [Float]) -> [Int] {
        let count = min(tokens.count, trimLength(stepProbabilities: stepProbabilities))
        return Array(tokens.prefix(count))
    }

    public static func greedyConfidences(fromLogits logits: MLXArray) -> [Float] {
        guard logits.size > 0 else { return [] }
        let rows2D: MLXArray
        if logits.ndim >= 3 {
            rows2D = logits[0]
        } else if logits.ndim == 2 {
            rows2D = logits
        } else {
            rows2D = logits.reshaped(1, -1)
        }
        let f32 = rows2D.asType(.float32)
        let rowMax = MLX.max(f32, axis: -1, keepDims: true)
        let z = MLX.sum(MLX.exp(f32 - rowMax), axis: -1)
        let topP = MLXArray(Float(1.0)) / z
        eval(topP)
        return topP.asArray(Float.self).map { $0.isFinite ? min(max($0, 0.0), 1.0) : 0.0 }
    }

    public func trimProposal(_ proposal: DFlashProposal) -> DFlashProposal {
        guard isEnabled, proposal.tokens.count > minDraftTokens else { return proposal }
        let probs = Self.greedyConfidences(fromLogits: proposal.logits)
        let kept = trimLength(stepProbabilities: Array(probs.prefix(proposal.tokens.count)))
        guard kept < proposal.tokens.count else { return proposal }
        let trimmedLogits: MLXArray
        if proposal.logits.ndim >= 3 {
            trimmedLogits = proposal.logits[0..., 0 ..< kept, 0...]
        } else {
            trimmedLogits = proposal.logits[0 ..< kept, 0...]
        }
        return DFlashProposal(tokens: Array(proposal.tokens.prefix(kept)), logits: trimmedLogits)
    }
}

public protocol ConfidenceMTPDrafterModel: MTPDrafterModel {
    func draftBlockWithConfidence(
        target: any LanguageModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState?,
        sampler: any LogitSampler
    ) -> (tokens: MLXArray, confidences: [Float])
}

public enum MTPChunkedPrefill {
    public struct Result {
        public let lastOutput: LMOutput
        public let hiddenStates: MLXArray?
        public let chunkCount: Int
    }

    public static func run(
        input: LMInput,
        model: any LanguageModel,
        cache: [any KVCache],
        chunkSize: Int = PrefillParameters.defaultStepSize
    ) -> Result {
        let promptTokens = input.text.tokens
        let totalLen = promptTokens.ndim == 0 ? 0 : promptTokens.dim(-1)
        let safeChunk = max(1, chunkSize)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        if totalLen <= safeChunk || input.text.mask != nil || promptTokens.ndim == 0 || promptTokens.ndim > 2 {
            let batched = promptTokens.ndim == 1 ? input.text[text: .newAxis] : input.text
            let out = model(batched, cache: cache, state: emitState)
            return Result(lastOutput: out, hiddenStates: out.state?[mtpLastHiddenStatesKey], chunkCount: 1)
        }
        let batched = promptTokens.ndim == 1 ? promptTokens.reshaped(1, totalLen) : promptTokens
        var pos = 0
        var chunks = 0
        var hiddenParts: [MLXArray] = []
        var allHiddenCovered = true
        var lastOut: LMOutput?
        var carryState = emitState
        while pos < totalLen {
            let end = min(pos + safeChunk, totalLen)
            let chunkLen = end - pos
            let slice = batched[0..., pos ..< end]
            carryState[mtpEmitFlagKey] = true
            let out = model(LMInput.Text(tokens: slice), cache: cache, state: carryState)
            var toEval = cache.flatMap { $0.innerState() }
            if let chunkHidden = out.state?[mtpLastHiddenStatesKey],
               chunkHidden.ndim >= 2, chunkHidden.dim(1) == chunkLen {
                toEval.append(chunkHidden)
                hiddenParts.append(chunkHidden)
            } else {
                allHiddenCovered = false
            }
            if !toEval.isEmpty { eval(toEval) }
            lastOut = out
            carryState = out.state ?? LMOutput.State()
            pos = end
            chunks += 1
        }
        let combined: MLXArray? = (!allHiddenCovered || hiddenParts.isEmpty || hiddenParts.count != chunks)
            ? nil
            : (hiddenParts.count == 1 ? hiddenParts[0] : concatenated(hiddenParts, axis: 1))
        return Result(lastOutput: lastOut!, hiddenStates: combined, chunkCount: chunks)
    }
}

public enum ConfidenceMTPError: Error, Equatable, Sendable {
    case invalidBlockSize(Int)
    case nonStageableCache
}

public struct ConfidenceMTPOptions {
    public var drafterState: MTPDrafterState?
    public var blockSize: Int
    public var confidencePolicy: MTPDraftConfidencePolicy
    public var prefillChunkSize: Int?
    public var components: GenerationComponents
    public var depthPolicy: DFlashBlockDepthPolicy?

    public init(
        drafterState: MTPDrafterState? = nil,
        blockSize: Int = 4,
        confidencePolicy: MTPDraftConfidencePolicy = MTPDraftConfidencePolicy(minConfidence: 0.0),
        prefillChunkSize: Int? = nil,
        components: GenerationComponents = .init(),
        depthPolicy: DFlashBlockDepthPolicy? = nil
    ) {
        self.drafterState = drafterState
        self.blockSize = blockSize
        self.confidencePolicy = confidencePolicy
        self.prefillChunkSize = prefillChunkSize
        self.components = components
        self.depthPolicy = depthPolicy
    }
}

public struct ConfidenceMTPSpeculativeIterator: TokenIteratorProtocol, MTPStatsCollecting {
    public let maxTokens: Int?
    public private(set) var tokenCount: Int = 0
    public private(set) var promptPrefillTime: TimeInterval = 0
    public var state: LMOutput.State? { mainState }
    public var evaluatedModel: (any LanguageModel)? { mainModel }
    public private(set) var proposedCount: Int = 0
    public private(set) var acceptedCount: Int = 0
    public private(set) var trimmedDraftCount: Int = 0
    public private(set) var prefillChunkCount: Int = 0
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
    let confidencePolicy: MTPDraftConfidencePolicy
    let prefillChunkSize: Int?
    let pathRecorder: ConfidenceMTPRecorder?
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
    var depthPolicy: DFlashBlockDepthPolicy
    var draftDepth: Int { depthPolicy.currentDepth }
    var passthrough: Bool = false
    var rounds: Int = 0
    var targetCalls: Int = 0
    var draftCalls: Int = 0
    var verifiedCount: Int = 0
    var emittedCount: Int = 0

    public init(
        input: LMInput,
        mainModel: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCache: [any KVCache]? = nil,
        parameters: GenerateParameters,
        options: ConfidenceMTPOptions = .init()
    ) throws {
        guard options.blockSize >= 2 else { throw ConfidenceMTPError.invalidBlockSize(options.blockSize) }
        let resolvedBlock = Swift.min(options.blockSize, drafter.maximumBlockSize ?? options.blockSize)
        guard resolvedBlock >= 2 else { throw ConfidenceMTPError.invalidBlockSize(resolvedBlock) }
        try options.components.validate(parameters: parameters)
        let resolvedCache = try mainCache ?? mainModel.newCache(parameters: parameters)
        self.mainModel = mainModel
        self.drafter = drafter
        self.mainCache = resolvedCache
        self.mainCacheStorage = KVCacheStorage(resolvedCache)
        self.drafterState = options.drafterState ?? (drafter as? any StatefulMTPDrafterModel)?.makeState(parameters: parameters)
        self.sampler = parameters.sampler()
        self.confidencePolicy = options.confidencePolicy
        self.prefillChunkSize = options.prefillChunkSize
        self.pathRecorder = ConfidenceMTPPathCounters.recorder
        self.processor = options.components.logitProcessor(parameters: parameters)
        self.maxTokens = parameters.maxTokens
        self.blockSize = resolvedBlock
        self.depthPolicy = options.depthPolicy?.clamped(toBlockSize: resolvedBlock)
            ?? DFlashBlockDepthPolicy(blockSize: resolvedBlock)
        self.temperature = parameters.temperature
        self.y = input.text

        guard let probe = mainCacheStorage.beginRound(maximumPositions: resolvedBlock) else {
            throw ConfidenceMTPError.nonStageableCache
        }
        _ = mainCacheStorage.rollback(probe)
        pathRecorder?.recordInit()
        let started = ContinuousClock.now
        try preparePrompt(input: input, prefill: parameters.prefill)
        let elapsed = started.duration(to: .now)
        self.promptPrefillTime = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        if drafter.requiresGreedySampling, temperature != 0 {
            switchToPassthrough(reason: "MTP drafter requires temperature == 0; generating without speculation")
        }
    }

    public mutating func discardGeneratedToken() {
        emittedCount = Swift.max(0, emittedCount - 1)
        let consumed = Swift.min(pendingIndex, committedPendingTokenCount)
        let lookahead = Swift.max(0, committedPendingTokenCount - consumed)
        if lookahead > 0 { _ = mainCacheStorage.rewindLastRound(lookahead) }
        pendingTokens.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
    }

    public mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if pendingIndex < pendingTokens.count { return popPendingToken() }
        if passthrough { return runPassthroughOrNil() }
        pendingTokens.removeAll(keepingCapacity: true)
        pendingIndex = 0
        committedPendingTokenCount = 0
        autoreleasepool { speculateRound() }
        if pendingTokens.isEmpty { return passthrough ? runPassthroughOrNil() : nil }
        return popPendingToken()
    }

    private mutating func popPendingToken() -> Int {
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        tokenCount += 1
        emittedCount += 1
        return token
    }

    private mutating func runPassthroughOrNil() -> Int? {
        guard let token = passthroughStep(emitDrafterState: false) else { return nil }
        tokenCount += 1
        emittedCount += 1
        return token
    }
}

extension ConfidenceMTPSpeculativeIterator {
    private static func sequenceLength(_ text: LMInput.Text) -> Int {
        text.tokens.ndim == 0 ? 0 : text.tokens.dim(-1)
    }

    private mutating func preparePrompt(input: LMInput, prefill: PrefillParameters) throws {
        processor?.prompt(input.text.tokens)
        let inputLength = Self.sequenceLength(input.text)
        if drafter.requiresPromptPrefill {
            let chunkSize = prefillChunkSize ?? (prefill.chunking == .unchunked ? Swift.max(1, inputLength) : prefill.resolvedStepSize())
            let prefilled = MTPChunkedPrefill.run(input: input, model: mainModel, cache: mainCache, chunkSize: chunkSize)
            prefillChunkCount = prefilled.chunkCount
            pathRecorder?.recordChunkedPrefill(chunks: prefilled.chunkCount)
            mainCacheStorage.commitProcessedTokens(inputLength)
            let bonus = sampleToken(from: prefilled.lastOutput.logits[0..., -1, 0...])
            pendingTokens.append(bonus.item(Int.self))
            y = .init(tokens: bonus)
            mainState = prefilled.lastOutput.state
            prepareStatefulDrafter(promptTokens: input.text.tokens, hidden: prefilled.hiddenStates, firstBonus: bonus)
            return
        }
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true
        var statelessPrefill = prefill
        statelessPrefill.lastRowLogitsOnly = false
        switch try mainModel.prepare(input, cache: mainCache, state: nil, prefill: statelessPrefill) {
        case .tokens(let tokens):
            let remaining = Self.sequenceLength(tokens)
            mainCacheStorage.commitProcessedTokens(inputLength - remaining)
            let result = mainModel(tokens[text: .newAxis], cache: mainCache, state: emitState)
            mainCacheStorage.commitProcessedTokens(remaining)
            let bonus = sampleToken(from: result.logits[0..., -1, 0...])
            pendingTokens.append(bonus.item(Int.self))
            y = .init(tokens: bonus)
            mainState = result.state
            prefillChunkCount = 1
        case .logits(let result):
            mainCacheStorage.commitProcessedTokens(inputLength)
            let bonus = sampleToken(from: result.logits[0..., -1, 0...])
            y = .init(tokens: bonus)
            mainState = result.state
            prefillChunkCount = 1
            if mainState?[mtpLastHiddenStatesKey] == nil {
                var primeState = mainState ?? emitState
                primeState[mtpEmitFlagKey] = true
                let primed = mainModel(y[text: .newAxis], cache: mainCache, state: primeState)
                mainCacheStorage.commitProcessedTokens(Self.sequenceLength(y))
                mainState = primed.state
                let nextBonus = sampleToken(from: primed.logits[0..., -1, 0...])
                y = .init(tokens: nextBonus)
                pendingTokens.append(bonus.item(Int.self))
                pendingTokens.append(nextBonus.item(Int.self))
                committedPendingTokenCount = 1
            } else {
                pendingTokens.append(bonus.item(Int.self))
            }
        }
    }

    private mutating func prepareStatefulDrafter(promptTokens: MLXArray, hidden: MLXArray?, firstBonus: MLXArray) {
        guard let stateful = drafter as? any StatefulMTPDrafterModel,
              var current = drafterState,
              let hidden,
              hidden.dim(1) >= promptTokens.dim(-1)
        else {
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

    private mutating func passthroughStep(emitDrafterState: Bool) -> Int? {
        passthroughStepArray(emitDrafterState: emitDrafterState)?.item(Int.self)
    }

    private mutating func passthroughStepArray(emitDrafterState: Bool) -> MLXArray? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        var callState = mainState ?? LMOutput.State()
        if emitDrafterState { callState[mtpEmitFlagKey] = true }
        let result = mainModel(y[text: .newAxis], cache: mainCache, state: callState)
        mainState = result.state
        mainCacheStorage.commitProcessedTokens(Self.sequenceLength(y))
        let token = sampleToken(from: result.logits[0..., -1, 0...])
        y = .init(tokens: token)
        lastRoundAccepted = nil
        return token
    }

    private mutating func switchToPassthrough(reason: String) {
        passthroughReason = passthroughReason ?? reason
        passthrough = true
        mainState?[mtpEmitFlagKey] = false
        mainState?[mtpLastHiddenStatesKey] = nil
    }
}

extension ConfidenceMTPSpeculativeIterator {
    private mutating func speculateRound() {
        guard !passthrough, let numDraft = resolveDraftBudget() else { return }
        guard let state = mainState, let lastHidden = state[mtpLastHiddenStatesKey] else {
            switchToPassthrough(reason: "main model did not emit drafter state")
            return
        }
        guard let round = mainCacheStorage.beginRound(maximumPositions: numDraft + 1) else {
            switchToPassthrough(reason: "main KV cache cannot stage a speculative round")
            return
        }
        let bonusHidden = lastRoundAccepted.map { lastHidden[0..., $0 ..< ($0 + 1), 0...] } ?? lastHidden[0..., (-1)..., 0...]
        let draftTokens = proposeTrimmedDrafts(bonusHidden: bonusHidden, state: state, numDraft: numDraft)
        let flatDraft = draftTokens.flattened()
        let actualDraft = flatDraft.size
        guard actualDraft > 0 else {
            _ = mainCacheStorage.rollback(round)
            if let stepToken = passthroughStepArray(emitDrafterState: true) {
                pathRecorder?.recordVerification(requested: numDraft, verified: 0, accepted: 0)
                pendingTokens.append(stepToken.item(Int.self))
                commitRoundState(
                    draftTokens: MLXArray.zeros([1, 0], dtype: .int32),
                    accepted: 0,
                    finalToken: stepToken,
                    verifyHidden: mainState?[mtpLastHiddenStatesKey] ?? lastHidden
                )
            }
            return
        }
        var verifyState = state
        verifyState[mtpEmitFlagKey] = true
        let verifyTokens = concatenated([y.tokens.reshaped(-1).asType(.int32), flatDraft.asType(.int32)])
        let verifyResult = mainModel(LMInput.Text(tokens: verifyTokens)[text: .newAxis], cache: round.caches, state: verifyState)
        mainState = verifyResult.state
        let (accepted, finalToken) = verifyDraftTokens(logits: verifyResult.logits, flatDraft: flatDraft, numDraft: actualDraft)
        commitRoundState(
            draftTokens: flatDraft.reshaped(1, actualDraft),
            accepted: accepted,
            finalToken: finalToken,
            verifyHidden: verifyResult.state?[mtpLastHiddenStatesKey] ?? lastHidden
        )
        _ = mainCacheStorage.commit(round, retaining: accepted + 1)
        pathRecorder?.recordVerification(requested: numDraft, verified: actualDraft, accepted: accepted)
        recordRoundMetrics(numDraft: actualDraft, accepted: accepted, finalToken: finalToken)
    }

    private mutating func resolveDraftBudget() -> Int? {
        guard let maxTokens else { return draftDepth }
        let remaining = maxTokens - tokenCount
        guard remaining > 0 else { return nil }
        let budget = Swift.min(remaining - 1, draftDepth)
        guard budget > 0 else {
            if let token = passthroughStep(emitDrafterState: false) { pendingTokens.append(token) }
            return nil
        }
        return budget
    }

    private mutating func proposeTrimmedDrafts(bonusHidden: MLXArray, state: LMOutput.State, numDraft: Int) -> MLXArray {
        let input = MTPDraftInput(
            lastToken: y.tokens,
            lastHidden: bonusHidden,
            sharedKV: state[mtpSharedKVStatesKey] ?? [:],
            positionDeltas: state[mtpPositionDeltasKey],
            queryOffset: mainCacheStorage.processedTokenCount,
            blockSize: numDraft + 1
        )
        if confidencePolicy.isEnabled, let confident = drafter as? any ConfidenceMTPDrafterModel {
            let (rawTokens, confs) = confident.draftBlockWithConfidence(
                target: mainModel, input: input, state: &drafterState, sampler: sampler
            )
            let flat = rawTokens.flattened()
            let proposed = flat.size
            let kept = confidencePolicy.trimLength(stepProbabilities: Array(confs.prefix(proposed)))
            let dropped = Swift.max(0, proposed - kept)
            trimmedDraftCount += dropped
            pathRecorder?.recordConfidenceTrim(trimmed: dropped)
            return kept == proposed ? rawTokens : (kept == 0 ? MLXArray.zeros([0], dtype: .int32) : flat[0 ..< kept].reshaped(1, kept))
        }
        if let stateful = drafter as? any StatefulMTPDrafterModel, var current = drafterState {
            let out = stateful.draftBlock(target: mainModel, input: input, state: &current, sampler: sampler)
            drafterState = current
            return out
        }
        return drafter.draftBlock(target: mainModel, input: input, sampler: sampler)
    }
}

extension ConfidenceMTPSpeculativeIterator {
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
        depthPolicy.recordRound(proposed: numDraft, accepted: accepted)
        y = .init(tokens: finalToken)
    }
}
