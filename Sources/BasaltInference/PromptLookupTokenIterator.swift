import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct PromptLookupTokenIterator: TokenIteratorProtocol {
    static let draftLimit = 16
    static let replayedProbeLimit = 4
    static let ngramSizes = [5, 4, 3]
    static let recycledDraftLimit = 6

    let model: any LanguageModel
    private(set) var cache: [KVCache]
    var state: LMOutput.State?
    var processor: LogitProcessor?
    let sampler: LogitSampler
    let maxTokens: Int?
    let recyclesTokens: Bool
    let speculativeLookup: Bool
    let grammarJumpForward: Bool
    let replaysRejections: Bool
    let nativeRewindLimit: Int
    let minNGram: Int
    let stagesRounds: Bool
    let lookupOptions: LookupOptions
    var tokenCount = 0
    var promptPrefillTime: TimeInterval = 0
    var evaluatedModel: (any LanguageModel)? { model }

    var history: [Int]
    var suffixIndex: TrigramSuffixIndex
    var suffixIndexCapacity: Int
    var lastRoundMs: Double = 0.0
    var inFlight: DecodedStep?
    private(set) var recycling = TokenRecyclingTable(vocabularySize: 0)
    var wscDrafter: WSCSpeculativeDrafter?
    private(set) var wscRounds = 0
    private(set) var wscDraftTokens = 0
    private(set) var acceptedWSCDrafts = 0
    private(set) var wscTier1Queries = 0
    private(set) var recycledRounds = 0
    private(set) var recycledDraftTokens = 0
    private(set) var acceptedRecycledDrafts = 0
    private(set) var forcedTokensCount = 0
    var queuedForced: [Int] = []
    var backoffs = DrafterBackoffs()
    var pending: [Int] = []
    var pendingIndex = 0
    var rounds = 0
    var drafted = 0
    var accepted = 0
    var verified = 0
    var verifyCalls = 0
    private(set) var replayRounds = 0
    var evalTargets: [MLXArray] = []
    let forwardProbe: (any ForwardProbe)?

    struct Prompt {
        let input: LMInput
        let history: [Int]
    }

    init(
        prompt: Prompt, model: any LanguageModel, cache: [KVCache], state: LMOutput.State? = nil,
        decoding: DecodingSettings, lookup: LookupOptions
    ) throws {
        let modelRoutesExperts = Self.routesExperts(model)
        let nativeLimit = Self.nativeRewindLimit(model: model, cache: cache)
        self.nativeRewindLimit = nativeLimit
        self.replaysRejections = nativeLimit == 0 && Self.isReplayableHybrid(cache)
        self.minNGram = Self.effectiveMinNGram(replaysRejections: self.replaysRejections, routesExperts: modelRoutesExperts)
        self.recyclesTokens = lookup.recycling && !(self.replaysRejections && modelRoutesExperts)
        self.speculativeLookup = lookup.speculative
        self.grammarJumpForward = lookup.jumpForward
        self.lookupOptions = lookup
        self.stagesRounds = !PromptCache(cache).isSharable && !replaysRejections && nativeLimit == 0 && Self.stagesRounds(cache)
        self.model = model
        self.cache = cache
        self.state = state
        self.processor = decoding.processor
        self.sampler = decoding.sampler
        self.maxTokens = decoding.maxTokens
        self.history = prompt.history
        let indexCap = Swift.max(prompt.history.count * 2, 16_384)
        self.suffixIndexCapacity = indexCap
        var builtIndex = TrigramSuffixIndex(minMatch: self.minNGram, maxMatch: Self.ngramSizes.first ?? 5, capacityTokens: indexCap)
        builtIndex.append(prompt.history)
        self.suffixIndex = builtIndex
        self.forwardProbe = decoding.forwardProbe
        if lookup.draftCostsPath != nil || lookup.lookupChain {
            self.backoffs.costPolicy = SpeculativeCostPolicy.loadConfigured(
                path: lookup.draftCostsPath,
                margin: lookup.draftPolicyMargin
            )
        }
        if let archive = lookup.wscArchive,
           WSCSpeculativeDrafter.supports(cache, routesExperts: modelRoutesExperts),
           WSCSpeculativeDrafter.canSampleTarget(sampling: decoding.sampling, sampler: decoding.sampler) {
            self.wscDrafter = WSCSpeculativeDrafter(
                archive: archive,
                sampling: decoding.sampling,
                warmsTier1OnCommit: lookup.warmsWSCTier1OnCommit)
        } else {
            self.wscDrafter = nil
        }
        let start = Date()
        try prepare(input: prompt.input, prefill: decoding.prefill, scratch: decoding.prefillScratch)
        promptPrefillTime = Date().timeIntervalSince(start)
    }

    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        rounds == 0 && forcedTokensCount == 0 ? nil : SpeculativeDecodingTelemetry(
            roundCount: rounds, draftTokenCount: drafted, acceptedDraftTokenCount: accepted,
            targetModelCallCount: verifyCalls, draftModelCallCount: 0,
            targetVerifiedTokenCount: verified, emittedTokenCount: tokenCount)
    }

    mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if pendingIndex == pending.count {
            autoreleasepool { advance() }
        }
        if tokenCount % 256 == 0 { Memory.clearCache() }
        tokenCount += 1
        pendingIndex += 1
        return pending[pendingIndex - 1]
    }
}

extension PromptLookupTokenIterator {
    mutating func prepare(
        input: LMInput,
        prefill: PrefillParameters,
        scratch: PrefillAttentionScratch? = nil
    ) throws {
        processor?.prompt(input.text.tokens)
        DecodeHookPipeline.prefetchPrompt(&processor, promptTokens: input.text.tokens)
        let probe = activeDecodeProbe
        let logits: MLXArray
        var prepareState = state
        let prepared = try withBasaltForwardProbe(probe) {
            try Gemma4LastRowPrefillHead.withScopedHead(
                model: model, cacheCount: cache.count, prefill: prefill, probe: probe
            ) {
                if let scratch {
                    return try scratch.prepare(
                        model: model, input: input, cache: cache, state: &prepareState, prefill: prefill)
                }
                return try model.prepare(input, cache: cache, state: prepareState, prefill: prefill)
            }
        }
        state = prepareState
        switch prepared {
        case .tokens(let rest):
            let output = forward(rest)
            logits = output.logits
            prefill.progress?(input.text.tokens.size, input.text.tokens.size)
        case .logits(let output):
            state = output.state
            logits = output.logits
            quantizeCache()
        }
        let last = logits[0..., -1, 0...]
        if recyclesTokens {
            recycling = TokenRecyclingTable(vocabularySize: last.dim(-1))
        }
        wscDrafter?.setVocabularySize(last.dim(-1))
        let needed = maxTokens ?? Int.max
        let forced = takeForcedTokens(limit: needed)
        if !forced.isEmpty {
            acceptForced(forced, feeding: forced, limit: needed)
            return
        }
        let token = sample(last).item(Int.self)
        if recyclesTokens {
            recycle(after: [history[history.count - 1]], successors: [argMax(last, axis: -1).item(Int.self)])
        }
        acceptOne(token)
    }

    mutating func acceptForced(_ forced: [Int], feeding fed: [Int], limit: Int) {
        forcedTokensCount += forced.count
        for id in forced {
            didSampleForced(id)
        }
        if forced.count >= limit {
            accept(forced)
            return
        }
        verifyCalls += 1
        verified += fed.count
        DecodeHookPipeline.prefetchTokens(&processor, tokens: fed)
        let logits = forward(LMInput.Text(tokens: MLXArray(fed.map(Int32.init))))
            .logits[0, 0..., 0...]
        let nextToken = sample(logits[fed.count - 1 ..< fed.count]).item(Int.self)
        if recyclesTokens {
            recycle(after: fed, successors: argMax(logits, axis: -1).asArray(Int.self))
        }
        accept(forced + [nextToken])
    }

    mutating func confirm(_ step: DecodedStep) -> Int {
        let token = step.token.item(Int.self)
        if let successor = step.successor {
            recycle(after: [history[history.count - 1]], successors: [successor.item(Int.self)])
        }
        return token
    }

    mutating func forward(_ input: LMInput.Text, through round: [KVCache]? = nil) -> LMOutput {
        let layers = round ?? cache
        let probe = activeDecodeProbe
        let output = withPreparedCache(layers, lengths: input.sequenceLengths) {
            withBasaltForwardProbe(probe) {
                model(input.batchedForForward, cache: layers, state: state)
            }
        }
        state = output.state
        if round == nil { quantizeCache() }
        return output
    }

    mutating func accept(_ tokens: [Int]) {
        history += tokens
        appendSuffixIndex(tokens)
        pending = tokens
        pendingIndex = 0
        warmWSCTier1IfNeeded()
    }

    mutating func acceptOne(_ token: Int) {
        history.append(token)
        appendSuffixIndex([token])
        pending.removeAll(keepingCapacity: true)
        pending.append(token)
        pendingIndex = 0
        warmWSCTier1IfNeeded()
    }

    private mutating func appendSuffixIndex(_ tokens: [Int]) {
        guard !tokens.isEmpty else { return }
        if history.count > suffixIndexCapacity {
            suffixIndexCapacity = Swift.max(suffixIndexCapacity * 2, history.count * 2)
            suffixIndex = TrigramSuffixIndex(minMatch: minNGram, maxMatch: Self.ngramSizes.first ?? 5, capacityTokens: suffixIndexCapacity)
            suffixIndex.append(history)
            return
        }
        suffixIndex.append(tokens)
    }
}

extension PromptLookupTokenIterator {
    mutating func advance() {
        let remaining = maxTokens.map { $0 - tokenCount } ?? Int.max
        guard remaining > 0, !history.isEmpty else { return }

        let forced = takeForcedTokens(limit: remaining)
        if forced.isEmpty {
            decode(remaining: remaining)
        } else {
            acceptForced(forced, feeding: [history[history.count - 1]] + forced, limit: remaining)
        }
    }

    mutating func lookupDraft(remaining: Int) -> [Int] {
        guard speculativeLookup && backoffs.lookup.allowsDraft else { return [] }
        let limit = replaysRejections && backoffs.lookup.probing ? Self.replayedProbeLimit : backoffs.lookup.effectiveLimit(lookupOptions.draftConditions ?? .live)
        let cap = Swift.min(limit, remaining - 1, draftRoom)
        let raw = Self.draftIndexed(history: history, index: &suffixIndex, limit: cap, minNGram: minNGram)
        guard !raw.isEmpty, backoffs.costPolicy != nil else { return raw }
        let keep = backoffs.adaptiveLookupLimit(contextPosition: history.count, availableLookup: raw.count, matchLength: raw.count, fallback: raw.count)
        return Array(raw.prefix(keep))
    }

    static func draftIndexed(history: [Int], index: inout TrigramSuffixIndex, limit: Int, minNGram: Int = 3) -> [Int] {
        guard limit > 0, history.count > Swift.max(3, minNGram) else { return [] }
        let candidate = index.propose(maxCount: limit)
        if candidate.isEmpty {
            return (minNGram <= 3 || index.lastMatchLength == 0) ? [] : draft(after: history, limit: limit, minNGram: minNGram)
        }
        if candidate.count == limit, index.lastMatchLength >= (ngramSizes.first ?? 5) {
            return candidate.map(Int.init)
        }
        return draft(after: history, limit: limit, minNGram: minNGram)
    }

    mutating func decode(remaining: Int) {
        let recycles = recyclesTokens && backoffs.recycling.allowsDraft
        let promptDraft = lookupDraft(remaining: remaining)
        if !promptDraft.isEmpty {
            if let step = inFlight, shouldKeepInFlight(for: promptDraft) {
                emit(step, lookingAhead: remaining > 1)
                return
            }
            consumeDraft(
                WSCDraftPlan(tokens: promptDraft, tier: .promptLookup, wscSteps: [], tier1Queries: 0),
                remaining: remaining
            )
            return
        }
        let dkeEmitting = DecodeHookPipeline.isDKEEmitting(processor)
        if let wscPlan = wscDraft(remaining: remaining, dkeEmitting: dkeEmitting) {
            consumeDraft(wscPlan, remaining: remaining)
            return
        }
        if let step = inFlight {
            if recycles && remaining > 1 && recycling.predicts(after: history[history.count - 1])
                && !recycling.chain(from: step.token.item(Int.self), limit: 1).isEmpty {
                inFlight = nil
                acceptOne(confirm(step))
            } else {
                emit(step, lookingAhead: remaining > 1)
            }
            return
        }
        recycleOrStep(recycles: recycles, remaining: remaining)
    }

    mutating func consumeDraft(_ plan: WSCDraftPlan, remaining: Int) {
        guard let step = inFlight else {
            speculate(plan)
            return
        }
        inFlight = nil
        let confirmed = confirm(step)
        if confirmed != plan.tokens[0] {
            backoffs.recordMismatch(tier: plan.tier)
            if remaining > 1 && canLookAhead() {
                launchLookAhead(after: step)
            }
        }
        acceptOne(confirmed)
    }

    mutating func recycleOrStep(recycles: Bool, remaining: Int) {
        let recycled = recycles
            ? recycling.chain(from: history[history.count - 1], limit: Swift.min(Self.recycledDraftLimit, remaining - 1, draftRoom))
            : []
        if recycled.isEmpty {
            DecodeHookPipeline.prefetchSingle(&processor, token: history[history.count - 1])
            emit(step(MLXArray([Int32(history[history.count - 1])])), lookingAhead: remaining > 1)
        } else {
            speculate(WSCDraftPlan(tokens: recycled, tier: .recycling, wscSteps: [], tier1Queries: 0))
        }
    }

    mutating func emit(_ current: DecodedStep, lookingAhead: Bool) {
        if lookingAhead && canLookAhead() {
            launchLookAhead(after: current)
        } else {
            inFlight = nil
        }
        backoffs.tick()
        acceptOne(confirm(current))
    }
}

struct RecurrentCheckpoint {
    let layer: ArraysCache
    let slots: [MLXArray?]
    let offset: Int

    init(_ layer: ArraysCache) {
        self.layer = layer
        let count = layer.metaState.first.flatMap(Int.init) ?? layer.state.count
        self.slots = (0 ..< count).map { layer[$0] }
        self.offset = layer.offset
    }

    func restore() {
        for (index, value) in slots.enumerated() {
            layer[index] = value
        }
        layer.offset = offset
    }
}

extension PromptLookupTokenIterator {
    mutating func speculate(_ plan: WSCDraftPlan) {
        let roundStart = ContinuousClock.now
        let draft = plan.tokens
        let roundAdapter = stagesRounds ? BasaltCacheRoundAdapter(cache, maximumPositions: draft.count + 1) : nil
        if stagesRounds && roundAdapter == nil { emitFallbackStep(); return }
        let usesNativeRewind = nativeRewindLimit > 0
        if usesNativeRewind && !beginNativeRewindIfSupported(draftCount: draft.count) {
            emitFallbackStep()
            return
        }
        defer {
            if usesNativeRewind { disarmNativeRewind() }
        }
        let fed = DecodeHookPipeline.prefetchDraft(&processor, last: history[history.count - 1], draft: draft)
        let savedState = state
        let recurrentCheckpoints = (roundAdapter == nil && !usesNativeRewind)
            ? cache.compactMap { $0 as? ArraysCache }.map(RecurrentCheckpoint.init)
            : []
        let logits = forward(LMInput.Text(tokens: MLXArray(fed.map(Int32.init))), through: roundAdapter?.caches)
            .logits[0, 0..., 0...]

        let emitted: [Int]
        if processor == nil, sampler is ArgMaxSampler {
            let tokens = sampler.sample(logits: logits).asArray(Int.self)
            var matched: [Int] = []
            for (index, token) in tokens.enumerated() {
                matched.append(token)
                if index == draft.count || token != draft[index] { break }
            }
            if recyclesTokens { recycle(after: fed, successors: tokens) }
            emitted = matched
        } else {
            emitted = verifySequentialSpeculative(logits: logits, plan: plan)
        }

        let acceptedDrafts = emitted.count - 1
        let matchedDrafts = queuedForced.isEmpty ? acceptedDrafts : acceptedDrafts + 1
        let replays = !recurrentCheckpoints.isEmpty && acceptedDrafts < draft.count
        if acceptedDrafts < draft.count { state = savedState }
        commitSpeculatedCache(
            roundAdapter: roundAdapter, checkpoints: recurrentCheckpoints,
            fed: fed, emitted: emitted, draftCount: draft.count)
        let elapsed = roundStart.duration(to: .now)
        let roundMs = Swift.max(1e-6, Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) * 1e-15)
        lastRoundMs = roundMs
        recordSpeculatedRound(
            plan: plan, fedCount: fed.count, emitted: emitted, matchedDrafts: matchedDrafts,
            replayed: replays, roundMs: roundMs)
    }

    mutating func commitSpeculatedCache(
        roundAdapter: BasaltCacheRoundAdapter?,
        checkpoints: [RecurrentCheckpoint],
        fed: [Int],
        emitted: [Int],
        draftCount: Int
    ) {
        let acceptedDrafts = emitted.count - 1
        let replays = !checkpoints.isEmpty && acceptedDrafts < draftCount
        if let roundAdapter {
            roundAdapter.commit(retaining: acceptedDrafts + 1)
        } else if checkpoints.isEmpty {
            trimPromptCache(cache, numTokens: draftCount - acceptedDrafts)
        } else if replays {
            for layer in cache where layer.isTrimmable { layer.trim(fed.count) }
            for entry in checkpoints {
                entry.restore()
            }
            let remaining = maxTokens.map { $0 - tokenCount } ?? Int.max
            let fusesNext = !grammarJumpForward && queuedForced.isEmpty && emitted.count < remaining && !DecodeHookPipeline.hasHooks(processor)
            let replayed = Array(fed[...acceptedDrafts]) + (fusesNext ? [emitted[emitted.count - 1]] : [])
            DecodeHookPipeline.prepareSpeculativeReplay(&processor)
            let logits = forward(LMInput.Text(tokens: MLXArray(replayed.map(Int32.init)))).logits[0..., -1, 0...]
            if fusesNext {
                let next = DecodedStep(token: sample(logits), successor: recyclesTokens ? argMax(logits, axis: -1) : nil)
                scheduleAsyncEval(for: next)
                inFlight = next
            }
            (replayRounds, verifyCalls) = (replayRounds + 1, verifyCalls + 1)
        }
        DecodeHookPipeline.endSpeculativeRound(&processor)
    }
}

extension PromptLookupTokenIterator {
    mutating func sample(_ logits: MLXArray) -> MLXArray {
        let processed = processor?.process(logits: logits) ?? logits
        let token = sampler.sample(logits: processed)
        processor?.didSample(token: token)
        return token
    }

    mutating func recycle(after fed: [Int], successors: [Int]) {
        for (token, successor) in zip(fed, successors) { recycling.record(token, successor: successor) }
    }

    fileprivate mutating func recordSpeculatedRound(
        plan: WSCDraftPlan, fedCount: Int, emitted: [Int], matchedDrafts: Int, replayed: Bool, roundMs: Double
    ) {
        let draftCount = plan.tokens.count
        let acceptedDrafts = emitted.count - 1
        switch plan.tier {
        case .recycling:
            recycledRounds += 1
            recycledDraftTokens += draftCount
            acceptedRecycledDrafts += acceptedDrafts
        case .bwstTier1:
            wscRounds += 1
            wscDraftTokens += draftCount
            acceptedWSCDrafts += acceptedDrafts
            wscTier1Queries += plan.tier1Queries
        case .promptLookup:
            break
        }
        backoffs.recordRound(tier: plan.tier, acceptedDrafts: matchedDrafts, draftCount: draftCount, replayed: replayed)
        if backoffs.costPolicy != nil {
            backoffs.recordCostObservation(
                lookup: plan.tier == .promptLookup, contextPosition: history.count,
                drafted: draftCount, accepted: acceptedDrafts, matchLength: draftCount, roundMs: roundMs
            )
        }
        ConfidenceProbeRecorder.recordDraftRound(through: processor, accepted: matchedDrafts, drafted: draftCount)
        rounds += 1
        drafted += draftCount
        accepted += acceptedDrafts
        verifyCalls += 1
        verified += fedCount
        accept(emitted)
    }

    static func supports(_ cache: [KVCache], routesExperts: Bool) -> Bool {
        !cache.contains(where: { $0 is PagedKVCache })
            && (PromptCache(cache).isSharable || stagesRounds(cache) || ((isReplayableHybrid(cache) || supportsNativeRewind(cache)) && !routesExperts))
    }

    static func stagesRounds(_ cache: [KVCache]) -> Bool {
        guard cache.contains(where: { $0 is RotatingKVCache }), !cache.contains(where: { $0 is FastWeightLayerCache }) else { return false }
        return BasaltCacheRoundAdapter.canStageRounds(cache, maximumPositions: draftLimit + 1)
    }

    static func isReplayableHybrid(_ cache: [KVCache]) -> Bool {
        cache.contains { $0 is ArraysCache }
            && cache.allSatisfy { $0 is ArraysCache || $0.holdsWholeContext }
    }

    fileprivate mutating func quantizeCache() {
        guard let kv = lookupOptions.kvQuantization else { return }
        maybeQuantizeKVCache(
            cache: &cache, kvBits: kv.kvBits, kvGroupSize: kv.kvGroupSize, quantizedKVStart: kv.quantizedKVStart, kvScheme: kv.kvScheme)
    }

    var draftRoom: Int {
        var cap = lookupOptions.maxDraftTokens ?? .max
        if let nativeCap = nativeRewindDraftCap {
            cap = Swift.min(cap, nativeCap)
        }
        guard let start = lookupOptions.kvQuantization?.quantizedKVStart, history.count <= start + 1 else { return cap }
        return Swift.min(cap, Swift.max(0, start - history.count))
    }
}

extension PromptLookupTokenIterator {
    var activeDecodeProbe: (any ForwardProbe)? { DecodeHookPipeline.makeProbe(base: forwardProbe, processor: processor) }

    mutating func takeForcedTokens(limit: Int) -> [Int] {
        guard limit > 0 else { return [] }
        if !queuedForced.isEmpty {
            defer { queuedForced.removeAll(keepingCapacity: true) }
            return Array(queuedForced.prefix(limit))
        }
        if var chain = processor as? LogitProcessorChain {
            let tokens = chain.takeForcedTokens(limit: limit, grammarJumpForward: grammarJumpForward)
            processor = chain
            return tokens
        }
        if var anchored = processor as? PromptAnchoredProcessor {
            let tokens = anchored.takeForcedTokens(limit: limit, grammarJumpForward: grammarJumpForward)
            processor = anchored
            return tokens
        }
        guard var source = processor as? ForcedTokenSource,
              grammarJumpForward || source is DKELogitHook
        else {
            return []
        }
        let tokens = source.takeForcedTokens(limit: limit)
        processor = source
        return tokens
    }

    mutating func didSampleForced(_ token: Int) {
        let arr = MLXArray([Int32(token)])
        if var source = processor as? ForcedTokenSource {
            source.didSampleForced(arr)
            processor = source
        } else {
            processor?.didSample(token: arr)
        }
    }

    mutating func emitFallbackStep() {
        let remaining = maxTokens.map { $0 - tokenCount } ?? Int.max
        DecodeHookPipeline.prefetchSingle(&processor, token: history[history.count - 1])
        emit(step(MLXArray([Int32(history[history.count - 1])])), lookingAhead: remaining > 1)
    }
}
