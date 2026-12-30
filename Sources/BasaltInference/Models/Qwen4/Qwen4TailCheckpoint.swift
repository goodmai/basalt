import BasaltCore
import MLXLMCommon

typealias Qwen4TailScheduleKind = PrefillTailStrideKind
typealias Qwen4TailObservable = PrefillTailObservable

struct Qwen4TailCheckpoint {
    let identity: PrefillTailSlotIdentity
    let tokens: [Int]
    let cache: PromptCache
    let bytes: ByteCount

    var namespace: String { identity.namespace }
    var epoch: ModelEpoch { ModelEpoch(identity.epoch) }
    var cacheFence: Int { identity.cacheFence }
    var family: PrefillTailModelFamily { identity.family }

    init(
        identity: PrefillTailSlotIdentity,
        tokens: [Int],
        cache: PromptCache,
        bytes: ByteCount
    ) {
        self.identity = identity
        self.tokens = tokens
        self.cache = cache
        self.bytes = bytes
    }

    init(
        namespace: String,
        epoch: ModelEpoch,
        tokens: [Int],
        cache: PromptCache,
        bytes: ByteCount
    ) {
        self.identity = PrefillTailSlotIdentity(
            namespace: namespace,
            epoch: epoch.rawValue,
            cacheFence: 0,
            family: .qwen4Hybrid,
            strideKind: cache.tailSchedule
        )
        self.tokens = tokens
        self.cache = cache
        self.bytes = bytes
    }

    static func matchesSchedule(
        offset: Int,
        stride: Int?,
        first: Int,
        prefill: PrefillParameters,
        hasPacer: Bool = false,
        schedule: Qwen4TailScheduleKind = .balanced
    ) -> Bool {
        HybridTailCheckpointAdapter.matchesSchedule(
            offset: offset,
            stride: stride,
            first: first,
            prefill: prefill,
            hasPacer: hasPacer,
            schedule: schedule
        )
    }

    func matchesSchedule(first: Int, prefill: PrefillParameters, hasPacer: Bool = false) -> Bool {
        Self.matchesSchedule(
            offset: cache.tokenCount,
            stride: cache.tailStride,
            first: first,
            prefill: prefill,
            hasPacer: hasPacer,
            schedule: cache.tailSchedule
        )
    }

    func candidate(
        for prompt: [Int],
        namespace: String,
        epoch: ModelEpoch,
        first: Int,
        prefill: PrefillParameters = PrefillParameters(),
        hasPacer: Bool = false
    ) -> PromptCache? {
        candidate(
            for: prompt,
            request: HybridTailLookup(
                namespace: namespace,
                epoch: epoch,
                cacheFence: 0,
                family: nil,
                prefill: prefill,
                hasPacer: hasPacer
            ),
            first: first
        )
    }

    func candidate(
        for prompt: [Int],
        request: HybridTailLookup,
        first: Int
    ) -> PromptCache? {
        guard self.namespace == request.namespace,
              self.epoch == request.epoch,
              self.cacheFence == request.cacheFence,
              request.family.map({ $0 == self.family }) ?? true,
              self.bytes > .zero,
              self.tokens.count == cache.tokenCount,
              prompt.starts(with: tokens),
              matchesSchedule(first: first, prefill: request.prefill, hasPacer: request.hasPacer)
        else { return nil }
        let copy = PromptCache(cache.layers.map { $0.copy() })
        copy.state = cache.state
        copy.tailStride = cache.tailStride
        copy.tailSchedule = cache.tailSchedule
        return copy
    }
}

extension PromptCacheTree {
    var tailRoom: ByteCount {
        min(
            byteBudget.remaining(after: byteCount + sharedA.byteCount),
            (snapshotByteBudget ?? byteBudget).remaining(after: snapshotByteCount)
        )
    }

    func exceedsSnapshotBudget(by incoming: ByteCount) -> Bool {
        incoming > 0 && (snapshotByteBudget.map { snapshotByteCount + incoming > $0 } ?? false)
    }

    mutating func storeTail(
        _ cache: PromptCache,
        tokens: [Int],
        namespace: String,
        epoch: ModelEpoch
    ) {
        let identity = PrefillTailSlotIdentity(
            namespace: namespace,
            epoch: epoch.rawValue,
            cacheFence: 0,
            family: .qwen4Hybrid,
            strideKind: cache.tailSchedule
        )
        storeTail(cache, tokens: tokens, identity: identity)
    }

    mutating func storeTail(
        _ cache: PromptCache,
        tokens: [Int],
        identity: PrefillTailSlotIdentity
    ) {
        let count = cache.tokenCount
        guard tailEvictFirst, let stride = cache.tailStride, count > 0, count < tokens.count,
              cache.isSnapshot(of: count),
              storedPrefix(of: tokens, in: identity.namespace) == tokens.count
        else { return }
        let bytes = cache.byteCount
        guard bytes > .zero else { return }
        let prefixTokens = Array(tokens.prefix(count))
        let metadata = PrefillTailSlotMetadata(
            identity: identity,
            tokens: prefixTokens,
            offset: count,
            stride: stride,
            bytes: Int(clamping: bytes.rawValue)
        )
        guard HybridTailCheckpointAdapter.shouldStore(metadata, in: self) else { return }
        qwenTail = Qwen4TailCheckpoint(
            identity: identity,
            tokens: prefixTokens,
            cache: cache,
            bytes: bytes
        )
    }
}

extension CachedPrompt {
    var hasNoExistingReuse: Bool {
        reuse == nil && blend == nil && sharedAHit == nil && sharedACapture == nil
    }

    func tailReplayEnd(for snapshot: PromptCache) -> Int {
        let first = min(cuts.min() ?? boundary, boundary)
        guard cuts.count == 1, first > snapshot.tokenCount, snapshot.tailSchedule == .balanced,
              snapshot.layers.contains(where: { $0 is NemotronMambaCache })
        else { return first }
        return boundary
    }

    @discardableResult
    mutating func resolveTail(prefill: PrefillParameters, enabled: @autoclosure () -> Bool) -> Bool {
        guard tailCandidate != nil || tailBudget > 0 else { return false }
        defer { tailCandidate = nil }
        guard enabled(), prefill.stepSize == nil, prefill.chunking == .balanced else {
            tailBudget = 0
            return false
        }
        guard let candidate = tailCandidate else { return false }
        let offset = candidate.tokenCount
        let first = tailReplayEnd(for: candidate)
        guard Qwen4TailCheckpoint.matchesSchedule(
            offset: offset,
            stride: candidate.tailStride,
            first: first,
            prefill: prefill,
            schedule: candidate.tailSchedule
        ), candidate.isSnapshot(of: offset) else { return false }
        if let cut = cuts.first, cut < first { cuts.removeAll() }
        reuse = (candidate, offset)
        return true
    }
}

extension Qwen4MoeVLModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .qwen4Hybrid }
    var tailScheduleKind: PrefillTailStrideKind { .balanced }
    var supportsTailCapture: Bool { !kvaConfig.enabled }

    func admitsTailLayer(_ layer: any KVCache) -> Bool {
        layer is Qwen4GDNCache || layer is Qwen4QSACache
    }

    func prepareObservedTail(
        _ input: LMInput, cache: [any KVCache], prefill: PrefillParameters, didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        try prepareObserved(input, cache: cache, prefill: prefill, didChunk: didChunk)
    }
}

extension Qwen4ExpModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .qwen4Hybrid }
    var tailScheduleKind: PrefillTailStrideKind { .fixedStep }
    var supportsTailCapture: Bool {
        !kvaConfig.enabled && (model.loopBridge.map { $0.config.numPasses <= 1 } ?? true)
    }

    func admitsTailLayer(_ layer: any KVCache) -> Bool {
        layer is Qwen4GDNCache || layer is Qwen4QSACache
    }

    func prepareObservedTail(
        _ input: LMInput, cache: [any KVCache], prefill: PrefillParameters, didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        try Qwen4Model.withPrefillGDNMode(cache) {
            if let kvaResult = try runKVAPrefillIfEligible(input: input, cache: cache, state: nil, prefill: prefill) {
                return kvaResult
            }
            return try runPrefillPrepare(input: input, cache: cache, state: nil, prefill: prefill, didChunk: didChunk)
        }
    }

    func prepareResumedFixedTail(
        _ input: LMInput, cache: [any KVCache], prefill: PrefillParameters
    ) throws -> PrepareResult {
        try Qwen4Model.withPrefillGDNMode(cache) {
            if let kvaResult = try runKVAPrefillIfEligible(input: input, cache: cache, state: nil, prefill: prefill) {
                return kvaResult
            }
            return try runPrefillPrepare(input: input, cache: cache, state: nil, prefill: prefill, preserveTrailingSplit: true)
        }
    }
}

extension MLXInferenceEngine {
    func tailIdentity(
        namespace: String,
        epoch: ModelEpoch,
        strideKind: PrefillTailStrideKind
    ) -> PrefillTailSlotIdentity {
        PrefillTailSlotIdentity(
            namespace: namespace,
            epoch: epoch.rawValue,
            cacheFence: modelFacts.cacheFence,
            family: modelFacts.tailFamily ?? .qwen4Hybrid,
            strideKind: strideKind
        )
    }

    private func canPlanTail(
        guardState: GenerationGuard,
        prompt: PromptInput,
        plan: GenerationPlan,
        options: LaunchOptions
    ) -> Bool {
        guard guardState.epoch == modelEpoch, self.container === guardState.container,
              !modelModified, modelFacts.cacheFence == guardState.expectedFence
        else { return false }
        let eligibleFamily = plan.findsAnchors || modelFacts.tailFamily != nil
        guard configuration.promptCacheTail, !configuration.cacheMessageBoundary,
              leases.count == 1, eligibleFamily, !plan.drafts, !plan.usesClassicCoDesignRuntime,
              options.latentReasoning?.enabled != true, effectiveSearchAnchorLimit() > 0
        else { return false }
        return !prompt.carriesMoreThanTokens && prompt.media.end == 0
            && prompt.renderedCount == prompt.tokens.count && options.supportsTailCheckpoint
    }

    func planTail(
        _ cached: inout CachedPrompt,
        guardState: GenerationGuard,
        namespace: String?,
        prompt: PromptInput,
        plan: GenerationPlan,
        options: LaunchOptions
    ) {
        guard let namespace, cached.hasNoExistingReuse,
              canPlanTail(guardState: guardState, prompt: prompt, plan: plan, options: options)
        else { return }
        if cached.cuts.isEmpty {
            let budget = HybridTailCheckpointAdapter.coldStartBudget(
                tree: promptCaches, observedSnapshotBytes: observedSnapshotBytes
            )
            if budget > .zero {
                cached.tailBudget = budget
            }
        } else if cached.cuts.count == 1, let checkpoint = promptCaches.qwenTail {
            let first = cached.tailReplayEnd(for: checkpoint.cache)
            let activePacer = options.pacer?.directive().prefillStepSize != nil
            let lookup = HybridTailLookup(
                namespace: namespace,
                epoch: guardState.epoch,
                cacheFence: guardState.expectedFence,
                family: modelFacts.tailFamily,
                prefill: options.params.prefill,
                hasPacer: activePacer
            )
            cached.tailCandidate = checkpoint.candidate(
                for: prompt.tokens,
                request: lookup,
                first: first
            )
        }
    }
}

extension LaunchOptions {
    var supportsTailCheckpoint: Bool {
        keepsCache && loopRequest == nil && batch == nil && !lookup.requested && !mtp && ringShards == nil &&
            kvPrecision == nil && params.kvBits == nil && params.kvScheme == nil && params.maxKVSize == nil &&
            tools == nil && patchResiduals.isEmpty && servedAdapterWeights == nil && !prefillHeadAlias
    }
}
