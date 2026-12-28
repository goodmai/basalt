import BasaltCore
import MLXLMCommon

enum Qwen4TailScheduleKind: Sendable, Equatable {
    case balanced
    case fixedStep
}

protocol Qwen4TailObservable: LanguageModel {
    var tailScheduleKind: Qwen4TailScheduleKind { get }
    var supportsTailCapture: Bool { get }
    func prepareObservedTail(
        _ input: LMInput,
        cache: [any KVCache],
        prefill: PrefillParameters,
        didChunk: (Int) -> Void
    ) throws -> PrepareResult
}

struct Qwen4TailCheckpoint {
    let namespace: String
    let epoch: ModelEpoch
    let tokens: [Int]
    let cache: PromptCache
    let bytes: ByteCount

    static func matchesSchedule(
        offset: Int,
        stride: Int?,
        first: Int,
        prefill: PrefillParameters,
        hasPacer: Bool = false,
        schedule: Qwen4TailScheduleKind = .balanced
    ) -> Bool {
        guard !hasPacer, prefill.stepSize == nil, prefill.chunking == .balanced,
              let stride, stride > 0,
              offset > 0, offset < first, offset.isMultiple(of: stride),
              first - 1 - offset <= stride
        else { return false }
        return switch schedule {
        case .balanced: prefill.chunkLength(forChunking: first - 1) == stride
        case .fixedStep: prefill.resolvedStepSize() == stride
        }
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
        guard self.namespace == namespace, self.epoch == epoch, prompt.starts(with: tokens),
              matchesSchedule(first: first, prefill: prefill, hasPacer: hasPacer)
        else { return nil }
        let copy = PromptCache(cache.layers.map { $0.copy() })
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

    mutating func storeTail(_ cache: PromptCache, tokens: [Int], namespace: String, epoch: ModelEpoch) {
        let count = cache.tokenCount
        guard tailEvictFirst, cache.tailStride != nil, count > 0, count < tokens.count,
              cache.isSnapshot(of: count),
              storedPrefix(of: tokens, in: namespace) == tokens.count else { return }
        let bytes = cache.byteCount
        let existingTail = qwenTail?.bytes ?? 0
        let available = min(
            byteBudget.remaining(after: byteCount - existingTail + sharedA.byteCount),
            (snapshotByteBudget ?? byteBudget).remaining(after: snapshotByteCount - existingTail)
        )
        guard bytes > 0, bytes <= available else { return }
        qwenTail = Qwen4TailCheckpoint(namespace: namespace, epoch: epoch,
            tokens: Array(tokens.prefix(count)), cache: cache, bytes: bytes)
    }
}

extension CachedPrompt {
    var hasNoExistingReuse: Bool {
        reuse == nil && blend == nil && sharedAHit == nil && sharedACapture == nil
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
        let first = min(cuts.min() ?? boundary, boundary)
        guard Qwen4TailCheckpoint.matchesSchedule(
            offset: offset,
            stride: candidate.tailStride,
            first: first,
            prefill: prefill,
            schedule: candidate.tailSchedule
        ), candidate.isSnapshot(of: offset) else { return false }
        reuse = (candidate, offset)
        return true
    }
}

extension Qwen4TailObservable {
    func prepareTail(
        _ input: LMInput, cache: PromptCache, prefill: PrefillParameters,
        budget: ByteCount, anchors: inout [PromptCache]
    ) throws -> PrepareResult {
        guard supportsTailCapture else {
            return try prepare(input, cache: cache.layers, state: nil, prefill: prefill)
        }
        let total = input.text.tokens.dim(-1) - 1
        let stride: Int = switch tailScheduleKind {
        case .balanced: prefill.chunkLength(forChunking: total) ?? 0
        case .fixedStep: prefill.resolvedStepSize()
        }
        var previous = 0
        return try prepareObservedTail(input, cache: cache.layers, prefill: prefill) { end in
            guard stride > 0, end - previous == stride else { return }
            previous = end
            guard PromptCacheTailPlanner.nearTailBoundary(totalTokens: total, doneTokens: end, chunkSize: stride) != nil,
                  cache.layers.allSatisfy({ $0 is Qwen4GDNCache || $0 is Qwen4QSACache }),
                  cache.isSnapshot(of: end), cache.byteCount <= budget else { return }
            let saved = cache.snapshot(at: end, state: nil)
            saved.tailStride = stride
            saved.tailSchedule = tailScheduleKind
            anchors.append(saved)
        }
    }
}

extension Qwen4MoeVLModel: Qwen4TailObservable {
    var tailScheduleKind: Qwen4TailScheduleKind { .balanced }
    var supportsTailCapture: Bool { !kvaConfig.enabled }

    func prepareObservedTail(
        _ input: LMInput, cache: [any KVCache], prefill: PrefillParameters, didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        try prepareObserved(input, cache: cache, prefill: prefill, didChunk: didChunk)
    }
}

extension Qwen4ExpModel: Qwen4TailObservable {
    var tailScheduleKind: Qwen4TailScheduleKind { .fixedStep }
    var supportsTailCapture: Bool {
        !kvaConfig.enabled && (model.loopBridge.map { $0.config.numPasses <= 1 } ?? true)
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
    private func canPlanTail(
        guardState: GenerationGuard,
        prompt: PromptInput,
        plan: GenerationPlan,
        options: LaunchOptions
    ) -> Bool {
        guard guardState.epoch == modelEpoch, self.container === guardState.container,
              !modelModified, modelFacts.cacheFence == guardState.expectedFence
        else { return false }
        guard configuration.promptCacheTail, !configuration.cacheMessageBoundary,
              leases.count == 1, plan.findsAnchors, !plan.drafts, effectiveSearchAnchorLimit() > 0
        else { return false }
        return prompt.media.end == 0 && prompt.renderedCount == prompt.tokens.count && options.supportsTailCheckpoint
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
            let budget = promptCaches.tailRoom / 2
            if budget > 0, observedSnapshotBytes == 0 || observedSnapshotBytes <= budget {
                cached.tailBudget = budget
            }
        } else if cached.cuts.count == 1 {
            let first = min(cached.cuts.min() ?? cached.boundary, cached.boundary)
            let activePacer = options.pacer?.directive().prefillStepSize != nil
            cached.tailCandidate = promptCaches.qwenTail?.candidate(
                for: prompt.tokens,
                namespace: namespace,
                epoch: guardState.epoch,
                first: first,
                prefill: options.params.prefill,
                hasPacer: activePacer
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
