import Foundation
import MLX
import MLXLLM
import MLXVLM
import MLXLMCommon
import MLXHuggingFace
import MLXGuidedGeneration
import Tokenizers
import Hub
import Jinja
import BasaltCore
import BasaltWSC

extension Duration {
    var inSeconds: Double {
        Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}

public actor MLXInferenceEngine: InferenceEngine {

    private(set) var state = EngineState.unloaded(0)
    let logger = BasaltLogger(module: "MLXInferenceEngine")

    let configuration: EngineConfiguration
    var wiredTicket: WiredMemoryTicket?

    var promptCaches: PromptCacheTree
    private(set) var leases: [Int: PromptCacheLeaseSlot] = [:]
    private(set) var launches: [Int: GenerationLaunch] = [:]
    var caleSwapSequence: UInt64 = 0
    var pendingTailMisses: Set<Int> = []
    var faults = FaultPlan()
    var experiments = (epoch: ModelEpoch(0), registry: OverlayRegistry())
    private var leaseCount = 0
    private(set) var mtpPrefixes: [(namespace: String, tokens: [Int], prefix: MTPPrefix)] = []
    var promptCacheFullBudget: ByteCount
    var appliedMemoryDirective = MemoryDirective.relaxed
    var coordinatorDirective = MemoryDirective.relaxed
    var appliedCacheLimit: Int?
    var observedSnapshotBytes = ByteCount.zero
    var headroomProbe: (@Sendable () -> (workingSet: ByteCount, activeMemory: ByteCount))?
    private(set) var prefillPacer: PrefillPacer?
    private var kvBudget: ByteCount?
    var templateSuffixes: [String: Int] = [:]
    var grammarVocabulary: Result<GrammarVocabulary, ConstraintUnavailable>?
    var sequenceBreakers: (strings: [String], ids: Set<Int>)?
    var grammarPool = GrammarPool()
    private(set) var cacheBlend: CacheBlendStore?
    public var kvMemoryBudget: ByteCount? { kvBudget }
    var promptCacheDisk: PromptCacheDiskStore?
    let telemetry: TelemetryTracker?
    var batchDecoder: BatchedDecoder?
    var recurrentBaselineNorms: [Int: Double] = [:]
    var loadedWeightBytes: (active: UInt64, drafter: UInt64) = (0, 0)
    var expertProfiles: (keeper: ExpertProfileKeeper?, saved: Bool) = (nil, false)
    var wscRuntime: (config: WSCFusionConfig?, archive: (any WSCArchiveLookup)?) = (nil, nil)
    var wscReasoningSpec: WSCReasoningSpec?
    var sarmSteerOverrides: (epoch: ModelEpoch, generation: UInt64, byHead: [String: [Int: Float]]) = (ModelEpoch(0), 0, [:])
    var residencyKeepAlive: MetalResidencyKeepAlive?
    var resolvedMessageTurnToken: Int?

    public init(
        _ configuration: EngineConfiguration = .standard,
        promptCacheDisk: PromptCacheDiskStore? = nil,
        telemetry: TelemetryTracker? = nil
    ) {
        let configuration = configuration.normalized
        self.configuration = configuration
        self.promptCacheDisk = promptCacheDisk
        self.telemetry = telemetry
        self.wscRuntime = (configuration.wscFusion, configuration.wscArchiveLookup)
        promptCaches = PromptCacheTree(byteBudget: ByteCount(configuration.promptCacheBytes ?? 0), anchorLimit: max(1, configuration.hybridAnchors), prefixPinPolicy: configuration.prefixPinPolicy)
        promptCaches.tailEvictFirst = configuration.promptCacheTail
        promptCaches.spreadEviction = configuration.promptCacheSpread
        promptCaches.rewindKeepMaxSuffix = configuration.promptCacheRewindKeepTokens
        promptCacheFullBudget = ByteCount(configuration.promptCacheBytes ?? 0)
    }

    func checkAdapter(_ requested: String?) throws(BasaltError) {
        guard !modelFacts.switchingAdapter else { throw .inferenceError("an adapter switch is in progress; try again when it finishes") }
        guard requested == activeAdapter else { throw .inferenceError("adapter \(requested ?? "none") was asked for while \(activeAdapter ?? "the base model") is active") }
    }

    public func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        guard let container else {
            throw .inferenceHardwareFailure(reason: "MLX engine not initialized — call load() first")
        }
        var request = prepareGenerationRequest(request)
        await noteResidencyKeepAliveActivity()
        try checkGenerationSelection(request)
        let guardState = GenerationGuard(
            epoch: modelEpoch, container: container, expectedFence: modelFacts.cacheFence, adapter: request.adapter)
        let (sampledParams, unbudgeted, shaping, exclusion, confidenceProbe) = try await checkedSampling(request)
        let toolSpecs = Self.toolSpecs(request.tools)
        let images = try await checkImages(&request, container: container)
        do {
            let rendered = try await render(request, tools: toolSpecs, images: images, container: container)
            let prompt = try await promptInput(rendered, request: request, container: container, epoch: guardState.epoch)
            let (components, closesThinking, params) = try await budgeted(
                unbudgeted, request, rendered.policy, endsWithThinking: prompt.endsWithThinking, params: sampledParams, container: container)
            try checkGenerationState(guardState)
            reconcileMemoryLimits()
            let settings = resolvedPlanSettings(for: request)
            let cacheEnabled = promptCaches.byteBudget > 0 && !modelModified && activeServedAdapter?.usesCoDesignRuntime != true
            let namespace = GenerationPlan.cacheNamespace(request, settings, cacheEnabled: cacheEnabled, media: prompt.media, sameEpoch: guardState.epoch == modelEpoch, reasoningPolicy: rendered.policy)
            let baseNamespace = GenerationPlan.baseCacheNamespace(request, settings, cacheEnabled: cacheEnabled, media: prompt.media, sameEpoch: guardState.epoch == modelEpoch, reasoningPolicy: rendered.policy)
            let constraint = try await checkedConstraint(request, settings, prompt, container: container)
            let boundary = max(prompt.media.end, try await boundary(namespace, prompt, rendered, container: container, epoch: guardState.epoch))
            let plan = makeGenerationPlan(request, settings, namespace: namespace, prompt: prompt, constraint: constraint)
            try await restoreIfNeeded(namespace, drafts: plan.drafts, tokens: prompt.tokens, container: container, epoch: guardState.epoch)
            try checkGenerationState(guardState)
            reconcileMemoryLimits()
            let claim = try claimCache(namespace, baseNamespace: baseNamespace, plan: plan, tokens: prompt.tokens, mediaEnd: prompt.media.end, boundary: boundary)
            var unreleasedLease: Int? = claim.leaseID
            defer { await releaseClaimedLease(unreleasedLease, tokens: prompt.tokens, epoch: guardState.epoch) }
            let search = AnchorSearch(prompt: prompt.tokens, reused: claim.reuse?.reusedTokens ?? 0, boundary: boundary, limit: effectiveSearchAnchorLimit())
            let anchors = plan.findsAnchors ? await anchorOffsets(rendered, search, container: container, tools: toolSpecs) : []
            let shapedComponents = Self.shaped(components, constraint, rendered.policy, prompt, shaping: shaping, exclusion: exclusion)
            let dkeComponents = try await applyingDKEHook(to: shapedComponents, for: request, epoch: guardState.epoch, temperature: params.temperature)
            try checkGenerationState(guardState)
            let (constrained, alarm) = NonFiniteLogitGuard.guarding(dkeComponents, temperature: params.temperature)
            var options = LaunchOptions(params: params, components: constrained, tools: constraint?.toolName == nil ? toolSpecs : nil, keepsCache: namespace != nil || claim.sharedAHit != nil || claim.sharedACapture != nil, reasoningPolicy: rendered.policy, defaultReasoningEffort: configuration.reasoningEffort)
            options.promptTokens = prompt.tokens
            options.latentReasoning = request.latentReasoning
            options.prefillHeadAlias = configuration.prefillHeadAlias
            (options.loopRequest, options.marlinMemory) = (configuration.mergedLoopRequest(request.loopRequest), configuration.mergedMarlinMemory(request.marlinMemory))
            try await route(&options, plan, jumpForward: constraint?.fastForward == true, mtpPrefix: claim.mtpPrefix, container: container, epoch: guardState.epoch)
            let blend = plan.blends && guardState.epoch == modelEpoch ? namespace.flatMap { space in cacheBlend.map { ($0, space) } } : nil
            let cuts = resolvedCuts(base: (claim.fork.map { [$0] } ?? []) + anchors, tokens: prompt.tokens, resume: claim.reuse?.reusedTokens ?? 0, boundary: boundary)
            let target = repeatBoundary(boundary, prompt: prompt, claim: claim, plan: plan, blending: blend != nil, options: options)
            var cached = CachedPrompt(reuse: claim.reuse, cuts: cuts, boundary: target, blend: blend, sharedAHit: claim.sharedAHit, sharedACapture: claim.sharedACapture)
            planTail(&cached, guardState: guardState, namespace: namespace, prompt: prompt, plan: plan, options: options)
            unreleasedLease = nil
            let launch = try await FWEMRequestContext.$current.withValue(Self.makeFWEMRequestContext(fwem: configuration.fwem, request: request, allowStore: settings.cacheStorePolicy.allowStore)) { try await startLaunch(guardState, prompt: prompt, cached: cached, options: options, leaseID: claim.leaseID) }
            launches[claim.leaseID] = launch
            let route = RelayRoute(namespace: namespace, leaseID: claim.leaseID, epoch: guardState.epoch, container: container, alarm: alarm, startsThinking: Self.relayStartsThinking(prompt, constrained: constraint != nil, policy: rendered.policy), confidenceProbe: confidenceProbe, closesThinking: closesThinking)
            return relayStream(launch, request, prompt, constraint, plan, route: route)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw error is CancellationError ? .cancelled : .inferenceHardwareFailure(reason: error.localizedDescription)
        }
    }

    private func resolvedCuts(base: [Int], tokens: [Int], resume: Int, boundary: Int) -> [Int] {
        let configuredTurn = configuration.cacheMessageTurnToken ?? resolvedMessageTurnToken
        guard configuration.cacheMessageBoundary, let turnToken = configuredTurn else {
            return base
        }
        return MessageBoundarySelector.insertIntoCuts(
            base, tokens: tokens, resume: resume, boundaryLimit: boundary, turnToken: turnToken
        )
    }

    private func releaseClaimedLease(_ leaseID: Int?, tokens: [Int], epoch: ModelEpoch) async {
        guard let leaseID else { return }
        await withTaskCancellationShield {
            await keep(tokens: tokens, namespace: nil, releasing: leaseID, epoch: epoch)
        }
    }

    private func repeatBoundary(_ boundary: Int, prompt: PromptInput, claim: CacheClaim, plan: GenerationPlan, blending: Bool, options: LaunchOptions) -> Int {
        let exact = prompt.tokens.count - 1
        let snapshotBudget = promptCaches.snapshotByteBudget ?? promptCaches.byteBudget
        guard plan.findsAnchors, !modelFacts.preservesTemplateBoundary, prompt.media.end == 0, prompt.renderedCount == prompt.tokens.count,
              boundary > 0, boundary < exact, let reuse = claim.reuse, reuse.reusedTokens == boundary,
              HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer(reuse.cache.layers),
              !blending,
              options.canReserveRepeatedPrefix(
                  observed: observedSnapshotBytes,
                  available: promptCaches.byteBudget.remaining(after: promptCaches.byteCount),
                  availableSnapshots: snapshotBudget.remaining(after: promptCaches.snapshotByteCount)
              ),
              effectiveSearchAnchorLimit() > 0
        else { return boundary }
        return exact
    }

    static func drainCompletionInfo(_ generations: inout AsyncStream<Generation>.Iterator) async -> GenerateCompletionInfo? {
        var info: GenerateCompletionInfo?
        while let generation = await generations.next() {
            if case .info(let completion) = generation { info = completion }
        }
        return info
    }

    static func settle(_ task: Task<Void, Never>?, cancelled: Bool) async {
        if cancelled { task?.cancel() }
        await task?.value
    }
}

extension MLXInferenceEngine {
    func record(_ event: EngineEvent) { state = .reduce(state, event) }

    public var hybridAnchorUsage: (count: Int, bytes: Int64)? {
        guard modelIsHybrid == true else { return nil }
        let usage = promptCaches.anchorUsage
        return (usage.count, usage.bytes.rawValue)
    }

    public func apply(_ directive: MemoryDirective) async -> MemoryLimits? {
        coordinatorDirective = directive
        reconcileMemoryLimits()
        let limits = MemoryLimits(
            cacheLimitBytes: configuration.gpuCacheLimit.map { appliedMemoryDirective.scaledCacheBytes($0) },
            promptCacheBudgetBytes: Int(promptCaches.byteBudget.rawValue), promptCacheBytes: Int(promptCaches.byteCount.rawValue),
            promptCacheEvictions: promptCaches.evictions)
        if let telemetry, let delta = promptCaches.takeTelemetryDelta() { await telemetry.recordCache(delta) }
        return limits
    }

    public func pace(with pacer: PrefillPacer) async {
        prefillPacer = pacer
    }

    @discardableResult
    func attach(_ container: ModelContainer, facts: ModelFacts, epoch: ModelEpoch, warming: Bool = false) -> Bool {
        state = .reduce(state, .loadFinished(epoch, container, facts, warming: warming))
        guard state.attached?.epoch == epoch else { return false }
        batchDecoder = nil
        grammarVocabulary = nil
        wscReasoningSpec = nil
        sarmSteerOverrides = (epoch: epoch, generation: sarmSteerOverrides.generation &+ 1, byHead: [:])
        sequenceBreakers = nil
        grammarPool = GrammarPool()
        let (workingSet, activeMemory) = currentWorkingSetAndActive()
        let initial = PromptCacheBudget.initial(
            workingSet: workingSet, activeMemory: activeMemory, expertReserve: facts.expertReserve, configuration: configuration)
        kvBudget = initial.kv
        let budget = initial.prompt
        let blendBytes = configuration.cacheBlendRatio == nil ? 0 : budget / 2
        promptCacheFullBudget = budget - blendBytes
        coordinatorDirective = .relaxed
        appliedMemoryDirective = .relaxed
        observedSnapshotBytes = .zero
        promptCaches = PromptCacheTree(byteBudget: promptCacheFullBudget, anchorLimit: max(1, configuration.hybridAnchors), prefixPinPolicy: configuration.prefixPinPolicy)
        promptCaches.tailEvictFirst = configuration.promptCacheTail
        promptCaches.spreadEviction = configuration.promptCacheSpread
        promptCaches.rewindKeepMaxSuffix = configuration.promptCacheRewindKeepTokens
        mtpPrefixes.removeAll()
        cacheBlend = configuration.cacheBlendRatio.map { CacheBlendStore(ratio: $0, byteBudget: Int(blendBytes.rawValue)) }
        templateSuffixes = [:]
        reconcileMemoryLimits(workingSet: workingSet, activeMemory: activeMemory)
        logger.info("Prompt cache budget: \(promptCaches.byteBudget.rawValue >> 20) MB")
        return true
    }

    public func unload() async {
        await unloadCurrentModel(closingWSC: true)
    }

    public func releaseCaches() async {
        dropPromptCaches()
        Memory.clearCache()
        if let telemetry, let delta = promptCaches.takeTelemetryDelta() { await telemetry.recordCache(delta) }
    }

    func drainPromptCacheTelemetry() async -> CacheTelemetry? {
        guard let delta = promptCaches.takeTelemetryDelta() else { return nil }
        guard let telemetry else { return delta }
        await telemetry.recordCache(delta)
        return nil
    }

    @discardableResult
    func unloadCurrentModel(closingWSC: Bool = false) async -> ModelEpoch? {
        let retiring = modelEpoch
        await stopResidencyKeepAlive()
        guard retiring == modelEpoch else { return nil }
        await persistPromptCache(within: Self.modelSwitchPersistDeadline)
        guard retiring == modelEpoch else { return nil }
        await persistExpertProfile()
        guard retiring == modelEpoch else { return nil }
        await shutdownDistributedRing()
        guard retiring == modelEpoch else { return nil }
        let retiringPrefetch = state.attached?.facts.expertPrefetch
        state = .reduce(state, .unloaded)
        let retired = modelEpoch
        let archive = closingWSC ? wscRuntime.archive : nil
        if closingWSC { wscRuntime = (nil, nil) }
        defer {
            if let archive { await withTaskCancellationShield { await archive.close() } }
        }
        batchDecoder = nil
        resolvedMessageTurnToken = nil
        wscReasoningSpec = nil
        sarmSteerOverrides = (epoch: ModelEpoch(0), generation: sarmSteerOverrides.generation &+ 1, byHead: [:])
        recurrentBaselineNorms.removeAll()
        loadedWeightBytes = (0, 0)
        dropPromptCaches()
        cacheBlend = nil
        await releaseRetiredResources(retiringPrefetch)
        guard retired == modelEpoch else { return nil }
        Memory.clearCache()
        if let telemetry, let delta = promptCaches.takeTelemetryDelta() { await telemetry.recordCache(delta) }
        guard retired == modelEpoch else { return nil }
        logger.info("Previous model unloaded, GPU cache cleared.")
        return retired
    }

    func releaseRetiredResources(_ prefetch: ContiguousPrefetchHandle?) async {
        await releaseWiredMemory()
        await prefetch?.shutdown()
    }
}

extension MLXInferenceEngine {
    func dropPromptCaches() { promptCaches.removeAll(); mtpPrefixes.removeAll() }

    func hold(_ lease: consuming PromptCacheLease?) -> Int {
        leaseCount += 1
        leases[leaseCount] = PromptCacheLeaseSlot(lease)
        return leaseCount
    }

    func settleTailAccess(for leaseID: Int, hit: Bool, epoch: ModelEpoch) {
        guard pendingTailMisses.remove(leaseID) != nil, epoch == modelEpoch else { return }
        promptCaches.settleDeferredAccess(hit: hit)
    }

    func keep(tokens prompt: [Int], namespace: String?, releasing lease: Int, epoch: ModelEpoch) async {
        leases[lease] = nil
        let launch = launches.removeValue(forKey: lease)
        settleTailAccess(for: lease, hit: false, epoch: epoch)
        guard epoch == modelEpoch, lease > modelFacts.cacheFence, faults.point != .keep, let launch else { return }
        let completedLayers = launch.stateLayers ?? launch.cache?.layers
        if let pagedUsage = launch.pagedUsage {
            promptCaches.pagedKV.add(pagedUsage)
        } else {
            promptCaches.notePaged(completedLayers ?? [])
        }
        let stateHealth = collectStateHealth(for: completedLayers)
        let retentionSnap = collectLastKVRetention(for: completedLayers)
        if let shared = launch.sharedAPrefill {
            promptCaches.storeSharedAPrefix(
                baseNamespace: shared.baseNamespace, fingerprint: shared.fingerprint,
                tokens: shared.tokens, layers: shared.layers, tenantID: shared.tenantID)
        }
        if let namespace {
            let (tokens, anchors) = (Array(prompt.prefix(launch.exactTokens.rawValue)), launch.anchors)
            let snapshotBytes = launch.cache.flatMap(RecurrentSnapshot.init(of:))?.bytes
                ?? anchors.first.flatMap(RecurrentSnapshot.init(of:))?.bytes
            if let snapshotBytes, snapshotBytes > observedSnapshotBytes {
                observedSnapshotBytes = snapshotBytes
            }
            reconcileMemoryLimits()
            let ordinaryAnchors = anchors.filter { $0.tailStride == nil }
            for anchor in ordinaryAnchors {
                promptCaches.store(namespace, tokens: Array(tokens.prefix(anchor.tokenCount)), cache: anchor)
            }
            if let bytes = ordinaryAnchors.first.flatMap(RecurrentSnapshot.init(of:))?.bytes {
                logger.info("Recurrent snapshots before the boundary at prompt tokens \(ordinaryAnchors.map(\.tokenCount)): \(bytes.rawValue >> 10) KB each")
            }
            if let cache = launch.cache {
                let keptTokens = Array(tokens.prefix(cache.tokenCount))
                promptCaches.store(namespace, tokens: keptTokens, cache: cache, drainSource: true)
                if let tail = anchors.first(where: { $0.tailStride != nil }) {
                    promptCaches.storeObservedTail(tail, tokens: keptTokens, identity: tailIdentity(namespace: namespace, epoch: epoch, strideKind: tail.tailSchedule))
                }
                if let mtpPrefix = launch.mtpPrefix {
                    mtpPrefixes.removeAll { $0.namespace == namespace }
                    mtpPrefixes.append((namespace, keptTokens, mtpPrefix))
                    mtpPrefixes = Array(mtpPrefixes.suffix(Self.mtpPrefixLimit))
                }
            }
        }
        if let telemetry {
            if let stateHealth, !stateHealth.layers.isEmpty {
                await telemetry.recordStateHealth(stateHealth)
            }
            if let retentionSnap, retentionSnap.isActive {
                await telemetry.recordLastKVRetention(retentionSnap)
            }
        }
    }

    private func collectStateHealth(for layers: [any KVCache]?) -> RecurrentStateHealthSnapshot? {
        guard telemetry != nil, let layers else { return nil }
        let health = RecurrentStateInspector.inspect(layers, baselineNorms: recurrentBaselineNorms)
        for layer in health.layers where layer.frobeniusNorm > 0 && recurrentBaselineNorms[layer.layerIndex] == nil {
            recurrentBaselineNorms[layer.layerIndex] = layer.frobeniusNorm
        }
        return health
    }

    private func collectLastKVRetention(for layers: [any KVCache]?) -> LastKVRetentionTelemetrySnapshot? {
        guard telemetry != nil, let layers, LastKVRetentionCacheFactory.isRetentionActive(in: layers) else {
            return nil
        }
        return LastKVRetentionCacheFactory.telemetry(for: layers)
    }
}

struct GenerationGuard: Sendable {
    let epoch: ModelEpoch
    let container: ModelContainer
    let expectedFence: Int
    let adapter: String?
}

extension MLXInferenceEngine {
    static func withDefaultLogitProbe(_ request: GenerationRequest) -> GenerationRequest {
        guard request.logprobs == true, request.logitProbe == nil else { return request }
        var copy = request
        copy.logitProbe = LogitProbe(topK: max(64, request.topLogprobs ?? 5))
        return copy
    }

    func checkGenerationState(_ guardState: GenerationGuard) throws(BasaltError) {
        guard guardState.epoch == modelEpoch, self.container === guardState.container else {
            throw .inferenceError("the model changed while the request was prepared; retry")
        }
        try checkAdapter(guardState.adapter)
        guard modelFacts.cacheFence == guardState.expectedFence else {
            throw .inferenceError("the model weights changed while the request was prepared; retry")
        }
    }

    func makeGenerationPlan(
        _ request: GenerationRequest,
        _ settings: GenerationPlan.Settings,
        namespace: String?,
        prompt: PromptInput,
        constraint: OutputConstraint?
    ) -> GenerationPlan {
        GenerationPlan.make(request, settings, GenerationPlan.Facts(
            namespace: namespace, promptTokens: prompt.tokens.count, carriesMoreThanTokens: prompt.carriesMoreThanTokens,
            constrained: constraint != nil, jumpsForward: constraint?.fastForward == true,
            hasMTPDrafter: hasMTPDrafter, drafterKeepsState: modelFacts.mtpDrafterKeepsState,
            penalized: penalizes(request), blendAvailable: cacheBlend != nil,
            sharedAKVAvailable: modelFacts.adapter != nil && activeServedAdapter?.sharedALoRA != nil,
            modelIsHybrid: modelIsHybrid, modelHasRecurrentState: modelHasRecurrentState,
            quantizedKVStart: configuration.quantizedKVStart,
            latentReasoning: request.latentReasoning?.enabled == true))
    }

    func startLaunch(
        _ guardState: GenerationGuard,
        prompt: PromptInput,
        cached: CachedPrompt,
        options: LaunchOptions,
        leaseID: Int
    ) async throws -> GenerationLaunch {
        do {
            try checkGenerationState(guardState)
            let launch = try await launching(prompt.input, cached, options: options, container: guardState.container)
            do {
                try checkGenerationState(guardState)
            } catch {
                await withTaskCancellationShield { await Self.settle(launch.task, cancelled: true) }
                throw error
            }
            settleTailAccess(for: leaseID, hit: launch.reusedTail, epoch: guardState.epoch)
            return launch
        } catch {
            await withTaskCancellationShield { await keep(tokens: prompt.tokens, namespace: nil, releasing: leaseID, epoch: guardState.epoch) }
            throw error
        }
    }
}
