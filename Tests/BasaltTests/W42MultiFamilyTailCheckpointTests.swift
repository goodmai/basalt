import Foundation
import HTTPTypes
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private final class ScriptedMemoryPressure: MemoryPressureSource, Sendable {
    private let storage = Synchronization::Mutex<(pressure: MemoryPressure, available: Int64, now: Duration)>(
        (.normal, Int64(16 << 30), .zero)
    )

    func set(pressure: MemoryPressure, now: Duration) {
        storage.withLock { state in
            state.pressure = pressure
            state.now = now
        }
    }

    func currentTime() -> Duration {
        storage.withLock { $0.now }
    }

    func sample() -> MemorySample {
        storage.withLock { MemorySample(pressure: $0.pressure, availableBytes: $0.available) }
    }
}

private final class SpyTailKVCache: KVCache {
    var offset: Int
    var copyCount = 0
    var maxSize: Int? { nil }
    var isTrimmable: Bool { false }
    var state: [MLXArray] = []
    var metaState: [String] = []

    init(offset: Int) {
        self.offset = offset
    }

    func innerState() -> [MLXArray] { [] }
    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) { (keys, values) }
    @discardableResult func trim(_ n: Int) -> Int { 0 }
    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode { .none }

    func copy() -> any KVCache {
        copyCount += 1
        return SpyTailKVCache(offset: offset)
    }
}

@Suite("Multi-family #1808 PrefillTailCheckpointCore wiring, parity, isolation, budget refusal, repeatBoundary, and relaxed audit", .serialized)
struct W42MultiFamilyTailCheckpointTests {
    static let wiredCases: [(TinyModel.Family, PrefillTailModelFamily)] = [
        (.gemma4, .swaHybrid),
        (.gemma4KEqV, .swaHybrid),
        (.museGlimmerText, .swaHybrid),
        (.nemotronH, .ssmLinearHybrid),
        (.qwen35, .arraysCacheGDN),
        (.gdn2, .arraysCacheGDN),
        (.mamba3Siso, .pureRecurrent),
        (.xlstm, .pureRecurrent),
    ]

    static let isolationFamilies: [TinyModel.Family] = [
        .gemma4, .nemotronH, .gdn2, .mamba3Siso,
    ]

    static let repeatCases: [(TinyModel.Family, Bool)] = [
        (.nemotronH, true),
        (.gdn2, true),
        (.mamba3Siso, true),
        (.gemma4, false),
        (.museGlimmerText, false),
    ]

    static func greedyWithLogprobs(_ prompt: String, key: String?, maxTokens: Int = 4) -> GenerationRequest {
        greedy(prompt, key: key, maxTokens: maxTokens).with {
            $0.logprobs = true
            $0.topLogprobs = 4
        }
    }

    static func makeEngine(
        container: ModelContainer,
        promptCacheBytes: Int = 1 << 28,
        tailEnabled: Bool = true,
        hybridAnchors: Int = 8
    ) async -> MLXInferenceEngine {
        var config = EngineConfiguration(promptCacheBytes: promptCacheBytes, hybridAnchors: hybridAnchors)
        config.promptCacheTail = tailEnabled
        let engine = MLXInferenceEngine(config)
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(container)
        return engine
    }

    static func makeNemotronLightning() throws -> NemotronLightningModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: 30)) {
            try NemotronLightningModel(configurationData: Data(TinyModel.Family.nemotronH.config.utf8))
        }
        try model.prepare()
        eval(model)
        return model
    }

    static func makeNemotronLightningContainer(
        processor: any UserInputProcessor = ByteInputProcessor()
    ) throws -> ModelContainer {
        let model = try makeNemotronLightning()
        return ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-nemotron-lightning-tail"),
            model: model,
            processor: processor,
            tokenizer: ByteTokenizer()
        ))
    }

    static func verifyEngineReplayParity(
        tailContainer: ModelContainer,
        coldContainer: ModelContainer,
        expectedFamily: PrefillTailModelFamily,
        key: String
    ) async throws {
        let tailEngine = await makeEngine(container: tailContainer, promptCacheBytes: 1 << 28, tailEnabled: true)
        let coldEngine = await makeEngine(container: coldContainer, promptCacheBytes: 0, tailEnabled: false)
        defer {
            await tailEngine.unload()
            await coldEngine.unload()
        }
        let prefix = String(repeating: "ab", count: 512)
        let initialReq = greedyWithLogprobs(prefix + "x", key: key, maxTokens: 4)
        let editReq = greedyWithLogprobs(prefix + "y", key: key, maxTokens: 4)
        let coldEditReq = greedyWithLogprobs(prefix + "y", key: nil, maxTokens: 4)

        let initialOut = try await tailEngine.generate(request: initialReq)
        #expect(initialOut.cachedPromptTokens == 0)
        let storedTail = await tailEngine.readPromptCaches { tree in
            (family: tree.qwenTail?.family, count: tree.qwenTail?.tokens.count, ns: tree.qwenTail?.namespace)
        }
        #expect(storedTail.family == expectedFamily)
        #expect(storedTail.count == 512)
        #expect(storedTail.ns == key)

        let coldOut = try await coldEngine.generate(request: coldEditReq)
        let editOut = try await tailEngine.generate(request: editReq)
        let editAudit = await tailEngine.budgetAudit
        #expect(editOut.cachedPromptTokens == 512)
        try PrefillCancelFixture.expectSameAnswer(editOut, coldOut)

        let afterEdit = await tailEngine.readPromptCaches { $0.telemetry }
        #expect(afterEdit.hits == 1 && afterEdit.misses == 1)

        let repeatOut = try await tailEngine.generate(request: editReq)
        let repeatAudit = await tailEngine.budgetAudit
        #expect(repeatOut.cachedPromptTokens == 1025)
        try PrefillCancelFixture.expectSameAnswer(repeatOut, coldOut)
        #expect(RelaxedBudgetTurnPair(edit: editAudit, repeated: repeatAudit).isRelaxedWithMatchedCap)

        let afterRepeat = await tailEngine.readPromptCaches { $0.telemetry }
        #expect(afterRepeat.hits == 2 && afterRepeat.misses == 1)
        #expect(await tailEngine.checkInvariants(idle: true).isEmpty)
    }
}

extension W42MultiFamilyTailCheckpointTests {
    @Test(
        "Wired hybrid, recurrent, and SWA families hit chunk-boundary tail checkpoints on edited prompts with exact greedy token-ID and logprob parity",
        arguments: wiredCases
    )
    func multiFamilyTailReplayParity(family: TinyModel.Family, expected: PrefillTailModelFamily) async throws {
        let probeModel = try TinyModel.make(family)
        let observable = try #require(probeModel as? any PrefillTailObservable)
        #expect(observable.tailModelFamily == expected)
        try await Self.verifyEngineReplayParity(
            tailContainer: try TinyModel.container(family),
            coldContainer: try TinyModel.container(family),
            expectedFamily: expected,
            key: "w42-\(family.rawValue)"
        )
    }

    @Test("Native NemotronLightningModel with NemotronMambaCache replays edited tail checkpoints with exact greedy token-ID and logprob parity")
    func nemotronLightningTailReplayParity() async throws {
        try await Self.verifyEngineReplayParity(
            tailContainer: try Self.makeNemotronLightningContainer(),
            coldContainer: try Self.makeNemotronLightningContainer(),
            expectedFamily: .ssmLinearHybrid,
            key: "w42-nemotron-lightning"
        )
    }

    @Test(
        "Cross-prompt isolation prevents SECRET_A and SECRET_B bleed across namespaces, X-Cache-Store off, cacheFence bumps, and family mismatches",
        arguments: isolationFamilies
    )
    func crossPromptIsolationAndNoStore(family: TinyModel.Family) async throws {
        let engine = await Self.makeEngine(container: try TinyModel.container(family), promptCacheBytes: 1 << 28, tailEnabled: true)
        let cold = await Self.makeEngine(container: try TinyModel.container(family), promptCacheBytes: 0, tailEnabled: false)
        defer {
            await engine.unload()
            await cold.unload()
        }
        let secretA = String(repeating: "a1", count: 512)
        let secretB = String(repeating: "b2", count: 512)

        var noStoreHeaders = HTTPFields()
        noStoreHeaders[PromptCacheKey.cacheStoreHeader] = "off"
        let noStoreReq = PromptCacheKey.scoped(Self.greedyWithLogprobs(secretA + "x", key: "tenant-a", maxTokens: 3), headers: noStoreHeaders)
        let noStoreOut = try await engine.generate(request: noStoreReq)
        #expect(noStoreOut.cachedPromptTokens == 0)
        #expect(await engine.readPromptCaches { $0.qwenTail == nil })

        _ = try await engine.generate(request: Self.greedyWithLogprobs(secretA + "x", key: "tenant-a", maxTokens: 3))
        #expect(await engine.readPromptCaches { $0.qwenTail?.namespace == "tenant-a" })

        let crossA = try await engine.generate(request: Self.greedyWithLogprobs(secretA + "y", key: "tenant-b", maxTokens: 3))
        let coldA = try await cold.generate(request: Self.greedyWithLogprobs(secretA + "y", key: nil, maxTokens: 3))
        #expect(crossA.cachedPromptTokens == 0)
        try PrefillCancelFixture.expectSameAnswer(crossA, coldA)

        _ = try await engine.generate(request: Self.greedyWithLogprobs(secretB + "x", key: "tenant-b", maxTokens: 3))
        let crossB = try await engine.generate(request: Self.greedyWithLogprobs(secretB + "y", key: "tenant-a", maxTokens: 3))
        let coldB = try await cold.generate(request: Self.greedyWithLogprobs(secretB + "y", key: nil, maxTokens: 3))
        #expect(crossB.cachedPromptTokens == 0)
        try PrefillCancelFixture.expectSameAnswer(crossB, coldB)
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }

    @Test("HybridTailLookup rejects cacheFence bumps and family mismatches without copying underlying cache layers")
    func lookupRejectsFenceAndFamilyWithoutCopy() throws {
        let spy = SpyTailKVCache(offset: 512)
        let cache = PromptCache([spy])
        cache.tailStride = 512
        let tokens = Array(1 ... 512)
        let prompt = tokens + [7, 8]
        let identity = PrefillTailSlotIdentity(
            namespace: "tenant-a",
            epoch: 3,
            cacheFence: 7,
            family: .swaHybrid,
            strideKind: .balanced
        )
        let slot = Qwen4TailCheckpoint(identity: identity, tokens: tokens, cache: cache, bytes: ByteCount(1024))

        let wrongFence = HybridTailLookup(namespace: "tenant-a", epoch: ModelEpoch(3), cacheFence: 8, family: .swaHybrid)
        let wrongFamily = HybridTailLookup(namespace: "tenant-a", epoch: ModelEpoch(3), cacheFence: 7, family: .ssmLinearHybrid)
        let wrongNamespace = HybridTailLookup(namespace: "tenant-b", epoch: ModelEpoch(3), cacheFence: 7, family: .swaHybrid)
        #expect(slot.candidate(for: prompt, request: wrongFence, first: 1024) == nil)
        #expect(slot.candidate(for: prompt, request: wrongFamily, first: 1024) == nil)
        #expect(slot.candidate(for: prompt, request: wrongNamespace, first: 1024) == nil)
        #expect(spy.copyCount == 0)

        let matched = HybridTailLookup(namespace: "tenant-a", epoch: ModelEpoch(3), cacheFence: 7, family: .swaHybrid)
        let cloned = try #require(slot.candidate(for: prompt, request: matched, first: 1024))
        #expect(cloned.tailStride == 512)
        #expect(spy.copyCount == 1)
    }
}

extension W42MultiFamilyTailCheckpointTests {
    @Test(
        "Tight budget refuses tail storage and misses safely with exact greedy parity and zero corruption",
        arguments: [TinyModel.Family.gemma4, .nemotronH, .gdn2, .xlstm]
    )
    func tightBudgetSafeRefusalAndParity(family: TinyModel.Family) async throws {
        let probeEngine = await Self.makeEngine(container: try TinyModel.container(family), promptCacheBytes: 1 << 28, tailEnabled: true)
        let prefix = String(repeating: "cd", count: 512)
        _ = try await probeEngine.generate(request: Self.greedyWithLogprobs(prefix + "x", key: "probe", maxTokens: 2))
        let measured = await probeEngine.readPromptCaches { tree in
            (total: tree.byteCount, tail: tree.qwenTail?.bytes ?? .zero)
        }
        await probeEngine.unload()
        try #require(measured.tail > .zero)

        let tightBudget = Int(measured.total.rawValue - measured.tail.rawValue)
        try #require(tightBudget > 0)
        let tightEngine = await Self.makeEngine(container: try TinyModel.container(family), promptCacheBytes: tightBudget, tailEnabled: true)
        let coldEngine = await Self.makeEngine(container: try TinyModel.container(family), promptCacheBytes: 0, tailEnabled: false)
        defer {
            await tightEngine.unload()
            await coldEngine.unload()
        }

        let initialOut = try await tightEngine.generate(request: Self.greedyWithLogprobs(prefix + "x", key: "tight", maxTokens: 3))
        #expect(initialOut.cachedPromptTokens == 0)
        #expect(await tightEngine.readPromptCaches { $0.qwenTail == nil })
        #expect(await tightEngine.readPromptCaches { $0.byteCount <= $0.byteBudget })

        let editOut = try await tightEngine.generate(request: Self.greedyWithLogprobs(prefix + "y", key: "tight", maxTokens: 3))
        let coldOut = try await coldEngine.generate(request: Self.greedyWithLogprobs(prefix + "y", key: nil, maxTokens: 3))
        #expect(editOut.cachedPromptTokens == 0)
        try PrefillCancelFixture.expectSameAnswer(editOut, coldOut)
        #expect(await tightEngine.checkInvariants(idle: true).isEmpty)
    }

    @Test("SWA hybrid skips tail capture on prompts shorter than slidingWindow while keeping exact greedy parity")
    func swaShortPromptSkipsTailCapture() async throws {
        let engine = await Self.makeEngine(container: try TinyModel.container(.gemma4), promptCacheBytes: 1 << 28, tailEnabled: true)
        let cold = await Self.makeEngine(container: try TinyModel.container(.gemma4), promptCacheBytes: 0, tailEnabled: false)
        defer {
            await engine.unload()
            await cold.unload()
        }
        let shortPrompt = "abcd"
        let out = try await engine.generate(request: Self.greedyWithLogprobs(shortPrompt, key: "swa-short", maxTokens: 3))
        let ref = try await cold.generate(request: Self.greedyWithLogprobs(shortPrompt, key: nil, maxTokens: 3))
        #expect(await engine.readPromptCaches { $0.qwenTail == nil })
        try PrefillCancelFixture.expectSameAnswer(out, ref)
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }

    @Test(
        "Repeat prompts preserve repeatBoundary promotion invariance while partial tail hits never promote partial boundaries",
        arguments: repeatCases
    )
    func repeatBoundaryInvarianceAcrossFamilies(family: TinyModel.Family, promotesRepeat: Bool) async throws {
        let repeatEngine = await Self.makeEngine(
            container: try TinyModel.container(family, processor: SuffixedInputProcessor()),
            promptCacheBytes: 1 << 28, tailEnabled: true, hybridAnchors: 8
        )
        let editEngine = await Self.makeEngine(
            container: try TinyModel.container(family, processor: SuffixedInputProcessor()),
            promptCacheBytes: 1 << 28, tailEnabled: true, hybridAnchors: 8
        )
        defer {
            await repeatEngine.unload()
            await editEngine.unload()
        }
        let stem = String(repeating: "ab", count: 511)
        let initialReq = Self.greedyWithLogprobs(stem + "x", key: "rep-\(family.rawValue)", maxTokens: 3)
        let editReq = Self.greedyWithLogprobs(stem + "y", key: "rep-\(family.rawValue)", maxTokens: 3)

        let cold = try await repeatEngine.generate(request: initialReq)
        let boundary = cold.promptTokens - SuffixedInputProcessor.suffix.count
        let exact = cold.promptTokens - 1
        #expect(boundary == 1025 && exact == 1029)
        #expect(await repeatEngine.readPromptCaches { $0.qwenTail?.tokens.count } == 512)

        let second = try await repeatEngine.generate(request: initialReq)
        #expect(second.cachedPromptTokens == boundary)
        try PrefillCancelFixture.expectSameAnswer(second, cold)

        let expectedThird = promotesRepeat ? exact : boundary
        let third = try await repeatEngine.generate(request: initialReq)
        #expect(third.cachedPromptTokens == expectedThird)
        try PrefillCancelFixture.expectSameAnswer(third, cold)

        _ = try await editEngine.generate(request: initialReq)
        let tailHit = try await editEngine.generate(request: editReq)
        #expect(tailHit.cachedPromptTokens == 512)
        let afterTailHit = try await editEngine.generate(request: editReq)
        #expect(afterTailHit.cachedPromptTokens == boundary)
        try PrefillCancelFixture.expectSameAnswer(afterTailHit, tailHit)
        #expect(await repeatEngine.checkInvariants(idle: true).isEmpty)
        #expect(await editEngine.checkInvariants(idle: true).isEmpty)
    }
}

extension W42MultiFamilyTailCheckpointTests {
    @Test("RelaxedBudgetAuditCore and BudgetPosture cover all four MemoryDirective cases and enforce matched observed caps across EDIT and REPEAT")
    func relaxedBudgetAuditCoversAllFourDirectivesAndTurnPairs() async throws {
        #expect(BudgetPosture.allCases == [.relaxed, .restoring, .tight, .critical])
        let directiveCases: [(MemoryDirective, BudgetPosture, String)] = [
            (.relaxed, .relaxed, "  RELAXED "),
            (.restoring, .restoring, "restoring"),
            (.tight, .tight, "Tight"),
            (.critical, .critical, "CRITICAL"),
        ]
        for (directive, expected, raw) in directiveCases {
            #expect(BudgetPosture(directive: directive) == expected)
            #expect(BudgetPosture(parsing: raw) == expected)
        }
        #expect(BudgetPosture(parsing: "unknown") == nil)

        let cap: Int64 = 1 << 28
        let relaxed = RelaxedBudgetAuditCore(
            effectiveDirective: .relaxed, workingSetBytes: 16 << 30, activeMemoryBytes: 1 << 30,
            effectivePromptBudgetBytes: cap, fullPromptBudgetBytes: cap
        )
        let restoring = RelaxedBudgetAuditCore(
            effectiveDirective: .restoring, workingSetBytes: 16 << 30, activeMemoryBytes: 1 << 30,
            effectivePromptBudgetBytes: cap / 2, fullPromptBudgetBytes: cap
        )
        let restoringMatchedCap = RelaxedBudgetAuditCore(
            effectiveDirective: .restoring, workingSetBytes: 16 << 30, activeMemoryBytes: 1 << 30,
            effectivePromptBudgetBytes: cap, fullPromptBudgetBytes: cap
        )
        let clampedRelaxed = RelaxedBudgetAuditCore(
            effectiveDirective: .relaxed, workingSetBytes: 16 << 30, activeMemoryBytes: 1 << 30,
            effectivePromptBudgetBytes: cap - 1, fullPromptBudgetBytes: cap
        )
        let tight = RelaxedBudgetAuditCore(
            effectiveDirective: .tight, workingSetBytes: 16 << 30, activeMemoryBytes: 1 << 30,
            effectivePromptBudgetBytes: cap / 4, fullPromptBudgetBytes: cap
        )
        let critical = RelaxedBudgetAuditCore(
            effectiveDirective: .critical, workingSetBytes: 16 << 30, activeMemoryBytes: 1 << 30,
            effectivePromptBudgetBytes: 0, fullPromptBudgetBytes: cap
        )
        #expect(relaxed.isRelaxed && relaxed.observedCapMatchesRequested && relaxed.preservesLongPrefillTail)
        #expect(restoring.isRestoring && !restoring.isRelaxed && !restoring.observedCapMatchesRequested)
        #expect(restoringMatchedCap.isRestoring && !restoringMatchedCap.isRelaxed)
        #expect(clampedRelaxed.isTight && !clampedRelaxed.isRelaxed && !clampedRelaxed.observedCapMatchesRequested)
        #expect(tight.isTight && !tight.preservesLongPrefillTail)
        #expect(critical.isCritical && !critical.preservesLongPrefillTail)

        let matchedPair = RelaxedBudgetTurnPair(edit: relaxed, repeated: relaxed)
        let driftedRestoring = RelaxedBudgetTurnPair(edit: relaxed, repeated: restoring)
        let driftedClamp = RelaxedBudgetTurnPair(edit: relaxed, repeated: clampedRelaxed)
        #expect(matchedPair.isRelaxedWithMatchedCap)
        #expect(!driftedRestoring.isRelaxedWithMatchedCap)
        #expect(!driftedClamp.isRelaxedWithMatchedCap)
        #expect(RelaxedBudgetAuditCore.isMatchedRelaxedAB(baseline: matchedPair, candidate: matchedPair))
        #expect(!RelaxedBudgetAuditCore.isMatchedRelaxedAB(baseline: matchedPair, candidate: driftedRestoring))
        #expect(!RelaxedBudgetAuditCore.isMatchedRelaxedAB(baseline: matchedPair, candidate: driftedClamp))
    }

    @Test("MemoryCoordinator and MLXInferenceEngine budgetAudit track relaxed, restoring, tight, and critical transitions deterministically")
    func coordinatorAndEngineLiveBudgetAuditTransitions() async throws {
        let pressure = ScriptedMemoryPressure()
        let coordinator = MemoryCoordinator(source: pressure, now: { pressure.currentTime() }, sleep: { _ in })
        #expect(await coordinator.isRelaxed)
        #expect(await coordinator.budgetPosture == .relaxed)

        pressure.set(pressure: .warning, now: .seconds(0))
        _ = await coordinator.sample()
        #expect(await !coordinator.isRelaxed)
        #expect(await coordinator.budgetPosture == .tight)

        pressure.set(pressure: .normal, now: .seconds(0))
        _ = await coordinator.sample()
        #expect(await coordinator.budgetPosture == .tight)

        pressure.set(pressure: .normal, now: .seconds(30))
        _ = await coordinator.sample()
        #expect(await !coordinator.isRelaxed)
        #expect(await coordinator.budgetPosture == .restoring)

        pressure.set(pressure: .normal, now: .seconds(60))
        _ = await coordinator.sample()
        #expect(await coordinator.isRelaxed)
        #expect(await coordinator.budgetPosture == .relaxed)

        pressure.set(pressure: .critical, now: .seconds(70))
        _ = await coordinator.sample()
        #expect(await !coordinator.isRelaxed)
        #expect(await coordinator.budgetPosture == .critical)

        let engine = await Self.makeEngine(container: try TinyModel.container(.gemma4), promptCacheBytes: 1 << 28, tailEnabled: true)
        defer { await engine.unload() }
        let relaxedAudit = await engine.budgetAudit
        #expect(relaxedAudit.isRelaxed && relaxedAudit.observedCapMatchesRequested)

        _ = await engine.apply(.restoring)
        let restoringAudit = await engine.budgetAudit
        #expect(restoringAudit.isRestoring && !restoringAudit.observedCapMatchesRequested)

        _ = await engine.apply(.tight)
        let tightAudit = await engine.budgetAudit
        #expect(tightAudit.isTight && !tightAudit.observedCapMatchesRequested)

        _ = await engine.apply(.critical)
        let criticalAudit = await engine.budgetAudit
        #expect(criticalAudit.isCritical && !criticalAudit.observedCapMatchesRequested)

        _ = await engine.apply(.relaxed)
        let recoveredAudit = await engine.budgetAudit
        #expect(RelaxedBudgetAuditCore.isMatchedRelaxedAB(relaxedAudit, recoveredAudit))
    }
}

extension W42MultiFamilyTailCheckpointTests {
    @Test("A short fork must remain a single forward even if its length matches a stored stride")
    func shortForkDeclinesBalancedTail() throws {
        for length in [514, 700, 1022] {
            let capture = try #require(PrefillTailScheduleCore.captureBoundary(
                promptLength: length, hasExistingCut: false, isBalanced: true, hasExplicitStepSize: false))
            #expect(!Qwen4TailCheckpoint.matchesSchedule(
                offset: capture.offset, stride: capture.stride, first: capture.offset + 1,
                prefill: PrefillParameters()))
            #expect(Qwen4TailCheckpoint.matchesSchedule(
                offset: capture.offset, stride: capture.stride, first: length, prefill: PrefillParameters()))
        }
        #expect(Qwen4TailCheckpoint.matchesSchedule(
            offset: 512, stride: 512, first: 513, prefill: PrefillParameters()))
    }

    @Test("Balanced tail replay preserves the last prefill chunk and reserved token at a 1,568-token fork")
    func balancedResumePreservesTrailingSplit() throws {
        let cache = PromptCache([])
        cache.tailStride = 392
        let head = PrefillParameters()
        let slice = 1176 ..< 1568
        let replay = HybridPrefixSnapshot.resumedPrefill(head, for: slice, reused: 1176, cache: cache)
        let step = try #require(replay.stepSize)
        #expect(step == 391)
        var replayed = [Int]()
        let done = try replay.forEachChunk(total: slice.count) { replayed.append($0.count) }
        replayed.append(slice.count - done)
        #expect(replayed == [391, 1])
        #expect(head.stepSize == nil)
        #expect(HybridPrefixSnapshot.resumedPrefill(head, for: 1568 ..< 1572, reused: 1176, cache: cache).stepSize == nil)
        let explicit = PrefillParameters(stepSize: 64)
        #expect(HybridPrefixSnapshot.resumedPrefill(explicit, for: slice, reused: 1176, cache: cache).stepSize == 64)
        cache.tailSchedule = .fixedStep
        #expect(HybridPrefixSnapshot.resumedPrefill(head, for: slice, reused: 1176, cache: cache).stepSize == nil)
        cache.tailSchedule = .balanced
        cache.tailStride = nil
        #expect(HybridPrefixSnapshot.resumedPrefill(head, for: slice, reused: 1176, cache: cache).stepSize == nil)
    }

    @Test("NemotronH keeps the same edited and repeated answer across a 392-token balanced tail replay")
    func nemotronBalancedResumeParity() async throws {
        let off = await Self.makeEngine(container: try TinyModel.container(.nemotronH), tailEnabled: false)
        let on = await Self.makeEngine(container: try TinyModel.container(.nemotronH))
        defer {
            await off.unload()
            await on.unload()
        }
        let prefix = String(repeating: "ab", count: 784)
        let start = Self.greedyWithLogprobs(prefix + "x", key: "tail-split")
        let edit = Self.greedyWithLogprobs(prefix + "y", key: "tail-split")
        _ = try await off.generate(request: start)
        _ = try await on.generate(request: start)
        let baseline = try await off.generate(request: edit)
        let resumed = try await on.generate(request: edit)
        #expect(baseline.cachedPromptTokens == 0)
        #expect(resumed.cachedPromptTokens == 1176)
        try PrefillCancelFixture.expectSameAnswer(resumed, baseline)
        let repeated = try await on.generate(request: edit)
        let ordinary = try await off.generate(request: edit)
        #expect(repeated.cachedPromptTokens == 1569)
        try PrefillCancelFixture.expectSameAnswer(repeated, ordinary)
    }
}
