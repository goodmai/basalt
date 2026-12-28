import Foundation
import HTTPTypes
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private final class CopyCountingKVCache: KVCache {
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
        return CopyCountingKVCache(offset: offset)
    }
}

private extension MLXInferenceEngine {
    func probePlanTail(
        guardState: GenerationGuard,
        tokens: [Int],
        namespace: String,
        cuts: [Int],
        boundary: Int
    ) async -> (hasCandidate: Bool, tailBudget: ByteCount) {
        let leaseID = hold(nil)
        let prompt = PromptInput(
            input: LMInput(tokens: MLXArray(tokens.map(Int32.init))),
            tokens: tokens,
            renderedCount: tokens.count,
            carriesMoreThanTokens: false,
            echoedPrefix: nil,
            endsWithThinking: false,
            prefixAnswer: "",
            media: .text,
            specialClosers: []
        )
        var plan = GenerationPlan()
        plan.findsAnchors = true
        let options = LaunchOptions(params: GenerateParameters(), keepsCache: true)
        var cached = CachedPrompt(cuts: cuts, boundary: boundary)
        planTail(&cached, guardState: guardState, namespace: namespace, prompt: prompt, plan: plan, options: options)
        let outcome = (cached.tailCandidate != nil, cached.tailBudget)
        await keep(tokens: [], namespace: nil, releasing: leaseID, epoch: modelEpoch)
        return outcome
    }

    func probeDeferredMissLifecycle(
        namespace: String,
        tokens: [Int],
        staleEpoch: Bool
    ) async throws -> (deltaBeforeSettle: CacheTelemetry?, missesAfterSettle: Int, pendingCount: Int) {
        _ = promptCaches.takeTelemetryDelta()
        var plan = GenerationPlan()
        plan.findsAnchors = true
        let claim = try claimCache(namespace, plan: plan, tokens: tokens, mediaEnd: 0, boundary: tokens.count - 1)
        let before = promptCaches.takeTelemetryDelta()
        let releaseEpoch = staleEpoch ? ModelEpoch(modelEpoch.rawValue + 1) : modelEpoch
        await keep(tokens: tokens, namespace: nil, releasing: claim.leaseID, epoch: releaseEpoch)
        return (before, promptCaches.telemetry.misses, pendingTailMisses.count)
    }
}

@Suite("Qwen4 tail checkpoint audit regressions: invalidation, sharedA budget, zero-copy guard, telemetry, reentrancy, isolation and headroom", .serialized)
struct W41Qwen4TailCheckpointAuditTests {
    private func makeFixture() throws -> (PromptCache, PromptCache, [Int]) {
        let model = try Qwen4TestFixtures.makeMoeVL()
        let ids = (0 ..< 1026).map { $0 % 100 + 1 }
        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(ids.map(Int32.init)), into: PromptCache(try model.newCache(parameters: nil)),
            plan: CachedPrompt(tailBudget: ByteCount(1 << 28), boundary: 1025), model: model, prefill: PrefillParameters())
        let tail = try #require(head.anchors.first)
        return (tail, try #require(head.kept), Array(ids.prefix(1025)))
    }

    private func makeEngine(promptCacheBytes: Int = 1 << 28, enabled: Bool = true) async throws -> MLXInferenceEngine {
        var config = EngineConfiguration(promptCacheBytes: promptCacheBytes)
        config.promptCacheTail = enabled
        let engine = MLXInferenceEngine(config)
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen4-tail-audit"), model: try Qwen4TestFixtures.makeMoeVL(),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        return engine
    }

    private func makeSharedALayers(tokens: Int) -> [SharedALoRALayerPrefill] {
        [SharedALoRALayerPrefill(
            layerIndex: 0,
            preNormK0: MLXArray.zeros([1, 2, tokens, 16], dtype: .float32),
            v0: MLXArray.zeros([1, 2, tokens, 16], dtype: .float32),
            uK: nil,
            uV: nil
        )]
    }

    @Test("F1: evictNamespace and evictPrefix clear qwenTail with active roots, absent roots, and missed prefix walks")
    func evictNamespaceAndPrefixInvalidateTail() throws {
        let (tail, terminal, ids) = try makeFixture()
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 28))
        tree.tailEvictFirst = true
        tree.store("ns-a", tokens: ids, cache: terminal)
        let trieBytes = tree.byteCount
        tree.store("ns-b", tokens: ids, cache: terminal)
        tree.storeTail(tail, tokens: ids, namespace: "ns-a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail?.namespace == "ns-a")

        _ = tree.evictNamespace("ns-b")
        #expect(tree.qwenTail?.namespace == "ns-a")
        #expect(tree.evictPrefix([999, 998], in: "ns-a") == .zero)
        #expect(tree.qwenTail?.namespace == "ns-a")

        let evictionsBeforeShort = tree.evictions
        let freedShort = tree.evictPrefix(Array(ids.prefix(64)), in: "ns-a")
        #expect(freedShort == trieBytes + tail.byteCount)
        #expect(tree.qwenTail == nil)
        #expect(tree.evictions > evictionsBeforeShort)
        #expect(tree.byteCount == .zero)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        tree.store("ns-a", tokens: ids, cache: terminal)
        tree.storeTail(tail, tokens: ids, namespace: "ns-a", epoch: ModelEpoch(1))
        let freedLong = tree.evictPrefix(Array(ids.prefix(768)), in: "ns-a")
        #expect(freedLong == trieBytes + tail.byteCount)
        #expect(tree.qwenTail == nil)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        tree.store("ns-a", tokens: ids, cache: terminal)
        tree.storeTail(tail, tokens: ids, namespace: "ns-a", epoch: ModelEpoch(1))
        let freedNamespace = tree.evictNamespace("ns-a")
        #expect(freedNamespace == trieBytes + tail.byteCount)
        #expect(tree.qwenTail == nil)
        #expect(tree.byteCount == .zero)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("F1: evictNamespace and evictPrefix clear qwenTail even when roots are absent or the prefix walk misses")
    func evictAbsentRootAndMissedWalkClearsTail() throws {
        let (tail, _, ids) = try makeFixture()
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 28))
        tree.tailEvictFirst = true
        let orphan = Qwen4TailCheckpoint(
            namespace: "orphan", epoch: ModelEpoch(1), tokens: Array(ids.prefix(512)), cache: tail, bytes: tail.byteCount)
        tree.qwenTail = orphan
        let evictionsBefore = tree.evictions
        let freedAbsentNs = tree.evictNamespace("orphan")
        #expect(freedAbsentNs == tail.byteCount)
        #expect(tree.qwenTail == nil)
        #expect(tree.evictions == evictionsBefore + 1)
        #expect(tree.byteCount == .zero)
        #expect(tree.snapshotByteCount == .zero)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        tree.qwenTail = orphan
        #expect(tree.evictPrefix([], in: "orphan") == .zero)
        #expect(tree.qwenTail != nil)
        let freedAbsentPrefix = tree.evictPrefix(Array(ids.prefix(32)), in: "orphan")
        #expect(freedAbsentPrefix == tail.byteCount)
        #expect(tree.qwenTail == nil)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        let unrelated = PromptCacheTreeTests().cache([200, 201, 202])
        tree.store("miss-root", tokens: [200, 201, 202], cache: unrelated)
        let rootBytes = tree.byteCount
        tree.qwenTail = Qwen4TailCheckpoint(
            namespace: "miss-root", epoch: ModelEpoch(1), tokens: Array(ids.prefix(512)), cache: tail, bytes: tail.byteCount)
        let freedMissedWalk = tree.evictPrefix(Array(ids.prefix(768)), in: "miss-root")
        #expect(freedMissedWalk == tail.byteCount)
        #expect(tree.qwenTail == nil)
        #expect(tree.byteCount == rootBytes)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("F2: sharedA combined budget refuses tail overflow, allows tight replacement, and evicts qwenTail before trimming sharedA")
    func sharedACombinedBudgetAndDisposableFirstEviction() throws {
        let (tail, terminal, ids) = try makeFixture()
        let sharedLayers = makeSharedALayers(tokens: 64)
        let sharedBytes = ByteCount(sharedLayers.reduce(0) { $0 + $1.byteCount })
        #expect(sharedBytes > .zero)

        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 28))
        tree.tailEvictFirst = true
        tree.store("a", tokens: ids, cache: terminal)
        let stock = tree.byteCount
        tree.storeSharedAPrefix(
            baseNamespace: "a", fingerprint: "fp", tokens: Array(1 ... 64), layers: sharedLayers, tenantID: "t1")
        #expect(tree.sharedA.byteCount == sharedBytes)

        tree.rebudget(stock + sharedBytes + tail.byteCount - 1)
        #expect(tree.tailRoom == tail.byteCount - 1)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail == nil)
        #expect(tree.byteCount + tree.sharedA.byteCount <= tree.byteBudget)

        tree.rebudget(stock + sharedBytes + tail.byteCount)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail?.namespace == "a")
        #expect(tree.tailRoom == .zero)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(2))
        #expect(tree.qwenTail?.epoch == ModelEpoch(2))
        #expect(tree.byteCount + tree.sharedA.byteCount == tree.byteBudget)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        tree.rebudget(stock + sharedBytes)
        #expect(tree.qwenTail == nil)
        #expect(tree.sharedA.byteCount == sharedBytes)
        #expect(tree.leaves().count == 1)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        tree.rebudget(stock + sharedBytes + tail.byteCount)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail != nil)
        let incoming = PromptCacheTreeTests().cache([1, 2, 3, 4])
        #expect(incoming.byteCount <= tail.byteCount)
        tree.store("b", tokens: [1, 2, 3, 4], cache: incoming)
        #expect(tree.qwenTail == nil)
        #expect(tree.sharedA.byteCount == sharedBytes)
        #expect(tree.storedPrefix(of: [1, 2, 3, 4], in: "b") == 4)
        #expect(tree.byteCount + tree.sharedA.byteCount <= tree.byteBudget)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }
}

extension W41Qwen4TailCheckpointAuditTests {
    @Test("F5: incompatible schedule, step size, chunking, or active pacer rejects tail reuse without copying layers")
    func incompatibleScheduleRejectsWithoutCopying() async throws {
        let spy = CopyCountingKVCache(offset: 512)
        let cache = PromptCache([spy])
        cache.tailStride = 512
        let tokens = Array(1 ... 512)
        let prompt = tokens + [7, 8]
        let slot = Qwen4TailCheckpoint(
            namespace: "a", epoch: ModelEpoch(1), tokens: tokens, cache: cache, bytes: ByteCount(1024))

        for badFirst in [0, 512, 1023, 1537] {
            #expect(!slot.matchesSchedule(first: badFirst, prefill: PrefillParameters(), hasPacer: false))
            #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: badFirst) == nil)
        }
        #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: 1024, prefill: PrefillParameters(stepSize: 256)) == nil)
        #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: 1024, prefill: PrefillParameters(chunking: .remainder)) == nil)
        #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: 1024, prefill: PrefillParameters(chunking: .unchunked)) == nil)
        #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: 1024, hasPacer: true) == nil)
        #expect(slot.candidate(for: prompt, namespace: "b", epoch: ModelEpoch(1), first: 1024) == nil)
        #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(2), first: 1024) == nil)
        #expect(slot.candidate(for: [999] + tokens, namespace: "a", epoch: ModelEpoch(1), first: 1024) == nil)
        cache.tailStride = nil
        #expect(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: 1024) == nil)
        #expect(spy.copyCount == 0)

        cache.tailStride = 512
        #expect(slot.matchesSchedule(first: 1024, prefill: PrefillParameters(), hasPacer: false))
        let cloned = try #require(slot.candidate(for: prompt, namespace: "a", epoch: ModelEpoch(1), first: 1024))
        #expect(cloned.tailStride == 512)
        #expect(spy.copyCount == 1)

        let engine = try await makeEngine()
        defer { await engine.unload() }
        let prefix = String(repeating: "ab", count: 512)
        await engine.pace(with: PrefillPacer(directive: { .normal }, pause: { _ in }))
        _ = try await engine.generate(request: greedy(prefix + "x", key: "normal", maxTokens: 2))
        let unthrottled = try await engine.generate(request: greedy(prefix + "y", key: "normal", maxTokens: 2))
        #expect(unthrottled.cachedPromptTokens == 512)
        _ = try await engine.generate(request: greedy(prefix + "x", key: "paced", maxTokens: 2))
        await engine.pace(with: PrefillPacer(directive: { .paced }, pause: { _ in }))
        let throttled = try await engine.generate(request: greedy(prefix + "z", key: "paced", maxTokens: 2))
        #expect(throttled.cachedPromptTokens == 0)
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }

    @Test("F7: kv_inspect report reconciles qwenTail bytes and snapshot counts across all, filtered, and tail-only namespaces")
    func kvInspectReconcilesTailAcrossNamespaces() throws {
        let (tail, terminal, ids) = try makeFixture()
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 28))
        tree.tailEvictFirst = true
        tree.store("a", tokens: ids, cache: terminal)
        let trieA = tree.byteCount
        tree.store("b", tokens: ids, cache: terminal)
        let trieB = tree.byteCount - trieA
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))

        let full = tree.report(namespace: nil)
        #expect(full.bytes == tree.byteCount)
        #expect(full.namespaces.map(\.name) == ["a", "b"])
        #expect(full.namespaces.reduce(ByteCount.zero) { $0 + $1.bytes } == full.bytes)
        let nsA = try #require(full.namespaces.first)
        let nsB = try #require(full.namespaces.last)
        #expect(nsA.bytes == trieA + tail.byteCount)
        #expect(nsA.snapshots == 2)
        #expect(nsB.bytes == trieB)
        #expect(nsB.snapshots == 1)

        let onlyA = tree.report(namespace: "a")
        #expect(onlyA.namespaces.count == 1)
        #expect(onlyA.namespaces[0].bytes == trieA + tail.byteCount)
        #expect(onlyA.namespaces[0].snapshots == 2)
        let onlyB = tree.report(namespace: "b")
        #expect(onlyB.namespaces.count == 1)
        #expect(onlyB.namespaces[0].bytes == trieB)
        #expect(tree.report(namespace: "missing").namespaces.isEmpty)

        tree.qwenTail = Qwen4TailCheckpoint(
            namespace: "tail-only", epoch: ModelEpoch(1), tokens: Array(ids.prefix(512)), cache: tail, bytes: tail.byteCount)
        let withTailOnly = tree.report(namespace: nil)
        #expect(withTailOnly.namespaces.map(\.name) == ["a", "b", "tail-only"])
        #expect(withTailOnly.namespaces.reduce(ByteCount.zero) { $0 + $1.bytes } == withTailOnly.bytes)
        let filteredTailOnly = tree.report(namespace: "tail-only")
        #expect(filteredTailOnly.namespaces.count == 1)
        #expect(filteredTailOnly.namespaces[0].bytes == tail.byteCount)
        #expect(filteredTailOnly.namespaces[0].snapshots == 1)
        #expect(tree.report(namespace: "a").namespaces.map(\.name) == ["a"])
    }

    @Test("F8: planTail rejects stale epoch, container, cacheFence, and modified model after route suspension")
    func planTailGuardsReentrancyState() async throws {
        let engine = try await makeEngine()
        defer { await engine.unload() }
        let prefix = String(repeating: "ab", count: 512)
        _ = try await engine.generate(request: greedy(prefix + "x", key: "guard", maxTokens: 2))
        let epoch = await engine.modelEpoch
        let container = try #require(await engine.container)
        let fence = await engine.modelFacts.cacheFence
        let editTokens = ByteTokenizer().encode(text: prefix + "y", addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]

        let valid = GenerationGuard(epoch: epoch, container: container, expectedFence: fence, adapter: nil)
        let ok = await engine.probePlanTail(guardState: valid, tokens: editTokens, namespace: "guard", cuts: [1024], boundary: 1025)
        #expect(ok.hasCandidate)

        let staleEpoch = GenerationGuard(epoch: ModelEpoch(epoch.rawValue + 1), container: container, expectedFence: fence, adapter: nil)
        let badEpoch = await engine.probePlanTail(guardState: staleEpoch, tokens: editTokens, namespace: "guard", cuts: [1024], boundary: 1025)
        #expect(!badEpoch.hasCandidate)

        let staleFence = GenerationGuard(epoch: epoch, container: container, expectedFence: fence - 1, adapter: nil)
        let badFence = await engine.probePlanTail(guardState: staleFence, tokens: editTokens, namespace: "guard", cuts: [1024], boundary: 1025)
        #expect(!badFence.hasCandidate)

        let otherContainer = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "other"), model: try Qwen4TestFixtures.makeMoeVL(),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer()))
        let staleContainer = GenerationGuard(epoch: epoch, container: otherContainer, expectedFence: fence, adapter: nil)
        let badContainer = await engine.probePlanTail(guardState: staleContainer, tokens: editTokens, namespace: "guard", cuts: [], boundary: 1025)
        #expect(badContainer.tailBudget == .zero)

        await engine.record(.learned(epoch) { $0.deltas["probe"] = AppliedDelta() })
        let modified = await engine.probePlanTail(guardState: valid, tokens: editTokens, namespace: "guard", cuts: [1024], boundary: 1025)
        #expect(!modified.hasCandidate)
        await engine.record(.learned(epoch) { $0.deltas.removeAll() })
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }
}

extension W41Qwen4TailCheckpointAuditTests {
    @Test("DJ-19 & DJ-21: two-tenant cross-namespace isolation and X-Cache-Store off prevent tail reuse and storage")
    func crossNamespaceIsolationAndNoStorePolicy() async throws {
        let engine = try await makeEngine()
        let fresh = try await makeEngine(promptCacheBytes: 0, enabled: false)
        defer {
            await engine.unload()
            await fresh.unload()
        }
        let secretA = String(repeating: "a1", count: 512)
        let secretB = String(repeating: "b2", count: 512)

        var noStoreHeaders = HTTPFields()
        noStoreHeaders[PromptCacheKey.cacheStoreHeader] = "off"
        let noStoreReq = PromptCacheKey.scoped(greedy(secretA + "x", key: "tenant-a", maxTokens: 2), headers: noStoreHeaders)
        #expect(noStoreReq.cacheKey == nil)
        let noStoreOut = try await engine.generate(request: noStoreReq)
        #expect(noStoreOut.cachedPromptTokens == 0)
        #expect(await engine.promptCacheReport(namespace: nil).bytes == .zero)
        #expect(await engine.readPromptCaches { $0.qwenTail == nil })

        var noStoreSettings = GenerationPlan.Settings()
        noStoreSettings.cacheStorePolicy = CacheStorePolicy.fromHeader("off")
        #expect(GenerationPlan.cacheNamespace(
            greedy(secretA + "x", key: "tenant-a", maxTokens: 2), noStoreSettings,
            cacheEnabled: true, media: .text, sameEpoch: true) == nil)

        _ = try await engine.generate(request: greedy(secretA + "x", key: "tenant-a", maxTokens: 2))
        #expect(await engine.readPromptCaches { $0.qwenTail?.namespace == "tenant-a" })

        let crossTenantEdit = try await engine.generate(request: greedy(secretA + "y", key: "tenant-b", maxTokens: 2))
        let freshEditA = try await fresh.generate(request: greedy(secretA + "y", key: nil, maxTokens: 2))
        #expect(crossTenantEdit.cachedPromptTokens == 0)
        #expect(crossTenantEdit.generatedText == freshEditA.generatedText)

        let noStoreEdit = PromptCacheKey.scoped(greedy(secretA + "z", key: "tenant-a", maxTokens: 2), headers: noStoreHeaders)
        let noStoreEditOut = try await engine.generate(request: noStoreEdit)
        #expect(noStoreEditOut.cachedPromptTokens == 0)

        _ = try await engine.generate(request: greedy(secretB + "x", key: "tenant-b", maxTokens: 2))
        let reverseCross = try await engine.generate(request: greedy(secretB + "y", key: "tenant-a", maxTokens: 2))
        let freshEditB = try await fresh.generate(request: greedy(secretB + "y", key: nil, maxTokens: 2))
        #expect(reverseCross.cachedPromptTokens == 0)
        #expect(reverseCross.generatedText == freshEditB.generatedText)
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }

    @Test("F4: long prefill at 8192+ tokens drops disposable tail under tight headroom and preserves it under relaxed headroom", arguments: [false, true])
    func longPrefillHeadroomBehavior(tightHeadroom: Bool) async throws {
        let engine = try await makeEngine()
        defer { await engine.unload() }
        let prefix = String(repeating: "ab", count: 4096)
        let initial = try await engine.generate(request: greedy(prefix + "x", key: "long", maxTokens: 2))
        #expect(initial.promptTokens >= MemoryDirective.longContextTokens)
        #expect(initial.cachedPromptTokens == 0)
        #expect(await engine.readPromptCaches { $0.qwenTail?.tokens.count } == 7680)

        if tightHeadroom {
            await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(15 << 30)) }
            _ = await engine.apply(.tight)
            #expect(await engine.readPromptCaches { $0.qwenTail != nil })
        }

        let edit = greedy(prefix + "y", key: "long", maxTokens: 2)
        let changed = try await engine.generate(request: edit)
        #expect(changed.cachedPromptTokens == (tightHeadroom ? 0 : 7680))
        if !tightHeadroom {
            let repeated = try await engine.generate(request: edit)
            #expect(repeated.cachedPromptTokens == 8193)
            #expect(changed.generatedText == repeated.generatedText)
        }
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }

    private func makeSnapshotCache(offset: Int, floatCount: Int, stride: Int? = nil) -> PromptCache {
        let layer = ArraysCache(size: 1)
        layer[0] = MLXArray.zeros([floatCount], dtype: .float32)
        layer.offset = offset
        eval(layer)
        let cache = PromptCache([layer])
        cache.tailStride = stride
        return cache
    }

    private func makeExactSharedALayers(tokens: Int, width: Int) -> [SharedALoRALayerPrefill] {
        [SharedALoRALayerPrefill(
            layerIndex: 0,
            preNormK0: MLXArray.zeros([1, 1, tokens, width], dtype: .float32),
            v0: MLXArray.zeros([1, 1, tokens, width], dtype: .float32),
            uK: nil,
            uV: nil
        )]
    }

    @Test("F2: keepSnapshot at a matched interior prefix enforces combined byteCount + sharedA budget and drops qwenTail first")
    func interiorKeepSnapshotEnforcesCombinedSharedABudget() throws {
        let tokens = Array(1 ... 10)
        var tree = PromptCacheTree(byteBudget: ByteCount(80))
        tree.tailEvictFirst = true
        tree.store("a", tokens: tokens, cache: makeSnapshotCache(offset: 10, floatCount: 8))
        tree.storeTail(makeSnapshotCache(offset: 5, floatCount: 4, stride: 5), tokens: tokens, namespace: "a", epoch: ModelEpoch(1))
        tree.storeSharedAPrefix(
            baseNamespace: "a", fingerprint: "fp1", tokens: [1, 2], layers: makeExactSharedALayers(tokens: 2, width: 2), tenantID: "t1")
        #expect(tree.byteCount == ByteCount(48))
        #expect(tree.sharedA.byteCount == ByteCount(32))

        tree.store("a", tokens: Array(1 ... 5), cache: makeSnapshotCache(offset: 5, floatCount: 8))
        #expect(tree.qwenTail == nil)
        #expect(tree.byteCount == ByteCount(64))
        #expect(tree.sharedA.byteCount == .zero)
        #expect(tree.byteCount + tree.sharedA.byteCount <= tree.byteBudget)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        var splitShared = PromptCacheTree(byteBudget: ByteCount(80))
        splitShared.tailEvictFirst = true
        splitShared.store("a", tokens: tokens, cache: makeSnapshotCache(offset: 10, floatCount: 8))
        splitShared.storeTail(makeSnapshotCache(offset: 5, floatCount: 4, stride: 5), tokens: tokens, namespace: "a", epoch: ModelEpoch(1))
        splitShared.storeSharedAPrefix(
            baseNamespace: "a", fingerprint: "fp1", tokens: [1, 2], layers: makeExactSharedALayers(tokens: 2, width: 1), tenantID: "t1")
        splitShared.storeSharedAPrefix(
            baseNamespace: "a", fingerprint: "fp2", tokens: [3, 4], layers: makeExactSharedALayers(tokens: 2, width: 1), tenantID: "t2")
        #expect(splitShared.sharedA.byteCount == ByteCount(32))

        splitShared.store("a", tokens: Array(1 ... 5), cache: makeSnapshotCache(offset: 5, floatCount: 8))
        #expect(splitShared.qwenTail == nil)
        #expect(splitShared.byteCount == ByteCount(64))
        #expect(splitShared.sharedA.byteCount == ByteCount(16))
        #expect(splitShared.byteCount + splitShared.sharedA.byteCount == splitShared.byteBudget)
        #expect(splitShared.checkInvariants(leases: 0).isEmpty)

        var pinned = PromptCacheTree(byteBudget: ByteCount(63))
        pinned.tailEvictFirst = true
        pinned.store("a", tokens: tokens, cache: makeSnapshotCache(offset: 10, floatCount: 8))
        pinned.storeTail(makeSnapshotCache(offset: 5, floatCount: 4, stride: 5), tokens: tokens, namespace: "a", epoch: ModelEpoch(1))
        let held = try pinned.required("a", for: tokens + [11])
        pinned.store("a", tokens: Array(1 ... 5), cache: makeSnapshotCache(offset: 5, floatCount: 8))
        #expect(pinned.qwenTail == nil)
        #expect(pinned.byteCount == ByteCount(32))
        #expect(pinned.byteCount + pinned.sharedA.byteCount <= pinned.byteBudget)
        #expect(pinned.checkInvariants(leases: 1).isEmpty)
        _ = consume held
        #expect(pinned.checkInvariants(leases: 0).isEmpty)
    }
}

extension W41Qwen4TailCheckpointAuditTests {
    private func leaseHit(_ tree: inout PromptCacheTree, namespace: String, tokens: [Int], deferMiss: Bool = false) -> Bool {
        switch tree.lease(namespace, for: tokens, deferMiss: deferMiss) {
        case .some(let lease):
            _ = consume lease
            return true
        case .none:
            return false
        }
    }

    @Test("F7: deferred tail miss stays monotonic across interleaved telemetry drains without swallowing subsequent misses")
    func deferredTailMissMonotonicTelemetryAcrossDrains() throws {
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 20))
        tree.store("a", tokens: [1, 2, 3, 4], cache: PromptCacheTreeTests().cache([1, 2, 3, 4]))
        _ = tree.takeTelemetryDelta()

        #expect(!leaseHit(&tree, namespace: "a", tokens: [9, 8, 7], deferMiss: true))
        let deferredDrain = tree.takeTelemetryDelta()
        #expect(deferredDrain == nil)

        tree.settleDeferredAccess(hit: true)
        let rawTailHitDelta = tree.takeTelemetryDelta()
        let tailHitDelta = try #require(rawTailHitDelta)
        #expect(tailHitDelta.hits == 1)
        #expect(tailHitDelta.misses == 0)

        #expect(!leaseHit(&tree, namespace: "a", tokens: [9, 8, 7]))
        let rawGenuineMissDelta = tree.takeTelemetryDelta()
        let genuineMissDelta = try #require(rawGenuineMissDelta)
        #expect(genuineMissDelta.hits == 0)
        #expect(genuineMissDelta.misses == 1)

        #expect(!leaseHit(&tree, namespace: "a", tokens: [9, 8, 7], deferMiss: true))
        let cancelPreDrain = tree.takeTelemetryDelta()
        #expect(cancelPreDrain == nil)
        tree.settleDeferredAccess(hit: false)
        let rawCancelMissDelta = tree.takeTelemetryDelta()
        let cancelMissDelta = try #require(rawCancelMissDelta)
        #expect(cancelMissDelta.hits == 0)
        #expect(cancelMissDelta.misses == 1)

        #expect(leaseHit(&tree, namespace: "a", tokens: [1, 2, 3, 4, 5], deferMiss: true))
        let rawOrdinaryHitDelta = tree.takeTelemetryDelta()
        let ordinaryHitDelta = try #require(rawOrdinaryHitDelta)
        #expect(ordinaryHitDelta.hits == 1)
        #expect(ordinaryHitDelta.misses == 0)
        #expect(tree.telemetry.hits == 2)
        #expect(tree.telemetry.misses == 2)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("F7: engine deferred tail miss settles once on early release or cancel and ignores stale epochs")
    func engineDeferredMissSettlesOnEarlyReleaseAndIgnoresStaleEpoch() async throws {
        let engine = try await makeEngine()
        defer { await engine.unload() }
        let cancelOutcome = try await engine.probeDeferredMissLifecycle(namespace: "reentry", tokens: [1, 2, 3, 4], staleEpoch: false)
        #expect(cancelOutcome.deltaBeforeSettle == nil)
        #expect(cancelOutcome.missesAfterSettle == 1)
        #expect(cancelOutcome.pendingCount == 0)

        let staleOutcome = try await engine.probeDeferredMissLifecycle(namespace: "reentry", tokens: [1, 2, 3, 4], staleEpoch: true)
        #expect(staleOutcome.deltaBeforeSettle == nil)
        #expect(staleOutcome.missesAfterSettle == 1)
        #expect(staleOutcome.pendingCount == 0)
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }
}
