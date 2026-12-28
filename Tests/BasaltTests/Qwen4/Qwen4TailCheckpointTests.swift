import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen4 tail checkpoints preserve the edited prefill schedule", .serialized)
struct Qwen4TailCheckpointTests {
    @Test("Only the opt-in engine replays an aligned edit from cold start and ordinary repeats take precedence", arguments: [false, true])
    func engineReplay(enabled: Bool) async throws {
        var config = EngineConfiguration(promptCacheBytes: 1 << 28)
        config.promptCacheTail = enabled
        let engine = MLXInferenceEngine(config)
        defer { await engine.unload() }
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen4-tail"), model: try Qwen4TestFixtures.makeMoeVL(),
            processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
        let prefix = String(repeating: "ab", count: 512)
        let initial = try await engine.generate(request: greedy(prefix + "x", key: "tail", maxTokens: 2))
        #expect(initial.cachedPromptTokens == 0)
        let afterInitial = await engine.readPromptCaches { $0.telemetry }
        #expect(afterInitial.hits == 0)
        #expect(afterInitial.misses == 1)
        let reportAfterInitial = await engine.promptCacheReport(namespace: nil)
        #expect(reportAfterInitial.namespaces.reduce(ByteCount.zero) { $0 + $1.bytes } == reportAfterInitial.bytes)
        let edit = greedy(prefix + "y", key: "tail", maxTokens: 2)
        let changed = try await engine.generate(request: edit)
        #expect(changed.cachedPromptTokens == (enabled ? 512 : 0))
        let afterEdit = await engine.readPromptCaches { $0.telemetry }
        #expect(afterEdit.hits == (enabled ? 1 : 0))
        #expect(afterEdit.misses == (enabled ? 1 : 2))
        let repeated = try await engine.generate(request: edit)
        #expect(repeated.cachedPromptTokens == 1025)
        #expect(changed.generatedText == repeated.generatedText)
        let afterRepeat = await engine.readPromptCaches { $0.telemetry }
        #expect(afterRepeat.hits == (enabled ? 2 : 1))
        #expect(await engine.checkInvariants(idle: true).isEmpty)
        await engine.dropPromptCaches()
        #expect(await engine.checkInvariants(idle: true).isEmpty)
        let cleared = try await engine.generate(request: edit)
        #expect(cleared.cachedPromptTokens == 0)
    }

    private func fixture() throws -> (Qwen4MoeVLModel, PromptCache, PromptCache, [Int]) {
        let model = try Qwen4TestFixtures.makeMoeVL()
        let ids = (0 ..< 1026).map { $0 % 100 + 1 }
        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(ids.map(Int32.init)), into: PromptCache(try model.newCache(parameters: nil)),
            plan: CachedPrompt(tailBudget: ByteCount(1 << 28), boundary: 1025), model: model, prefill: PrefillParameters())
        let tail = try #require(head.anchors.first)
        #expect(head.anchors.count == 1)
        #expect(tail.tokenCount == 512)
        return (model, tail, try #require(head.kept), Array(ids.prefix(1025)))
    }

    @Test("A compatible fork restores identical logits and leaves the original snapshot unmodified")
    func replay() throws {
        let (model, tail, terminal, ids) = try fixture()
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 28))
        tree.tailEvictFirst = true
        tree.store("a", tokens: ids, cache: terminal)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        let slot = try #require(tree.qwenTail)
        let edit = Array(ids.prefix(1024)) + [71, 72]
        let candidate = try #require(slot.candidate(for: edit, namespace: "a", epoch: ModelEpoch(1), first: 1024))
        var plan = CachedPrompt(tailCandidate: candidate, cuts: [1024], boundary: 1025)
        let resolved = plan.resolveTail(prefill: PrefillParameters(), enabled: true)
        #expect(resolved)
        let hit = try #require(plan.reuse)
        #expect(hit.reusedTokens == 512)
        func logits(_ cache: PromptCache, _ plan: CachedPrompt) throws -> MLXArray {
            _ = try HybridPrefixSnapshot.prefillHead(MLXArray(edit.map(Int32.init)), into: cache,
                plan: plan, model: model, prefill: PrefillParameters())
            return model(TinyHybrid.row([72]), cache: cache.layers)
        }
        let stock = try logits(PromptCache(model.newCache(parameters: nil)), CachedPrompt(cuts: [1024], boundary: 1025))
        let restored = try logits(hit.cache, plan)
        #expect(arrayEqual(stock, restored).item(Bool.self))
        #expect(slot.cache.tokenCount == 512)
        let second = try #require(slot.candidate(for: edit, namespace: "a", epoch: ModelEpoch(1), first: 1024))
        let replayed = try logits(second, CachedPrompt(reuse: (second, 512), cuts: [1024], boundary: 1025))
        #expect(arrayEqual(stock, replayed).item(Bool.self))
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("Changes to schedule, prefix, epoch, pacer or namespace reject the extra snapshot")
    func incompatibility() throws {
        let (_, tail, _, ids) = try fixture()
        let slot = Qwen4TailCheckpoint(namespace: "a", epoch: ModelEpoch(1), tokens: Array(ids.prefix(512)), cache: tail, bytes: tail.byteCount)
        #expect(slot.candidate(for: ids, namespace: "b", epoch: ModelEpoch(1), first: 1024) == nil)
        #expect(slot.candidate(for: ids, namespace: "a", epoch: ModelEpoch(2), first: 1024) == nil)
        #expect(slot.candidate(for: [44] + ids, namespace: "a", epoch: ModelEpoch(1), first: 1024) == nil)
        #expect(slot.candidate(for: ids, namespace: "a", epoch: ModelEpoch(1), first: 1024, hasPacer: true) == nil)
        #expect(slot.candidate(for: ids, namespace: "a", epoch: ModelEpoch(1), first: 1024, prefill: PrefillParameters(stepSize: 256)) == nil)
        for cut in [512, 1023, 1537] {
            #expect(slot.candidate(for: ids, namespace: "a", epoch: ModelEpoch(1), first: cut) == nil)
            var plan = CachedPrompt(tailCandidate: tail, cuts: [cut], boundary: 1600)
            let cutResolved = plan.resolveTail(prefill: PrefillParameters(), enabled: true)
            #expect(!cutResolved)
            #expect(plan.reuse == nil)
        }
        var custom = CachedPrompt(tailCandidate: tail, cuts: [1024], boundary: 1025)
        let customResolved = custom.resolveTail(prefill: PrefillParameters(stepSize: 256), enabled: true)
        #expect(!customResolved)
        #expect(custom.reuse == nil)
    }

    @Test("Only one tail is charged and memory pressure releases it before ordinary entries")
    func eviction() throws {
        let (_, tail, terminal, ids) = try fixture()
        var tree = PromptCacheTree(byteBudget: ByteCount(1 << 28))
        tree.store("a", tokens: ids, cache: terminal)
        tree.store("b", tokens: ids, cache: terminal)
        let stock = tree.byteCount
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail == nil)
        tree.tailEvictFirst = true
        for key in ["a", "b"] {
            tree.storeTail(tail, tokens: ids, namespace: key, epoch: ModelEpoch(1))
            #expect(tree.qwenTail?.namespace == key)
            #expect(tree.byteCount == stock + tail.byteCount)
        }
        tree.rebudget(stock)
        #expect(tree.qwenTail == nil)
        #expect(tree.byteCount == stock)
        #expect(tree.leaves().count == 2)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail == nil)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
        tree.rebudget(stock + tail.byteCount, anchorLimit: 1, snapshotByteBudget: stock)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail == nil)
        tree.rebudget(stock + tail.byteCount, anchorLimit: 1, snapshotByteBudget: stock + tail.byteCount)
        tree.storeTail(tail, tokens: ids, namespace: "a", epoch: ModelEpoch(1))
        #expect(tree.qwenTail?.namespace == "a")
        #expect(tree.tailRoom == 0)
        tree.storeTail(tail, tokens: ids, namespace: "b", epoch: ModelEpoch(1))
        #expect(tree.qwenTail?.namespace == "b")
        #expect(tree.byteCount == stock + tail.byteCount)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
        tree.removeAll()
        #expect(tree.byteCount == 0)
        #expect(tree.qwenTail == nil)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }
}

extension Qwen4TailCheckpointTests {
    @Test("Text-only Qwen4ExpModel replays a fixed-step tail edit with bit-exact chunk schedule and GDN/QSA state across remainder lengths")
    func qwen4ExpModelFixedStepParity() throws {
        let model = Qwen4ExpModel(try Qwen4TestFixtures.makeMoeVL().configuration)
        for remainder in [1, 2, 510, 512, 513] {
            let expected: [Range<Int>] = remainder == 1 ? [] : [0 ..< (remainder - 1)]
            let actual = model.buildPrefillChunkRanges(
                total: remainder, stepSize: 512, reserved: 1, tailTokens: 0, tailStart: remainder, preserveTrailingSplit: true)
            #expect(actual == expected)
        }
        let ids = (0 ..< 1024).map { $0 % 100 + 1 }
        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(ids.map(Int32.init)), into: PromptCache(try model.newCache(parameters: nil)),
            plan: CachedPrompt(tailBudget: ByteCount(1 << 28), boundary: 1023), model: model, prefill: PrefillParameters())
        let tail = try #require(head.anchors.first)
        #expect(tail.tokenCount == 512 && tail.tailStride == 512 && tail.tailSchedule == .fixedStep)
        let slot = Qwen4TailCheckpoint(namespace: "a", epoch: ModelEpoch(1), tokens: Array(ids.prefix(512)), cache: tail, bytes: tail.byteCount)
        for cut in [513, 514, 1022, 1024] {
            let edit = Array(ids.prefix(cut)) + [71, 72]
            let cand = try #require(slot.candidate(for: edit, namespace: "a", epoch: ModelEpoch(1), first: cut))
            var plan = CachedPrompt(tailCandidate: cand, cuts: [cut], boundary: cut + 1)
            let ok = plan.resolveTail(prefill: PrefillParameters(), enabled: true)
            #expect(ok)
            let hit = try #require(plan.reuse)
            let stockCache = PromptCache(try model.newCache(parameters: nil))
            _ = try HybridPrefixSnapshot.prefillHead(
                MLXArray(edit.map(Int32.init)), into: stockCache,
                plan: CachedPrompt(cuts: [cut], boundary: cut + 1), model: model, prefill: PrefillParameters())
            _ = try HybridPrefixSnapshot.prefillHead(
                MLXArray(edit.map(Int32.init)), into: hit.cache, plan: plan, model: model, prefill: PrefillParameters())
            let stockLogits = model(TinyHybrid.row([72]), cache: stockCache.layers)
            let restoredLogits = model(TinyHybrid.row([72]), cache: hit.cache.layers)
            #expect(arrayEqual(stockLogits, restoredLogits).item(Bool.self))
            for (sLayer, rLayer) in zip(stockCache.layers, hit.cache.layers) {
                for (sArr, rArr) in zip(sLayer.innerState(), rLayer.innerState()) {
                    #expect(arrayEqual(sArr, rArr).item(Bool.self))
                }
            }
        }
    }

    @Test("Text-only Qwen4ExpModel replays an aligned edit from cold start in engine with greedy parity and rejects custom schedules")
    func qwen4ExpModelEngineReplay() async throws {
        let model = Qwen4ExpModel(try Qwen4TestFixtures.makeMoeVL().configuration)
        let prefix = String(repeating: "ab", count: 512)
        func run(enabled: Bool) async throws -> (editCached: Int, editText: String, repeatCached: Int, repeatText: String, hits: Int, misses: Int) {
            var config = EngineConfiguration(promptCacheBytes: 1 << 28)
            config.promptCacheTail = enabled
            let engine = MLXInferenceEngine(config)
            defer { await engine.unload() }
            await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
            await engine.attach(ModelContainer(context: ModelContext(
                configuration: ModelConfiguration(id: "tiny-qwen4-exp-tail"), model: model,
                processor: ByteInputProcessor(), tokenizer: ByteTokenizer())))
            let initial = try await engine.generate(request: greedy(prefix + "x", key: "exp", maxTokens: 3))
            #expect(initial.cachedPromptTokens == 0)
            let edit = greedy(prefix + "y", key: "exp", maxTokens: 3)
            let changed = try await engine.generate(request: edit)
            let repeated = try await engine.generate(request: edit)
            let telemetry = await engine.readPromptCaches { $0.telemetry }
            #expect(await engine.checkInvariants(idle: true).isEmpty)
            return (changed.cachedPromptTokens, changed.generatedText, repeated.cachedPromptTokens, repeated.generatedText, telemetry.hits, telemetry.misses)
        }
        let off = try await run(enabled: false)
        let on = try await run(enabled: true)
        #expect(off.editCached == 0 && on.editCached == 512)
        #expect(off.repeatCached == 1025 && on.repeatCached == 1025)
        #expect(off.editText == on.editText && on.editText == on.repeatText)
        #expect(off.hits == 1 && off.misses == 2 && on.hits == 2 && on.misses == 1)
        #expect(!Qwen4TailCheckpoint.matchesSchedule(offset: 512, stride: 512, first: 1022, prefill: PrefillParameters(stepSize: 256), schedule: .fixedStep))
        #expect(!Qwen4TailCheckpoint.matchesSchedule(offset: 512, stride: 512, first: 1022, prefill: PrefillParameters(), hasPacer: true, schedule: .fixedStep))
        #expect(!Qwen4TailCheckpoint.matchesSchedule(offset: 512, stride: 512, first: 1022, prefill: PrefillParameters(chunking: .remainder), schedule: .fixedStep))
    }
}
