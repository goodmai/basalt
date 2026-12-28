import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Qwen4 tail checkpoints preserve the edited prefill schedule", .serialized)
struct Qwen4TailCheckpointTests {
    @Test("Only the opt-in engine replays an aligned edit and ordinary repeats take precedence", arguments: [false, true])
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
        _ = try await engine.generate(request: greedy("warm", key: "tail", maxTokens: 2))
        let initial = try await engine.generate(request: greedy(prefix + "x", key: "tail", maxTokens: 2))
        #expect(initial.cachedPromptTokens == 0)
        let edit = greedy(prefix + "y", key: "tail", maxTokens: 2)
        let changed = try await engine.generate(request: edit)
        #expect(changed.cachedPromptTokens == (enabled ? 512 : 0))
        let repeated = try await engine.generate(request: edit)
        #expect(repeated.cachedPromptTokens == 1025)
        #expect(changed.generatedText == repeated.generatedText)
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
        let candidate = try #require(slot.candidate(for: edit, namespace: "a", epoch: ModelEpoch(1)))
        var plan = CachedPrompt(tailCandidate: candidate, cuts: [1024], boundary: 1025)
        plan.resolveTail(prefill: PrefillParameters(), enabled: true)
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
        let second = try #require(slot.candidate(for: edit, namespace: "a", epoch: ModelEpoch(1)))
        let replayed = try logits(second, CachedPrompt(reuse: (second, 512), cuts: [1024], boundary: 1025))
        #expect(arrayEqual(stock, replayed).item(Bool.self))
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }

    @Test("Changes to schedule, prefix, epoch or namespace reject the extra snapshot")
    func incompatibility() throws {
        let (_, tail, _, ids) = try fixture()
        let slot = Qwen4TailCheckpoint(namespace: "a", epoch: ModelEpoch(1), tokens: Array(ids.prefix(512)), cache: tail, bytes: tail.byteCount)
        #expect(slot.candidate(for: ids, namespace: "b", epoch: ModelEpoch(1)) == nil)
        #expect(slot.candidate(for: ids, namespace: "a", epoch: ModelEpoch(2)) == nil)
        #expect(slot.candidate(for: [44] + ids, namespace: "a", epoch: ModelEpoch(1)) == nil)
        for cut in [512, 1023, 1537] {
            var plan = CachedPrompt(tailCandidate: tail, cuts: [cut], boundary: 1600)
            plan.resolveTail(prefill: PrefillParameters(), enabled: true)
            #expect(plan.reuse == nil)
        }
        var custom = CachedPrompt(tailCandidate: tail, cuts: [1024], boundary: 1025)
        custom.resolveTail(prefill: PrefillParameters(stepSize: 256), enabled: true)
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
        #expect(tree.checkInvariants(leases: 0).isEmpty)
        tree.removeAll()
        #expect(tree.byteCount == 0)
        #expect(tree.qwenTail == nil)
        #expect(tree.checkInvariants(leases: 0).isEmpty)
    }
}
