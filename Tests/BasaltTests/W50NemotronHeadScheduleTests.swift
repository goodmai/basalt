import BasaltCore
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltInference

@Suite(.serialized)
struct W50NemotronHeadScheduleTests {
    private static let boundary = 1_602
    private static let stride = 401

    private static func run(
        _ model: NemotronLightningModel, prompt: [Int32], plan: CachedPrompt, cache: PromptCache
    ) throws -> (ends: [Int], anchors: [PromptCache], next: MLXArray) {
        let processed = Mutex<[Int]>([])
        let prefill = PrefillParameters(progress: { count, _ in
            processed.withLock { $0.append(count) }
        })
        let ids = MLXArray(prompt)
        let result = try HybridPrefixSnapshot.prefillHead(
            ids, into: cache, plan: plan, model: model, prefill: prefill
        )
        try #require(result.start == boundary)
        let tail = ids[boundary...].reshaped(1, prompt.count - boundary)
        let next = model(tail, cache: cache.layers)[0, -1]
        eval(next)
        return (processed.withLock { $0 }, result.anchors, next)
    }

    @Test
    func observationAndEditedReplayUseOrdinaryChunks() throws {
        let model = try W42MultiFamilyTailCheckpointTests.makeNemotronLightning()
        model.train(false)
        let prompt = (0 ..< Self.boundary + 8).map { Int32(1 + $0 % 200) }
        let cold = CachedPrompt(boundary: Self.boundary)
        let observed = CachedPrompt(tailBudget: ByteCount(1 << 28), boundary: Self.boundary)
        let off = try Self.run(model, prompt: prompt, plan: cold, cache: PromptCache(model.newCache(parameters: nil)))
        let on = try Self.run(model, prompt: prompt, plan: observed, cache: PromptCache(model.newCache(parameters: nil)))
        #expect(off.ends == [401, 802, 1_203, 1_601])
        #expect(on.ends == off.ends)
        #expect(arrayEqual(off.next, on.next).item(Bool.self))
        try #require(on.anchors.count == 1)
        let anchor = try #require(on.anchors.first)
        try #require(anchor.tokenCount == 1_203 && anchor.tailStride == Self.stride)
        try #require(anchor.tailSchedule == .balanced)
        for cut in [1_540, 1_601] {
            var edited = prompt
            edited[cut] = 250
            let reference = try Self.run(model, prompt: edited, plan: cold, cache: PromptCache(model.newCache(parameters: nil)))
            let snapshot = PromptCache(anchor.layers.map { $0.copy() })
            snapshot.tailStride = anchor.tailStride
            snapshot.tailSchedule = anchor.tailSchedule
            var plan = CachedPrompt(tailCandidate: snapshot, cuts: [cut], boundary: Self.boundary)
            let hit = plan.resolveTail(prefill: PrefillParameters(), enabled: true)
            try #require(hit)
            try #require(plan.cuts.isEmpty && plan.reuse?.reusedTokens == 1_203)
            let resumed = try Self.run(model, prompt: edited, plan: plan, cache: snapshot)
            #expect(resumed.ends == [398])
            #expect(arrayEqual(resumed.next, reference.next).item(Bool.self))
        }
    }

    @Test
    func incompatibleTailLeavesOriginalForkUntouched() {
        let layer = NemotronMambaCache()
        layer.offset = 1_203
        let saved = PromptCache([layer])
        saved.tailStride = Self.stride
        for (cut, end) in [(1_200, Self.boundary), (1_203, Self.boundary), (1_540, 1_601)] {
            var plan = CachedPrompt(tailCandidate: saved, cuts: [cut], boundary: end)
            let hit = plan.resolveTail(prefill: PrefillParameters(), enabled: true)
            #expect(!hit)
            #expect(plan.cuts == [cut])
            #expect(plan.reuse == nil)
        }
    }
}
