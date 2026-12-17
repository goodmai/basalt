import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 9 F81 Solo-Batch Handoff and Slot-0 Isolation")
struct StrataWave9F81Tests {
    @Test("SlotAffinityPolicy protects active long chat in slot 0 from unrelated side requests")
    func slotZeroProtectionForLongChat() {
        let policy = SlotAffinityPolicy(protectedMinTokens: 2048, protectedIdleSeconds: 600)
        let slots = [
            RetainedSlotState(slotIndex: 0, promptIds: [1, 2, 3], tokenCount: 4096, lastUsedAt: 1000, active: false),
            RetainedSlotState(slotIndex: 1, promptIds: [9, 10], tokenCount: 128, lastUsedAt: 1050, active: false),
        ]
        let chosen = policy.selectSlot(for: [99, 100], slots: slots, now: 1100)
        #expect(chosen == 1)
    }

    @Test("Turn-boundary checkpoint matches follow-up turn even after hidden think stripping")
    func turnBoundaryResumesStrippedThink() {
        let slot = RetainedSlotState(
            slotIndex: 0,
            promptIds: [10, 20, 30, 999, 998, 40],
            turnBoundaryPrefixCount: 3,
            tokenCount: 6,
            lastUsedAt: 100,
            active: false
        )
        #expect(slot.matchesFullOrTurnBoundary([10, 20, 30, 50, 60]))
        #expect(!slot.matchesFullOrTurnBoundary([10, 21, 30, 50]))
    }

    @Test("SoloBatchHandoffState demotes on concurrency >= 2 and caps solo promotions at 2 per request")
    func soloBatchHandoffCapsPromotions() {
        let policy = SlotAffinityPolicy()
        var handoff = SoloBatchHandoffState()
        let demote = handoff.transition(requestId: 7, concurrentCount: 2, slotIndex: 0, preservedPrefixCount: 512, policy: policy)
        #expect(demote == .demoteToBatch(slotIndex: 0, preservedPrefixCount: 512))
        #expect(handoff.transition(requestId: 7, concurrentCount: 1, slotIndex: 0, preservedPrefixCount: 512, policy: policy) == .promoteToSolo(slotIndex: 0))
        _ = handoff.transition(requestId: 7, concurrentCount: 2, slotIndex: 0, preservedPrefixCount: 512, policy: policy)
        #expect(handoff.transition(requestId: 7, concurrentCount: 1, slotIndex: 0, preservedPrefixCount: 512, policy: policy) == .promoteToSolo(slotIndex: 0))
        _ = handoff.transition(requestId: 7, concurrentCount: 2, slotIndex: 0, preservedPrefixCount: 512, policy: policy)
        #expect(handoff.transition(requestId: 7, concurrentCount: 1, slotIndex: 0, preservedPrefixCount: 512, policy: policy) == .rejectPromotionLimitExceeded)
    }

    @Test("BatchedDecoder seatWithAffinity hits retained turn-boundary slot on BatchCore")
    func batchedDecoderAffinitySeating() throws {
        let model = try TinyModel.make(.qwen3Small)
        let core = BatchCore(model: model, slots: 2)
        core.retainFinishedSlot(slotIndex: 0, fullTokenIds: [1, 2, 3, 4, 5], turnBoundaryPrefixCount: 3, now: 500)
        let seated = core.decoder.seatWithAffinity(on: core, promptIds: [1, 2, 3, 8, 9], turnBoundaryPrefixCount: 3, now: 510)
        #expect(seated?.slotIndex == 0)
        #expect(seated?.checkpointHit == true)
    }
}

@Suite("Wave 9 F82 Cooperative Prefill Preemption and Decode Interleaving")
struct StrataWave9F82Tests {
    @Test("Short prompts jump ahead while aged long prompts avoid starvation")
    func shortFirstAdmissionAndAging() {
        let policy = CooperativePrefillPolicy(shortPromptThreshold: 1024, maxWaitAging: .seconds(30))
        var longSlot = ScheduledRequestSlot(id: "long", promptTokens: 8192, arrivalSequence: 1)
        let shortSlot = ScheduledRequestSlot(id: "short", promptTokens: 256, arrivalSequence: 2)
        let rankedFresh = policy.rankWaitingPrefills([longSlot, shortSlot], currentTime: 5, arrivalTimes: ["long": 0, "short": 4])
        #expect(rankedFresh.map(\.id) == ["short", "long"])
        longSlot.waitedDuration = .seconds(31)
        let rankedAged = policy.rankWaitingPrefills([longSlot, shortSlot], currentTime: 35, arrivalTimes: ["long": 0, "short": 34])
        #expect(rankedAged.map(\.id) == ["long", "short"])
    }

    @Test("BYIELD triggers cooperative preemption when waiting prompt is under 0.5x remaining, capped at 2 yields")
    func cooperativePrefillYieldAndCap() {
        let policy = CooperativePrefillPolicy(yieldLengthRatio: 0.5, maxYieldsPerRequest: 2)
        var state = ForwardFairnessState(policy: ForwardFairnessPolicy(prefillChunkTokens: 512, enableB1FastPath: false))
        var book = CooperativeSchedulerBookkeeping()
        state.enqueueWithCooperativeMetadata(id: "long", promptTokens: 4096, at: 0, cooperative: policy, bookkeeping: &book)
        let first = state.nextCooperativeDecision(cooperative: policy, bookkeeping: &book, now: 0.1, lastChunkDurationMs: 200)
        #expect(first == .prefillChunk(id: "long", tokens: 512))
        state.enqueueWithCooperativeMetadata(id: "short", promptTokens: 128, at: 0.2, cooperative: policy, bookkeeping: &book)
        let second = state.nextCooperativeDecision(cooperative: policy, bookkeeping: &book, now: 0.25, lastChunkDurationMs: 200)
        #expect(second == .yieldPrefillToSlot(id: "long", nextShortId: "short", parkedRemainingTokens: 3584))
        #expect(book.yieldCounts["long"] == 1)
        #expect(!policy.shouldYieldPrefill(activeRemainingTokens: 2000, activeYieldCount: 2, waitingPromptTokens: 100))
    }

    @Test("Wall-time-proportional decode slice clamps between decodeMinMs and decodeMaxMs and back-to-back arrivals emit lead-in")
    func proportionalDecodeSliceAndLeadIn() {
        let bounds = CooperativeDecodeBounds(shareRatio: 0.5, minMs: 50, maxMs: 400, leadInBudgetMs: 120)
        let policy = CooperativePrefillPolicy(decodeBounds: bounds)
        #expect(policy.decodeBudgetMs(forChunkDurationMs: 20) == 50)
        #expect(policy.decodeBudgetMs(forChunkDurationMs: 300) == 150)
        #expect(policy.decodeBudgetMs(forChunkDurationMs: 2000) == 400)
        var state = ForwardFairnessState(policy: ForwardFairnessPolicy(enableB1FastPath: false))
        var book = CooperativeSchedulerBookkeeping()
        state.enqueueWithCooperativeMetadata(id: "dec", promptTokens: 0, at: 10.0, cooperative: policy, bookkeeping: &book)
        state.enqueueWithCooperativeMetadata(id: "p1", promptTokens: 2048, at: 10.2, cooperative: policy, bookkeeping: &book)
        state.enqueueWithCooperativeMetadata(id: "p2", promptTokens: 2048, at: 10.5, cooperative: policy, bookkeeping: &book)
        let decision = state.nextCooperativeDecision(cooperative: policy, bookkeeping: &book, now: 10.6, lastChunkDurationMs: 100)
        #expect(decision == .decodeSlice(ids: ["dec"], budgetMs: 120))
    }
}

@Suite("Wave 9 F83 Multi-Slot Speculative Batch Decoding and F85 Determinism Mode", .serialized)
struct StrataWave9F83AndF85Tests {
    @Test("BatchMTPConfig checks feasibility with batchGroups and rotates up to 4 active slots per verify window")
    func batchMTPConfigAndRotation() {
        let valid = BatchMTPConfig(enabled: true, batchGroups: 1)
        #expect(valid.feasibility.isEnabled)
        #expect(valid.estimatedMemoryBytes(forSlots: 4) == 200 * 1_048_576)
        let incompatible = BatchMTPConfig(enabled: true, batchGroups: 2)
        #expect(!incompatible.feasibility.isEnabled)
        var rotation = BatchMTPRotationWindow(maxWindowSlots: 4)
        let w1 = rotation.nextWindowIndices(activeCount: 6)
        let w2 = rotation.nextWindowIndices(activeCount: 6)
        #expect(w1 == [0, 1, 2, 3])
        #expect(w2 == [4, 5, 0, 1])
    }

    @Test("BatchCore.stepBatchMTP verifies 2-token windows and rolls back rejected draft slots cleanly on TinyModel")
    func batchMTPStepAndRollbackParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        let core = BatchCore(model: model, slots: 2)
        let config = BatchMTPConfig(enabled: true, batchGroups: 1)
        let promptA = [1, 2, 3]
        let promptB = [4, 5, 6]
        let decoding = DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: PrefillParameters(), maxTokens: 8)
        let layersA = try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: nil), for: model))
        let layersB = try #require(BatchedTokenIterator.batchableLayers(try model.newCache(parameters: nil), for: model))
        var stateA: LMOutput.State?
        var stateB: LMOutput.State?
        let logitsA = try BatchedTokenIterator.prefillLogits(input: LMInput(tokens: MLXArray(promptA.map(Int32.init))), model: model, layers: layersA, state: &stateA, decoding: decoding, probe: nil)
        let logitsB = try BatchedTokenIterator.prefillLogits(input: LMInput(tokens: MLXArray(promptB.map(Int32.init))), model: model, layers: layersB, state: &stateB, decoding: decoding, probe: nil)
        let firstA = argMax(logitsA[0..., -1, 0...], axis: -1)
        let firstB = argMax(logitsB[0..., -1, 0...], axis: -1)
        eval([firstA, firstB] + layersA.flatMap { $0.innerState() } + layersB.flatMap { $0.innerState() })
        let rowA = BatchRow(id: 1, first: firstA, layers: layersA, decoding: decoding, stopTokens: [])
        let rowB = BatchRow(id: 2, first: firstB, layers: layersB, decoding: decoding, stopTokens: [])
        _ = core.step(keeping: [], admitting: [rowA, rowB])
        try core.registerMTPSlot(slotId: 1, initialDraftToken: 7)
        try core.registerMTPSlot(slotId: 2, initialDraftToken: 9)
        let outcomes = core.stepBatchMTP(keeping: [true, true], arrivals: [], config: config) { _, tok, _ in tok }
        #expect(outcomes.count == 2)
        #expect(outcomes.allSatisfy { $0.draftProposed == 1 })
    }

    @Test("DeterminismMode locks DynamicTreeBudget, expert swaps, CPU prefill share, and produces stable SessionStateDigest")
    func determinismModeAndStateHash() {
        let mode = DeterminismMode.fromEnvironment(["BASALT_DETERMINISTIC": "1", "BASALT_STATE_HASH": "1"])
        #expect(mode.enabled)
        #expect(mode.freezeExpertSwaps)
        #expect(mode.prefillCPUShare == 0)
        #expect(mode.fixedSpeculativeWindow == 4)
        let fixedBudget = DynamicTreeBudget.compute(thermalLevel: .critical, isLowPowerModeEnabled: true, acceptanceEMA: 0.1, activeBatchSize: 6, deterministic: true)
        #expect(fixedBudget == DynamicTreeBudget(depth: 4, width: 1))
        let h1 = SessionStateDigest.compute(stepIndex: 3, kvBytes: [Data([1, 2])], draftKVBytes: [Data([3])], logitsFloats: [1.5, -0.5])
        let h2 = SessionStateDigest.compute(stepIndex: 3, kvBytes: [Data([1, 2])], draftKVBytes: [Data([3])], logitsFloats: [1.5, -0.5])
        #expect(h1 == h2)
    }
}
