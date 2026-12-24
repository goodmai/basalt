import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Frontier 2027 M8 KV and Spec Core Tests")
struct Frontier2027M8KVAndSpecCoreTests {
    @Test("ClosedBookNotePlanner skips only archived source blocks after verified note closure and protects system, active, and recent windows")
    func closedBookProtectionAndSkipping() throws {
        let blocks = [
            ClosedBookKVBlock(blockIndex: 0, tokenRange: 0 ..< 16, role: .systemPrompt),
            ClosedBookKVBlock(blockIndex: 1, tokenRange: 16 ..< 48, role: .sourceDocument, noteGroupID: 1),
            ClosedBookKVBlock(blockIndex: 2, tokenRange: 48 ..< 64, role: .sourceDocument, noteGroupID: 2),
            ClosedBookKVBlock(blockIndex: 3, tokenRange: 64 ..< 80, role: .sourceDocument, noteGroupID: nil),
            ClosedBookKVBlock(blockIndex: 4, tokenRange: 80 ..< 96, role: .verifiedNote, isVerifiedClosed: true, noteGroupID: 1),
            ClosedBookKVBlock(blockIndex: 5, tokenRange: 96 ..< 112, role: .activeNote, isVerifiedClosed: false, noteGroupID: 2),
            ClosedBookKVBlock(blockIndex: 6, tokenRange: 112 ..< 128, role: .recentWindow),
        ]
        let config = ClosedBookPlanConfig(systemPromptProtectedTokens: 16, recentWindowTokens: 16)
        let plan = try ClosedBookNotePlanner.plan(blocks: blocks, totalTokens: 128, closedNoteGroupIDs: [1, 2], config: config)
        #expect(plan.skipBlockRanges == [1 ..< 2])
        #expect(plan.skipTokenRanges == [16 ..< 48])
        #expect(plan.protectedBlockIndices == [0, 2, 3, 4, 5, 6])
        #expect(plan.pinTokenRanges == [0 ..< 16, 80 ..< 96])
        #expect(plan.skippedTokenCount == 32)
        #expect(plan.retainedTokenCount == 96)
        #expect(ClosedBookNotePlanner.hasClosedNoteBlock(in: "<note>fact</note> answer"))
        #expect(!ClosedBookNotePlanner.hasClosedNoteBlock(in: "<note>open"))
        #expect(!ClosedBookNotePlanner.hasClosedNoteBlock(in: "<note>   </note>"))
    }

    @Test("ClosedBookNotePlanner rejects invalid windows, overlaps, and duplicates")
    func closedBookValidationErrors() {
        let valid = ClosedBookKVBlock(blockIndex: 0, tokenRange: 0 ..< 8, role: .sourceDocument, noteGroupID: 1)
        let overlap = ClosedBookKVBlock(blockIndex: 1, tokenRange: 4 ..< 12, role: .verifiedNote, isVerifiedClosed: true, noteGroupID: 1)
        let dup = ClosedBookKVBlock(blockIndex: 0, tokenRange: 8 ..< 16, role: .recentWindow)
        #expect(throws: ClosedBookPlanError.invalidTotalTokens) {
            _ = try ClosedBookNotePlanner.plan(blocks: [], totalTokens: -1, closedNoteGroupIDs: [])
        }
        #expect(throws: ClosedBookPlanError.overlappingOrUnsortedBlocks) {
            _ = try ClosedBookNotePlanner.plan(blocks: [valid, overlap], totalTokens: 16, closedNoteGroupIDs: [1])
        }
        #expect(throws: ClosedBookPlanError.duplicateBlockIndex(0)) {
            _ = try ClosedBookNotePlanner.plan(blocks: [valid, dup], totalTokens: 16, closedNoteGroupIDs: [])
        }
        #expect(throws: ClosedBookPlanError.invalidNoteTags) {
            _ = try ClosedBookNotePlanner.plan(blocks: [], totalTokens: 0, closedNoteGroupIDs: [], config: ClosedBookPlanConfig(openNoteTag: ""))
        }
    }

    @Test("HiDraftTierPlanner enforces exact strict weak ordering across 64 close scores, NaN rejection, and post-sort hysteresis")
    func hiDraftOrderingAndHysteresis() throws {
        var entries: [HiDraftKVEntry] = []
        for idx in 0 ..< 64 {
            entries.append(HiDraftKVEntry(
                entryID: UInt64(idx + 1),
                importanceScore: 1.0 + Double(idx % 8) * 1e-7,
                recencyRank: Double(idx % 4),
                byteSize: 10
            ))
        }
        let tiers = [HiDraftTierSpec(tierID: 0, rank: 0, budgetBytes: 160), HiDraftTierSpec(tierID: 1, rank: 1, budgetBytes: 640)]
        let forward = try HiDraftTierPlanner.plan(entries: entries, tiers: tiers)
        let reversed = try HiDraftTierPlanner.plan(entries: entries.reversed(), tiers: tiers)
        #expect(forward == reversed)
        #expect(forward.tierUsedBytes[0] == 160)
        #expect(forward.tierUsedBytes[1] == 480)
        #expect(forward.evictedEntryIDs.isEmpty)

        let badEntry = HiDraftKVEntry(entryID: 99, importanceScore: .nan, recencyRank: 1.0, byteSize: 8)
        #expect(throws: HiDraftPlannerError.nonFiniteValue(entryID: 99)) {
            _ = try HiDraftTierPlanner.plan(entries: [badEntry], tiers: tiers)
        }
        #expect(throws: HiDraftPlannerError.duplicateEntryID(1)) {
            _ = try HiDraftTierPlanner.plan(entries: [entries[0], entries[0]], tiers: tiers)
        }
        #expect(throws: HiDraftPlannerError.duplicateTierID(0)) {
            _ = try HiDraftTierPlanner.plan(entries: [], tiers: [tiers[0], tiers[0]])
        }
        #expect(throws: HiDraftPlannerError.invalidHysteresisEpsilon) {
            _ = try HiDraftTierPlanner.plan(entries: [], tiers: tiers, hysteresisEpsilon: .nan)
        }

        let hystEntries = [
            HiDraftKVEntry(entryID: 1, importanceScore: 0.90, recencyRank: 1, byteSize: 10, currentTierID: 0),
            HiDraftKVEntry(entryID: 2, importanceScore: 0.85, recencyRank: 1, byteSize: 10, currentTierID: nil),
            HiDraftKVEntry(entryID: 3, importanceScore: 0.84, recencyRank: 1, byteSize: 10, currentTierID: 0),
            HiDraftKVEntry(entryID: 4, importanceScore: 0.70, recencyRank: 1, byteSize: 10, currentTierID: 0),
        ]
        let hystPlan = try HiDraftTierPlanner.plan(
            entries: hystEntries,
            tiers: [HiDraftTierSpec(tierID: 0, rank: 0, budgetBytes: 20)],
            hysteresisEpsilon: 0.02
        )
        let retained = hystPlan.placements.first { $0.entryID == 3 }
        #expect(retained?.assignedTierID == 0)
        #expect(retained?.retainedByHysteresis == true)
        #expect(hystPlan.evictedEntryIDs.contains(2))
        #expect(hystPlan.evictedEntryIDs.contains(4))
    }
}

extension Frontier2027M8KVAndSpecCoreTests {
    @Test("MZEGate handles empty, singleton, extreme magnitude, zero and tiny temperatures, and rejects invalid inputs")
    func mzeEdgeCases() throws {
        #expect(throws: UncertaintyMathError.emptyLogits) {
            _ = try MZEGate.evaluate(logits: [])
        }
        #expect(throws: UncertaintyMathError.nonFiniteLogits) {
            _ = try MZEGate.evaluate(logits: [1.0, .nan])
        }
        #expect(throws: UncertaintyMathError.invalidTemperature) {
            _ = try MZEGate.evaluate(logits: [1.0, 2.0], config: MZEConfig(temperature: -1.0))
        }
        #expect(throws: UncertaintyMathError.invalidTemperature) {
            _ = try MZEGate.evaluate(logits: [1.0, 2.0], config: MZEConfig(temperature: .nan))
        }
        #expect(throws: UncertaintyMathError.invalidThreshold) {
            _ = try MZEGate.evaluate(logits: [1.0, 2.0], config: MZEConfig(maxNormalizedEntropy: 1.5))
        }

        let single = try MZEGate.evaluate(logits: [42.0])
        #expect(single.entropy == 0.0 && single.normalizedEntropy == 0.0 && single.accepted)

        let tied = try MZEGate.evaluate(logits: [1e4, 1e4], config: MZEConfig(temperature: 1.0, maxNormalizedEntropy: 0.5))
        #expect(abs(tied.entropy - log(2.0)) < 1e-12)
        #expect(abs(tied.normalizedEntropy - 1.0) < 1e-12)
        #expect(!tied.accepted)

        let sharp = try MZEGate.evaluate(logits: [1e4, -1e4], config: MZEConfig(temperature: 1.0, maxNormalizedEntropy: 0.1))
        #expect(sharp.entropy == 0.0 && sharp.normalizedEntropy == 0.0 && sharp.topTokenIndex == 0 && sharp.accepted)

        let tinyTau = try MZEGate.evaluate(logits: [1.0, 0.5, -2.0], config: MZEConfig(temperature: 1e-30, maxNormalizedEntropy: 0.1))
        #expect(tinyTau.entropy.isFinite && tinyTau.entropy == 0.0 && tinyTau.topTokenIndex == 0 && tinyTau.accepted)

        let greedy = try MZEGate.evaluate(logits: [0.1, 0.2, 0.2], config: MZEConfig(temperature: 0.0, maxNormalizedEntropy: 0.0))
        #expect(greedy.entropy == 0.0 && greedy.normalizedEntropy == 0.0 && greedy.topTokenIndex == 1 && greedy.accepted)

        let warmStart = MZEGate.predictDraftWarmStart(decisions: [sharp, tied])
        #expect(warmStart.shouldWarmStart && warmStart.predictedAcceptedPrefix == 1)
    }

    @Test("DraftAcceptanceTracker returns nil empirical rate when empty, validates counts, and maintains exact ring-buffer totals")
    func draftAcceptanceRingBufferAndPrior() throws {
        #expect(throws: UncertaintyMathError.invalidWindowSize) {
            _ = try DraftAcceptanceTracker(windowSize: 0)
        }
        #expect(throws: UncertaintyMathError.invalidPrior) {
            _ = try DraftAcceptanceTracker(windowSize: 4, prior: DraftAcceptancePrior(alpha: 0, beta: 1))
        }
        var tracker = try DraftAcceptanceTracker(windowSize: 2, prior: DraftAcceptancePrior(alpha: 2, beta: 2))
        let empty = tracker.snapshot()
        #expect(empty.empiricalAcceptRate == nil)
        #expect(abs(empty.posteriorMean - 0.5) < 1e-12)

        #expect(throws: UncertaintyMathError.invalidAcceptanceCounts) {
            try tracker.record(accepted: 3, proposed: 2)
        }
        try tracker.record(accepted: 2, proposed: 4)
        try tracker.record(accepted: 3, proposed: 3)
        let full = tracker.snapshot()
        #expect(full.totalAccepted == 5 && full.totalProposed == 7)
        #expect(abs((full.empiricalAcceptRate ?? 0) - 5.0 / 7.0) < 1e-12)

        try tracker.record(accepted: 1, proposed: 2)
        let wrapped = tracker.snapshot()
        #expect(wrapped.windowCount == 2 && wrapped.totalAccepted == 4 && wrapped.totalProposed == 5)
        tracker.reset()
        #expect(tracker.snapshot().empiricalAcceptRate == nil)
    }

    @Test("ElidedJSONSpecCore enforces depth caps, ref cycles, duplicate keys, scalar escaping, multi-EOS, and byte-exact round-trips")
    func elidedJSONValidationAndRoundTrip() throws {
        let tooDeep = String(repeating: "[", count: 129) + String(repeating: "]", count: 129)
        #expect(throws: ElidedJSONSpecError.nestingDepthExceeded(depth: 129, limit: 128)) {
            _ = try ElidedJSONSpecCore.parse(tooDeep, options: ElidedJSONSpecOptions(maxDepth: 128))
        }
        let defaultTooDeep = String(repeating: "{", count: 65) + String(repeating: "}", count: 65)
        #expect(throws: ElidedJSONSpecError.nestingDepthExceeded(depth: 65, limit: 64)) {
            _ = try ElidedJSONSpecCore.parse(defaultTooDeep)
        }
        #expect(throws: ElidedJSONSpecError.inputTooLarge(byteCount: 10, limit: 4)) {
            _ = try ElidedJSONSpecCore.parse("{\"a\":1234}", options: ElidedJSONSpecOptions(maxInputBytes: 4))
        }
        #expect(throws: ElidedJSONSpecError.unbalancedDelimiters) {
            _ = try ElidedJSONSpecCore.parse("{\"a\":[1,2}")
        }
        #expect(throws: ElidedJSONSpecError.unclosedString) {
            _ = try ElidedJSONSpecCore.parse("{\"a\":\"unterminated")
        }
        #expect(throws: ElidedJSONSpecError.duplicateKey("k")) {
            _ = try ElidedJSONSpecCore.parse("{\"k\":1,\"k\":2}")
        }
        #expect(throws: ElidedJSONSpecError.refCycleDetected("#/$defs/A")) {
            _ = try ElidedJSONSpecCore.parse("{\"$ref\":\"#/$defs/A\",\"$defs\":{\"A\":{\"$ref\":\"#/$defs/B\"},\"B\":{\"$ref\":\"#/$defs/A\"}}}")
        }
        #expect(throws: ElidedJSONSpecError.invalidEOSTokenID(-1)) {
            _ = try ElidedJSONSpecCore.parse("{}", options: ElidedJSONSpecOptions(eosTokenIDs: [-1]))
        }

        let wideArray = "[" + Array(repeating: "0", count: 4096).joined(separator: ",") + "]"
        #expect(throws: ElidedJSONSpecError.astNodeLimitExceeded(limit: 4096)) {
            _ = try ElidedJSONSpecCore.parse(wideArray)
        }

        let scalar = ElidedJSONSpecCore.encodeStringScalar("a\"b\\c\n\t\r\u{0007}")
        let parsedScalar = try ElidedJSONSpecCore.parse(scalar)
        #expect(parsedScalar.canonicalJSON == scalar)
        #expect(try ElidedJSONSpecCore.parse(ElidedJSONSpecCore.encodeBoolScalar(true)).canonicalJSON == "true")
        #expect(try ElidedJSONSpecCore.parse(ElidedJSONSpecCore.encodeNullScalar()).canonicalJSON == "null")

        let diamond = "{\"type\":\"object\",\"properties\":{\"x\":{\"$ref\":\"#/$defs/Leaf\"},\"y\":{\"$ref\":\"#/$defs/Leaf\"}},\"$defs\":{\"Leaf\":{\"type\":\"string\"}}}"
        let spec = try ElidedJSONSpecCore.parse(diamond, options: ElidedJSONSpecOptions(eosTokenIDs: [151645, 151643, 151645]))
        let reparsed = try ElidedJSONSpecCore.parse(spec.canonicalJSON, options: ElidedJSONSpecOptions(eosTokenIDs: spec.eosTokenIDs))
        #expect(reparsed.canonicalJSON == spec.canonicalJSON)
        #expect(reparsed.resolvedRefs == ["#/$defs/Leaf"])
        #expect(reparsed.eosTokenIDs == [151645, 151643])
    }
}

@Suite("Frontier 2027 M8 KV and Spec MLX Tests", .serialized)
struct Frontier2027M8KVAndSpecMLXTests {
    private static func sequentialGreedy(model: PHOTONModel, prompt: [Int], count: Int) throws -> [Int] {
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let promptTensor = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
        let logits = model.forward(promptTensor, cache: caches, mode: .hierGen)
        let first = MLX.argMax(logits[0, -1, 0...], axis: -1)
        eval(first)
        var pending = Int(first.item(Int32.self))
        var out: [Int] = []
        for _ in 0 ..< count {
            out.append(pending)
            let hidden = model.forwardSingleStepHidden(token: pending, caches: caches, mode: .hierGen)
            let nextID = MLX.argMax(model.projectLogits(hidden)[0, -1, 0...], axis: -1)
            eval(nextID)
            pending = Int(nextID.item(Int32.self))
        }
        return out
    }

    private static func gatedGreedy(
        model: PHOTONModel,
        drafter: PHOTONLevel0DFlashDrafter,
        prompt: [Int],
        count: Int,
        maxNormalizedEntropy: Double
    ) throws -> (tokens: [Int], draftSteps: Int, snapshot: DraftAcceptanceSnapshot) {
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let promptTensor = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
        let logits = model.forward(promptTensor, cache: caches, mode: .hierGen)
        let first = MLX.argMax(logits[0, -1, 0...], axis: -1)
        eval(first)
        var pending = Int(first.item(Int32.self))
        var tracker = try DraftAcceptanceTracker(windowSize: 16)
        var out: [Int] = []
        var draftSteps = 0
        let mzeConfig = MZEConfig(temperature: 1.0, maxNormalizedEntropy: maxNormalizedEntropy)
        while out.count < count {
            out.append(pending)
            if out.count >= count { break }
            let outcome = try MZESpeculativeVerifierMLX.draftAndVerifyPHOTONStep(
                model: model,
                drafter: drafter,
                caches: caches,
                request: MZESpeculativeStepRequest(anchorToken: pending, prefixTokens: [pending], mode: .hierGen, mzeConfig: mzeConfig),
                tracker: &tracker
            )
            if outcome.usedDraftStep { draftSteps += 1 }
            let res = outcome.verification
            let committed = res.chunkCompleted ? res.emittedTokens.count : res.acceptedDraftCount
            out.append(contentsOf: res.emittedTokens.prefix(min(committed, count - out.count)))
            guard out.count < count, let next = res.nextPendingToken else { break }
            pending = next
        }
        return (out, draftSteps, tracker.snapshot())
    }

    @Test("PHOTON TinyModel + Level-0 DFlash drafter preserve exact greedy parity with MZE gating and ClosedBook PagedKVCache bridges")
    func photonMZEParityAndClosedBookBridge() throws {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        var cfg = base.configuration
        cfg.chunkFactors = [4, 2]
        cfg.decodingMode = .hierGen
        let model = PHOTONModel(cfg)
        model.train(false)
        let drafter = PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: 2)
        drafter.train(false)
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]

        let expected = try Self.sequentialGreedy(model: model, prompt: prompt, count: 12)
        let permissive = try Self.gatedGreedy(model: model, drafter: drafter, prompt: prompt, count: 12, maxNormalizedEntropy: 1.0)
        let strict = try Self.gatedGreedy(model: model, drafter: drafter, prompt: prompt, count: 12, maxNormalizedEntropy: 0.0)
        #expect(permissive.tokens == expected)
        #expect(strict.tokens == expected)
        #expect(permissive.draftSteps > 0)
        #expect(strict.draftSteps == 0)
        #expect(strict.snapshot.empiricalAcceptRate == nil)

        let badLogits = MLXArray([Float(1.0), .nan, 2.0]).reshaped(1, 1, 3)
        #expect(throws: UncertaintyMathError.nonFiniteLogits) {
            _ = try MZESpeculativeVerifierMLX.evaluateDraftLogits(badLogits, slotIndex: 0)
        }

        let blockTokens = 16
        let blocks = [
            ClosedBookKVBlock(blockIndex: 0, tokenRange: 0 ..< 16, role: .systemPrompt),
            ClosedBookKVBlock(blockIndex: 1, tokenRange: 16 ..< 52, role: .sourceDocument, noteGroupID: 7),
            ClosedBookKVBlock(blockIndex: 2, tokenRange: 52 ..< 64, role: .verifiedNote, isVerifiedClosed: true, noteGroupID: 7),
        ]
        let plan = try ClosedBookNotePlanner.plan(
            blocks: blocks,
            totalTokens: 64,
            closedNoteGroupIDs: [7],
            config: ClosedBookPlanConfig(systemPromptProtectedTokens: 16, recentWindowTokens: 12)
        )
        let pins = ClosedBookKVBridge.pinRequests(for: plan, tokens: Array(0 ..< 64), namespace: "m8")
        #expect(pins.count == 2)
        #expect(pins[0].priority == .systemPrompt && pins[0].tokens.count == 16)
        #expect(pins[1].priority == .agentTool && pins[1].tokens.count == 64)

        let paged = PagedKVCache(blockTokens: blockTokens)
        let zeros = MLXArray.zeros([1, 2, 64, 4], dtype: .float32)
        _ = paged.update(keys: zeros, values: zeros)
        let skipRanges = ClosedBookKVBridge.validatedSkipRanges(for: paged, plan: plan)
        #expect(skipRanges == [1 ..< 3])

        let flatArray = "[" + Array(repeating: "0", count: 5000).joined(separator: ",") + "]"
        #expect(throws: ElidedJSONSpecError.astNodeLimitExceeded(limit: 4096)) {
            _ = try ElidedJSONSpecCore.parse(flatArray)
        }
        #expect(throws: ElidedJSONSpecError.containsNullByte) {
            _ = try ElidedJSONSpecCore.parse("{\"k\":\"a\\u0000b\"}")
        }
        let propRef = try ElidedJSONSpecCore.parse("{\"properties\":{\"$ref\":{\"type\":\"string\"}}}")
        #expect(propRef.resolvedRefs.isEmpty)
        let dupKey = "{\"a\":1,\"a\":2}"
        #expect(throws: ElidedJSONSpecError.self) {
            _ = try ElidedJSONSpecCore.parse(dupKey)
        }
        let bigKey = String(repeating: "a", count: 5000)
        let dag = "{\"big\":\"" + bigKey + "\",\"x\":{\"$ref\":\"#/big\"},\"r1\":{\"$ref\":\"#/x\"},\"r2\":{\"$ref\":\"#/x\"}}"
        let parsedDag = try ElidedJSONSpecCore.parse(dag)
        #expect(parsedDag.resolvedRefs.contains("#/x"))
    }
}
