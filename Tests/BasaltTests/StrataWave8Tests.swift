import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("StrataWave8CPUTests")
struct StrataWave8CPUTests {
    @Test("F71: LoopThinkingPhaseTracker tracks think spans and rewinds adaptiveSkipPos")
    func phaseTrackerAndRewind() {
        var tracker = LoopThinkingPhaseTracker(startTokenId: 100, endTokenId: 101)
        let prefill = tracker.observe(tokens: [10, 100, 11, 12], pos0: 0, isDecode: false, adaptiveEnabled: true)
        #expect(prefill.thinkFlags == [0.0, 1.0, 1.0, 1.0])
        #expect(!prefill.adaptiveT1)

        let close = tracker.observe(tokens: [101], pos0: 4, isDecode: true, adaptiveEnabled: true)
        #expect(close.thinkFlags == [0.0])
        #expect(close.afterCloseFlags == [1.0])
        #expect(close.adaptiveT1)
        #expect(tracker.adaptiveSkipPos == 4)

        tracker.rewind(to: 3)
        #expect(tracker.adaptiveSkipPos == Int.max)
        #expect(tracker.thinkAfter.count == 3)
        let inside = tracker.observe(tokens: [13], pos0: 3, isDecode: true, adaptiveEnabled: true)
        #expect(inside.thinkFlags == [1.0])
        #expect(!inside.adaptiveT1)
    }

    @Test("F74: LoopedRequestConfig resolves direct T1 bypass and isolates cache loopKey")
    func loopedRequestConfigAndLoopKey() {
        let reqDefault = LoopedRequestConfig()
        let base = reqDefault.resolved(defaultPasses: 3, defaultCDOmega: 0.15, defaultCDThinking: true)
        #expect(base.activePasses == 3)
        #expect(base.cdOmega == 0.15)
        #expect(base.cdThinking)
        #expect(base.loopKey >= 2)

        let t1 = LoopedRequestConfig(enableThinking: false, reasoningEffort: "none")
            .resolved(defaultPasses: 3, defaultCDOmega: 0.15, defaultCDThinking: true, directT1: true)
        #expect(t1.activePasses == 1)
        #expect(t1.cdOmega == 0.0)
        #expect(t1.loopKey == 1)

        let unloaded = ResolvedLoopedSettings.cacheKey(
            loaded: false, activePasses: 3, cdOmega: 0.15, cdThinking: true,
            thinkStartTokenId: 248_068, thinkEndTokenId: 248_069
        )
        #expect(unloaded == 0)

        let otherOmega = LoopedRequestConfig(loopCDOmega: 0.25)
            .resolved(defaultPasses: 3, defaultCDOmega: 0.15, defaultCDThinking: true)
        #expect(otherOmega.loopKey >= 2)
        #expect(otherOmega.loopKey != base.loopKey)
    }

    @Test("F77: PLEConvKernelWeightPlan validates dtypes and narrows F32/BF16 RNE to F16")
    func pleConvWeightValidationAndRNE() throws {
        let f32TieEven: [Float] = [1.0, 1.0 + Float(1) / 2048.0, 1.0 + Float(3) / 2048.0, -2.5]
        var f32Bytes: [UInt8] = []
        for val in f32TieEven {
            var le = val.bitPattern.littleEndian
            withUnsafeBytes(of: &le) { f32Bytes.append(contentsOf: $0) }
        }
        let narrowedF32 = try PLEConvKernelWeightPlan.narrowToF16Bits(type: .f32, raw: f32Bytes.span.bytes, count: 4)
        #expect(narrowedF32.count == 4)
        #expect(narrowedF32[1] == Float16(1.0).bitPattern)
        #expect(narrowedF32[2] == Float16(1.0 + Float(4) / 2048.0).bitPattern)

        let bfBits: [UInt16] = [0x3F80, 0x4000, 0xBF80]
        var bfBytes: [UInt8] = []
        for val in bfBits {
            var le = val.littleEndian
            withUnsafeBytes(of: &le) { bfBytes.append(contentsOf: $0) }
        }
        let narrowedBF = try PLEConvKernelWeightPlan.narrowToF16Bits(type: .bf16, raw: bfBytes.span.bytes, count: 3)
        #expect(narrowedBF == [Float16(1.0).bitPattern, Float16(2.0).bitPattern, Float16(-1.0).bitPattern])

        let layout = GGUFQwen4ExpLayout()
        let plan = try layout.validatedPLEConvWeight(
            GGUFTensor(name: "blk.0.engram.ple_conv1d.weight", type: .f32, dims: [4, 256], offset: 0)
        )
        #expect(plan == .narrowF32)

        #expect(throws: BasaltError.self) {
            _ = try layout.validatedPLEConvWeight(
                GGUFTensor(name: "blk.0.engram.ple_conv1d.weight", type: .q4_0, dims: [4, 256], offset: 0)
            )
        }
    }

    @Test("F79: CostLearner and SpeculativeCostFile persist strata-draft-costs v2")
    func costLearnerAndPersistence() throws {
        var learner = SpeculativeCostLearner()
        for t in 1 ... 4 {
            for i in 0 ..< 10 {
                learner.add(bucket: 0, width: t, ms: Double(2 + t) + Double(i) * 0.01)
                learner.add(bucket: 2, width: t, ms: Double(4 + t) + Double(i) * 0.01)
            }
        }
        let row0 = learner.table(bucket: 0, minN: 3)
        #expect(row0.count == 4)
        #expect(zip(row0, row0.dropFirst()).allSatisfy { $0 <= $1 })
        let verdict = learner.check(minRounds: 20, minN: 3)
        #expect(verdict.ready)
        #expect(!verdict.disturbed)

        let dir = FileManager.default.temporaryDirectory.appending(path: "sw8-costs-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appending(path: "draft_costs.txt")
        let exported = try #require(learner.toCostFile(key: "modelA", minN: 3))
        try exported.write(to: file)
        let loaded = try SpeculativeCostFile.read(from: file, key: "modelA")
        #expect(loaded.tables[0].count == 4)
        #expect(loaded.tables[2].count == 4)

        #expect(throws: BasaltError.self) { _ = try SpeculativeCostFile.read(from: file, key: "wrongKey") }
        let badFile = dir.appending(path: "bad_costs.txt")
        try Data("strata-draft-costs 2\nkey modelA\nbadline\nend\n".utf8).write(to: badFile)
        #expect(throws: BasaltError.self) { _ = try SpeculativeCostFile.read(from: badFile, key: "modelA") }
    }

    @Test("F79+F80: DraftPolicy calibration, TrigramSuffixIndex ways=4, and DraftPolicyOptions")
    func draftPolicyTrigramAndCLIOptions() throws {
        var policy = SpeculativeCostPolicy(margin: 0.03)
        policy.setFixedCosts([10.0, 12.0, 14.0, 16.0, 18.0])
        policy.observeProbs([0.92, 0.91, 0.12], accepted: 2)
        #expect(policy.draftRate(probability: 0.92) > 0.85)
        #expect(policy.draftRate(probability: 0.12) < 0.25)

        var chainState = SpeculativeCostPolicy.ChainState()
        #expect(policy.keepDraft(&chainState, index: 0, probability: 0.95, cap: 5))
        #expect(!policy.keepDraft(&chainState, index: 2, probability: 0.10, cap: 5))

        let pick = policy.choose(mtpWidth: 1, lookupCount: 4, matchLength: 16)
        #expect(pick.useLookup)
        #expect(pick.width >= 2)

        var index = TrigramSuffixIndex(capacityTokens: 64)
        index.append([1, 2, 3, 10, 11, 1, 2, 3, 20, 21, 1, 2, 3])
        let extraProposal = index.proposeAfter([20, 21], maxCount: 2)
        #expect(!extraProposal.tokens.isEmpty)
        #expect(index.tokenCount == 13)

        let suffixK = policy.chain(mtpWidth: 2, mtpJointProb: 0.95, suffixAvailable: 3, matchLength: 16)
        #expect(suffixK > 0)

        let opts = try DraftPolicyOptions.parse(["--draft-costs", "/tmp/c.txt", "--draft-policy-margin", "0.08", "--lookup-chain", "--loop-direct-t1"])
        try opts.validate()
        var cfg = EngineConfiguration.standard
        opts.configure(&cfg)
        #expect(cfg.draftCostsPath == "/tmp/c.txt")
        #expect(cfg.draftPolicyMargin == 0.08)
        #expect(cfg.lookupChain)
        #expect(cfg.loopDirectT1)
    }
}
