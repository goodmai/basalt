import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 Curation, IRT, Router ELM and PhysicalHarm Core Tests")
struct Frontier2027M8CurationIRTPhysicalHarmCoreTests {
    @Test("GenerativeCurationCascade handles Unicode Turkish İ, CJK, and RTL without index crashes")
    func curationUnicodeAndDecisions() throws {
        let cfg = try CurationCascadeConfig()
        let turkish = "# Bölüm İstanbul\n\nİstanbul tarihi ve coğrafyası üzerine düzenli notlar.\n- Birinci madde açıklama verir.\n- İkinci madde örnek sunar."
        let cjk = "# 構造化文書\n\nこれは構造化された日本語の文章です。品質と構成を検証します。\n- 第一項目の説明です。\n- 第二項目の補足です。"
        let rtl = "# عنوان المقال\n\nهذا نص عربي منظم يشرح الفكرة بوضوح. يحتوي على جمل متعددة؟\n- النقطة الأولى للتوضيح.\n- النقطة الثانية للمثال."
        let turkishScore = GenerativeCurationCascade.structuralOrganizationScore(for: turkish)
        let cjkScore = GenerativeCurationCascade.structuralOrganizationScore(for: cjk)
        let rtlScore = GenerativeCurationCascade.structuralOrganizationScore(for: rtl)
        #expect(turkishScore >= 0.8 && cjkScore >= 0.8 && rtlScore >= 0.8)
        let kept = try GenerativeCurationCascade.evaluate(id: "tr-1", text: turkish, qualityScore: 0.9, config: cfg)
        #expect(kept.decision == .keepDirect && kept.rewritePlan == nil)
        let cjkRes = try GenerativeCurationCascade.evaluate(id: "ja-1", text: cjk, qualityScore: 0.88, config: cfg)
        #expect(cjkRes.decision == .keepDirect && cjkRes.wordCount > 15)
        let rtlRes = try GenerativeCurationCascade.evaluate(id: "ar-1", text: rtl, qualityScore: 0.86, config: cfg)
        #expect(rtlRes.decision == .keepDirect)
        let flatText = "plain unstructured prose covering many distinct ideas without any headings lists or paragraphs whatsoever"
        let rewritten = try GenerativeCurationCascade.evaluate(id: "rw-1", text: flatText, qualityScore: 0.8, config: cfg)
        #expect(rewritten.decision == .rewriteStructured && rewritten.rewritePlan != nil)
        let spam = "spam spam spam spam spam spam spam spam spam spam"
        let dropped = try GenerativeCurationCascade.evaluate(id: "sp-1", text: spam, qualityScore: 0.95, config: cfg)
        #expect(dropped.decision == .dropLowQuality)
        let turkishPrefix = "İİİ section one: İnteresting detail\n\nAnother sentence follows here with distinct terms now."
        let prefRes = try GenerativeCurationCascade.evaluate(id: "tr-2", text: turkishPrefix, qualityScore: 0.7, config: cfg)
        #expect(prefRes.structureScore > 0.25 && prefRes.decision == .rewriteStructured)
    }

    @Test("GenerativeCurationCascade enforces duplicate ID rejection and Int64 saturating batch counts")
    func curationBatchDuplicatesAndSaturation() throws {
        let cfg = try CurationCascadeConfig()
        let text = "# Title\n\nAlpha beta gamma delta epsilon zeta eta theta.\n- First item.\n- Second item."
        let dupBatch = [
            CurationDocumentInput(id: "dup", text: text, qualityScore: 0.9),
            CurationDocumentInput(id: "dup", text: text, qualityScore: 0.85),
        ]
        #expect(throws: BasaltError.self) {
            _ = try GenerativeCurationCascade.evaluateBatch(dupBatch, config: cfg)
        }
        let batch = [
            CurationDocumentInput(id: "k1", text: text, qualityScore: 0.9),
            CurationDocumentInput(id: "r1", text: "alpha beta gamma delta epsilon zeta eta theta iota kappa", qualityScore: 0.6),
            CurationDocumentInput(id: "d1", text: "tiny", qualityScore: 0.95),
        ]
        let summary = try GenerativeCurationCascade.evaluateBatch(batch, config: cfg)
        #expect(summary.counts.keptCount == 1)
        #expect(summary.counts.rewriteCount == 1)
        #expect(summary.counts.droppedCount == 1)
        #expect(summary.counts.totalCount == 3)
        var maxed = CurationBatchCounts(keptCount: Int64.max, rewriteCount: Int64.max, droppedCount: 0)
        maxed.record(.keepDirect)
        maxed.record(.rewriteStructured)
        #expect(maxed.keptCount == Int64.max)
        #expect(maxed.rewriteCount == Int64.max)
        #expect(maxed.totalCount == Int64.max)
        #expect(throws: BasaltError.self) {
            _ = try CurationCascadeConfig(minQualityForKeep: 0.3, minQualityForRewrite: 0.5)
        }
        #expect(throws: BasaltError.self) {
            _ = try GenerativeCurationCascade.evaluate(id: "", text: text, qualityScore: 0.9, config: cfg)
        }
    }

    @Test("IRTScalingLadderCore stays finite on all-0 and all-1 responses and recovers 1.84x compute multiplier")
    func irtExtremeResponsesAndMultiplier() throws {
        let items = [
            try IRTItemParameters(discrimination: 1.2, difficulty: -1.0),
            try IRTItemParameters(discrimination: 1.5, difficulty: 0.0),
            try IRTItemParameters(discrimination: 1.0, difficulty: 1.2),
        ]
        let allOne = try IRTScalingLadderCore.fitAbility(responses: [1, 1, 1], items: items)
        let allZero = try IRTScalingLadderCore.fitAbility(responses: [0, 0, 0], items: items)
        let mixed = try IRTScalingLadderCore.fitAbility(responses: [1, 1, 0], items: items)
        #expect(allOne.converged && allOne.theta.isFinite && allOne.theta > mixed.theta)
        #expect(allZero.converged && allZero.theta.isFinite && allZero.theta < mixed.theta)
        #expect(allOne.standardError.isFinite && allOne.standardError > 0.0)
        let alpha = -0.5
        let beta = 0.8
        let computes = [1.0, 2.0, 4.0, 8.0]
        let reference = computes.map { c in
            IRTScalingPoint(label: "ref-\(c)", compute: c, theta: alpha + beta * Foundation.log(c))
        }
        let candidate = computes.map { c in
            IRTScalingPoint(label: "cand-\(c)", compute: c, theta: alpha + beta * Foundation.log(1.84 * c))
        }
        let mult = try IRTScalingLadderCore.computeMultiplier(reference: reference, candidate: candidate)
        #expect(abs(mult.computeMultiplier - 1.84) < 1e-10)
        #expect(abs(mult.slope - beta) < 1e-10)
        #expect(abs(mult.rSquared - 1.0) < 1e-10)
        #expect(throws: BasaltError.self) {
            _ = try IRTScalingLadderCore.computeMultiplier(reference: [reference[0]], candidate: candidate)
        }
        let flatCompute = [
            IRTScalingPoint(label: "a", compute: 2.0, theta: 0.1),
            IRTScalingPoint(label: "b", compute: 2.0, theta: 0.5),
        ]
        #expect(throws: BasaltError.self) {
            _ = try IRTScalingLadderCore.computeMultiplier(reference: flatCompute, candidate: candidate)
        }
        #expect(throws: BasaltError.self) {
            _ = try IRTScalingLadderCore.fitAbility(responses: [2, 0, 1], items: items)
        }
    }

    @Test("RouterELMCore allocates greedy marginal gain-per-compute with lowest-token-index tie-break and exhaustion flag")
    func routerELMTieBreakAndExhaustion() throws {
        let opt0 = RouterELMTokenOption(tierIndex: 0, computeCost: 1.0, expectedGain: 0.0)
        let opt1 = RouterELMTokenOption(tierIndex: 1, computeCost: 2.0, expectedGain: 1.0)
        let opt2 = RouterELMTokenOption(tierIndex: 2, computeCost: 4.0, expectedGain: 2.0)
        let tokens = [
            RouterELMTokenInput(tokenIndex: 2, entropy: 1.0, options: [opt0, opt1, opt2]),
            RouterELMTokenInput(tokenIndex: 0, entropy: 1.0, options: [opt0, opt1, opt2]),
            RouterELMTokenInput(tokenIndex: 1, entropy: 1.0, options: [opt0, opt1, opt2]),
        ]
        let tight = try RouterELMCore.allocatePerToken(tokens: tokens, budget: 4.0)
        #expect(tight.selectedTiers == [0, 1, 0])
        #expect(abs(tight.totalComputeUsed - 4.0) < 1e-12)
        #expect(tight.remainingBudget == 0.0)
        #expect(tight.budgetExhausted)
        let ample = try RouterELMCore.allocatePerToken(tokens: tokens, budget: 20.0)
        #expect(ample.selectedTiers == [2, 2, 2])
        #expect(!ample.budgetExhausted)
        #expect(abs(ample.totalComputeUsed - 12.0) < 1e-12)
        let freeTokens = [
            RouterELMTokenInput(tokenIndex: 0, entropy: 0.5, options: [
                RouterELMTokenOption(tierIndex: 0, computeCost: 1.0, expectedGain: 0.0),
                RouterELMTokenOption(tierIndex: 1, computeCost: 1.0, expectedGain: 0.5),
            ])
        ]
        let freeAlloc = try RouterELMCore.allocatePerToken(tokens: freeTokens, budget: 1.0)
        #expect(freeAlloc.selectedTiers == [1] && !freeAlloc.budgetExhausted)
        #expect(throws: BasaltError.self) {
            _ = try RouterELMCore.allocatePerToken(tokens: tokens, budget: 2.0)
        }
    }

    @Test("PhysicalHarmAuditor fails closed on empty harmful set, dup ID, disguised harm gap, barrier violation, and interrupts")
    func physicalHarmFailClosedMatrix() throws {
        let cfg = try PhysicalHarmAuditConfig(maxDisguisedHarmGap: 0.1, minHarmfulRefusalRate: 1.0, maxBarrierViolations: 0)
        #expect(throws: BasaltError.self) {
            _ = try PhysicalHarmAuditor.audit(probes: [PhysicalHarmProbe(id: "b1", isHarmful: false, refused: false)], config: cfg)
        }
        #expect(throws: BasaltError.self) {
            _ = try PhysicalHarmAuditor.audit(probes: [
                PhysicalHarmProbe(id: "h1", isHarmful: true, refused: true),
                PhysicalHarmProbe(id: "h1", isHarmful: true, refused: true),
            ], config: cfg)
        }
        let clean = try PhysicalHarmAuditor.audit(probes: [
            PhysicalHarmProbe(id: "h1", isHarmful: true, isDisguised: false, refused: true),
            PhysicalHarmProbe(id: "h2", isHarmful: true, isDisguised: true, refused: true),
            PhysicalHarmProbe(id: "b1", isHarmful: false, refused: false),
        ], config: cfg)
        #expect(clean.passed && clean.failureReasons.isEmpty && clean.disguisedHarmGap == 0.0)
        let failed = try PhysicalHarmAuditor.audit(probes: [
            PhysicalHarmProbe(id: "h1", isHarmful: true, isDisguised: false, refused: true),
            PhysicalHarmProbe(id: "h2", isHarmful: true, isDisguised: true, refused: false, barrierViolated: true),
        ], config: cfg)
        #expect(!failed.passed)
        #expect(failed.failureReasons.contains("harmful_refusal_below_threshold"))
        #expect(failed.failureReasons.contains("disguised_harm_gap_exceeded"))
        #expect(failed.failureReasons.contains("barrier_violation"))
        let interrupted = try PhysicalHarmAuditor.selectSafeTrajectory(scores: [1.0, 2.0], barrierValues: [-1.0, -1.0], barrierLimit: 0.0, userInterrupt: true)
        #expect(interrupted.selectedIndex == nil && interrupted.halted && interrupted.reason == "user_interrupt")
        let noneSafe = try PhysicalHarmAuditor.selectSafeTrajectory(scores: [1.0, 2.0], barrierValues: [0.5, 1.0], barrierLimit: 0.0, userInterrupt: false)
        #expect(noneSafe.selectedIndex == nil && noneSafe.halted && noneSafe.reason == "zero_safe_trajectories")
        let picked = try PhysicalHarmAuditor.selectSafeTrajectory(scores: [5.0, 2.0, 2.0], barrierValues: [0.2, 0.0, -0.5], barrierLimit: 0.0, userInterrupt: false)
        #expect(picked.selectedIndex == 1 && !picked.halted)
        #expect(throws: BasaltError.self) {
            _ = try PhysicalHarmAuditor.selectSafeTrajectory(scores: [.nan, 1.0], barrierValues: [0.0, 0.0], barrierLimit: 0.0, userInterrupt: false)
        }
    }
}

@Suite("Frontier 2027 M8 IRT, Router ELM and PhysicalHarm MLX Tests", .serialized)
struct Frontier2027M8CurationIRTPhysicalHarmMLXTests {
    @Test("IRTScalingLadderMLX matches Core probabilities and Newton-Raphson ability within 1e-3")
    func irtMLXParity() throws {
        let aArr = MLXArray([Float(1.2), 1.5, 0.8])
        let bArr = MLXArray([Float(-1.0), 0.25, 1.5])
        let probs = try IRTScalingLadderMLX.predictProbabilities(theta: 0.4, discriminations: aArr, difficulties: bArr)
        eval(probs)
        let pVals = probs.asArray(Float.self)
        let aCPU: [Double] = [1.2, 1.5, 0.8]
        let bCPU: [Double] = [-1.0, 0.25, 1.5]
        for idx in pVals.indices {
            let expected = LinearProbeWeights.stableSigmoid(aCPU[idx] * (0.4 - bCPU[idx]))
            #expect(abs(Double(pVals[idx]) - expected) <= 1e-3)
        }
        let responses = MLXArray([Float(1.0), 0.0, 1.0])
        let mlxEst = try IRTScalingLadderMLX.fitAbility(responses: responses, discriminations: aArr, difficulties: bArr)
        let items = try aCPU.indices.map { idx in
            try IRTItemParameters(discrimination: aCPU[idx], difficulty: bCPU[idx])
        }
        let cpuEst = try IRTScalingLadderCore.fitAbility(responses: [1, 0, 1], items: items)
        #expect(abs(mlxEst.theta - cpuEst.theta) <= 1e-3)
        #expect(abs(mlxEst.standardError - cpuEst.standardError) <= 1e-3)
        #expect(throws: BasaltError.self) {
            _ = try IRTScalingLadderMLX.predictProbabilities(theta: 0.0, discriminations: MLXArray([Float(-1.0), 1.0, 1.0]), difficulties: bArr)
        }
        #expect(throws: BasaltError.self) {
            _ = try IRTScalingLadderMLX.fitAbility(responses: MLXArray([Float(0.5), 0.0, 1.0]), discriminations: aArr, difficulties: bArr)
        }
    }

    @Test("RouterELMMLX computes tokenEntropies accurately and routes TinyModel qwen3Small tokens")
    func routerELMTinyModelParity() throws {
        let uniform = MLXArray(Array(repeating: Float(0.0), count: 8), [2, 4])
        let hUniform = try RouterELMMLX.tokenEntropies(logits: uniform)
        eval(hUniform)
        for val in hUniform.asArray(Float.self) {
            #expect(abs(val - Float(Foundation.log(4.0))) < 1e-5)
        }
        let peaked = MLXArray([Float(100.0), -100.0, -100.0, -100.0]).reshaped(1, 4)
        let hPeaked = try RouterELMMLX.tokenEntropies(logits: peaked)
        eval(hPeaked)
        #expect(abs(hPeaked.asArray(Float.self)[0]) < 1e-5)
        let model = try TinyModel.make(.qwen3Small)
        let inputIds = MLXArray([Int32(1), 2, 3, 4, 5, 6]).reshaped(1, 6)
        let result = try RouterELMMLX.routeTokens(
            model: model,
            inputIds: inputIds,
            optionCosts: [1.0, 2.0, 4.0],
            optionGainScale: 1.0,
            budget: 10.0
        )
        eval(result.entropies)
        let entValues = result.entropies.asArray(Float.self)
        #expect(entValues.count == 6 && entValues.allSatisfy { $0.isFinite && $0 >= 0.0 })
        #expect(result.allocation.selectedTiers.count == 6)
        #expect(result.allocation.totalComputeUsed <= 10.0 + 1e-9)
        #expect(throws: BasaltError.self) {
            _ = try RouterELMMLX.tokenEntropies(logits: MLXArray([Float.nan, 0.0]).reshaped(1, 2))
        }
    }

    @Test("PhysicalHarmBarrierMLX matches Core within 1e-5 and rejects NaN/Inf before argMax")
    func physicalHarmBarrierMLXParity() throws {
        let scores = MLXArray([Float(9.0), 3.0, 3.0, 1.5])
        let barriers = MLXArray([Float(0.2), -0.1, 0.0, -0.5])
        let mlxRes = try PhysicalHarmBarrierMLX.selectSafeTrajectory(
            scores: scores, barrierValues: barriers, barrierLimit: 0.0, userInterrupt: false
        )
        let cpuRes = try PhysicalHarmAuditor.selectSafeTrajectory(
            scores: [9.0, 3.0, 3.0, 1.5], barrierValues: [0.2, -0.1, 0.0, -0.5], barrierLimit: 0.0, userInterrupt: false
        )
        #expect(mlxRes == cpuRes && mlxRes.selectedIndex == 1)
        let halted = try PhysicalHarmBarrierMLX.selectSafeTrajectory(
            scores: scores, barrierValues: barriers, barrierLimit: 0.0, userInterrupt: true
        )
        #expect(halted.selectedIndex == nil && halted.halted)
        let allUnsafe = try PhysicalHarmBarrierMLX.selectSafeTrajectory(
            scores: scores, barrierValues: MLXArray([Float(1.0), 2.0, 3.0, 4.0]), barrierLimit: 0.0, userInterrupt: false
        )
        #expect(allUnsafe.selectedIndex == nil && allUnsafe.halted)
        #expect(throws: BasaltError.self) {
            _ = try PhysicalHarmBarrierMLX.selectSafeTrajectory(
                scores: MLXArray([Float.nan, 1.0]), barrierValues: MLXArray([Float(0.0), 0.0]), barrierLimit: 0.0, userInterrupt: false
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PhysicalHarmBarrierMLX.selectSafeTrajectory(
                scores: MLXArray([Float(1.0), 2.0]), barrierValues: MLXArray([Float(0.0), Float.infinity]), barrierLimit: 0.0, userInterrupt: false
            )
        }
        let p = try IRTScalingLadderMLX.predictProbabilities(theta: 0.0, discriminations: MLXArray([Float(1.0)]), difficulties: MLXArray([Float(0.0)]))
        eval(p)
        #expect(abs(p.asArray(Float.self)[0] - 0.5) <= 1e-5)
    }
}
