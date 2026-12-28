import BasaltCore
import Foundation
import Testing

@Suite("PHOTONPromptOnlySCBPolicyTests")
struct PHOTONPromptOnlySCBPolicyTests {
    @Test("Welleck seq-rep-3 returns zero for fewer than three tokens and exact ratios on longer streams")
    func seqRep3ExactMathematics() {
        #expect(PHOTONRepetitionDiagnostics.seqRep3(tokens: []) == 0.0)
        #expect(PHOTONRepetitionDiagnostics.seqRep3(tokens: [42]) == 0.0)
        #expect(PHOTONRepetitionDiagnostics.seqRep3(tokens: [42, 43]) == 0.0)
        #expect(PHOTONRepetitionDiagnostics.seqRep3(tokens: [1, 2, 3]) == 0.0)
        #expect(PHOTONRepetitionDiagnostics.seqRep3(tokens: [1, 2, 3, 4, 5, 6]) == 0.0)

        let constant = PHOTONRepetitionDiagnostics.analyze(tokens: [7, 7, 7, 7, 7, 7])
        #expect(constant.tokenCount == 6)
        #expect(constant.totalTrigrams == 4)
        #expect(constant.uniqueTrigrams == 1)
        #expect(constant.repeatedTrigrams == 3)
        #expect(abs(constant.seqRep3 - 0.75) < 1e-12)

        let period4 = PHOTONRepetitionDiagnostics.analyze(tokens: [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40])
        #expect(period4.totalTrigrams == 10)
        #expect(period4.uniqueTrigrams == 4)
        #expect(abs(period4.seqRep3 - 0.6) < 1e-12)

        let slice = [99, 98, 10, 20, 30, 40, 10, 20, 30, 40][2...]
        let sliced = PHOTONRepetitionDiagnostics.analyzeSlice(slice)
        #expect(sliced.totalTrigrams == 6)
        #expect(sliced.uniqueTrigrams == 4)
        #expect(abs(sliced.seqRep3 - (1.0 - 4.0 / 6.0)) < 1e-12)
        #expect(sliced.period4MatchCount == 2)
    }

    @Test("Lag-4 and period-C analyzer isolates true chunk-stride loops without aliasing period-1 or period-2 stutters")
    func lag4AndChunkStrideLoopDetection() {
        let diag4 = PHOTONRepetitionDiagnostics.analyze(tokens: [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], chunkStride: 4)
        #expect(diag4.period4MatchCount == 6)
        #expect(diag4.periodChunkMatchCount == 6)
        #expect(diag4.dominantLag == 4)
        #expect(diag4.lagHistogram == [4: 6])
        #expect(diag4.orderedLagBins == [PHOTONLagHistogramBin(lag: 4, count: 6)])
        #expect(abs(diag4.period4MatchRate - 0.6) < 1e-12)
        #expect(abs(diag4.period4ShareOfRepeats - 1.0) < 1e-12)
        #expect(diag4.hasPeriod4Loop(minMatches: 2))

        let stutter1 = PHOTONRepetitionDiagnostics.analyze(tokens: [5, 5, 5, 5, 5, 5, 5, 5], chunkStride: 4)
        #expect(stutter1.dominantLag == 1)
        #expect(stutter1.period4MatchCount == 0)
        #expect(!stutter1.hasPeriod4Loop(minMatches: 1))

        let stutter2 = PHOTONRepetitionDiagnostics.analyze(tokens: [1, 2, 1, 2, 1, 2, 1, 2, 1, 2], chunkStride: 4)
        #expect(stutter2.dominantLag == 2)
        #expect(stutter2.period4MatchCount == 0)
        #expect(!stutter2.hasPeriod4Loop(minMatches: 1))

        let diag8 = PHOTONRepetitionDiagnostics.analyze(
            tokens: [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8],
            chunkStride: 8
        )
        #expect(diag8.period4MatchCount == 0)
        #expect(diag8.periodChunkMatchCount == 6)
        #expect(diag8.dominantLag == 8)
        #expect(abs(diag8.periodChunkMatchRate - (6.0 / 14.0)) < 1e-12)

        let tieDiag = PHOTONRepetitionDiagnostics.analyze(
            tokens: [1, 2, 3, 4, 1, 2, 3, 10, 11, 12, 13, 14, 10, 11, 12],
            chunkStride: 4
        )
        #expect(tieDiag.lagHistogram[4] == 1)
        #expect(tieDiag.lagHistogram[5] == 1)
        #expect(tieDiag.dominantLag == 4)
    }

    @Test("Prompt-only SCB key window strictly masks generated keys j >= P while preserving prompt keys j < P")
    func promptOnlyKeyBoundaryClamping() throws {
        let clamped = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 10, totalLength: 18, chunkStride: 4, minimumDistance: 1)
        #expect(clamped.clampsToPrompt)
        #expect(clamped.allowedKeyRange == 0 ..< 10)
        #expect(clamped.maskedGeneratedKeyRange == 10 ..< 18)
        #expect(clamped.excludesAllGeneratedKeys)
        #expect(clamped.generatedTokenCount == 8)
        #expect(clamped.promptTailPhase == 2)
        #expect(!clamped.isPromptChunkAligned)
        #expect(clamped.completePromptChunks == 2)
        #expect(clamped.alignedPromptPrefixLength == 8)
        for key in 0 ..< 10 { #expect(clamped.isKeyAllowed(key) && !clamped.isGeneratedKey(key)) }
        for key in 10 ..< 18 { #expect(!clamped.isKeyAllowed(key) && clamped.isGeneratedKey(key)) }
        #expect(!clamped.isKeyAllowed(-1) && !clamped.isKeyAllowed(18))
        #expect(clamped.keyVisibilityMask() == Array(repeating: true, count: 10) + Array(repeating: false, count: 8))
        #expect(clamped.excludesGeneratedKeys(in: Array(0 ..< 10)))
        #expect(!clamped.excludesGeneratedKeys(in: [0, 9, 10]))
        #expect(!clamped.excludesGeneratedKeys(in: [-1, 0]))

        let stock = try PHOTONSCBKeyWindow(mode: .unrestrictedStock, promptLength: 10, totalLength: 18, chunkStride: 4, minimumDistance: 1)
        #expect(!stock.clampsToPrompt)
        #expect(stock.allowedKeyRange == 0 ..< 18)
        #expect(stock.maskedGeneratedKeyRange.isEmpty)
        #expect(!stock.excludesAllGeneratedKeys)
        #expect(stock.isKeyAllowed(10) && stock.isKeyAllowed(17))
    }

    @Test("Prompt-only window intersects causal minimumDistance geometry and verifies chunk alignment phases")
    func causalDistanceIntersectionAndAlignment() throws {
        let aligned = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 12, totalLength: 20, chunkStride: 4, minimumDistance: 4)
        #expect(aligned.isPromptChunkAligned && aligned.promptTailPhase == 0)
        #expect(aligned.completePromptChunks == 3 && aligned.alignedPromptPrefixLength == 12)
        #expect(aligned.allowedKeyRange(forQueryAt: 1) == 0 ..< 0)
        #expect(aligned.allowedKeyRange(forQueryAt: 5) == 0 ..< 3)
        #expect(aligned.allowedKeyRange(forQueryAt: 16) == 0 ..< 12)
        #expect(aligned.allowedKeyRange(forQueryAt: 19) == 0 ..< 12)
        #expect(aligned.allowedKeyRange(forQueryAt: -1) == 0 ..< 0)
        #expect(aligned.allowedKeyRange(forQueryAt: 20) == 0 ..< 0)

        let stock = try PHOTONSCBKeyWindow(mode: .unrestrictedStock, promptLength: 12, totalLength: 20, chunkStride: 4, minimumDistance: 4)
        #expect(stock.allowedKeyRange(forQueryAt: 16) == 0 ..< 14)
        #expect(stock.allowedKeyRange(forQueryAt: 19) == 0 ..< 17)
        let mask16 = stock.keyVisibilityMask(forQueryAt: 16)
        #expect(mask16.prefix(14).allSatisfy { $0 } && mask16.dropFirst(14).allSatisfy { !$0 })

        let spec = try JSONDecoder().decode(PHOTONSparseCopySpec.self, from: Data("{\"enabled\":true,\"min_copy_distance\":4}".utf8))
        let resolved = try PHOTONSCBKeyWindow.resolve(mode: .promptOnlyClamped, spec: spec, promptLength: 12, totalLength: 20)
        #expect(resolved == aligned)
    }

    @Test("Adaptive loop clamping engages at threshold and fails closed on non-finite signals")
    func adaptiveLoopClampingPolicy() throws {
        let mode = PHOTONSCBKeyVisibilityMode.adaptiveLoopClamped(lagThreshold: 0.35)
        #expect(!mode.clampsGeneratedKeys(observedLagMetric: 0.092))
        #expect(!mode.clampsGeneratedKeys(observedLagMetric: 0.349))
        #expect(mode.clampsGeneratedKeys(observedLagMetric: 0.35))
        #expect(mode.clampsGeneratedKeys(observedLagMetric: 0.535))
        #expect(mode.clampsGeneratedKeys(observedLagMetric: .nan))
        #expect(mode.clampsGeneratedKeys(observedLagMetric: .infinity))

        let below = try PHOTONSCBKeyWindow(mode: mode, promptLength: 8, totalLength: 16, observedLagMetric: 0.092)
        #expect(!below.clampsToPrompt && below.allowedKeyRange == 0 ..< 16)

        let above = try PHOTONSCBKeyWindow(mode: mode, promptLength: 8, totalLength: 16, observedLagMetric: 0.535)
        #expect(above.clampsToPrompt && above.allowedKeyRange == 0 ..< 8)
    }
}

extension PHOTONPromptOnlySCBPolicyTests {
    @Test("Generated-key SCB attention mass flags P170 cap96 collapse at 53.5% and clears stop at 9.2%")
    func scbAttentionMassP170Anchors() throws {
        let cap96 = try PHOTONSCBAttentionMassReport.fromTotals(generatedKeyMass: 0.535, totalMass: 1.0)
        #expect(abs(cap96.generatedKeyMassRatio - 0.535) < 1e-12)
        #expect(abs(cap96.promptKeyMassRatio - 0.465) < 1e-12)
        #expect(cap96.isLoopCollapseRisk)

        let stop = try PHOTONSCBAttentionMassReport.fromTotals(generatedKeyMass: 0.092, totalMass: 1.0)
        #expect(abs(stop.generatedKeyMassRatio - 0.092) < 1e-12)
        #expect(!stop.isLoopCollapseRisk)

        let exactBoundary = try PHOTONSCBAttentionMassReport.fromTotals(generatedKeyMass: 0.35, totalMass: 1.0)
        #expect(!exactBoundary.isLoopCollapseRisk)

        let justAbove = try PHOTONSCBAttentionMassReport.fromTotals(generatedKeyMass: 0.3501, totalMass: 1.0)
        #expect(justAbove.isLoopCollapseRisk)

        let fromWeights = try PHOTONSCBAttentionMassReport.fromWeights([0.20, 0.15, 0.115, 0.185, 0.20, 0.15], promptLength: 3)
        #expect(abs(fromWeights.promptKeyMass - 0.465) < 1e-12)
        #expect(abs(fromWeights.generatedKeyMass - 0.535) < 1e-12)
        #expect(fromWeights.isLoopCollapseRisk)

        let withSink = try PHOTONSCBAttentionMassReport.fromWeights([0.4, 0.2], promptLength: 1, sinkMass: 0.4)
        #expect(abs(withSink.totalMass - 1.0) < 1e-12)
        #expect(abs(withSink.generatedKeyMassRatio - 0.2) < 1e-12)
        #expect(!withSink.isLoopCollapseRisk)

        let emptyWeights = try PHOTONSCBAttentionMassReport.fromWeights([], promptLength: 4)
        #expect(emptyWeights.generatedKeyMassRatio == 0.0 && !emptyWeights.isLoopCollapseRisk)

        let diag = PHOTONRepetitionDiagnostics.analyze(tokens: [1, 2, 3, 4, 1, 2, 3, 4], chunkStride: 4, scbAttentionMass: cap96)
        #expect(diag.isLoopCollapseRisk)
    }

    @Test("Visibility modes, windows, and diagnostics round-trip through JSON and reject invalid parameters")
    func codableRoundTripAndValidation() throws {
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()

        for mode in [PHOTONSCBKeyVisibilityMode.unrestrictedStock, .promptOnlyClamped, .adaptiveLoopClamped(lagThreshold: 0.35)] {
            let decoded = try decoder.decode(PHOTONSCBKeyVisibilityMode.self, from: try encoder.encode(mode))
            #expect(decoded == mode)
        }
        #expect(try decoder.decode(PHOTONSCBKeyVisibilityMode.self, from: Data("\"prompt_only_clamped\"".utf8)) == .promptOnlyClamped)
        #expect(try decoder.decode(PHOTONSCBKeyVisibilityMode.self, from: Data("\"unrestricted_stock\"".utf8)) == .unrestrictedStock)

        let window = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 10, totalLength: 18, chunkStride: 4, minimumDistance: 4)
        #expect(try decoder.decode(PHOTONSCBKeyWindow.self, from: try encoder.encode(window)) == window)

        let diag = PHOTONRepetitionDiagnostics.analyze(tokens: [1, 2, 3, 4, 1, 2, 3, 4])
        #expect(try decoder.decode(PHOTONRepetitionDiagnostics.self, from: try encoder.encode(diag)) == diag)

        #expect(throws: DecodingError.self) {
            _ = try decoder.decode(PHOTONSCBKeyVisibilityMode.self, from: Data("\"unknown_mode\"".utf8))
        }
        #expect(throws: DecodingError.self) {
            _ = try decoder.decode(PHOTONSCBKeyVisibilityMode.self, from: Data("{\"mode\":\"adaptive_loop_clamped\",\"lag_threshold\":1.5}".utf8))
        }
        #expect(throws: EncodingError.self) {
            _ = try encoder.encode(PHOTONSCBKeyVisibilityMode.adaptiveLoopClamped(lagThreshold: -0.1))
        }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBKeyVisibilityMode.adaptiveLoopClamped(lagThreshold: .nan).validated() }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 10, totalLength: 8) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: -1, totalLength: 8) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 4, totalLength: 8, chunkStride: 0) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 4, totalLength: 8, minimumDistance: 0) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBKeyWindow(mode: .promptOnlyClamped, promptLength: 4, totalLength: 8, observedLagMetric: .nan) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBAttentionMassReport.fromTotals(generatedKeyMass: 1.2, totalMass: 1.0) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBAttentionMassReport.fromWeights([0.5, -0.1], promptLength: 1) }
        #expect(throws: BasaltError.self) { _ = try PHOTONSCBAttentionMassReport.fromWeights([0.5, .nan], promptLength: 1) }
    }
}

extension PHOTONPromptOnlySCBPolicyTests {
    struct P170CheckpointVector: Sendable {
        let checkpoint: String
        let baseline: PHOTONEvalArmSummary
        let variant: PHOTONEvalArmSummary
        let deltaPass: Int
    }

    private static func makePeriod4Cap96Tokens(seed: Int) -> [Int] {
        var tokens = Array(seed ..< (seed + 16))
        let cycle = [seed + 100, seed + 101, seed + 102, seed + 103]
        while tokens.count < 96 { tokens.append(cycle[tokens.count % 4]) }
        return tokens
    }

    @Test("Length-matched paired delta prevents short-output truncation from gaming rep3 while rewarding true loop removal")
    func lengthMatchedPairedDeltaBlocksLengthConfound() {
        let baseCap = Self.makePeriod4Cap96Tokens(seed: 1000)
        let cheatPair = PHOTONPairedEvaluationSample(
            promptID: "cheat-truncate",
            baseline: PHOTONGenerationSample(tokens: baseCap, passed: false, termination: .cap),
            variant: PHOTONGenerationSample(tokens: Array(baseCap.prefix(12)), passed: false, termination: .stop)
        )
        let cheatDelta = PHOTONRepetitionDiagnostics.comparePair(cheatPair)
        #expect(cheatDelta.matchedLength == 12)
        #expect(cheatDelta.baseline.rawRep3 > 0.75 && cheatDelta.variant.rawRep3 == 0.0)
        #expect(cheatDelta.deltaRawRep3 < -0.75 && cheatDelta.deltaMatchedRep3 == 0.0)
        let cheatGate = PHOTONRepetitionDiagnostics.comparePaired([cheatPair]).evaluateGate(criteria: .p170AntiLoop)
        #expect(!cheatGate.passed && cheatGate.violations.contains(.matchedRep3Regressed))

        let cleanStop = Array(2000 ..< 2048)
        let genuinePair = PHOTONPairedEvaluationSample(
            promptID: "genuine-unloop",
            baseline: PHOTONGenerationSample(tokens: baseCap, passed: false, termination: .cap),
            variant: PHOTONGenerationSample(tokens: cleanStop, passed: true, termination: .stop)
        )
        let genuineDelta = PHOTONRepetitionDiagnostics.comparePair(genuinePair)
        #expect(genuineDelta.matchedLength == 48 && genuineDelta.deltaMatchedRep3 < -0.5)
        #expect(genuineDelta.baseline.period4Matches >= 70 && genuineDelta.variant.period4Matches == 0)

        let scorecard = PHOTONRepetitionDiagnostics.comparePaired([genuinePair])
        #expect(scorecard.deltaPassCount == 1 && scorecard.deltaStopCount == 1)
        #expect(scorecard.deltaCapCount == -1 && scorecard.deltaPeriod4LoopCount == -1)
        #expect(abs(scorecard.meanEligibleMatchedDeltaRep3 - genuineDelta.deltaMatchedRep3) < 1e-12)
        #expect(scorecard.evaluateGate(criteria: .p170AntiLoop).passed)
    }

    @Test(
        "P170 and P171 reduce loops without improving pass counts or clearing the matched repetition threshold",
        arguments: [
            P170CheckpointVector(
                checkpoint: "P159",
                baseline: .init(passCount: 24, stopCount: 48, capCount: 64, period4LoopCount: 20, meanRawRep3: 0.418430165, meanMatchedRep3: 0.251789640),
                variant: .init(passCount: 23, stopCount: 93, capCount: 17, period4LoopCount: 2, meanRawRep3: 0.119250438, meanMatchedRep3: 0.114637298),
                deltaPass: -1
            ),
            P170CheckpointVector(
                checkpoint: "P165",
                baseline: .init(passCount: 23, stopCount: 57, capCount: 57, period4LoopCount: 18, meanRawRep3: 0.387171234, meanMatchedRep3: 0.244956516),
                variant: .init(passCount: 22, stopCount: 93, capCount: 17, period4LoopCount: 2, meanRawRep3: 0.130016740, meanMatchedRep3: 0.123377697),
                deltaPass: -1
            ),
            P170CheckpointVector(
                checkpoint: "P166",
                baseline: .init(passCount: 24, stopCount: 58, capCount: 59, period4LoopCount: 20, meanRawRep3: 0.382924710, meanMatchedRep3: 0.233285968),
                variant: .init(passCount: 24, stopCount: 92, capCount: 17, period4LoopCount: 2, meanRawRep3: 0.118528779, meanMatchedRep3: 0.112416897),
                deltaPass: 0
            ),
        ]
    )
    func p170AndP171CheckpointRegressionVectors(vector: P170CheckpointVector) {
        let scorecard = PHOTONPairedEvalScorecard(
            sampleCount: 119, lengthMatchedEligibleCount: 118, baseline: vector.baseline, variant: vector.variant
        )
        #expect(!vector.checkpoint.isEmpty)
        #expect(scorecard.deltaRawRep3 < -0.25 && scorecard.deltaCapCount <= -40)
        #expect(scorecard.deltaMatchedRep3 > -0.15 && scorecard.deltaMatchedRep3 < -0.12)
        #expect(scorecard.deltaPeriod4LoopCount <= -16 && scorecard.deltaPassCount == vector.deltaPass)
        let result = scorecard.evaluateGate(criteria: .p170AntiLoop)
        #expect(!result.passed && result.violations.contains(.matchedRep3Regressed))
        #expect(result.violations.contains(.passCountRegressed) == (vector.deltaPass < 0))
    }

    @Test("Paired eval gate fails closed on insufficient samples, regressions, and non-finite metrics")
    func pairedEvalGateViolations() {
        let emptyGate = PHOTONRepetitionDiagnostics.comparePaired([]).evaluateGate(criteria: .nonRegressing)
        #expect(!emptyGate.passed && emptyGate.violations == [.insufficientSamples])

        let baseline = PHOTONEvalArmSummary(passCount: 40, stopCount: 43, capCount: 57, period4LoopCount: 18, meanRawRep3: 0.38, meanMatchedRep3: 0.38)
        let regressed = PHOTONEvalArmSummary(passCount: 35, stopCount: 38, capCount: 62, period4LoopCount: 22, meanRawRep3: 0.45, meanMatchedRep3: 0.45)
        let badResult = PHOTONPairedEvalScorecard(sampleCount: 100, lengthMatchedEligibleCount: 100, baseline: baseline, variant: regressed).evaluateGate(criteria: .nonRegressing)
        #expect(!badResult.passed)
        #expect(badResult.violations == [.matchedRep3Regressed, .passCountRegressed, .capCountRegressed, .period4LoopRegressed])

        let nanSummary = PHOTONEvalArmSummary(passCount: 40, stopCount: 43, capCount: 57, period4LoopCount: 18, meanRawRep3: 0.38, meanMatchedRep3: .nan)
        let nanResult = PHOTONPairedEvalScorecard(sampleCount: 100, lengthMatchedEligibleCount: 100, baseline: baseline, variant: nanSummary).evaluateGate(criteria: .nonRegressing)
        #expect(!nanResult.passed && nanResult.violations == [.nonFiniteMetric])
    }
}

extension PHOTONPromptOnlySCBPolicyTests {
    @Test("Lag-four matches alone are insufficient evidence of three complete periods")
    func distinguishLagAndPeriod() {
        let fragment = [1, 2, 3, 4, 1, 2, 3, 4, 8, 8, 8, 8, 8]
        let stats = PHOTONRepetitionDiagnostics.analyze(tokens: fragment)
        #expect(stats.period4MatchCount == 2)
        #expect(!stats.hasPeriod4Loop())
        let sample = PHOTONGenerationSample(tokens: fragment, passed: false, termination: .cap)
        let pair = PHOTONPairedEvaluationSample(promptID: "fragment", baseline: sample, variant: sample)
        let card = PHOTONRepetitionDiagnostics.comparePaired([pair])
        #expect(card.baseline.period4LoopCount == 0)
        let offset = [9, 8, 3, 3, 3, 4, 3, 3, 3, 4, 3, 3, 3, 4]
        #expect(PHOTONRepetitionDiagnostics.analyzeSlice(offset.dropFirst()).hasPeriod4Loop())
    }

    @Test("Paired evidence must cover distinct nonempty prompt IDs, comparable lengths and consistent summaries")
    func pairedEvidenceGuards() {
        let ref = PHOTONGenerationSample(tokens: [1, 2, 3, 4], passed: true, termination: .stop)
        let pair = PHOTONPairedEvaluationSample(promptID: "1", baseline: ref, variant: ref)
        let anonymous = PHOTONPairedEvaluationSample(promptID: "  ", baseline: ref, variant: ref)
        let empty = PHOTONGenerationSample(tokens: [], passed: false, termination: .stop)
        let short = PHOTONPairedEvaluationSample(promptID: "short", baseline: empty, variant: empty)
        let valid = PHOTONRepetitionDiagnostics.comparePaired([pair])
        #expect(valid.evaluateGate().passed)
        #expect(!PHOTONRepetitionDiagnostics.comparePaired([pair, pair]).evaluateGate().passed)
        #expect(!PHOTONRepetitionDiagnostics.comparePaired([anonymous]).evaluateGate().passed)
        #expect(!PHOTONRepetitionDiagnostics.comparePaired([short]).evaluateGate().passed)
        let invalid = PHOTONPairedEvalScorecard(
            sampleCount: 2, lengthMatchedEligibleCount: 2,
            baseline: valid.baseline, variant: valid.variant, pairDeltas: valid.pairDeltas
        )
        #expect(!invalid.evaluateGate().passed)
        #expect(!valid.evaluateGate(criteria: .init(minSampleCount: 0)).passed)
    }

    @Test("Invalid score and repetition bounds cannot pass even if their difference looks favorable")
    func impossibleSummary() {
        let baseline = PHOTONEvalArmSummary(
            passCount: 1, stopCount: 2, capCount: 0, period4LoopCount: 0, meanRawRep3: 0.1, meanMatchedRep3: 0.1
        )
        for (passed, rate) in [(3, 0.1), (2, -0.1), (Int.max, 0.05)] {
            let variant = PHOTONEvalArmSummary(
                passCount: passed, stopCount: 2, capCount: 0, period4LoopCount: 0, meanRawRep3: 0.1, meanMatchedRep3: rate
            )
            let card = PHOTONPairedEvalScorecard(sampleCount: 2, lengthMatchedEligibleCount: 2, baseline: baseline, variant: variant)
            #expect(!card.evaluateGate().passed)
        }
        let corrupt = PHOTONEvalArmSummary(
            passCount: .min, stopCount: .min, capCount: .min, period4LoopCount: .min, meanRawRep3: 0.1, meanMatchedRep3: 0.1
        )
        let unsafeDelta = PHOTONPairedEvalScorecard(sampleCount: 2, lengthMatchedEligibleCount: 2, baseline: corrupt, variant: baseline)
        #expect(!unsafeDelta.evaluateGate().passed)
        #expect(unsafeDelta.deltaPassCount == .max)
        #expect(unsafeDelta.deltaStopCount == .max)
    }
}
