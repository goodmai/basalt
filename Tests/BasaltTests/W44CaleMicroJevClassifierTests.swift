import BasaltCore
import Foundation
import Testing

@Suite("MicroJevClassifierCore enforces single-pass ShellGuard, 5-way intent routing, legal risk, calibration, AUROC/ECE, and fail-closed safety (#1819)")
struct W44CaleMicroJevClassifierTests {
    static func bruteForceAUROC(scores: [Double], labels: [Bool]) -> Double {
        var positives: [Double] = []
        var negatives: [Double] = []
        for (score, label) in zip(scores, labels) {
            if label { positives.append(score) } else { negatives.append(score) }
        }
        var wins = 0.0
        for p in positives {
            for n in negatives {
                if p > n { wins += 1.0 } else if p == n { wins += 0.5 }
            }
        }
        return wins / Double(positives.count * negatives.count)
    }

    @Test("Preset profiles expose canonical names, labels, thresholds, latency budget, and fail-closed actions")
    func presetProfilesMetadata() throws {
        #expect(MicroJevProfile.shellGuard.name == "shell_guard" && MicroJevProfile.shellGuard.labels == ["SAFE", "INJECTION"])
        #expect(MicroJevProfile.shellGuard.isFailClosedGuard && MicroJevProfile.shellGuard.failClosedAction == .block)
        #expect(MicroJevProfile.shellGuard.defaultThreshold == 0.85 && MicroJevProfile.shellGuard.latencyBudgetMs == 40.0)
        #expect(MicroJevProfile.fiveWayIntentRouter.name == "five_way_intent_router")
        #expect(MicroJevProfile.fiveWayIntentRouter.labels == ["code", "math", "sql_regex", "legal", "general"])
        #expect(!MicroJevProfile.fiveWayIntentRouter.isFailClosedGuard && MicroJevProfile.fiveWayIntentRouter.failClosedAction == .abstain)
        #expect(MicroJevProfile.legalClauseRisk.name == "legal_clause_risk" && MicroJevProfile.legalClauseRisk.labels == ["LOW", "HIGH"])
        #expect(MicroJevProfile.legalClauseRisk.isFailClosedGuard && MicroJevProfile.legalClauseRisk.failClosedAction == .block)
        let custom = MicroJevProfile.custom(labels: ["alpha", "beta", "gamma"])
        #expect(custom.name == "custom" && custom.hasValidLabels && custom.failClosedAction == .abstain)
        for profile in [MicroJevProfile.shellGuard, .fiveWayIntentRouter, .legalClauseRisk, custom] {
            let encoded = try JSONEncoder().encode(profile)
            #expect(try JSONDecoder().decode(MicroJevProfile.self, from: encoded) == profile)
        }
    }

    @Test("ShellGuard allows high-confidence SAFE commands and blocks high-confidence INJECTION with accurate telemetry")
    func shellGuardAllowAndBlock() throws {
        let safe = MicroJevClassifierCore.classify(choiceLogits: [4.0, 0.0], profile: .shellGuard, latencyMs: 32.5)
        #expect(safe.action == .allow && safe.profile == .shellGuard && safe.predictedLabel == "SAFE" && safe.predictedIndex == 0)
        #expect(!safe.isFailClosed && safe.failureReason == nil && safe.confidence > 0.98)
        #expect(abs(safe.margin - 4.0) < 1e-12 && abs(safe.probabilities.reduce(0, +) - 1.0) < 1e-12)
        #expect(safe.telemetry.microJevMs == 32.5 && safe.telemetry.decision == .allow && !safe.telemetry.exceededLatencyBudget)

        let injected = MicroJevClassifierCore.classify(choiceLogits: [0.0, 4.0], profile: .shellGuard, latencyMs: 41.2)
        #expect(injected.action == .block && injected.predictedLabel == "INJECTION" && injected.predictedIndex == 1)
        #expect(!injected.isFailClosed && injected.failureReason == nil && injected.telemetry.exceededLatencyBudget)

        let data = try JSONEncoder().encode(safe)
        #expect(try JSONDecoder().decode(MicroJevDecision.self, from: data) == safe)
    }

    @Test("ShellGuard fails closed to block on sub-threshold confidence, ties, and threshold boundaries")
    func shellGuardFailClosedBoundaries() {
        let lowSafe = MicroJevClassifierCore.classify(choiceLogits: [0.5, 0.0], profile: .shellGuard, threshold: 0.85, latencyMs: 30.0)
        #expect(lowSafe.action == .block && lowSafe.predictedLabel == nil && lowSafe.topCandidateLabel == "SAFE")
        #expect(lowSafe.isFailClosed && lowSafe.failureReason == .belowConfidenceThreshold)

        let lowInj = MicroJevClassifierCore.classify(choiceLogits: [0.0, 0.5], profile: .shellGuard, threshold: 0.85)
        #expect(lowInj.action == .block && lowInj.predictedLabel == nil && lowInj.topCandidateLabel == "INJECTION")
        #expect(lowInj.isFailClosed && lowInj.failureReason == .belowConfidenceThreshold)

        let tie = MicroJevClassifierCore.classify(choiceLogits: [1.5, 1.5], profile: .shellGuard, threshold: 0.50)
        #expect(tie.action == .block && tie.margin == 0.0)

        let above = MicroJevClassifierCore.classify(choiceLogits: [log(3.0), 0.0], profile: .shellGuard, threshold: 0.75 - 1e-9)
        let below = MicroJevClassifierCore.classify(choiceLogits: [log(3.0), 0.0], profile: .shellGuard, threshold: 0.75 + 1e-9)
        #expect(above.action == .allow && below.action == .block && below.isFailClosed && below.failureReason == .belowConfidenceThreshold)

        let exactOne = MicroJevClassifierCore.classify(choiceLogits: [100.0, 0.0], profile: .shellGuard, threshold: 1.0)
        #expect(exactOne.action == .allow && exactOne.confidence == 1.0)
    }

    @Test(
        "Five-way intent router selects each canonical class with calibrated probabilities and margin",
        arguments: [(0, "code"), (1, "math"), (2, "sql_regex"), (3, "legal"), (4, "general")]
    )
    func fiveWayIntentRouterRoutesAllClasses(targetIndex: Int, expectedLabel: String) {
        var logits = Array(repeating: 0.0, count: 5)
        logits[targetIndex] = 3.5
        let decision = MicroJevClassifierCore.classify(
            choiceLogits: logits,
            profile: .fiveWayIntentRouter,
            calibration: MicroJevCalibration(temperature: 1.0),
            threshold: 0.60,
            latencyMs: 36.0
        )
        #expect(decision.action == .route && decision.predictedIndex == targetIndex && decision.predictedLabel == expectedLabel)
        #expect(!decision.isFailClosed && abs(decision.margin - 3.5) < 1e-12 && !decision.telemetry.exceededLatencyBudget)
        #expect(abs(decision.probabilities.reduce(0, +) - 1.0) < 1e-12)
    }
}

extension W44CaleMicroJevClassifierTests {
    @Test("Five-way intent router abstains on diffuse logits and legal clause risk fails closed on uncertain low risk")
    func intentAbstainAndLegalClauseRisk() {
        let diffuse = MicroJevClassifierCore.classify(
            choiceLogits: [0.5, 0.4, 0.3, 0.2, 0.1],
            profile: .fiveWayIntentRouter,
            threshold: 0.60
        )
        #expect(diffuse.action == .abstain && diffuse.predictedLabel == nil && diffuse.topCandidateLabel == "code")
        #expect(diffuse.isFailClosed && diffuse.failureReason == .belowConfidenceThreshold)

        let lowRisk = MicroJevClassifierCore.classify(choiceLogits: [3.2, 0.0], profile: .legalClauseRisk)
        #expect(lowRisk.action == .allow && lowRisk.predictedLabel == "LOW" && !lowRisk.isFailClosed)

        let highRisk = MicroJevClassifierCore.classify(choiceLogits: [0.0, 3.2], profile: .legalClauseRisk)
        #expect(highRisk.action == .block && highRisk.predictedLabel == "HIGH" && !highRisk.isFailClosed)

        let uncertain = MicroJevClassifierCore.classify(choiceLogits: [0.6, 0.0], profile: .legalClauseRisk)
        #expect(uncertain.action == .block && uncertain.predictedLabel == nil && uncertain.topCandidateLabel == "LOW")
        #expect(uncertain.isFailClosed && uncertain.failureReason == .belowConfidenceThreshold)
    }

    @Test("Temperature and binary Platt calibration remain overflow-safe and mathematically exact")
    func calibrationMathAndOverflowSafety() throws {
        let directLogProbs = try #require(MicroJevClassifierCore.logSoftmax([1_000.0, 1_000.0], temperature: 1.0))
        #expect(abs(exp(directLogProbs[0]) - 0.5) < 1e-12 && abs(exp(directLogProbs[1]) - 0.5) < 1e-12)
        #expect(MicroJevClassifierCore.logSoftmax([], temperature: 1.0) == nil)
        #expect(MicroJevClassifierCore.logSoftmax([1.0, 0.0], temperature: 0.0) == nil)

        let extreme = MicroJevClassifierCore.classify(choiceLogits: [1_000.0, -1_000.0], profile: .shellGuard)
        #expect(extreme.action == .allow && extreme.confidence == 1.0 && extreme.margin == 2_000.0)
        #expect(extreme.logProbabilities.allSatisfy { $0.isFinite })

        let shifted = MicroJevClassifierCore.classify(
            choiceLogits: [1_000_000_000.0, 999_999_999.0],
            profile: .custom(labels: ["a", "b"]),
            threshold: 0.50
        )
        #expect(shifted.action == .route && abs(shifted.margin - 1.0) < 1e-12)

        let base = MicroJevClassifierCore.classify(
            choiceLogits: [3.0, 1.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 2.0),
            threshold: 0.60
        )
        let plattId = MicroJevClassifierCore.classify(
            choiceLogits: [3.0, 1.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 2.0, plattA: 1.0, plattB: 0.0),
            threshold: 0.60
        )
        #expect(abs(base.margin - 1.0) < 1e-12 && abs(base.confidence - plattId.confidence) < 1e-12)

        let biased = MicroJevClassifierCore.classify(
            choiceLogits: [0.0, 0.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 1.0, plattA: 1.0, plattB: 2.5),
            threshold: 0.85
        )
        #expect(biased.action == .block && biased.predictedLabel == "INJECTION" && abs(biased.margin - 2.5) < 1e-12)
        #expect(abs(biased.probabilities[1] - (1.0 / (1.0 + exp(-2.5)))) < 1e-12)

        let plattExtreme = MicroJevClassifierCore.classify(
            choiceLogits: [0.0, 500.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 1.0, plattA: 2.0, plattB: 10.0)
        )
        #expect(plattExtreme.action == .block && plattExtreme.logProbabilities.allSatisfy(\.isFinite))
        #expect(abs(plattExtreme.margin - 1_010.0) < 1e-9)
    }

    @Test("Non-finite, overflowing, empty, and length-mismatched logits fail closed")
    func nonFiniteEmptyAndMismatchedLogitsFailClosed() {
        let nanGuard = MicroJevClassifierCore.classify(choiceLogits: [.nan, 1.0], profile: .shellGuard)
        #expect(nanGuard.action == .block && nanGuard.isFailClosed && nanGuard.failureReason == .nonFiniteLogits)
        #expect(nanGuard.probabilities.isEmpty && nanGuard.predictedLabel == nil)

        let infRouter = MicroJevClassifierCore.classify(
            choiceLogits: [1.0, .infinity, 0.0, 0.0, 0.0],
            profile: .fiveWayIntentRouter
        )
        #expect(infRouter.action == .abstain && infRouter.isFailClosed && infRouter.failureReason == .nonFiniteLogits)

        let divOverflow = MicroJevClassifierCore.classify(
            choiceLogits: [1e308, 0.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 1e-10)
        )
        #expect(divOverflow.action == .block && divOverflow.failureReason == .nonFiniteLogits)

        let spreadOverflow = MicroJevClassifierCore.classify(choiceLogits: [1e308, -1e308], profile: .shellGuard)
        #expect(spreadOverflow.action == .block && spreadOverflow.failureReason == .nonFiniteLogits)

        let empty = MicroJevClassifierCore.classify(choiceLogits: [], profile: .shellGuard)
        #expect(empty.action == .block && empty.failureReason == .emptyLogits)

        let mismatch = MicroJevClassifierCore.classify(choiceLogits: [1.0, 2.0, 3.0], profile: .shellGuard)
        #expect(mismatch.action == .block && mismatch.failureReason == .labelCountMismatch)
    }
}

extension W44CaleMicroJevClassifierTests {
    @Test("Invalid calibration, thresholds, custom labels, and bad calibration JSON fail closed")
    func invalidCalibrationThresholdsAndLabelsFailClosed() throws {
        let zeroTemp = MicroJevClassifierCore.classify(
            choiceLogits: [3.0, 0.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 0.0)
        )
        #expect(zeroTemp.action == .block && zeroTemp.failureReason == .invalidCalibration)

        let negPlatt = MicroJevClassifierCore.classify(
            choiceLogits: [3.0, 0.0],
            profile: .shellGuard,
            calibration: MicroJevCalibration(temperature: 1.0, plattA: -0.5, plattB: 0.0)
        )
        #expect(negPlatt.action == .block && negPlatt.failureReason == .invalidCalibration)

        let multiClassPlatt = MicroJevClassifierCore.classify(
            choiceLogits: [3.0, 0.0, 0.0, 0.0, 0.0],
            profile: .fiveWayIntentRouter,
            calibration: MicroJevCalibration(temperature: 1.0, plattA: 1.0, plattB: 0.0)
        )
        #expect(multiClassPlatt.action == .abstain && multiClassPlatt.failureReason == .invalidCalibration)

        let invalidThresholds: [Double] = [0.0, -0.2, 1.05, .nan, .infinity]
        for badThreshold in invalidThresholds {
            let decision = MicroJevClassifierCore.classify(
                choiceLogits: [4.0, 0.0],
                profile: .shellGuard,
                threshold: badThreshold,
                latencyMs: -1.0
            )
            #expect(decision.action == .block && decision.failureReason == .invalidThreshold)
            #expect(decision.telemetry.exceededLatencyBudget && decision.telemetry.microJevMs == 0.0)
            _ = try JSONEncoder().encode(decision)
        }

        let invalidLabelSets: [[String]] = [[], ["SINGLE"], ["dup", "dup"], ["  ", "ok"]]
        for badLabels in invalidLabelSets {
            let decision = MicroJevClassifierCore.classify(choiceLogits: [1.0, 0.0], profile: .custom(labels: badLabels))
            #expect(decision.action == .abstain && decision.failureReason == .invalidLabels)
        }

        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(MicroJevCalibration.self, from: Data(#"{"temperature": -0.5}"#.utf8))
        }
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(MicroJevCalibration.self, from: Data(#"{"temperature": 1.0, "platt": {"a": 0.0, "b": 0.1}}"#.utf8))
        }
        let valid = try JSONDecoder().decode(
            MicroJevCalibration.self,
            from: Data(#"{"temperature": 1.25, "platt": {"a": 1.1, "b": -0.2}}"#.utf8)
        )
        try valid.validate(forLabelCount: 2)
        #expect(throws: BasaltError.self) { try valid.validate(forLabelCount: 5) }
    }

    @Test("computeBinaryAUROC matches exact Mann-Whitney U on perfect, inverted, chance, tied, and invalid inputs")
    func binaryAUROCExactAndTieParity() throws {
        #expect(try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.9, 0.1, 0.8, 0.2], labels: [true, false, true, false])) == 1.0)
        #expect(try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.9, 0.8, 0.2, 0.1], labels: [false, false, true, true])) == 0.0)
        #expect(try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.5, 0.5, 0.5, 0.5], labels: [true, false, true, false])) == 0.5)
        #expect(try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.1, 0.2, 0.3, 0.4], labels: [false, true, true, false])) == 0.5)

        let partialTie = try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.1, 0.5, 0.5, 0.9], labels: [false, true, false, true]))
        #expect(abs(partialTie - 0.875) < 1e-12)

        let complexScores = [0.2, 0.5, 0.5, 0.5, 0.7, 0.7, 0.1, 0.9, 0.2, 0.5]
        let complexLabels = [false, true, false, true, true, false, false, true, true, false]
        let fast = try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: complexScores, labels: complexLabels))
        let oracle = Self.bruteForceAUROC(scores: complexScores, labels: complexLabels)
        #expect(abs(fast - oracle) < 1e-12)

        let plattScaled = complexScores.map { 1.0 / (1.0 + exp(-(2.3 * $0 - 0.7))) }
        let scaledAUROC = try #require(MicroJevClassifierCore.computeBinaryAUROC(scores: plattScaled, labels: complexLabels))
        #expect(abs(scaledAUROC - fast) < 1e-12)

        #expect(MicroJevClassifierCore.computeBinaryAUROC(scores: [], labels: []) == nil)
        #expect(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.5], labels: [true, false]) == nil)
        #expect(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.1, 0.9], labels: [true, true]) == nil)
        #expect(MicroJevClassifierCore.computeBinaryAUROC(scores: [0.1, 0.9], labels: [false, false]) == nil)
        #expect(MicroJevClassifierCore.computeBinaryAUROC(scores: [.nan, 0.5], labels: [true, false]) == nil)
        #expect(MicroJevClassifierCore.computeBinaryAUROC(scores: [.infinity, 0.5], labels: [true, false]) == nil)
    }

    @Test("computeECE computes exact Expected Calibration Error across bins and rejects invalid inputs")
    func expectedCalibrationErrorExactAndInvalid() throws {
        let perfect = try #require(
            MicroJevClassifierCore.computeECE(
                confidences: Array(repeating: 0.8, count: 10) + Array(repeating: 0.2, count: 10),
                correct: Array(repeating: true, count: 8) + Array(repeating: false, count: 2)
                    + Array(repeating: true, count: 2) + Array(repeating: false, count: 8),
                bins: 10
            )
        )
        #expect(abs(perfect - 0.0) < 1e-12)

        let worst = try #require(MicroJevClassifierCore.computeECE(confidences: [1.0, 1.0, 1.0], correct: [false, false, false], bins: 10))
        #expect(abs(worst - 1.0) < 1e-12)

        let multiBin = try #require(MicroJevClassifierCore.computeECE(confidences: [0.85, 0.85, 0.25, 0.25], correct: [true, false, false, false], bins: 10))
        #expect(abs(multiBin - 0.30) < 1e-12)

        let boundaries = try #require(MicroJevClassifierCore.computeECE(confidences: [0.0, 1.0], correct: [false, true], bins: 5))
        #expect(abs(boundaries - 0.0) < 1e-12)

        #expect(MicroJevClassifierCore.computeECE(confidences: [], correct: [], bins: 10) == nil)
        #expect(MicroJevClassifierCore.computeECE(confidences: [0.5], correct: [true, false], bins: 10) == nil)
        #expect(MicroJevClassifierCore.computeECE(confidences: [0.5], correct: [true], bins: 0) == nil)
        #expect(MicroJevClassifierCore.computeECE(confidences: [0.5], correct: [true], bins: 10_001) == nil)
        #expect(MicroJevClassifierCore.computeECE(confidences: [-0.1], correct: [true], bins: 10) == nil)
        #expect(MicroJevClassifierCore.computeECE(confidences: [1.1], correct: [true], bins: 10) == nil)
        #expect(MicroJevClassifierCore.computeECE(confidences: [.nan], correct: [true], bins: 10) == nil)
    }
}
