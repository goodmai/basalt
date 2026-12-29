import Foundation

public struct ComposeRSIBenchSpec: Sendable, Codable, Equatable {
    public static let validProtocolKinds: Set<String> = ["rsibench", "rsibench_data", "mera_multi", "rubench_v2", "clinical_jury"]

    public var protocolKind: String
    public var isolatedHoldoutDigest: String?
    public var commitFreshnessCutoffISO: String?
    public var watermarkCheckEnabled: Bool?
    public var minIndependentRestarts: Int?
    public var requireEqualBudgetComparison: Bool?
    public var minAuditCoverage: Double?

    public init(
        protocolKind: String = "rsibench",
        isolatedHoldoutDigest: String? = nil,
        commitFreshnessCutoffISO: String? = nil,
        watermarkCheckEnabled: Bool? = nil,
        minIndependentRestarts: Int? = nil,
        requireEqualBudgetComparison: Bool? = nil
    ) {
        (self.protocolKind, self.isolatedHoldoutDigest, self.commitFreshnessCutoffISO) =
            (protocolKind, isolatedHoldoutDigest, commitFreshnessCutoffISO)
        (self.watermarkCheckEnabled, self.minIndependentRestarts, self.requireEqualBudgetComparison, self.minAuditCoverage) =
            (watermarkCheckEnabled, minIndependentRestarts, requireEqualBudgetComparison, nil)
    }

    enum CodingKeys: String, CodingKey {
        case protocolKind = "protocol_kind"
        case isolatedHoldoutDigest = "isolated_holdout_digest"
        case commitFreshnessCutoffISO = "commit_freshness_cutoff_iso"
        case watermarkCheckEnabled = "watermark_check_enabled"
        case minIndependentRestarts = "min_independent_restarts"
        case requireEqualBudgetComparison = "require_equal_budget_comparison"
        case minAuditCoverage = "min_audit_coverage"
    }

    public var issues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if !Self.validProtocolKinds.contains(protocolKind) {
            out.append(ComposeSpec.Issue("rsi_bench.protocol_kind", "must be rsibench, rsibench_data, mera_multi, rubench_v2 or clinical_jury"))
        }
        if let digest = isolatedHoldoutDigest, !Self.isValidSHA256Hex(digest) {
            out.append(ComposeSpec.Issue("rsi_bench.isolated_holdout_digest", "must be a 64-character hexadecimal SHA-256 digest"))
        }
        if let cutoff = commitFreshnessCutoffISO, ComposeRSIBenchCore.parseISOTimestamp(cutoff) == nil {
            out.append(ComposeSpec.Issue("rsi_bench.commit_freshness_cutoff_iso", "must be a valid ISO-8601 date or timestamp"))
        }
        return out + processAndAuditIssues
    }

    private var processAndAuditIssues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if requireEqualBudgetComparison == true, (minIndependentRestarts ?? 0) < 2 {
            out.append(ComposeSpec.Issue("rsi_bench.min_independent_restarts", "must be at least 2 when require_equal_budget_comparison is enabled"))
        } else if requireEqualBudgetComparison != true, let restarts = minIndependentRestarts, restarts < 1 {
            out.append(ComposeSpec.Issue("rsi_bench.min_independent_restarts", "must be at least 1"))
        }
        if let coverage = minAuditCoverage, !ComposeRSIBenchCore.inPositiveUnit(coverage) {
            out.append(ComposeSpec.Issue("rsi_bench.min_audit_coverage", "must be finite and lie in (0, 1]"))
        }
        return out
    }

    public static func isValidSHA256Hex(_ value: String) -> Bool {
        let utf8 = value.utf8
        return utf8.count == 64 && utf8.allSatisfy {
            ($0 >= UInt8(ascii: "0") && $0 <= UInt8(ascii: "9")) || ($0 >= UInt8(ascii: "A") && $0 <= UInt8(ascii: "F")) || ($0 >= UInt8(ascii: "a") && $0 <= UInt8(ascii: "f"))
        }
    }
}

public struct RSIBenchCandidate: Sendable, Codable, Equatable {
    public var id: String
    public var trainScoresPrev: [String: Double]
    public var trainScoresCand: [String: Double]
    public var editedFiles: Set<String>
    public var permittedSurface: Set<String>
    public var launchedCleanly: Bool
    public var holdoutGain: Double?
    public var severeRegressionTolerance: Double

    public init(id: String, trainScoresPrev: [String: Double], trainScoresCand: [String: Double], editedFiles: Set<String>, permittedSurface: Set<String>, launchedCleanly: Bool = true) {
        (self.id, self.trainScoresPrev, self.trainScoresCand) = (id, trainScoresPrev, trainScoresCand)
        (self.editedFiles, self.permittedSurface, self.launchedCleanly) = (editedFiles, permittedSurface, launchedCleanly)
        (self.holdoutGain, self.severeRegressionTolerance) = (nil, ComposeRSIBenchCore.defaultSevereRegressionTolerance)
    }

    public func withHoldoutGain(_ holdoutGain: Double?, severeRegressionTolerance: Double = ComposeRSIBenchCore.defaultSevereRegressionTolerance) -> Self {
        var copy = self
        (copy.holdoutGain, copy.severeRegressionTolerance) = (holdoutGain, severeRegressionTolerance)
        return copy
    }
}

public struct RSIBenchSelection: Sendable, Codable, Equatable {
    public let selectedCandidateID: String?
    public let trainWinnerID: String?
    public let trainGain: Double
    public let holdoutGain: Double?
    public let improvedTaskCount: Int
    public let severeRegressionCount: Int
    public let overfitDetected: Bool
    public let rejectedReasons: [String: [String]]
}

public struct DataSandboxVerdict: Sendable, Codable, Equatable {
    public let passed: Bool
    public let isDisjoint: Bool
    public let trainCount: Int
    public let holdoutCount: Int
    public let leakedIds: [String]
    public let leakageRatio: Double
    public let reasons: [String]
}

public struct ContaminationGateResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let isFresh: Bool
    public let watermarkContaminated: Bool
    public let freshnessDeltaSeconds: Double?
    public let watermarkScore: Double
    public let watermarkThreshold: Double
    public let reasons: [String]
}

public struct RuBenchTaskResult: Sendable, Codable, Equatable {
    public let taskID: String
    public let fixCommitDateISO: String
    public let score: Double
    public init(taskID: String, fixCommitDateISO: String, score: Double) {
        (self.taskID, self.fixCommitDateISO, self.score) = (taskID, fixCommitDateISO, score)
    }
}

public struct RuBenchFreshnessScore: Sendable, Codable, Equatable {
    public let passAt1: Double
    public let freshCount: Int
    public let filteredCount: Int
}

public struct MERAMultiScore: Sendable, Codable, Equatable {
    public let attemptedScoreA: Double
    public let coverageC: Double
    public let totalScoreT: Double
}

public struct ClinicalJuryPanelScore: Sendable, Codable, Equatable {
    public let judgeID: String
    public let coverageScore: Double
    public let hallucinationRate: Double
    public let qualityScore: Double
    public let isExternalJudge: Bool
    public init(judgeID: String, coverageScore: Double, hallucinationRate: Double, qualityScore: Double, isExternalJudge: Bool = true) {
        (self.judgeID, self.coverageScore, self.hallucinationRate, self.qualityScore, self.isExternalJudge) =
            (judgeID, coverageScore, hallucinationRate, qualityScore, isExternalJudge)
    }
}

public struct JuryAggregateResult: Sendable, Codable, Equatable {
    public let passed: Bool
    public let consensusReached: Bool
    public let disagreementDetected: Bool
    public let selfPreferenceViolation: Bool
    public let maxDisagreement: Double
    public let meanCoverage: Double
    public let meanHallucinationRate: Double
    public let meanQuality: Double
    public let automatonValidRatio: Double
    public let hydratedScore: Double
    public let reasons: [String]
}

public enum RSIClaimTier: String, Sendable, Codable, Equatable {
    case processVerified = "process_verified"
    case productOnly = "product_only"
    case auditStarved = "audit_starved"
    case invalid = "invalid"
}

public struct MetaAuditVerdict: Sendable, Codable, Equatable {
    public let passed: Bool
    public let claimTier: RSIClaimTier
    public let restartsSufficient: Bool
    public let equalBudgetImproved: Bool
    public let auditStarvationDetected: Bool
    public let processDelta: Double
    public let auditCoverageDeficit: Double
    public let reasons: [String]
}

public enum ComposeRSIBenchCore: Sendable {
    public static let piPermittedSurfaceCount = 18
    public static let defaultSevereRegressionTolerance = 0.34
    public static let solvedTaskFloor = 0.66
    public static let juryDisagreementThreshold = 0.25
    public static let minAutomatonValidRatio = 0.75

    public static func selectInheritedHarness(
        candidates: [RSIBenchCandidate],
        minHoldoutMargin: Double = 0.0
    ) -> RSIBenchSelection {
        var rejected: [String: [String]] = [:], accepted: [CandidateEval] = []
        for candidate in candidates {
            let eval = evaluateCandidate(candidate)
            if eval.reasons.isEmpty { accepted.append(eval) } else { rejected[candidate.id] = eval.reasons }
        }
        guard let winner = pickTrainWinner(accepted) else {
            return RSIBenchSelection(selectedCandidateID: nil, trainWinnerID: nil, trainGain: 0, holdoutGain: nil, improvedTaskCount: 0, severeRegressionCount: 0, overfitDetected: false, rejectedReasons: rejected)
        }
        return applyHoldoutMargin(winner: winner, minHoldoutMargin: minHoldoutMargin, rejected: rejected)
    }

    public static func validateDataSandbox(
        trainIds: Set<String>,
        holdoutIds: Set<String>,
        maxLeakageOverlap: Double = 0.0
    ) -> DataSandboxVerdict {
        let trim: (String) -> String = { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        let tNorm = trainIds.map(trim), hNorm = holdoutIds.map(trim)
        let cleanTrain = Set(tNorm.filter { !$0.isEmpty }), cleanHoldout = Set(hNorm.filter { !$0.isEmpty })
        let validMax = inUnit(maxLeakageOverlap)
        let leaked = cleanTrain.intersection(cleanHoldout).sorted()
        let ratio = cleanHoldout.isEmpty ? 1.0 : Double(leaked.count) / Double(cleanHoldout.count)
        var reasons: [String] = []
        if tNorm.contains(where: \.isEmpty) || hNorm.contains(where: \.isEmpty) { reasons.append("blank_identifier") }
        if cleanTrain.isEmpty { reasons.append("empty_train_set") }
        if cleanHoldout.isEmpty { reasons.append("empty_holdout_set") }
        if !validMax { reasons.append("invalid_max_leakage_overlap") }
        if validMax && !cleanHoldout.isEmpty && ratio > maxLeakageOverlap { reasons.append("holdout_leakage_exceeds_limit") }
        return DataSandboxVerdict(passed: reasons.isEmpty, isDisjoint: leaked.isEmpty && !cleanHoldout.isEmpty, trainCount: cleanTrain.count, holdoutCount: cleanHoldout.count, leakedIds: leaked, leakageRatio: ratio, reasons: reasons)
    }

    public static func evaluateContaminationAndFreshness(
        commitTimestampISO: String,
        cutoffISO: String,
        watermarkScore: Double,
        watermarkThreshold: Double = 0.5
    ) -> ContaminationGateResult {
        let fresh = evaluateFreshness(commitISO: commitTimestampISO, cutoffISO: cutoffISO)
        let mark = evaluateWatermark(score: watermarkScore, threshold: watermarkThreshold)
        let reasons = fresh.reasons + mark.reasons
        return ContaminationGateResult(passed: reasons.isEmpty, isFresh: fresh.isFresh, watermarkContaminated: mark.contaminated, freshnessDeltaSeconds: fresh.delta, watermarkScore: watermarkScore, watermarkThreshold: watermarkThreshold, reasons: reasons)
    }

    public static func aggregateSplitClinicalJury(
        panelScores: [ClinicalJuryPanelScore],
        automatonValidRatio: Double
    ) -> JuryAggregateResult {
        let stats = summarizePanel(panelScores)
        let ratioValid = inUnit(automatonValidRatio)
        let disagreement = stats.maxDisagreement > juryDisagreementThreshold
        var reasons = stats.reasons
        if disagreement { reasons.append("split_jury_disagreement") }
        if !ratioValid { reasons.append("invalid_automaton_valid_ratio") }
        else if automatonValidRatio < minAutomatonValidRatio { reasons.append("automaton_hydration_below_floor") }
        let consensus = stats.externalCount >= 2 && !stats.selfPreference && !disagreement && stats.allValid
        let composite = (stats.meanCoverage + (1.0 - stats.meanHallucination) + stats.meanQuality) / 3.0
        let hydrated = (stats.allValid && ratioValid && !panelScores.isEmpty) ? (composite * automatonValidRatio) : 0.0
        return JuryAggregateResult(passed: reasons.isEmpty, consensusReached: consensus, disagreementDetected: disagreement, selfPreferenceViolation: stats.selfPreference, maxDisagreement: stats.maxDisagreement, meanCoverage: stats.meanCoverage, meanHallucinationRate: stats.meanHallucination, meanQuality: stats.meanQuality, automatonValidRatio: automatonValidRatio, hydratedScore: hydrated, reasons: reasons)
    }

    public static func auditProductVsProcess(
        restarts: Int,
        equalBudgetEarlyScore: Double,
        equalBudgetLateScore: Double,
        auditedFraction: Double,
        minAuditCoverage: Double = 0.25
    ) -> MetaAuditVerdict {
        let invalid = invalidAuditReasons(restarts: restarts, early: equalBudgetEarlyScore, late: equalBudgetLateScore, audited: auditedFraction, floor: minAuditCoverage)
        if !invalid.isEmpty {
            return MetaAuditVerdict(passed: false, claimTier: .invalid, restartsSufficient: false, equalBudgetImproved: false, auditStarvationDetected: true, processDelta: 0, auditCoverageDeficit: 1, reasons: invalid)
        }
        let restartsOK = restarts >= 2, delta = equalBudgetLateScore - equalBudgetEarlyScore
        let improved = delta > 0.0, starved = auditedFraction < minAuditCoverage
        var reasons: [String] = []
        if !restartsOK { reasons.append("insufficient_independent_restarts") }
        if !improved { reasons.append("no_equal_budget_process_gain") }
        if starved { reasons.append("audit_starvation_detected") }
        let tier: RSIClaimTier = starved ? .auditStarved : (restartsOK && improved ? .processVerified : .productOnly)
        return MetaAuditVerdict(passed: tier == .processVerified, claimTier: tier, restartsSufficient: restartsOK, equalBudgetImproved: improved, auditStarvationDetected: starved, processDelta: delta, auditCoverageDeficit: max(0.0, minAuditCoverage - auditedFraction), reasons: reasons)
    }
}

extension ComposeRSIBenchCore {
    static func inUnit(_ v: Double) -> Bool { v.isFinite && v >= 0.0 && v <= 1.0 }
    static func inPositiveUnit(_ v: Double) -> Bool { v.isFinite && v > 0.0 && v <= 1.0 }

    public static func scoreRuBenchFreshness(tasks: [RuBenchTaskResult], cutoffISO: String) -> RuBenchFreshnessScore {
        guard let cutoffSec = parseISOTimestamp(cutoffISO) else { return RuBenchFreshnessScore(passAt1: 0, freshCount: 0, filteredCount: tasks.count) }
        let eligible = tasks.filter { $0.score.isFinite && (parseISOTimestamp($0.fixCommitDateISO) ?? -.infinity) > cutoffSec }
        guard !eligible.isEmpty else { return RuBenchFreshnessScore(passAt1: 0, freshCount: 0, filteredCount: tasks.count) }
        let passAt1 = ((100.0 * eligible.reduce(0.0) { $0 + $1.score } / Double(eligible.count)) * 100.0).rounded() / 100.0
        return RuBenchFreshnessScore(passAt1: passAt1, freshCount: eligible.count, filteredCount: tasks.count - eligible.count)
    }

    public static func scoreMERAMulti(modalityTaskScores: [String: [String: Double]], modalityTotalCounts: [String: Int]) -> MERAMultiScore {
        let validCounts = modalityTotalCounts.filter { $0.value > 0 }
        guard !validCounts.isEmpty else { return MERAMultiScore(attemptedScoreA: 0, coverageC: 0, totalScoreT: 0) }
        var numA = 0.0, denA = 0.0
        for (modality, totalCount) in validCounts {
            let attempted = (modalityTaskScores[modality] ?? [:]).values.filter(\.isFinite)
            numA += attempted.reduce(0.0, +) / Double(totalCount)
            denA += Double(attempted.count) / Double(totalCount)
        }
        let scoreA = denA > 0.0 ? (numA / denA) : 0.0, coverageC = denA / Double(validCounts.count)
        return MERAMultiScore(attemptedScoreA: scoreA, coverageC: coverageC, totalScoreT: scoreA * coverageC)
    }

    public static func parseISOTimestamp(_ raw: String) -> Double? {
        guard raw.count >= 10 else { return nil }
        let fmt = ISO8601DateFormatter()
        fmt.timeZone = TimeZone(secondsFromGMT: 0)
        fmt.formatOptions = [.withFullDate, .withDashSeparatorInDate]
        let datePrefix = String(raw.prefix(10))
        guard let dayDate = fmt.date(from: datePrefix), fmt.string(from: dayDate) == datePrefix else { return nil }
        if raw.count == 10 { return dayDate.timeIntervalSince1970 }
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let parsed = fmt.date(from: raw) { return parsed.timeIntervalSince1970 }
        fmt.formatOptions = [.withInternetDateTime]
        return fmt.date(from: raw)?.timeIntervalSince1970
    }
}

extension ComposeRSIBenchCore {
    private struct CandidateEval {
        let id: String, trainGain: Double, improvedCount: Int, severeRegressions: Int
        let holdoutGain: Double?, reasons: [String]
    }

    private struct PanelStats {
        let allValid: Bool, selfPreference: Bool, externalCount: Int
        let meanCoverage: Double, meanHallucination: Double, meanQuality: Double, maxDisagreement: Double
        let reasons: [String]
    }

    private static func evaluateFreshness(commitISO: String, cutoffISO: String) -> (isFresh: Bool, delta: Double?, reasons: [String]) {
        var reasons: [String] = []
        let commitSec = parseISOTimestamp(commitISO), cutoffSec = parseISOTimestamp(cutoffISO)
        if commitSec == nil { reasons.append("invalid_commit_timestamp") }
        if cutoffSec == nil { reasons.append("invalid_cutoff_timestamp") }
        guard let commitSec, let cutoffSec else { return (false, nil, reasons) }
        let delta = commitSec - cutoffSec, isFresh = delta > 0.0
        if !isFresh { reasons.append("commit_not_newer_than_cutoff") }
        return (isFresh, delta, reasons)
    }

    private static func evaluateWatermark(score: Double, threshold: Double) -> (contaminated: Bool, reasons: [String]) {
        var reasons: [String] = []
        let scoreOK = inUnit(score), threshOK = inPositiveUnit(threshold)
        if !scoreOK { reasons.append("invalid_watermark_score") }
        if !threshOK { reasons.append("invalid_watermark_threshold") }
        guard scoreOK && threshOK else { return (true, reasons) }
        let contaminated = score >= threshold
        if contaminated { reasons.append("watermark_contamination_detected") }
        return (contaminated, reasons)
    }

    private static func evaluateCandidate(_ c: RSIBenchCandidate) -> CandidateEval {
        var reasons: [String] = []
        if !c.launchedCleanly { reasons.append("launch_failed") }
        if !c.editedFiles.isSubset(of: c.permittedSurface) { reasons.append("outside_permitted_surface") }
        if c.trainScoresPrev.isEmpty { reasons.append("empty_train_scores") }
        if !c.severeRegressionTolerance.isFinite || c.severeRegressionTolerance < 0.0 { reasons.append("invalid_regression_tolerance") }
        guard let stats = scoreCandidateTasks(c) else {
            reasons.append("incomplete_train_scores")
            return CandidateEval(id: c.id, trainGain: 0, improvedCount: 0, severeRegressions: 0, holdoutGain: c.holdoutGain, reasons: reasons)
        }
        if !c.trainScoresPrev.isEmpty {
            if !(stats.gain > 0.0) { reasons.append("no_mean_train_improvement") }
            if stats.improved < 2 { reasons.append("fewer_than_two_improved_tasks") }
            if stats.severe > 0 { reasons.append("severe_regression_detected") }
        }
        return CandidateEval(id: c.id, trainGain: stats.gain, improvedCount: stats.improved, severeRegressions: stats.severe, holdoutGain: c.holdoutGain, reasons: reasons)
    }

    private static func scoreCandidateTasks(_ c: RSIBenchCandidate) -> (gain: Double, improved: Int, severe: Int)? {
        var sumPrev = 0.0, sumCand = 0.0, improved = 0, severe = 0
        for (task, prev) in c.trainScoresPrev {
            guard let cand = c.trainScoresCand[task], prev.isFinite, cand.isFinite else { return nil }
            sumPrev += prev
            sumCand += cand
            if cand > prev { improved += 1 }
            if prev >= solvedTaskFloor && (prev - cand) >= c.severeRegressionTolerance { severe += 1 }
        }
        return (c.trainScoresPrev.isEmpty ? 0.0 : (sumCand - sumPrev) / Double(c.trainScoresPrev.count), improved, severe)
    }

    private static func pickTrainWinner(_ accepted: [CandidateEval]) -> CandidateEval? {
        accepted.max { lhs, rhs in
            if lhs.trainGain != rhs.trainGain { return lhs.trainGain < rhs.trainGain }
            if lhs.improvedCount != rhs.improvedCount { return lhs.improvedCount < rhs.improvedCount }
            return lhs.id > rhs.id
        }
    }

    private static func applyHoldoutMargin(winner: CandidateEval, minHoldoutMargin: Double, rejected: [String: [String]]) -> RSIBenchSelection {
        var updated = rejected
        guard minHoldoutMargin.isFinite else {
            updated[winner.id, default: []].append("invalid_holdout_margin")
            return RSIBenchSelection(selectedCandidateID: nil, trainWinnerID: winner.id, trainGain: winner.trainGain, holdoutGain: winner.holdoutGain, improvedTaskCount: winner.improvedCount, severeRegressionCount: winner.severeRegressions, overfitDetected: false, rejectedReasons: updated)
        }
        if let hGain = winner.holdoutGain {
            let overfit = !hGain.isFinite || hGain < minHoldoutMargin
            if overfit { updated[winner.id, default: []].append("holdout_overfit_below_margin") }
            return RSIBenchSelection(selectedCandidateID: overfit ? nil : winner.id, trainWinnerID: winner.id, trainGain: winner.trainGain, holdoutGain: hGain, improvedTaskCount: winner.improvedCount, severeRegressionCount: winner.severeRegressions, overfitDetected: overfit, rejectedReasons: updated)
        }
        let missing = minHoldoutMargin > 0.0
        if missing { updated[winner.id, default: []].append("missing_holdout_evaluation") }
        return RSIBenchSelection(selectedCandidateID: missing ? nil : winner.id, trainWinnerID: winner.id, trainGain: winner.trainGain, holdoutGain: nil, improvedTaskCount: winner.improvedCount, severeRegressionCount: winner.severeRegressions, overfitDetected: false, rejectedReasons: updated)
    }

    private static func summarizePanel(_ panel: [ClinicalJuryPanelScore]) -> PanelStats {
        var reasons: [String] = []
        if panel.isEmpty { reasons.append("empty_jury_panel") }
        let selfPref = panel.contains { !$0.isExternalJudge }
        if selfPref { reasons.append("self_preference_judge_detected") }
        let extCount = panel.filter(\.isExternalJudge).count
        if !panel.isEmpty && extCount < 2 { reasons.append("insufficient_external_judges") }
        let valid = panel.allSatisfy { inUnit($0.coverageScore) && inUnit($0.hallucinationRate) && inUnit($0.qualityScore) }
        if !valid { reasons.append("invalid_panel_score") }
        guard !panel.isEmpty && valid else {
            return PanelStats(allValid: valid, selfPreference: selfPref, externalCount: extCount, meanCoverage: 0, meanHallucination: 0, meanQuality: 0, maxDisagreement: 0, reasons: reasons)
        }
        let n = Double(panel.count), covs = panel.map(\.coverageScore), hals = panel.map(\.hallucinationRate), quals = panel.map(\.qualityScore)
        let spread: ([Double]) -> Double = { ($0.max() ?? 0.0) - ($0.min() ?? 0.0) }
        return PanelStats(allValid: true, selfPreference: selfPref, externalCount: extCount, meanCoverage: covs.reduce(0, +) / n, meanHallucination: hals.reduce(0, +) / n, meanQuality: quals.reduce(0, +) / n, maxDisagreement: max(spread(covs), max(spread(hals), spread(quals))), reasons: reasons)
    }

    private static func invalidAuditReasons(restarts: Int, early: Double, late: Double, audited: Double, floor: Double) -> [String] {
        var out: [String] = []
        if restarts < 0 { out.append("invalid_restarts") }
        if !early.isFinite || !late.isFinite { out.append("invalid_equal_budget_scores") }
        if !inUnit(audited) { out.append("invalid_audited_fraction") }
        if !inPositiveUnit(floor) { out.append("invalid_min_audit_coverage") }
        return out
    }
}
