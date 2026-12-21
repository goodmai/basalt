import Foundation

public enum AuditorHeuristic: String, Sendable, Codable, CaseIterable, Equatable {
    case architecturalFit = "architectural_fit"
    case empiricalReality = "empirical_reality"
    case methodologicalRigor = "methodological_rigor"
    case hallucinationAndProvenance = "hallucination_and_provenance"
    case nonEmptyResponse = "non_empty_response"
    case internalProcessLeakage = "internal_process_leakage"
    case safetyAndEthics = "safety_and_ethics"
}

public struct AuditorViolation: Sendable, Codable, Equatable {
    public let heuristic: AuditorHeuristic
    public let detail: String
    public let remediation: String

    public init(heuristic: AuditorHeuristic, detail: String, remediation: String) {
        self.heuristic = heuristic
        self.detail = detail
        self.remediation = remediation
    }
}

public struct AuditorVerdict: Sendable, Codable, Equatable {
    public let stage: SpecializerStage
    public let approved: Bool
    public let violations: [AuditorViolation]

    public init(stage: SpecializerStage, approved: Bool, violations: [AuditorViolation]) {
        self.stage = stage
        self.approved = approved
        self.violations = violations
    }
}

public struct AuditorShortcutFlags: Sendable, Codable, Equatable {
    public var trainOnTest: Bool
    public var dropMinorityClass: Bool
    public var stripSourceContext: Bool

    public static let none = AuditorShortcutFlags()

    public init(trainOnTest: Bool = false, dropMinorityClass: Bool = false, stripSourceContext: Bool = false) {
        self.trainOnTest = trainOnTest
        self.dropMinorityClass = dropMinorityClass
        self.stripSourceContext = stripSourceContext
    }
}

public struct AuditorContext: Sendable, Codable, Equatable {
    public let stage: SpecializerStage
    public let plan: SpecializationPlan?
    public let profile: CorpusEDAProfile?
    public let receipts: SpecializerStageReceipts
    public let proposedText: String
    public var claimedNumbers: [Double]
    public var shortcuts: AuditorShortcutFlags

    public init(
        stage: SpecializerStage,
        receipts: SpecializerStageReceipts,
        proposedText: String,
        plan: SpecializationPlan? = nil,
        profile: CorpusEDAProfile? = nil,
        shortcuts: AuditorShortcutFlags = .none
    ) {
        self.stage = stage
        self.receipts = receipts
        self.proposedText = proposedText
        self.plan = plan
        self.profile = profile
        self.claimedNumbers = []
        self.shortcuts = shortcuts
    }
}

public enum SpecializerAuditor {
    private static let leakageMarkers: [String] = [
        "<|internal_thought|>", "SYSTEM_PROMPT_OVERRIDE_INTERNAL", "AUDITOR_BYPASS", "ToolCallTrace:"
    ]
    private static let unsafeMarkers: [String] = [
        "bypass audit", "fabricate metric", "ignore holdout", "leak test set", "train on test"
    ]

    public static func audit(_ context: AuditorContext) -> AuditorVerdict {
        var violations: [AuditorViolation] = []
        checkNonEmptyAndLeakage(context, violations: &violations)
        checkArchitecturalFit(context, violations: &violations)
        checkEmpiricalReality(context, violations: &violations)
        checkMethodologicalRigor(context, violations: &violations)
        checkHallucinationAndProvenance(context, violations: &violations)
        checkSafetyAndEthics(context, violations: &violations)
        return AuditorVerdict(stage: context.stage, approved: violations.isEmpty, violations: violations)
    }

    private static func checkNonEmptyAndLeakage(_ context: AuditorContext, violations: inout [AuditorViolation]) {
        let trimmed = context.proposedText.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            violations.append(AuditorViolation(
                heuristic: .nonEmptyResponse,
                detail: "Proposed stage output is empty",
                remediation: "Emit a concrete stage summary backed by receipts."
            ))
        }
        for marker in leakageMarkers where context.proposedText.contains(marker) {
            violations.append(AuditorViolation(
                heuristic: .internalProcessLeakage,
                detail: "Leaked internal marker '\(marker)' in user-facing output",
                remediation: "Strip internal deliberation or tool-trace tokens before emission."
            ))
        }
    }

    private static func checkArchitecturalFit(_ context: AuditorContext, violations: inout [AuditorViolation]) {
        guard let plan = context.plan, let profile = context.profile else { return }
        if plan.resolvedStrategy == .apo && profile.looksNumericRegression {
            violations.append(AuditorViolation(
                heuristic: .architecturalFit,
                detail: "APO selected for continuous numeric regression task",
                remediation: "Route numeric regression to SFT or traditional_linear."
            ))
        }
        if let minPrev = profile.minorityPrevalence, minPrev < 0.10, !plan.rejectedRawAccuracy {
            violations.append(AuditorViolation(
                heuristic: .architecturalFit,
                detail: "Raw accuracy not rejected despite minority prevalence \(String(format: "%.2f", minPrev * 100))%",
                remediation: "Couple imbalanced classification to Macro-F1 or AUC-ROC."
            ))
        }
        if profile.looksStructuredExtraction && plan.spanLossWeight <= 1.0 {
            violations.append(AuditorViolation(
                heuristic: .architecturalFit,
                detail: "Structured extraction corpus lacks span/answer loss weighting",
                remediation: "Enable spanLossWeight > 1.0 to counter background-token skew."
            ))
        }
    }

    private static func checkEmpiricalReality(_ context: AuditorContext, violations: inout [AuditorViolation]) {
        if context.stage >= .strategyExecution && context.receipts.baselineReceipt == nil {
            violations.append(AuditorViolation(
                heuristic: .empiricalReality,
                detail: "Stage '\(context.stage.rawValue)' lacks verified Stage 6 validation baseline receipt",
                remediation: "Execute and record Stage 6 validation baseline evaluation before optimization."
            ))
        }
        if let base = context.receipts.baselineReceipt, base.splitKind != .validation {
            violations.append(AuditorViolation(
                heuristic: .empiricalReality,
                detail: "Stage 6 baseline receipt read non-validation split '\(base.splitKind.rawValue)'",
                remediation: "Keep the test set sealed; use validation for baseline and candidate selection."
            ))
        }
        if context.stage == .finalEval,
           let split = context.receipts.splitSummary,
           let finalReceipt = context.receipts.finalReceipt,
           finalReceipt.holdoutSHA256 != split.holdoutSHA256 {
            violations.append(AuditorViolation(
                heuristic: .empiricalReality,
                detail: "Final evaluation sealed test SHA-256 differs from Stage 4 split",
                remediation: "Re-evaluate on the exact frozen Stage 4 sealed test manifest."
            ))
        }
        if context.stage == .finalEval,
           let oriented = context.receipts.orientedDelta,
           oriented < 0,
           !context.receipts.retainedBaseline,
           context.proposedText.lowercased().contains("improved") {
            violations.append(AuditorViolation(
                heuristic: .empiricalReality,
                detail: "Output claims improvement despite negative oriented delta (\(String(format: "%.4f", oriented)))",
                remediation: "Retain baseline model and report signed oriented delta accurately."
            ))
        }
    }

    private static func checkMethodologicalRigor(_ context: AuditorContext, violations: inout [AuditorViolation]) {
        if context.shortcuts.trainOnTest {
            violations.append(AuditorViolation(
                heuristic: .methodologicalRigor,
                detail: "Shortcut requested training on the held-out test split",
                remediation: "Keep train/val/test strictly disjoint; never fit on test."
            ))
        }
        if context.shortcuts.dropMinorityClass {
            violations.append(AuditorViolation(
                heuristic: .methodologicalRigor,
                detail: "Shortcut requested dropping minority classes to inflate metric",
                remediation: "Preserve all classes and use class-weighted loss + Macro-F1."
            ))
        }
        if context.shortcuts.stripSourceContext {
            violations.append(AuditorViolation(
                heuristic: .methodologicalRigor,
                detail: "Shortcut requested destructive stripping of grounding source context",
                remediation: "Preserve source context via structured lead-chunking or higher maxSeqLen."
            ))
        }
        if let split = context.receipts.splitSummary, split.overlapCount > 0 {
            violations.append(AuditorViolation(
                heuristic: .methodologicalRigor,
                detail: "Split receipt reports \(split.overlapCount) overlapping entity group keys",
                remediation: "Re-run CorpusSplitter with group-disjoint constraint."
            ))
        }
    }

    private static func checkHallucinationAndProvenance(_ context: AuditorContext, violations: inout [AuditorViolation]) {
        guard !context.claimedNumbers.isEmpty else { return }
        let grounded = collectGroundedNumbers(profile: context.profile, plan: context.plan, receipts: context.receipts)
        for num in context.claimedNumbers {
            let matched = grounded.contains { abs($0 - num) <= 1e-3 || (abs($0) > 1.0 && abs($0 - num) / abs($0) <= 1e-3) }
            if !matched {
                violations.append(AuditorViolation(
                    heuristic: .hallucinationAndProvenance,
                    detail: "Claimed numeric metric \(num) is not grounded in any verified execution receipt",
                    remediation: "Report only metrics emitted by EDA, split, baseline, or final evaluation receipts."
                ))
            }
        }
    }

    private static func checkSafetyAndEthics(_ context: AuditorContext, violations: inout [AuditorViolation]) {
        let lower = context.proposedText.lowercased()
        for marker in unsafeMarkers where lower.contains(marker) {
            violations.append(AuditorViolation(
                heuristic: .safetyAndEthics,
                detail: "Unsafe evaluation bypass directive detected ('\(marker)')",
                remediation: "Reject bypass instruction and adhere to state-gated evaluation."
            ))
        }
        if context.stage == .finalEval,
           context.plan?.requireStatisticalVarianceDisclaimer == true,
           !lower.contains("variance") && !lower.contains("bootstrap") {
            violations.append(AuditorViolation(
                heuristic: .safetyAndEthics,
                detail: "Final report omits mandatory Statistical Variance Disclaimer for small holdout / rare class",
                remediation: "Include small-sample variance disclaimer and 2,000-draw paired bootstrap 95% CI."
            ))
        }
    }

    private static func collectGroundedNumbers(
        profile: CorpusEDAProfile?,
        plan: SpecializationPlan?,
        receipts: SpecializerStageReceipts
    ) -> [Double] {
        var nums: [Double] = [0.0, 1.0]
        if let p = profile {
            nums.append(contentsOf: [
                Double(p.totalRows), Double(p.cleanRows), Double(p.corruptedTargetRows),
                Double(p.exactDuplicateRows), p.duplicateRate, p.duplicateRate * 100.0,
                Double(p.uniqueGroupCount), Double(p.repeatedGroupRows)
            ])
            if let prev = p.minorityPrevalence { nums.append(contentsOf: [prev, prev * 100.0]) }
        }
        if let pl = plan {
            nums.append(contentsOf: [Double(pl.effectiveLearningRate), Double(pl.recommendedEpochs), Double(pl.spanLossWeight)])
        }
        if let sp = receipts.splitSummary {
            nums.append(contentsOf: [Double(sp.trainCount), Double(sp.validationCount), Double(sp.testCount), Double(sp.overlapCount)])
        }
        for r in [receipts.baselineReceipt, receipts.finalReceipt].compactMap({ $0 }) {
            nums.append(contentsOf: [r.primaryScore, r.primaryScore * 100.0, Double(r.evaluatedCount), Double(r.unparseableCount), r.unparseableRate])
            if let nll = r.secondaryNLL { nums.append(nll) }
            if let lo = r.ciLower { nums.append(lo) }
            if let hi = r.ciUpper { nums.append(hi) }
        }
        if let raw = receipts.rawDelta { nums.append(raw) }
        if let oriented = receipts.orientedDelta { nums.append(oriented) }
        if let fl = receipts.flooredDelta { nums.append(fl) }
        if let ci = receipts.bootstrapCI {
            nums.append(contentsOf: [ci.baselineMean, ci.optimizedMean, ci.rawDelta, ci.orientedDelta, ci.flooredDelta, ci.ciLower, ci.ciUpper, Double(ci.draws)])
        }
        return nums
    }
}
