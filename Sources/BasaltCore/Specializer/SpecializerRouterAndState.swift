import Crypto
import Foundation

public struct SpecializerRunProvenance: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let runID: String
    public let modelID: String
    public let tokenizerRevision: String
    public let corpusSHA256: String
    public let requestedStrategy: SpecializationStrategy
    public let effectiveStrategy: SpecializationStrategy
    public let resolvedMetric: SpecializerMetricKind
    public let systemPromptOverride: String?
    public let requestedLearningRate: Float
    public let effectiveLearningRate: Float
    public let planFingerprint: String
    public let auditorEnabled: Bool
    public let retainBaseline: Bool
    public let reviewStatus: String

    public init(
        runID: String,
        modelID: String,
        tokenizerRevision: String,
        corpusSHA256: String,
        plan: SpecializationPlan,
        config: SpecializerConfiguration
    ) {
        self.schemaVersion = 1
        self.runID = runID
        self.modelID = modelID
        self.tokenizerRevision = tokenizerRevision
        self.corpusSHA256 = corpusSHA256
        self.requestedStrategy = plan.requestedStrategy
        self.effectiveStrategy = plan.resolvedStrategy
        self.resolvedMetric = plan.resolvedMetric
        self.systemPromptOverride = plan.systemPromptOverride
        self.requestedLearningRate = plan.requestedLearningRate
        self.effectiveLearningRate = plan.effectiveLearningRate
        self.planFingerprint = plan.canonicalFingerprint
        self.auditorEnabled = config.auditorEnabled
        self.retainBaseline = config.retainBaseline
        self.reviewStatus = config.auditorEnabled ? "audited" : "unaudited_opt_out"
    }
}

public struct SpecializerComparisonResult: Sendable, Codable, Equatable {
    public let baseline: Double
    public let candidate: Double
    public let direction: MetricDirection
    public let rawDelta: Double
    public let orientedDelta: Double
    public let displayFlooredImprovement: Double
    public let selectedCandidate: Bool
    public let retainedBaseline: Bool
    public let tiePolicy: SelectionTiePolicy

    public static func evaluate(
        baseline: Double,
        candidate: Double,
        direction: MetricDirection,
        retainBaseline: Bool = true,
        tiePolicy: SelectionTiePolicy = .retainBaselineOnTie
    ) throws(BasaltError) -> SpecializerComparisonResult {
        guard baseline.isFinite, candidate.isFinite else {
            throw .invalidRequestStructure(details: "specializer: nonfinite baseline or candidate metric cannot pass comparison")
        }
        let rawDelta = candidate - baseline
        let orientedDelta = direction == .higherIsBetter ? (candidate - baseline) : (baseline - candidate)
        let isImproved: Bool
        if orientedDelta > 0 {
            isImproved = true
        } else if orientedDelta < 0 {
            isImproved = false
        } else {
            isImproved = tiePolicy == .preferCandidateOnTie
        }
        let keepBase = retainBaseline && !isImproved
        return SpecializerComparisonResult(
            baseline: baseline,
            candidate: candidate,
            direction: direction,
            rawDelta: rawDelta,
            orientedDelta: orientedDelta,
            displayFlooredImprovement: max(0.0, orientedDelta),
            selectedCandidate: !keepBase,
            retainedBaseline: keepBase,
            tiePolicy: tiePolicy
        )
    }
}

public struct SpecializationPlan: Sendable, Codable, Equatable {
    public let requestedStrategy: SpecializationStrategy
    public let resolvedStrategy: SpecializationStrategy
    public let resolvedMetric: SpecializerMetricKind
    public let metricDirection: MetricDirection
    public let useClassWeightedLoss: Bool
    public let classWeights: [String: Double]
    public let requestedSpanLossWeight: Float
    public let spanLossWeight: Float
    public let requestedLearningRate: Float
    public let effectiveLearningRate: Float
    public let packLRFloorApplied: Bool
    public let recommendedEpochs: Int
    public let applySystemPromptOverride: Bool
    public let systemPromptOverride: String?
    public let requireStatisticalVarianceDisclaimer: Bool
    public let rejectedRawAccuracy: Bool
    public let rationale: [String]

    public var canonicalFingerprint: String {
        var hasher = SHA256()
        let fields: [String] = [
            requestedStrategy.rawValue, resolvedStrategy.rawValue, resolvedMetric.rawValue,
            metricDirection.rawValue, String(useClassWeightedLoss),
            String(requestedSpanLossWeight.bitPattern), String(spanLossWeight.bitPattern),
            String(requestedLearningRate.bitPattern), String(effectiveLearningRate.bitPattern),
            String(packLRFloorApplied), String(recommendedEpochs),
            String(applySystemPromptOverride), systemPromptOverride ?? "<nil>",
            String(requireStatisticalVarianceDisclaimer), String(rejectedRawAccuracy)
        ]
        for field in fields {
            hasher.update(data: Data("\(field.utf8.count):\(field)\0".utf8))
        }
        for key in classWeights.keys.sorted() {
            let bits = (classWeights[key] ?? 0).bitPattern
            hasher.update(data: Data("w:\(key.utf8.count):\(key)=\(bits)\0".utf8))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

public struct SplitReceiptSummary: Sendable, Codable, Equatable {
    public let trainCount: Int
    public let validationCount: Int
    public let testCount: Int
    public let groupColumn: String?
    public let independentGroupCount: Int
    public let overlapCount: Int
    public let isStratified: Bool
    public let overrodePreassignedSplits: Bool
    public let externalHoldoutPreserved: Bool
    public let validationSHA256: String
    public let holdoutSHA256: String
    public let excludedOverlengthCount: Int
    public let sparsityWarnings: [String]

    public init(from split: CorpusSplitResult) {
        self.trainCount = split.train.count
        self.validationCount = split.validation.count
        self.testCount = split.test.count
        self.groupColumn = split.groupColumn
        self.independentGroupCount = split.independentGroupCount
        self.overlapCount = split.overlapCount
        self.isStratified = split.isStratified
        self.overrodePreassignedSplits = split.overrodePreassignedSplits
        self.externalHoldoutPreserved = split.externalHoldoutPreserved
        self.validationSHA256 = split.validationSHA256
        self.holdoutSHA256 = split.holdoutSHA256
        self.excludedOverlengthCount = split.manifest.excludedOverlengthIDs.count
        self.sparsityWarnings = split.sparsityWarnings
    }
}

public struct SpecializerEvaluationReceipt: Sendable, Codable, Equatable {
    public var runID: String
    public var splitKind: SpecializerSplitKind
    public let metricKind: SpecializerMetricKind
    public let direction: MetricDirection
    public let primaryScore: Double
    public var secondaryNLL: Double?
    public let evaluatedCount: Int
    public var unparseableCount: Int
    public let holdoutSHA256: String
    public var scorerVersion: String
    public var ciLower: Double?
    public var ciUpper: Double?

    public var unparseableRate: Double {
        evaluatedCount > 0 ? Double(unparseableCount) / Double(evaluatedCount) : 0
    }

    public init(
        metricKind: SpecializerMetricKind,
        primaryScore: Double,
        evaluatedCount: Int,
        holdoutSHA256: String,
        splitKind: SpecializerSplitKind = .validation,
        runID: String = "run-default"
    ) {
        self.runID = runID
        self.splitKind = splitKind
        self.metricKind = metricKind
        self.direction = metricKind.direction
        self.primaryScore = primaryScore
        self.evaluatedCount = evaluatedCount
        self.holdoutSHA256 = holdoutSHA256
        self.secondaryNLL = nil
        self.unparseableCount = 0
        self.scorerVersion = "specializer-v1"
        self.ciLower = nil
        self.ciUpper = nil
    }
}

public struct SpecializerStageReceipts: Sendable, Codable, Equatable {
    public let provenance: SpecializerRunProvenance
    public var edaProfile: CorpusEDAProfile?
    public var feasibilitySummary: String?
    public var plan: SpecializationPlan?
    public var splitSummary: SplitReceiptSummary?
    public var manifest: SealedSplitManifest?
    public var evalSetupVerified: Bool = false
    public var baselineReceipt: SpecializerEvaluationReceipt?
    public var validationCandidateReceipt: SpecializerEvaluationReceipt?
    public var validationSelectionComparison: SpecializerComparisonResult?
    public var executionSummary: String?
    public var finalReceipt: SpecializerEvaluationReceipt?
    public var sealedComparison: SpecializerComparisonResult?
    public var rawDelta: Double?
    public var orientedDelta: Double?
    public var flooredDelta: Double?
    public var retainedBaseline: Bool = false
    public var testUnsealed: Bool = false
    public var bootstrapCI: BootstrapCIResult?
    public var auditorVerdicts: [AuditorVerdict] = []

    public init(provenance: SpecializerRunProvenance) {
        self.provenance = provenance
    }
}

public enum SpecializationRouter {
    public static func plan(
        profile: CorpusEDAProfile,
        config: SpecializerConfiguration,
        baseLearningRate: Float
    ) throws(BasaltError) -> SpecializationPlan {
        let strategy = try resolveStrategy(requested: config.strategy, metric: config.metric, profile: profile)
        let (metric, rejectedAccuracy) = resolveMetric(requested: config.metric, profile: profile)
        let weights = computeClassWeights(profile: profile, power: config.classWeightPower)
        let spanWeight: Float = profile.looksStructuredExtraction ? config.spanLossWeight : 1.0
        let applyFloor = config.packFFD && config.applyPackedLRFloor
        let effectiveLR = FFDSequencePacker.effectivePackedLearningRate(
            baseLearningRate, floor: config.packedBatchLRFloor, applyFloor: applyFloor
        )
        let trainEst = max(1, (profile.cleanRows * config.splitRatios.trainPercent) / 100)
        let promptOverride = buildPromptOverride(profile: profile)
        let rationale = buildRationale(RationaleInputs(
            profile: profile, strategy: strategy, metric: metric, rejectedAccuracy: rejectedAccuracy,
            useClassWeights: !weights.isEmpty, spanWeight: spanWeight,
            requestedLR: baseLearningRate, effectiveLR: effectiveLR
        ))
        return SpecializationPlan(
            requestedStrategy: config.strategy,
            resolvedStrategy: strategy,
            resolvedMetric: metric,
            metricDirection: metric.direction,
            useClassWeightedLoss: !weights.isEmpty,
            classWeights: weights,
            requestedSpanLossWeight: config.spanLossWeight,
            spanLossWeight: spanWeight,
            requestedLearningRate: baseLearningRate,
            effectiveLearningRate: effectiveLR,
            packLRFloorApplied: effectiveLR > baseLearningRate,
            recommendedEpochs: FFDSequencePacker.recommendedEpochs(trainCount: trainEst),
            applySystemPromptOverride: promptOverride != nil,
            systemPromptOverride: promptOverride,
            requireStatisticalVarianceDisclaimer: profile.varianceDisclaimerRequired,
            rejectedRawAccuracy: rejectedAccuracy,
            rationale: rationale
        )
    }

    private static func resolveStrategy(
        requested: SpecializationStrategy,
        metric: SpecializerMetricKind,
        profile: CorpusEDAProfile
    ) throws(BasaltError) -> SpecializationStrategy {
        if requested == .apo && profile.looksNumericRegression {
            throw .invalidRequestStructure(
                details: "specializer: APO is structurally unsuited for continuous numeric regression; select sft or traditional_linear"
            )
        }
        if requested != .auto { return requested }
        if metric == .nll { return .sft }
        if profile.looksNumericRegression && profile.cleanRows < 500 { return .traditionalLinear }
        if profile.cleanRows < 40 && !profile.looksNumericRegression { return .apo }
        return .sft
    }

    private static func resolveMetric(
        requested: SpecializerMetricKind,
        profile: CorpusEDAProfile
    ) -> (SpecializerMetricKind, Bool) {
        let skewed = (profile.minorityPrevalence ?? 1.0) < 0.15
        if requested != .auto { return (requested, skewed) }
        if profile.looksNumericRegression { return (.mae, false) }
        if profile.isClassification {
            if let prev = profile.minorityPrevalence, prev < 0.10, profile.classCounts.count == 2 {
                return (.aucROC, true)
            }
            return (.macroF1, skewed || profile.isClassification)
        }
        if profile.looksStructuredExtraction { return (.entityMacroF1, false) }
        return (.rougeL, false)
    }

    private static func computeClassWeights(profile: CorpusEDAProfile, power: Double) -> [String: Double] {
        guard profile.isClassification, let minPrev = profile.minorityPrevalence, minPrev < 0.15, power > 0 else {
            return [:]
        }
        let total = Double(profile.classCounts.values.reduce(0, +))
        let k = Double(profile.classCounts.count)
        guard total > 0, k > 0 else { return [:] }
        var raw: [String: Double] = [:]
        for (cls, count) in profile.classCounts { raw[cls] = pow(total / (k * Double(max(1, count))), power) }
        let meanW = raw.values.reduce(0, +) / Double(raw.count)
        guard meanW > 0 else { return raw }
        var normalized: [String: Double] = [:]
        for (cls, w) in raw { normalized[cls] = w / meanW }
        return normalized
    }

    private static func buildPromptOverride(profile: CorpusEDAProfile) -> String? {
        var clauses: [String] = []
        if profile.promptTargetContradiction {
            let labels = profile.classCounts.keys.sorted().joined(separator: ", ")
            clauses.append("Output ONLY one exact categorical label from [\(labels)]. Do not output numeric Likert scores or XML tags.")
        }
        if let quirk = profile.literalNullQuirk {
            clauses.append("When no error or target applies, respond with the exact literal string '\(quirk)'.")
        }
        return clauses.isEmpty ? nil : clauses.joined(separator: " ")
    }

    private struct RationaleInputs {
        let profile: CorpusEDAProfile
        let strategy: SpecializationStrategy
        let metric: SpecializerMetricKind
        let rejectedAccuracy: Bool
        let useClassWeights: Bool
        let spanWeight: Float
        let requestedLR: Float
        let effectiveLR: Float
    }

    private static func buildRationale(_ input: RationaleInputs) -> [String] {
        var notes: [String] = ["strategy=\(input.strategy.rawValue)", "metric=\(input.metric.rawValue)"]
        if input.rejectedAccuracy { notes.append("rejected raw accuracy due to classification skew") }
        if input.useClassWeights { notes.append("enabled inverse-frequency class weights") }
        if input.spanWeight > 1.0 { notes.append("enabled span loss weight \(input.spanWeight)x") }
        if input.profile.selectedGroupColumn != nil { notes.append("enforced transitive group-disjoint splitting") }
        notes.append("requested_lr=\(input.requestedLR) effective_lr=\(input.effectiveLR)")
        return notes
    }
}

public struct SpecializerStateMachine: Sendable, Codable, Equatable {
    public private(set) var completedStages: [SpecializerStage] = []
    public private(set) var receipts: SpecializerStageReceipts
    public let retainBaseline: Bool
    public let tiePolicy: SelectionTiePolicy

    public var runID: String { receipts.provenance.runID }
    public var currentStage: SpecializerStage? { completedStages.last }
    public var isComplete: Bool { completedStages.count == SpecializerStage.allCases.count }

    public init(
        provenance: SpecializerRunProvenance,
        tiePolicy: SelectionTiePolicy = .retainBaselineOnTie
    ) {
        self.receipts = SpecializerStageReceipts(provenance: provenance)
        self.retainBaseline = provenance.retainBaseline
        self.tiePolicy = tiePolicy
    }

    public mutating func recordIntakeEDA(_ profile: CorpusEDAProfile) throws(BasaltError) {
        try requireNextStage(.intakeEDA)
        receipts.edaProfile = profile
        completedStages.append(.intakeEDA)
    }

    public mutating func recordResearchFeasibility(_ summary: String) throws(BasaltError) {
        try requireNextStage(.researchFeasibility)
        guard !summary.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "specializer: feasibility summary receipt must not be empty")
        }
        receipts.feasibilitySummary = summary
        completedStages.append(.researchFeasibility)
    }

    public mutating func recordStrategyPitch(_ plan: SpecializationPlan) throws(BasaltError) {
        try requireNextStage(.strategyPitch)
        let prov = receipts.provenance
        guard plan.canonicalFingerprint == prov.planFingerprint,
              plan.requestedStrategy == prov.requestedStrategy,
              plan.resolvedStrategy == prov.effectiveStrategy,
              plan.resolvedMetric == prov.resolvedMetric,
              plan.systemPromptOverride == prov.systemPromptOverride,
              plan.requestedLearningRate == prov.requestedLearningRate,
              plan.effectiveLearningRate == prov.effectiveLearningRate else {
            throw .invalidRequestStructure(details: "specializer: Stage 3 plan conflicts with bound run provenance")
        }
        receipts.plan = plan
        completedStages.append(.strategyPitch)
    }

    public mutating func recordDataSplitting(_ split: CorpusSplitResult) throws(BasaltError) {
        try requireNextStage(.dataSplitting)
        guard split.overlapCount == 0 else {
            throw .invalidRequestStructure(details: "specializer: cannot pass Stage 4 with non-zero overlap (\(split.overlapCount))")
        }
        guard !split.validationSHA256.isEmpty, !split.holdoutSHA256.isEmpty, !split.validation.isEmpty, !split.test.isEmpty else {
            throw .invalidRequestStructure(details: "specializer: Stage 4 requires non-empty validation and sealed test splits")
        }
        guard split.manifest.runID == runID, split.manifest.corpusSHA256 == receipts.provenance.corpusSHA256 else {
            throw .invalidRequestStructure(details: "specializer: split manifest provenance mismatch")
        }
        receipts.splitSummary = SplitReceiptSummary(from: split)
        receipts.manifest = split.manifest
        completedStages.append(.dataSplitting)
    }

    public mutating func recordEvaluationSetup(verified: Bool) throws(BasaltError) {
        try requireNextStage(.evaluationSetup)
        guard verified else {
            throw .invalidRequestStructure(details: "specializer: Stage 5 evaluation harness verification failed")
        }
        receipts.evalSetupVerified = true
        completedStages.append(.evaluationSetup)
    }

    public mutating func recordBaselineEval(_ receipt: SpecializerEvaluationReceipt) throws(BasaltError) {
        try requireNextStage(.baselineEval)
        guard receipt.runID == runID, receipt.splitKind == .validation, receipt.primaryScore.isFinite else {
            throw .invalidRequestStructure(details: "specializer: Stage 6 requires finite validation receipt bound to runID '\(runID)'")
        }
        guard let plan = receipts.plan, receipt.metricKind == plan.resolvedMetric else {
            throw .invalidRequestStructure(details: "specializer: Stage 6 baseline metric does not match Stage 3 plan")
        }
        guard let split = receipts.splitSummary,
              receipt.holdoutSHA256 == split.validationSHA256,
              receipt.evaluatedCount == split.validationCount else {
            throw .invalidRequestStructure(details: "specializer: Stage 6 validation SHA-256 or count mismatch")
        }
        receipts.baselineReceipt = receipt
        completedStages.append(.baselineEval)
    }

    public mutating func recordStrategyExecution(
        _ summary: String,
        validationCandidate: SpecializerEvaluationReceipt
    ) throws(BasaltError) {
        guard !receipts.testUnsealed else {
            throw .invalidRequestStructure(details: "specializer: sealed test split already consumed; cannot run another optimization round")
        }
        try requireNextStage(.strategyExecution)
        guard let split = receipts.splitSummary, let baseline = receipts.baselineReceipt else {
            throw .invalidRequestStructure(details: "specializer: Stage 7 blocked until Stage 4 splits and Stage 6 validation baseline exist")
        }
        guard !summary.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "specializer: Stage 7 execution receipt must not be empty")
        }
        guard validationCandidate.runID == runID,
              validationCandidate.splitKind == .validation,
              validationCandidate.metricKind == baseline.metricKind,
              validationCandidate.evaluatedCount == split.validationCount,
              validationCandidate.holdoutSHA256 == split.validationSHA256 else {
            throw .invalidRequestStructure(details: "specializer: Stage 7 validation candidate receipt failed integrity check")
        }
        let valComparison = try SpecializerComparisonResult.evaluate(
            baseline: baseline.primaryScore,
            candidate: validationCandidate.primaryScore,
            direction: baseline.metricKind.direction,
            retainBaseline: retainBaseline,
            tiePolicy: tiePolicy
        )
        receipts.validationCandidateReceipt = validationCandidate
        receipts.validationSelectionComparison = valComparison
        receipts.retainedBaseline = valComparison.retainedBaseline
        receipts.executionSummary = summary
        completedStages.append(.strategyExecution)
    }

    public mutating func recordFinalEval(
        _ receipt: SpecializerEvaluationReceipt,
        baselineOnSealedTest: Double,
        bootstrapCI: BootstrapCIResult? = nil
    ) throws(BasaltError) {
        guard !receipts.testUnsealed else {
            throw .invalidRequestStructure(details: "specializer: sealed test split already evaluated once; repeated test selection is forbidden")
        }
        try requireNextStage(.finalEval)
        guard receipt.runID == runID, receipt.splitKind == .sealedTest else {
            throw .invalidRequestStructure(details: "specializer: Stage 8 requires sealed_test receipt bound to runID '\(runID)'")
        }
        guard let split = receipts.splitSummary, let baseline = receipts.baselineReceipt else {
            throw .invalidRequestStructure(details: "specializer: Stage 8 requires Stage 4 split and Stage 6 baseline receipts")
        }
        guard receipt.holdoutSHA256 == split.holdoutSHA256,
              receipt.evaluatedCount == split.testCount,
              receipt.metricKind == baseline.metricKind else {
            throw .invalidRequestStructure(details: "specializer: Stage 8 sealed test SHA-256, count, or metric mismatch")
        }
        let sealedComp = try SpecializerComparisonResult.evaluate(
            baseline: baselineOnSealedTest,
            candidate: receipt.primaryScore,
            direction: receipt.metricKind.direction,
            retainBaseline: false,
            tiePolicy: tiePolicy
        )
        receipts.finalReceipt = receipt
        receipts.sealedComparison = sealedComp
        receipts.rawDelta = sealedComp.rawDelta
        receipts.orientedDelta = sealedComp.orientedDelta
        receipts.flooredDelta = sealedComp.displayFlooredImprovement
        receipts.testUnsealed = true
        receipts.bootstrapCI = bootstrapCI
        completedStages.append(.finalEval)
    }

    public mutating func appendAuditorVerdict(_ verdict: AuditorVerdict) {
        receipts.auditorVerdicts.append(verdict)
    }

    private func requireNextStage(_ expected: SpecializerStage) throws(BasaltError) {
        let nextOrder = completedStages.count + 1
        guard expected.order == nextOrder else {
            let expectedStage = SpecializerStage.allCases.first { $0.order == nextOrder }?.rawValue ?? "none"
            throw .invalidRequestStructure(
                details: "specializer: state-gate violation — attempted '\(expected.rawValue)' when next required stage is '\(expectedStage)'"
            )
        }
    }
}
