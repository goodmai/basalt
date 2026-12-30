import Foundation

public enum PrefillTailParityClassification: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case exact
    case bf16Tie = "bf16_tie"
    case diverged
}

public struct PrefillTailParityThresholds: Sendable, Codable, Equatable {
    public static let defaultLogitTolerance: Double = 1e-3
    public static let defaultBF16TieMargin: Double = 1e-3

    public static let exactBF16Tie = PrefillTailParityThresholds(
        logitTolerance: defaultLogitTolerance,
        bf16TieMargin: 0.0
    )

    public var logitTolerance: Double
    public var bf16TieMargin: Double

    public init(
        logitTolerance: Double = PrefillTailParityThresholds.defaultLogitTolerance,
        bf16TieMargin: Double = PrefillTailParityThresholds.defaultBF16TieMargin
    ) {
        self.logitTolerance = logitTolerance
        self.bf16TieMargin = bf16TieMargin
    }

    public var isValid: Bool {
        logitTolerance.isFinite && logitTolerance >= 0
            && bf16TieMargin.isFinite && bf16TieMargin >= 0
    }
}

public struct PrefillTailRankedScore: Sendable, Codable, Equatable, Hashable {
    public let tokenID: Int
    public let score: Float

    public init(tokenID: Int, score: Float) {
        self.tokenID = tokenID
        self.score = score
    }
}

public struct PrefillTailTokenStep: Sendable, Codable, Equatable {
    public let tokenID: Int
    public let logprob: Float
    public let topLogprobs: [PrefillTailRankedScore]

    public init(
        tokenID: Int,
        logprob: Float,
        topLogprobs: [PrefillTailRankedScore] = []
    ) {
        self.tokenID = tokenID
        self.logprob = logprob
        self.topLogprobs = topLogprobs
    }

    public init(_ telemetry: OutputTokenTelemetry) {
        self.tokenID = telemetry.tokenId
        self.logprob = telemetry.logprob
        self.topLogprobs = telemetry.topLogprobs.map {
            PrefillTailRankedScore(tokenID: $0.tokenId, score: $0.logprob)
        }
    }
}

public struct PrefillTailParityStepResult: Sendable, Codable, Equatable {
    public let stepIndex: Int
    public let classification: PrefillTailParityClassification
    public let referenceTokenID: Int
    public let candidateTokenID: Int
    public let tieMarginGap: Double?
    public let maxAbsDiff: Double?

    public init(
        stepIndex: Int,
        classification: PrefillTailParityClassification,
        referenceTokenID: Int,
        candidateTokenID: Int,
        tieMarginGap: Double?,
        maxAbsDiff: Double?
    ) {
        self.stepIndex = stepIndex
        self.classification = classification
        self.referenceTokenID = referenceTokenID
        self.candidateTokenID = candidateTokenID
        self.tieMarginGap = tieMarginGap
        self.maxAbsDiff = maxAbsDiff
    }
}

public struct PrefillTailParityAuditReport: Sendable, Codable, Equatable {
    public let verdict: PrefillTailParityClassification
    public let steps: [PrefillTailParityStepResult]
    public let maxObservedDiff: Double?

    public init(
        verdict: PrefillTailParityClassification,
        steps: [PrefillTailParityStepResult],
        maxObservedDiff: Double?
    ) {
        self.verdict = verdict
        self.steps = steps
        self.maxObservedDiff = maxObservedDiff
    }

    public var exactStepCount: Int {
        steps.count { $0.classification == .exact }
    }

    public var bf16TieStepCount: Int {
        steps.count { $0.classification == .bf16Tie }
    }

    public var divergedStepCount: Int {
        steps.count { $0.classification == .diverged }
    }

    public var firstTieStep: Int? {
        steps.first { $0.classification == .bf16Tie }?.stepIndex
    }

    public var firstDivergedStep: Int? {
        steps.first { $0.classification == .diverged }?.stepIndex
    }

    public var isParityPass: Bool {
        verdict != .diverged && !steps.isEmpty
    }

    public var divergedBeforeAnyTie: Bool {
        guard let diverged = firstDivergedStep else { return false }
        guard let tie = firstTieStep else { return true }
        return diverged < tie
    }
}

public enum PrefillTailArchitectureClass: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case dense
    case swaHybrid = "swa_hybrid"
    case linearAttentionHybrid = "linear_attention_hybrid"
    case convSSMHybrid = "conv_ssm_hybrid"
    case pureRecurrent = "pure_recurrent"
}

public struct PrefillTailFamilyEligibility: Sendable, Codable, Equatable, Hashable {
    public let modelType: String
    public let architectureClass: PrefillTailArchitectureClass
    public let tailFamily: PrefillTailModelFamily?
    public let eligibleForPromptCacheTail: Bool
    public let requiresStrictBalancedStride: Bool
    public let needsSlidingWindowBoundary: Bool

    public init(
        modelType: String,
        architectureClass: PrefillTailArchitectureClass,
        tailFamily: PrefillTailModelFamily?,
        eligibleForPromptCacheTail: Bool,
        requiresStrictBalancedStride: Bool,
        needsSlidingWindowBoundary: Bool
    ) {
        self.modelType = modelType
        self.architectureClass = architectureClass
        self.tailFamily = tailFamily
        self.eligibleForPromptCacheTail = eligibleForPromptCacheTail
        self.requiresStrictBalancedStride = requiresStrictBalancedStride
        self.needsSlidingWindowBoundary = needsSlidingWindowBoundary
    }
}

public enum PrefillTailParityAuditCore {
    public static func argMaxLowestID(_ logits: [Float]) -> Int? {
        guard let first = logits.first, first.isFinite else { return nil }
        var bestIndex = 0
        var bestValue = first
        for index in 1 ..< logits.count {
            let value = logits[index]
            guard value.isFinite else { return nil }
            if value > bestValue {
                bestValue = value
                bestIndex = index
            }
        }
        return bestIndex
    }

    public static func auditLogitStep(
        stepIndex: Int = 0,
        referenceLogits: [Float],
        candidateLogits: [Float],
        candidateTokenID: Int? = nil,
        thresholds: PrefillTailParityThresholds = PrefillTailParityThresholds()
    ) -> PrefillTailParityStepResult {
        guard thresholds.isValid,
              !referenceLogits.isEmpty,
              referenceLogits.count == candidateLogits.count,
              let refTop = argMaxLowestID(referenceLogits),
              let candArgMax = argMaxLowestID(candidateLogits)
        else {
            return PrefillTailParityStepResult(
                stepIndex: stepIndex,
                classification: .diverged,
                referenceTokenID: -1,
                candidateTokenID: candidateTokenID ?? -1,
                tieMarginGap: nil,
                maxAbsDiff: nil
            )
        }
        let resolvedCand = candidateTokenID ?? candArgMax
        guard candidateLogits.indices.contains(resolvedCand) else {
            return PrefillTailParityStepResult(
                stepIndex: stepIndex,
                classification: .diverged,
                referenceTokenID: refTop,
                candidateTokenID: resolvedCand,
                tieMarginGap: nil,
                maxAbsDiff: nil
            )
        }
        let maxDiff = maxAbsLogitDiff(referenceLogits, candidateLogits)
        let refGap = abs(Double(referenceLogits[refTop]) - Double(referenceLogits[resolvedCand]))
        let candBestGap = abs(Double(candidateLogits[candArgMax]) - Double(candidateLogits[resolvedCand]))
        let candCrossGap = abs(Double(candidateLogits[resolvedCand]) - Double(candidateLogits[refTop]))
        let tieGap = max(refGap, max(candBestGap, candCrossGap))
        let verdict: PrefillTailParityClassification
        if maxDiff > thresholds.logitTolerance {
            verdict = .diverged
        } else if refTop == resolvedCand {
            verdict = .exact
        } else if tieGap <= thresholds.bf16TieMargin {
            verdict = .bf16Tie
        } else {
            verdict = .diverged
        }
        return PrefillTailParityStepResult(
            stepIndex: stepIndex,
            classification: verdict,
            referenceTokenID: refTop,
            candidateTokenID: resolvedCand,
            tieMarginGap: tieGap,
            maxAbsDiff: maxDiff
        )
    }

    public static func auditLogitSequence(
        reference: [[Float]],
        candidate: [[Float]],
        thresholds: PrefillTailParityThresholds = PrefillTailParityThresholds()
    ) -> PrefillTailParityAuditReport {
        let count = min(reference.count, candidate.count)
        var steps: [PrefillTailParityStepResult] = []
        steps.reserveCapacity(count)
        for index in 0 ..< count {
            steps.append(auditLogitStep(
                stepIndex: index,
                referenceLogits: reference[index],
                candidateLogits: candidate[index],
                thresholds: thresholds
            ))
        }
        return aggregateReport(
            steps: steps,
            lengthMismatch: reference.count != candidate.count,
            thresholdsValid: thresholds.isValid
        )
    }

    public static func auditTokenStep(
        stepIndex: Int = 0,
        reference: PrefillTailTokenStep,
        candidate: PrefillTailTokenStep,
        thresholds: PrefillTailParityThresholds = PrefillTailParityThresholds()
    ) -> PrefillTailParityStepResult {
        guard thresholds.isValid,
              reference.logprob.isFinite,
              candidate.logprob.isFinite,
              reference.topLogprobs.allSatisfy({ $0.score.isFinite }),
              candidate.topLogprobs.allSatisfy({ $0.score.isFinite })
        else {
            return PrefillTailParityStepResult(
                stepIndex: stepIndex,
                classification: .diverged,
                referenceTokenID: reference.tokenID,
                candidateTokenID: candidate.tokenID,
                tieMarginGap: nil,
                maxAbsDiff: nil
            )
        }
        let chosenDiff = abs(Double(candidate.logprob) - Double(reference.logprob))
        let maxDiff = maxSharedTopKDiff(
            reference: reference.topLogprobs,
            candidate: candidate.topLogprobs,
            initial: chosenDiff
        )
        if reference.tokenID == candidate.tokenID {
            let verdict: PrefillTailParityClassification = maxDiff <= thresholds.logitTolerance ? .exact : .diverged
            return PrefillTailParityStepResult(
                stepIndex: stepIndex,
                classification: verdict,
                referenceTokenID: reference.tokenID,
                candidateTokenID: candidate.tokenID,
                tieMarginGap: 0.0,
                maxAbsDiff: maxDiff
            )
        }
        return classifyTokenMismatch(
            stepIndex: stepIndex,
            reference: reference,
            candidate: candidate,
            sharedDiff: maxDiff,
            thresholds: thresholds
        )
    }

    public static func auditTokenSequence(
        reference: [PrefillTailTokenStep],
        candidate: [PrefillTailTokenStep],
        thresholds: PrefillTailParityThresholds = PrefillTailParityThresholds()
    ) -> PrefillTailParityAuditReport {
        let count = min(reference.count, candidate.count)
        var steps: [PrefillTailParityStepResult] = []
        steps.reserveCapacity(count)
        for index in 0 ..< count {
            steps.append(auditTokenStep(
                stepIndex: index,
                reference: reference[index],
                candidate: candidate[index],
                thresholds: thresholds
            ))
        }
        return aggregateReport(
            steps: steps,
            lengthMismatch: reference.count != candidate.count,
            thresholdsValid: thresholds.isValid
        )
    }

    public static func auditTelemetrySequence(
        reference: [OutputTokenTelemetry],
        candidate: [OutputTokenTelemetry],
        thresholds: PrefillTailParityThresholds = PrefillTailParityThresholds()
    ) -> PrefillTailParityAuditReport {
        auditTokenSequence(
            reference: reference.map(PrefillTailTokenStep.init),
            candidate: candidate.map(PrefillTailTokenStep.init),
            thresholds: thresholds
        )
    }
}

extension PrefillTailParityAuditCore {
    private static let eligibilityTable: [String: PrefillTailFamilyEligibility] = {
        let specs: [(canonical: String, aliases: [String], arch: PrefillTailArchitectureClass, family: PrefillTailModelFamily?)] = [
            ("dense", ["qwen3", "qwen3_moe", "llama", "mistral"], .dense, nil),
            ("gemma4", ["gemma4_text", "gemma4_unified", "gemma3", "gemma3_text", "muse_glimmer", "muse_glimmer_text"], .swaHybrid, .swaHybrid),
            ("qwen3_5", ["qwen3_5_text", "qwen3_5_moe", "qwen3_next", "gdn2"], .linearAttentionHybrid, .arraysCacheGDN),
            ("qwen4", ["qwen4_moe", "qwen4_exp"], .linearAttentionHybrid, .qwen4Hybrid),
            ("lfm2", ["lfm_2", "lfm2_vl"], .convSSMHybrid, .ssmLinearHybrid),
            ("lfm2_moe", ["lfm_2_moe", "lfm2_5", "lfm2_5_moe"], .convSSMHybrid, .ssmLinearHybrid),
            ("lfm3", ["lfm_3", "lfm3_vl", "lfm3_audio", "lfm3_omni"], .convSSMHybrid, .ssmLinearHybrid),
            ("nemotron_h", ["nemotron_lightning", "bailing_hybrid", "gigachat4", "alice_ai"], .convSSMHybrid, .ssmLinearHybrid),
            ("rwkv7", ["mamba3", "xlstm"], .pureRecurrent, .pureRecurrent),
        ]
        var table: [String: PrefillTailFamilyEligibility] = [:]
        for spec in specs {
            for key in [spec.canonical] + spec.aliases {
                table[key] = makeEligibility(modelType: key, architectureClass: spec.arch, family: spec.family)
            }
        }
        return table
    }()

    public static func canonicalEligibilityMatrix() -> [PrefillTailFamilyEligibility] {
        let keys = ["dense", "gemma4", "qwen3_5", "qwen4", "lfm2", "lfm2_moe", "lfm3", "nemotron_h", "rwkv7"]
        return keys.compactMap { eligibilityTable[$0] }
    }

    public static func eligibility(forModelType rawModelType: String) -> PrefillTailFamilyEligibility? {
        let normalized = normalizeModelType(rawModelType)
        guard !normalized.isEmpty else { return nil }
        return eligibilityTable[normalized]
    }

    public static func isCaptureEligible(
        modelType: String,
        promptLength: Int,
        slidingWindow: Int? = nil,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep,
        hasExistingCut: Bool = false
    ) -> Bool {
        guard let entry = eligibility(forModelType: modelType),
              entry.eligibleForPromptCacheTail,
              let family = entry.tailFamily,
              promptLength >= family.minimumPromptLength(slidingWindow: slidingWindow)
        else {
            return false
        }
        let schedule = PrefillTailScheduleOptions(defaultStep: defaultStep)
        return PrefillTailScheduleCore.captureBoundary(
            promptLength: promptLength,
            hasExistingCut: hasExistingCut,
            schedule: schedule
        ) != nil
    }
}

private extension PrefillTailParityAuditCore {
    static func makeEligibility(
        modelType: String,
        architectureClass: PrefillTailArchitectureClass,
        family: PrefillTailModelFamily?
    ) -> PrefillTailFamilyEligibility {
        PrefillTailFamilyEligibility(
            modelType: modelType,
            architectureClass: architectureClass,
            tailFamily: family,
            eligibleForPromptCacheTail: family != nil,
            requiresStrictBalancedStride: family?.requiresStrictBalancedStride ?? false,
            needsSlidingWindowBoundary: family == .swaHybrid
        )
    }

    static func normalizeModelType(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: ".", with: "_")
    }

    static func maxAbsLogitDiff(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var worst = 0.0
        for index in lhs.indices {
            let delta = abs(Double(rhs[index]) - Double(lhs[index]))
            if delta > worst { worst = delta }
        }
        return worst
    }

    static func score(for tokenID: Int, in ranked: [PrefillTailRankedScore]) -> Float? {
        ranked.first { $0.tokenID == tokenID }?.score
    }

    static func maxSharedTopKDiff(
        reference: [PrefillTailRankedScore],
        candidate: [PrefillTailRankedScore],
        initial: Double
    ) -> Double {
        var worst = initial
        for entry in reference {
            if let matched = score(for: entry.tokenID, in: candidate) {
                let delta = abs(Double(matched) - Double(entry.score))
                if delta > worst { worst = delta }
            }
        }
        return worst
    }

    static func classifyTokenMismatch(
        stepIndex: Int,
        reference: PrefillTailTokenStep,
        candidate: PrefillTailTokenStep,
        sharedDiff: Double,
        thresholds: PrefillTailParityThresholds
    ) -> PrefillTailParityStepResult {
        guard let refScoreOfCand = score(for: candidate.tokenID, in: reference.topLogprobs),
              let candScoreOfRef = score(for: reference.tokenID, in: candidate.topLogprobs)
        else {
            return PrefillTailParityStepResult(
                stepIndex: stepIndex,
                classification: .diverged,
                referenceTokenID: reference.tokenID,
                candidateTokenID: candidate.tokenID,
                tieMarginGap: nil,
                maxAbsDiff: sharedDiff
            )
        }
        let refGap = abs(Double(reference.logprob) - Double(refScoreOfCand))
        let candGap = abs(Double(candidate.logprob) - Double(candScoreOfRef))
        let crossDiff = max(
            abs(Double(candScoreOfRef) - Double(reference.logprob)),
            abs(Double(candidate.logprob) - Double(refScoreOfCand))
        )
        let effectiveDiff = max(sharedDiff, crossDiff)
        let tieGap = max(refGap, candGap)
        let isTie = effectiveDiff <= thresholds.logitTolerance && tieGap <= thresholds.bf16TieMargin
        return PrefillTailParityStepResult(
            stepIndex: stepIndex,
            classification: isTie ? .bf16Tie : .diverged,
            referenceTokenID: reference.tokenID,
            candidateTokenID: candidate.tokenID,
            tieMarginGap: tieGap,
            maxAbsDiff: effectiveDiff
        )
    }

    static func aggregateReport(
        steps: [PrefillTailParityStepResult],
        lengthMismatch: Bool,
        thresholdsValid: Bool
    ) -> PrefillTailParityAuditReport {
        let maxDiff = steps.compactMap { $0.maxAbsDiff }.max()
        let verdict: PrefillTailParityClassification
        if !thresholdsValid || lengthMismatch || steps.isEmpty {
            verdict = .diverged
        } else if steps.contains(where: { $0.classification == .diverged }) {
            verdict = .diverged
        } else if steps.contains(where: { $0.classification == .bf16Tie }) {
            verdict = .bf16Tie
        } else {
            verdict = .exact
        }
        return PrefillTailParityAuditReport(
            verdict: verdict,
            steps: steps,
            maxObservedDiff: maxDiff
        )
    }
}
