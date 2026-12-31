import Foundation

public enum OpenFrontierPreferenceError: Error, Sendable, Codable, Equatable, LocalizedError {
    case invalidThreshold(name: String, value: Int, minAllowed: Int)
    case invalidWeight(name: String, value: Double)
    case invalidMargin(value: Double)
    case receiptEncodingFailed(details: String)

    public var errorDescription: String? {
        switch self {
        case .invalidThreshold(let name, let value, let minAllowed): "Invalid preference threshold '\(name)'=\(value); expected >= \(minAllowed)"
        case .invalidWeight(let name, let value): "Invalid preference weight '\(name)'=\(value); expected finite value in valid bounds"
        case .invalidMargin(let value): "Invalid minimum preference margin \(value); expected finite value >= 0"
        case .receiptEncodingFailed(let details): "OpenFrontier preference receipt encoding failed: \(details)"
        }
    }
}

public struct OpenFrontierTraceFlags: Sendable, Codable, Equatable {
    public var loopDetectedChosen: Bool
    public var loopDetectedRejected: Bool
    public var verifiedOutcomeChosen: Bool
    public var verifiedOutcomeRejected: Bool

    public init(
        loopDetectedChosen: Bool = false, loopDetectedRejected: Bool = false,
        verifiedOutcomeChosen: Bool = true, verifiedOutcomeRejected: Bool = false
    ) {
        (self.loopDetectedChosen, self.loopDetectedRejected) = (loopDetectedChosen, loopDetectedRejected)
        (self.verifiedOutcomeChosen, self.verifiedOutcomeRejected) = (verifiedOutcomeChosen, verifiedOutcomeRejected)
    }
}

public struct OpenFrontierPairedDistillRecord: Sendable, Codable, Equatable {
    public let promptID: String
    public let chosenTrace: String
    public let rejectedTrace: String
    public let loopDetectedChosen: Bool
    public let loopDetectedRejected: Bool
    public let verifiedOutcomeChosen: Bool
    public let verifiedOutcomeRejected: Bool
    public let teacherTopKDigest: String

    public init(
        promptID: String, chosenTrace: String, rejectedTrace: String,
        teacherTopKDigest: String, flags: OpenFrontierTraceFlags = OpenFrontierTraceFlags()
    ) {
        (self.promptID, self.chosenTrace, self.rejectedTrace, self.teacherTopKDigest) = (
            promptID, chosenTrace, rejectedTrace, teacherTopKDigest
        )
        (self.loopDetectedChosen, self.loopDetectedRejected) = (flags.loopDetectedChosen, flags.loopDetectedRejected)
        (self.verifiedOutcomeChosen, self.verifiedOutcomeRejected) = (flags.verifiedOutcomeChosen, flags.verifiedOutcomeRejected)
    }
}

public struct OpenFrontierLoopPreferenceWeights: Sendable, Codable, Equatable {
    public let verifiedOutcomeReward: Double
    public let unverifiedOutcomePenalty: Double
    public let loopPenalty: Double
    public let loopSeverityWeight: Double
    public let dpoBeta: Double
    public let minPreferenceMargin: Double

    public init(
        verifiedOutcomeReward: Double = 1.0, unverifiedOutcomePenalty: Double = 0.75,
        loopPenalty: Double = 1.25, loopSeverityWeight: Double = 0.50,
        dpoBeta: Double = 1.0, minPreferenceMargin: Double = 0.0
    ) {
        (self.verifiedOutcomeReward, self.unverifiedOutcomePenalty, self.loopPenalty) = (
            verifiedOutcomeReward, unverifiedOutcomePenalty, loopPenalty
        )
        (self.loopSeverityWeight, self.dpoBeta, self.minPreferenceMargin) = (
            loopSeverityWeight, dpoBeta, minPreferenceMargin
        )
    }

    public func validate() throws(OpenFrontierPreferenceError) {
        for (name, value, strictlyPositive) in [
            ("verifiedOutcomeReward", verifiedOutcomeReward, true),
            ("unverifiedOutcomePenalty", unverifiedOutcomePenalty, false),
            ("loopPenalty", loopPenalty, true),
            ("loopSeverityWeight", loopSeverityWeight, false),
            ("dpoBeta", dpoBeta, true),
        ] {
            let valid = value.isFinite && (strictlyPositive ? value > 0.0 : value >= 0.0)
            guard valid else { throw .invalidWeight(name: name, value: value) }
        }
        guard minPreferenceMargin.isFinite, minPreferenceMargin >= 0.0 else {
            throw .invalidMargin(value: minPreferenceMargin)
        }
    }
}

public struct OpenFrontierLoopPreferenceConfig: Sendable, Codable, Equatable {
    public let trigramRepeatThreshold: Int
    public let fourgramRepeatThreshold: Int
    public let maxRepeatRatio: Double
    public let requireVerifiedChosenOutcome: Bool
    public let weights: OpenFrontierLoopPreferenceWeights

    public init(
        trigramRepeatThreshold: Int = 3, fourgramRepeatThreshold: Int = 3,
        maxRepeatRatio: Double = 0.25, requireVerifiedChosenOutcome: Bool = true,
        weights: OpenFrontierLoopPreferenceWeights = OpenFrontierLoopPreferenceWeights()
    ) {
        (self.trigramRepeatThreshold, self.fourgramRepeatThreshold, self.maxRepeatRatio) = (
            trigramRepeatThreshold, fourgramRepeatThreshold, maxRepeatRatio
        )
        (self.requireVerifiedChosenOutcome, self.weights) = (requireVerifiedChosenOutcome, weights)
    }

    public func validate() throws(OpenFrontierPreferenceError) {
        guard trigramRepeatThreshold >= 2 else {
            throw .invalidThreshold(name: "trigramRepeatThreshold", value: trigramRepeatThreshold, minAllowed: 2)
        }
        guard fourgramRepeatThreshold >= 2 else {
            throw .invalidThreshold(name: "fourgramRepeatThreshold", value: fourgramRepeatThreshold, minAllowed: 2)
        }
        guard maxRepeatRatio.isFinite, maxRepeatRatio > 0.0, maxRepeatRatio <= 1.0 else {
            throw .invalidWeight(name: "maxRepeatRatio", value: maxRepeatRatio)
        }
        try weights.validate()
    }
}

public struct OpenFrontierLoopAnalysis: Sendable, Codable, Equatable {
    public let tokenCount: Int
    public let maxTrigramCount: Int
    public let maxFourgramCount: Int
    public let trigramRepeatRatio: Double
    public let fourgramRepeatRatio: Double
    public let hasContiguousLoop: Bool
    public let loopDetected: Bool
    public let loopSeverity: Double

    public init(
        tokenCount: Int, maxTrigramCount: Int, maxFourgramCount: Int,
        trigramRepeatRatio: Double, fourgramRepeatRatio: Double, hasContiguousLoop: Bool
    ) {
        (self.tokenCount, self.maxTrigramCount, self.maxFourgramCount) = (tokenCount, maxTrigramCount, maxFourgramCount)
        (self.trigramRepeatRatio, self.fourgramRepeatRatio, self.hasContiguousLoop) = (
            trigramRepeatRatio, fourgramRepeatRatio, hasContiguousLoop
        )
        (self.loopDetected, self.loopSeverity) = (false, 0.0)
    }

    public init(base: OpenFrontierLoopAnalysis, loopDetected: Bool, loopSeverity: Double) {
        (self.tokenCount, self.maxTrigramCount, self.maxFourgramCount) = (base.tokenCount, base.maxTrigramCount, base.maxFourgramCount)
        (self.trigramRepeatRatio, self.fourgramRepeatRatio, self.hasContiguousLoop) = (
            base.trigramRepeatRatio, base.fourgramRepeatRatio, base.hasContiguousLoop
        )
        (self.loopDetected, self.loopSeverity) = (loopDetected, loopSeverity)
    }
}

public enum OpenFrontierPairRejectionReason: String, Sendable, Codable, Equatable, CaseIterable {
    case emptyPromptID = "empty_prompt_id"
    case emptyChosenTrace = "empty_chosen_trace"
    case emptyRejectedTrace = "empty_rejected_trace"
    case invalidTeacherDigest = "invalid_teacher_digest"
    case identicalTraces = "identical_traces"
    case contaminatedPrompt = "contaminated_prompt"
    case duplicatePair = "duplicate_pair"
    case chosenSelfLoop = "chosen_self_loop"
    case unverifiedChosenOutcome = "unverified_chosen_outcome"
    case nonPositiveMargin = "non_positive_margin"
}

public struct OpenFrontierPairLoopSummary: Sendable, Codable, Equatable {
    public let chosen: OpenFrontierLoopAnalysis
    public let rejected: OpenFrontierLoopAnalysis
    public let effectiveChosenLoop: Bool
    public let effectiveRejectedLoop: Bool

    public init(
        chosen: OpenFrontierLoopAnalysis, rejected: OpenFrontierLoopAnalysis,
        effectiveChosenLoop: Bool, effectiveRejectedLoop: Bool
    ) {
        (self.chosen, self.rejected, self.effectiveChosenLoop, self.effectiveRejectedLoop) = (
            chosen, rejected, effectiveChosenLoop, effectiveRejectedLoop
        )
    }
}

public struct OpenFrontierScoredPair: Sendable, Codable, Equatable {
    public let promptID: String
    public let pairDigest: String
    public let preferenceMargin: Double
    public let dpoLoss: Double
    public let preferenceWinProbability: Double
    public let loopSummary: OpenFrontierPairLoopSummary

    public init(
        promptID: String, pairDigest: String, preferenceMargin: Double,
        dpoLoss: Double, preferenceWinProbability: Double, loopSummary: OpenFrontierPairLoopSummary
    ) {
        (self.promptID, self.pairDigest, self.preferenceMargin) = (promptID, pairDigest, preferenceMargin)
        (self.dpoLoss, self.preferenceWinProbability, self.loopSummary) = (dpoLoss, preferenceWinProbability, loopSummary)
    }
}

public struct OpenFrontierRejectedPair: Sendable, Codable, Equatable {
    public let promptID: String
    public let pairDigest: String
    public let reasons: [OpenFrontierPairRejectionReason]
    public let preferenceMargin: Double
    public let dpoLoss: Double

    public init(
        promptID: String, pairDigest: String, reasons: [OpenFrontierPairRejectionReason],
        preferenceMargin: Double, dpoLoss: Double
    ) {
        (self.promptID, self.pairDigest, self.reasons, self.preferenceMargin, self.dpoLoss) = (
            promptID, pairDigest, reasons, preferenceMargin, dpoLoss
        )
    }
}

public struct OpenFrontierPreferenceMetrics: Sendable, Codable, Equatable {
    public let totalRecords: Int
    public let acceptedCount: Int
    public let rejectedCount: Int
    public let chosenLoopCount: Int
    public let rejectedLoopCount: Int
    public let meanPreferenceMargin: Double
    public let meanDPOLoss: Double

    public init(
        acceptedCount: Int, rejectedCount: Int, chosenLoopCount: Int,
        rejectedLoopCount: Int, meanPreferenceMargin: Double, meanDPOLoss: Double
    ) {
        (self.totalRecords, self.acceptedCount, self.rejectedCount) = (acceptedCount + rejectedCount, acceptedCount, rejectedCount)
        (self.chosenLoopCount, self.rejectedLoopCount, self.meanPreferenceMargin, self.meanDPOLoss) = (
            chosenLoopCount, rejectedLoopCount, meanPreferenceMargin, meanDPOLoss
        )
    }
}

public struct OpenFrontierPreferenceReceipt: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = "openfrontier-10k-v1.1.1-preference-receipt"

    public let schemaVersion: String
    public let metrics: OpenFrontierPreferenceMetrics
    public let rejectionBreakdown: [String: Int]
    public let acceptedPairs: [OpenFrontierScoredPair]
    public let rejectedPairs: [OpenFrontierRejectedPair]
    public let receiptDigestSHA256: String

    public var totalRecords: Int { metrics.totalRecords }
    public var acceptedCount: Int { metrics.acceptedCount }
    public var rejectedCount: Int { metrics.rejectedCount }
    public var chosenLoopCount: Int { metrics.chosenLoopCount }
    public var rejectedLoopCount: Int { metrics.rejectedLoopCount }
    public var meanPreferenceMargin: Double { metrics.meanPreferenceMargin }
    public var meanDPOLoss: Double { metrics.meanDPOLoss }

    public init(
        metrics: OpenFrontierPreferenceMetrics, rejectionBreakdown: [String: Int],
        acceptedPairs: [OpenFrontierScoredPair], rejectedPairs: [OpenFrontierRejectedPair], receiptDigestSHA256: String
    ) {
        (self.schemaVersion, self.metrics, self.rejectionBreakdown) = (Self.currentSchemaVersion, metrics, rejectionBreakdown)
        (self.acceptedPairs, self.rejectedPairs, self.receiptDigestSHA256) = (acceptedPairs, rejectedPairs, receiptDigestSHA256)
    }

    public func canonicalJSONData() throws(OpenFrontierPreferenceError) -> Data {
        do throws(BasaltError) { return try CanonicalManifestDigest.canonicalJSONData(self) }
        catch { throw .receiptEncodingFailed(details: error.localizedDescription) }
    }
}

private struct OpenFrontierReceiptDigestPayload: Encodable {
    let schemaVersion: String
    let metrics: OpenFrontierPreferenceMetrics
    let rejectionBreakdown: [String: Int]
    let acceptedPairs: [OpenFrontierScoredPair]
    let rejectedPairs: [OpenFrontierRejectedPair]
}

private struct OpenFrontierTriGram: Hashable { let a: Substring; let b: Substring; let c: Substring }
private struct OpenFrontierFourGram: Hashable { let a: Substring; let b: Substring; let c: Substring; let d: Substring }

private struct OpenFrontierIndexedRecord {
    let normalizedPromptID: String
    let chosenFP: String
    let rejectedFP: String
    let pairDigest: String
    let directedPairKey: String
    let unorderedPairKey: String
    let record: OpenFrontierPairedDistillRecord

    var evidenceBits: UInt8 {
        var bits: UInt8 = 0
        if record.loopDetectedChosen { bits |= 1 }
        if record.loopDetectedRejected { bits |= 2 }
        if record.verifiedOutcomeChosen { bits |= 4 }
        if record.verifiedOutcomeRejected { bits |= 8 }
        return bits
    }
}

public struct OpenFrontierLoopPreferenceScorer: Sendable, Codable, Equatable {
    public let config: OpenFrontierLoopPreferenceConfig

    public init(config: OpenFrontierLoopPreferenceConfig = OpenFrontierLoopPreferenceConfig()) { self.config = config }

    public static func teacherTopKDigest(for payload: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data(payload.utf8))
    }

    public func detectRepetitionLoop(in trace: String) -> OpenFrontierLoopAnalysis {
        let tokens = OpenFrontierDAGValidator.normalizeText(trace).split(separator: " ")
        guard tokens.count >= 3 else {
            return OpenFrontierLoopAnalysis(
                tokenCount: tokens.count, maxTrigramCount: 0, maxFourgramCount: 0,
                trigramRepeatRatio: 0.0, fourgramRepeatRatio: 0.0, hasContiguousLoop: false
            )
        }
        let (maxTri, triRatio) = analyzeTrigrams(tokens)
        let (maxFour, fourRatio) = analyzeFourgrams(tokens)
        let contiguous = hasContiguousNGramLoop(tokens)
        let ratioTriggered = tokens.count >= 8 && max(triRatio, fourRatio) >= config.maxRepeatRatio
        let detected = contiguous || maxTri >= config.trigramRepeatThreshold || maxFour >= config.fourgramRepeatThreshold || ratioTriggered
        let severity = detected ? min(1.0, max(max(triRatio, fourRatio), contiguous ? 0.50 : 0.25)) : 0.0
        let base = OpenFrontierLoopAnalysis(
            tokenCount: tokens.count, maxTrigramCount: maxTri, maxFourgramCount: maxFour,
            trigramRepeatRatio: triRatio, fourgramRepeatRatio: fourRatio, hasContiguousLoop: contiguous
        )
        return OpenFrontierLoopAnalysis(base: base, loopDetected: detected, loopSeverity: severity)
    }

    public func score(
        records: [OpenFrontierPairedDistillRecord], quarantineReport: OpenFrontierQuarantineReport
    ) throws(OpenFrontierPreferenceError) -> OpenFrontierPreferenceReceipt {
        try score(records: records, contaminatedPromptIDs: Set(quarantineReport.quarantinedProbeIDs), contaminatedFingerprints: [])
    }

    public func score(
        records: [OpenFrontierPairedDistillRecord], contaminatedPromptIDs: Set<String> = [],
        contaminatedFingerprints: Set<String> = []
    ) throws(OpenFrontierPreferenceError) -> OpenFrontierPreferenceReceipt {
        try config.validate()
        let normalizedContamIDs = Set(contaminatedPromptIDs.map { OpenFrontierDAGValidator.normalizeText($0) })
        let ordered = canonicalizeRecords(records)
        let conflictingKeys = findConflictingUnorderedKeys(ordered)
        var seenDirectedPairs = Set<String>()
        var accepted: [OpenFrontierScoredPair] = [], rejected: [OpenFrontierRejectedPair] = []
        var rejectionCounts: [String: Int] = [:], chosenLoops = 0, rejectedLoops = 0
        for item in ordered {
            let eval = evaluateItem(
                item, normalizedContamIDs: normalizedContamIDs,
                contaminatedFingerprints: contaminatedFingerprints,
                conflictingKeys: conflictingKeys, seenDirectedPairs: &seenDirectedPairs
            )
            if eval.loopSummary.effectiveChosenLoop { chosenLoops += 1 }
            if eval.loopSummary.effectiveRejectedLoop { rejectedLoops += 1 }
            if eval.reasons.isEmpty {
                accepted.append(OpenFrontierScoredPair(
                    promptID: item.record.promptID, pairDigest: item.pairDigest, preferenceMargin: eval.margin,
                    dpoLoss: eval.dpoLoss, preferenceWinProbability: eval.winProbability, loopSummary: eval.loopSummary
                ))
            } else {
                for reason in eval.reasons { rejectionCounts[reason.rawValue, default: 0] += 1 }
                rejected.append(OpenFrontierRejectedPair(
                    promptID: item.record.promptID, pairDigest: item.pairDigest,
                    reasons: eval.reasons, preferenceMargin: eval.margin, dpoLoss: eval.dpoLoss
                ))
            }
        }
        return try finalizeReceipt(
            accepted: accepted, rejected: rejected, rejectionCounts: rejectionCounts,
            chosenLoops: chosenLoops, rejectedLoops: rejectedLoops
        )
    }
}

extension OpenFrontierLoopPreferenceScorer {
    private struct ItemEvaluation {
        let reasons: [OpenFrontierPairRejectionReason]
        let margin: Double
        let dpoLoss: Double
        let winProbability: Double
        let loopSummary: OpenFrontierPairLoopSummary
    }

    private func canonicalizeRecords(_ records: [OpenFrontierPairedDistillRecord]) -> [OpenFrontierIndexedRecord] {
        var indexed: [OpenFrontierIndexedRecord] = []
        indexed.reserveCapacity(records.count)
        for record in records {
            let normPrompt = OpenFrontierDAGValidator.normalizeText(record.promptID)
            let chosenFP = OpenFrontierDAGValidator.fingerprint(for: record.chosenTrace)
            let rejectedFP = OpenFrontierDAGValidator.fingerprint(for: record.rejectedTrace)
            let pairDigest = CanonicalManifestDigest.sha256Hex(
                of: Data("\(normPrompt)\u{0}\(chosenFP)\u{0}\(rejectedFP)\u{0}\(record.teacherTopKDigest)".utf8)
            )
            let lowFP = chosenFP <= rejectedFP ? chosenFP : rejectedFP
            let highFP = chosenFP <= rejectedFP ? rejectedFP : chosenFP
            indexed.append(OpenFrontierIndexedRecord(
                normalizedPromptID: normPrompt, chosenFP: chosenFP, rejectedFP: rejectedFP,
                pairDigest: pairDigest, directedPairKey: "\(normPrompt)\u{0}\(chosenFP)\u{0}\(rejectedFP)",
                unorderedPairKey: "\(normPrompt)\u{0}\(lowFP)\u{0}\(highFP)", record: record
            ))
        }
        return indexed.sorted { lhs, rhs in
            if lhs.normalizedPromptID != rhs.normalizedPromptID { return lhs.normalizedPromptID < rhs.normalizedPromptID }
            if lhs.pairDigest != rhs.pairDigest { return lhs.pairDigest < rhs.pairDigest }
            if lhs.evidenceBits != rhs.evidenceBits { return lhs.evidenceBits < rhs.evidenceBits }
            return lhs.record.promptID.utf8.lexicographicallyPrecedes(rhs.record.promptID.utf8)
        }
    }

    private func findConflictingUnorderedKeys(_ items: [OpenFrontierIndexedRecord]) -> Set<String> {
        var firstDecision: [String: (String, UInt8)] = [:]
        var conflicting = Set<String>()
        for item in items where item.chosenFP != item.rejectedFP {
            let decision = (item.directedPairKey, item.evidenceBits)
            if let existing = firstDecision[item.unorderedPairKey] {
                if existing != decision { conflicting.insert(item.unorderedPairKey) }
            } else {
                firstDecision[item.unorderedPairKey] = decision
            }
        }
        return conflicting
    }

    private func evaluateItem(
        _ item: OpenFrontierIndexedRecord, normalizedContamIDs: Set<String>,
        contaminatedFingerprints: Set<String>, conflictingKeys: Set<String>,
        seenDirectedPairs: inout Set<String>
    ) -> ItemEvaluation {
        let record = item.record
        let chosenLoop = detectRepetitionLoop(in: record.chosenTrace)
        let rejectedLoop = detectRepetitionLoop(in: record.rejectedTrace)
        let effectiveChosen = record.loopDetectedChosen || chosenLoop.loopDetected
        let effectiveRejected = record.loopDetectedRejected || rejectedLoop.loopDetected
        let loopSummary = OpenFrontierPairLoopSummary(
            chosen: chosenLoop, rejected: rejectedLoop,
            effectiveChosenLoop: effectiveChosen, effectiveRejectedLoop: effectiveRejected
        )
        let chosenScore = traceScore(verified: record.verifiedOutcomeChosen, looped: effectiveChosen, analysis: chosenLoop)
        let rejectedScore = traceScore(verified: record.verifiedOutcomeRejected, looped: effectiveRejected, analysis: rejectedLoop)
        let margin = chosenScore - rejectedScore
        let (dpoLoss, winProb) = stableDPOMetrics(margin: margin)
        let isDuplicate = conflictingKeys.contains(item.unorderedPairKey) || !seenDirectedPairs.insert(item.directedPairKey).inserted
        let reasons = collectRejectionReasons(
            item: item, normalizedContamIDs: normalizedContamIDs,
            contaminatedFingerprints: contaminatedFingerprints, isDuplicate: isDuplicate,
            effectiveChosenLoop: effectiveChosen, margin: margin
        )
        return ItemEvaluation(reasons: reasons, margin: margin, dpoLoss: dpoLoss, winProbability: winProb, loopSummary: loopSummary)
    }

    private func validateStructuralReasons(_ item: OpenFrontierIndexedRecord) -> [OpenFrontierPairRejectionReason] {
        var reasons: [OpenFrontierPairRejectionReason] = []
        if item.normalizedPromptID.isEmpty { reasons.append(.emptyPromptID) }
        if OpenFrontierDAGValidator.normalizeText(item.record.chosenTrace).isEmpty { reasons.append(.emptyChosenTrace) }
        if OpenFrontierDAGValidator.normalizeText(item.record.rejectedTrace).isEmpty { reasons.append(.emptyRejectedTrace) }
        if !DistillationEndpointRedactor.isHexSHA256(item.record.teacherTopKDigest) {
            reasons.append(.invalidTeacherDigest)
        }
        if item.chosenFP == item.rejectedFP { reasons.append(.identicalTraces) }
        return reasons
    }

    private func collectRejectionReasons(
        item: OpenFrontierIndexedRecord, normalizedContamIDs: Set<String>,
        contaminatedFingerprints: Set<String>, isDuplicate: Bool,
        effectiveChosenLoop: Bool, margin: Double
    ) -> [OpenFrontierPairRejectionReason] {
        var reasons = validateStructuralReasons(item)
        let isContaminated = normalizedContamIDs.contains(item.normalizedPromptID)
            || contaminatedFingerprints.contains(item.chosenFP)
            || contaminatedFingerprints.contains(item.rejectedFP)
        if isContaminated { reasons.append(.contaminatedPrompt) }
        if isDuplicate { reasons.append(.duplicatePair) }
        if effectiveChosenLoop { reasons.append(.chosenSelfLoop) }
        if config.requireVerifiedChosenOutcome, !item.record.verifiedOutcomeChosen { reasons.append(.unverifiedChosenOutcome) }
        if !margin.isFinite || margin <= config.weights.minPreferenceMargin { reasons.append(.nonPositiveMargin) }
        return reasons
    }

    private func traceScore(verified: Bool, looped: Bool, analysis: OpenFrontierLoopAnalysis) -> Double {
        let w = config.weights
        let outcome = verified ? w.verifiedOutcomeReward : -w.unverifiedOutcomePenalty
        return outcome - (looped ? w.loopPenalty : 0.0) - analysis.loopSeverity * w.loopSeverityWeight
    }

    private func stableDPOMetrics(margin: Double) -> (loss: Double, winProbability: Double) {
        let z = config.weights.dpoBeta * margin
        if z >= 0.0 {
            let expNeg = exp(-z)
            return (log1p(expNeg), 1.0 / (1.0 + expNeg))
        }
        let expPos = exp(z)
        return (-z + log1p(expPos), expPos / (1.0 + expPos))
    }
}

extension OpenFrontierLoopPreferenceScorer {
    private func analyzeTrigrams(_ tokens: [Substring]) -> (maxCount: Int, repeatRatio: Double) {
        let total = tokens.count - 2
        guard total > 0 else { return (0, 0.0) }
        var counts: [OpenFrontierTriGram: Int] = [:]
        counts.reserveCapacity(total)
        var maxCount = 0
        for i in 0 ..< total {
            let gram = OpenFrontierTriGram(a: tokens[i], b: tokens[i + 1], c: tokens[i + 2])
            let updated = counts[gram, default: 0] + 1
            counts[gram] = updated
            if updated > maxCount { maxCount = updated }
        }
        return (maxCount, Double(total - counts.count) / Double(total))
    }

    private func analyzeFourgrams(_ tokens: [Substring]) -> (maxCount: Int, repeatRatio: Double) {
        let total = tokens.count - 3
        guard total > 0 else { return (0, 0.0) }
        var counts: [OpenFrontierFourGram: Int] = [:]
        counts.reserveCapacity(total)
        var maxCount = 0
        for i in 0 ..< total {
            let gram = OpenFrontierFourGram(a: tokens[i], b: tokens[i + 1], c: tokens[i + 2], d: tokens[i + 3])
            let updated = counts[gram, default: 0] + 1
            counts[gram] = updated
            if updated > maxCount { maxCount = updated }
        }
        return (maxCount, Double(total - counts.count) / Double(total))
    }

    private func hasContiguousNGramLoop(_ tokens: [Substring]) -> Bool {
        for n in [3, 4] {
            guard tokens.count >= 2 * n else { continue }
            for i in 0 ... (tokens.count - 2 * n) {
                var matched = true
                for offset in 0 ..< n where tokens[i + offset] != tokens[i + n + offset] {
                    matched = false
                    break
                }
                if matched { return true }
            }
        }
        return false
    }

    private func finalizeReceipt(
        accepted: [OpenFrontierScoredPair], rejected: [OpenFrontierRejectedPair],
        rejectionCounts: [String: Int], chosenLoops: Int, rejectedLoops: Int
    ) throws(OpenFrontierPreferenceError) -> OpenFrontierPreferenceReceipt {
        let meanMargin = accepted.isEmpty ? 0.0 : accepted.reduce(0.0) { $0 + $1.preferenceMargin } / Double(accepted.count)
        let meanLoss = accepted.isEmpty ? 0.0 : accepted.reduce(0.0) { $0 + $1.dpoLoss } / Double(accepted.count)
        let metrics = OpenFrontierPreferenceMetrics(
            acceptedCount: accepted.count, rejectedCount: rejected.count, chosenLoopCount: chosenLoops,
            rejectedLoopCount: rejectedLoops, meanPreferenceMargin: meanMargin, meanDPOLoss: meanLoss
        )
        let payload = OpenFrontierReceiptDigestPayload(
            schemaVersion: OpenFrontierPreferenceReceipt.currentSchemaVersion, metrics: metrics,
            rejectionBreakdown: rejectionCounts, acceptedPairs: accepted, rejectedPairs: rejected
        )
        let digest: String
        do throws(BasaltError) { digest = try CanonicalManifestDigest.sha256Hex(of: payload) }
        catch { throw .receiptEncodingFailed(details: error.localizedDescription) }
        return OpenFrontierPreferenceReceipt(
            metrics: metrics, rejectionBreakdown: rejectionCounts,
            acceptedPairs: accepted, rejectedPairs: rejected, receiptDigestSHA256: digest
        )
    }
}
