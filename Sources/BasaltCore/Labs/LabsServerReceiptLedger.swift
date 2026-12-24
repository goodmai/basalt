import Foundation

public struct LabsReceiptBinding: Equatable, Sendable {
    public let ownerPrincipalID: String?
    public let modelID: String
    public let modelGeneration: UInt64
    public let verifiedAtMs: Int64

    public init(
        ownerPrincipalID: String?,
        modelID: String,
        modelGeneration: UInt64,
        verifiedAtMs: Int64
    ) {
        let trimmedOwner = ownerPrincipalID?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.ownerPrincipalID = (trimmedOwner?.isEmpty == false) ? trimmedOwner : nil
        self.modelID = modelID
        self.modelGeneration = modelGeneration
        self.verifiedAtMs = verifiedAtMs
    }
}

public struct LabsServerReceiptLedger: Sendable {
    public static let defaultMaxEntriesPerKind = 256

    private enum Payload: Equatable, Sendable {
        case board(boardKind: LabsBoardKind, outcome: LabsBoardOutcome, plyCount: Int)
        case arena(boardKind: LabsBoardKind, counts: LabsArenaCounts, aborted: Bool)
        case training(phase: LabsJobPhase, artifactSHA256: String, qualityMetricScore: Double?)
        case diagnostic(kind: LabsReceiptKind, phase: LabsJobPhase, qualityMetricScore: Double?)
    }

    private struct Entry: Sendable {
        let binding: LabsReceiptBinding
        let payload: Payload

        func matches(_ other: Entry) -> Bool {
            binding.ownerPrincipalID == other.binding.ownerPrincipalID
                && binding.modelID == other.binding.modelID
                && binding.modelGeneration == other.binding.modelGeneration
                && payload == other.payload
        }
    }

    private struct Bucket: Sendable {
        var entries: [String: Entry] = [:]
        var order: [String] = []

        mutating func insert(_ entry: Entry, id: String, limit: Int) {
            if entries[id] == nil {
                order.append(id)
                if order.count > limit {
                    entries.removeValue(forKey: order.removeFirst())
                }
            }
            entries[id] = entry
        }
    }

    private let maxEntriesPerKind: Int
    private var buckets: [LabsReceiptKind: Bucket] = [:]

    public init(maxEntriesPerKind: Int = defaultMaxEntriesPerKind) {
        self.maxEntriesPerKind = max(1, maxEntriesPerKind)
    }

    @discardableResult
    public mutating func recordBoardOutcome(
        id: String,
        binding: LabsReceiptBinding,
        boardKind: LabsBoardKind,
        outcome: LabsBoardOutcome,
        plyCount: Int
    ) -> Bool {
        store(
            id: id,
            kind: .boardSession,
            binding: binding,
            payload: .board(boardKind: boardKind, outcome: outcome, plyCount: plyCount)
        )
    }

    @discardableResult
    public mutating func recordArenaOutcome(
        id: String,
        binding: LabsReceiptBinding,
        boardKind: LabsBoardKind,
        counts: LabsArenaCounts,
        aborted: Bool
    ) -> Bool {
        store(
            id: id,
            kind: .arenaRun,
            binding: binding,
            payload: .arena(boardKind: boardKind, counts: counts, aborted: aborted)
        )
    }

    @discardableResult
    public mutating func recordTrainingJob(
        id: String,
        binding: LabsReceiptBinding,
        phase: LabsJobPhase,
        artifactSHA256: String,
        qualityMetricScore: Double? = nil
    ) -> Bool {
        let sha = artifactSHA256.trimmingCharacters(in: .whitespacesAndNewlines)
        return store(
            id: id,
            kind: .trainingJob,
            binding: binding,
            payload: .training(
                phase: phase,
                artifactSHA256: sha,
                qualityMetricScore: Self.finiteScore(qualityMetricScore)
            )
        )
    }

    @discardableResult
    public mutating func recordDiagnostic(
        id: String,
        kind: LabsReceiptKind,
        binding: LabsReceiptBinding,
        phase: LabsJobPhase,
        qualityMetricScore: Double? = nil
    ) -> Bool {
        guard kind == .compressionMeasurement || kind == .surgeryInspection || kind == .auditEvaluation else {
            return false
        }
        return store(
            id: id,
            kind: kind,
            binding: binding,
            payload: .diagnostic(
                kind: kind,
                phase: phase,
                qualityMetricScore: Self.finiteScore(qualityMetricScore)
            )
        )
    }

    public func verify(
        request: LabsStepRecordRequest,
        spec: LabsCampaignStepSpec,
        principalID: String,
        modelID: String,
        modelGeneration: UInt64
    ) throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        let receiptID = request.receiptID.trimmingCharacters(in: .whitespacesAndNewlines)
        let principal = principalID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !receiptID.isEmpty, !principal.isEmpty,
              spec.id == request.stepID,
              spec.trackID == request.campaignID,
              spec.requiredReceiptKind == request.receiptKind else {
            throw .receiptRejected(.mismatched)
        }
        guard let entry = buckets[request.receiptKind]?.entries[receiptID] else {
            throw .receiptRejected(.mismatched)
        }
        guard let owner = entry.binding.ownerPrincipalID, owner == principal,
              entry.binding.modelID == modelID else {
            throw .receiptRejected(.mismatched)
        }
        guard entry.binding.modelGeneration == modelGeneration else {
            throw .receiptRejected(.stale)
        }
        let normalized = LabsStepRecordRequest(
            campaignID: request.campaignID,
            stepID: spec.id,
            receiptKind: request.receiptKind,
            receiptID: receiptID
        )
        let evidence = makeEvidence(id: receiptID, spec: spec, principal: principal, entry: entry)
        let status = evidence.validate(
            spec: spec,
            request: normalized,
            principalID: principal,
            modelID: modelID,
            modelGeneration: modelGeneration
        )
        guard status == .succeeded else {
            throw .receiptRejected(status)
        }
        return evidence
    }

    private mutating func store(
        id: String,
        kind: LabsReceiptKind,
        binding: LabsReceiptBinding,
        payload: Payload
    ) -> Bool {
        let trimmedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty else { return false }
        let candidate = Entry(binding: binding, payload: payload)
        var bucket = buckets[kind] ?? Bucket()
        if let existing = bucket.entries[trimmedID], !existing.matches(candidate) {
            return false
        }
        bucket.insert(candidate, id: trimmedID, limit: maxEntriesPerKind)
        buckets[kind] = bucket
        return true
    }

    private func makeEvidence(
        id: String,
        spec: LabsCampaignStepSpec,
        principal: String,
        entry: Entry
    ) -> LabsVerifiedServerEvidence {
        let scope = LabsEvidenceScope(
            principalID: principal,
            campaignID: spec.trackID,
            stepID: spec.id,
            modelID: entry.binding.modelID,
            modelGeneration: entry.binding.modelGeneration,
            verifiedAtMs: entry.binding.verifiedAtMs
        )
        switch entry.payload {
        case let .board(boardKind, outcome, plyCount):
            return .boardOutcome(VerifiedBoardOutcomeReceipt(
                boardSessionID: id, scope: scope, boardKind: boardKind, outcome: outcome, plyCount: plyCount
            ))
        case let .arena(boardKind, counts, aborted):
            return .arenaOutcome(VerifiedArenaOutcomeReceipt(
                arenaRunID: id, scope: scope, boardKind: boardKind, counts: counts, aborted: aborted
            ))
        case let .training(phase, artifactSHA256, qualityMetricScore):
            return .training(VerifiedTrainingReceipt(
                jobID: id, scope: scope, phase: phase, artifactSHA256: artifactSHA256, qualityMetricScore: qualityMetricScore
            ))
        case let .diagnostic(kind, phase, qualityMetricScore):
            return .diagnostic(VerifiedDiagnosticReceipt(
                evidenceID: id, receiptKind: kind, scope: scope, phase: phase, qualityMetricScore: qualityMetricScore
            ))
        }
    }

    private static func finiteScore(_ score: Double?) -> Double? {
        guard let score, score.isFinite else { return nil }
        return score
    }
}
