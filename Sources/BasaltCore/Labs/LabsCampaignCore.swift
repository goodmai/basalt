import Foundation

public enum LabsCampaignTrackID: String, CaseIterable, Codable, Equatable, Hashable, Identifiable, Sendable {
    case grandmastersForge, loraDoraBTX, compressionAlchemy, surgeonAndShield
    public var id: String { rawValue }
    public var displayTitle: String {
        switch self {
        case .grandmastersForge: "Grandmaster's Forge"; case .loraDoraBTX: "LoRA/DoRA & BTX"
        case .compressionAlchemy: "Compression Alchemy"; case .surgeonAndShield: "Surgeon & Shield"
        }
    }
    public var legacyCampaignID: LabsCampaignID {
        switch self { case .grandmastersForge, .loraDoraBTX: .grandmastersForge; case .compressionAlchemy: .compressionAlchemy; case .surgeonAndShield: .surgeonAndShield }
    }
}
public enum LabsReceiptKind: String, CaseIterable, Codable, Equatable, Hashable, Sendable {
    case boardSession, trainingJob, arenaRun, compressionMeasurement, surgeryInspection, auditEvaluation
}
public enum LabsJobPhase: String, CaseIterable, Codable, Equatable, Hashable, Sendable {
    case queued, running, succeeded, cancelled, failed
    public var isTerminal: Bool { self == .succeeded || self == .cancelled || self == .failed }
}
public enum LabsReceiptTerminalStatus: String, Codable, Equatable, Hashable, Sendable {
    case succeeded, cancelled, failed, stale, mismatched, unavailable
}
public struct LabsServerPrincipal: Codable, Equatable, Hashable, Sendable {
    public let principalID, serverSessionID: String
    public init(principalID: String, serverSessionID: String) { (self.principalID, self.serverSessionID) = (principalID, serverSessionID) }
}
public struct LabsStepRequirement: Codable, Equatable, Hashable, Sendable {
    public let requiredReceiptKind: LabsReceiptKind
    public let prerequisites: [String]
    public let rewardXP: UInt64
    public let expectedBoardKind: LabsBoardKind?
    public init(requiredReceiptKind: LabsReceiptKind, prerequisites: [String], rewardXP: UInt64, expectedBoardKind: LabsBoardKind? = nil) {
        (self.requiredReceiptKind, self.prerequisites, self.rewardXP, self.expectedBoardKind) = (requiredReceiptKind, prerequisites, rewardXP, expectedBoardKind)
    }
}
public struct LabsCampaignStepSpec: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id, title, summary: String
    public let trackID: LabsCampaignTrackID
    public let requirement: LabsStepRequirement
    public var requiredReceiptKind: LabsReceiptKind { requirement.requiredReceiptKind }
    public var prerequisites: [String] { requirement.prerequisites }
    public var rewardXP: UInt64 { requirement.rewardXP }
    public var expectedBoardKind: LabsBoardKind? { requirement.expectedBoardKind }
    public init(id: String, trackID: LabsCampaignTrackID, title: String, summary: String, requirement: LabsStepRequirement) {
        (self.id, self.trackID, self.title, self.summary, self.requirement) = (id, trackID, title, summary, requirement)
    }
}
public enum LabsCampaignTrackCatalog {
    public static let allSteps: [LabsCampaignStepSpec] = [
        LabsCampaignStepSpec(id: "gf-chess-solver", trackID: .grandmastersForge, title: "Chess Solver Board", summary: "Play and replay a legal Chess solver line with hypothesis and takeaway.", requirement: LabsStepRequirement(requiredReceiptKind: .boardSession, prerequisites: [], rewardXP: 100, expectedBoardKind: .chess)),
        LabsCampaignStepSpec(id: "gf-draughts-solver", trackID: .grandmastersForge, title: "Draughts Solver Board", summary: "Complete a verified 10x10 Draughts tactical sequence.", requirement: LabsStepRequirement(requiredReceiptKind: .boardSession, prerequisites: ["gf-chess-solver"], rewardXP: 120, expectedBoardKind: .draughts)),
        LabsCampaignStepSpec(id: "ldb-train-adapter", trackID: .loraDoraBTX, title: "Guided LoRA/DoRA Run", summary: "Finish a server-verified local LoRA or DoRA training job.", requirement: LabsStepRequirement(requiredReceiptKind: .trainingJob, prerequisites: ["gf-chess-solver"], rewardXP: 180)),
        LabsCampaignStepSpec(id: "ldb-btx-arena", trackID: .loraDoraBTX, title: "BTX Assembly & Local Arena", summary: "Evaluate candidate vs baseline across matched positions with explicit W/D/L/unresolved.", requirement: LabsStepRequirement(requiredReceiptKind: .arenaRun, prerequisites: ["ldb-train-adapter"], rewardXP: 220)),
        LabsCampaignStepSpec(id: "ca-quant-compare", trackID: .compressionAlchemy, title: "Quantization & Submodel Comparison", summary: "Compare quantization and submodel variants with actual measurements.", requirement: LabsStepRequirement(requiredReceiptKind: .compressionMeasurement, prerequisites: ["ldb-btx-arena"], rewardXP: 200)),
        LabsCampaignStepSpec(id: "ca-distill-verify", trackID: .compressionAlchemy, title: "Distillation Verification", summary: "Verify a distilled student checkpoint against baseline measurements.", requirement: LabsStepRequirement(requiredReceiptKind: .trainingJob, prerequisites: ["ca-quant-compare"], rewardXP: 240)),
        LabsCampaignStepSpec(id: "ss-routing-surgery", trackID: .surgeonAndShield, title: "Reversible Routing Inspection", summary: "Inspect redacted expert routing telemetry and verify reversible surgery.", requirement: LabsStepRequirement(requiredReceiptKind: .surgeryInspection, prerequisites: ["ldb-btx-arena"], rewardXP: 200)),
        LabsCampaignStepSpec(id: "ss-defensive-audit", trackID: .surgeonAndShield, title: "Defensive Audit Check", summary: "Complete a report-only defensive evaluation from the Audit Center.", requirement: LabsStepRequirement(requiredReceiptKind: .auditEvaluation, prerequisites: ["ss-routing-surgery"], rewardXP: 240)),
    ]
    private static let byID: [String: LabsCampaignStepSpec] = Dictionary(uniqueKeysWithValues: allSteps.map { ($0.id, $0) })
    public static func step(id: String) -> LabsCampaignStepSpec? { byID[id] }
    public static func steps(in trackID: LabsCampaignTrackID) -> [LabsCampaignStepSpec] { allSteps.filter { $0.trackID == trackID } }
}
public struct LabsCampaignTrackAvailability: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: LabsCampaignTrackID { trackID }
    public let trackID: LabsCampaignTrackID
    public let available: Bool
    public let unavailableReason: String?
    public init(trackID: LabsCampaignTrackID, available: Bool, unavailableReason: String? = nil) { (self.trackID, self.available, self.unavailableReason) = (trackID, available, unavailableReason) }
}
public struct LabsStepRecordRequest: Codable, Equatable, Hashable, Sendable {
    public static let allowedJSONKeys: Set<String> = ["campaignID", "stepID", "receiptKind", "receiptID"]
    public let campaignID: LabsCampaignTrackID
    public let stepID, receiptID: String
    public let receiptKind: LabsReceiptKind
    public init(campaignID: LabsCampaignTrackID, stepID: String, receiptKind: LabsReceiptKind, receiptID: String) { (self.campaignID, self.stepID, self.receiptKind, self.receiptID) = (campaignID, stepID, receiptKind, receiptID) }
}
public struct LabsStepOperationReceipt: Codable, Equatable, Hashable, Sendable {
    public let principalID, stepID, receiptID, modelID: String
    public let receiptKind: LabsReceiptKind
    public let modelGeneration: UInt64
    public init(principalID: String, stepID: String, receiptKind: LabsReceiptKind, receiptID: String, modelID: String, modelGeneration: UInt64 = 0) {
        (self.principalID, self.stepID, self.receiptKind, self.receiptID, self.modelID, self.modelGeneration) = (principalID, stepID, receiptKind, receiptID, modelID, modelGeneration)
    }
    public func matches(spec: LabsCampaignStepSpec, principalID: String, modelID: String, modelGeneration: UInt64) -> Bool {
        self.principalID == principalID && stepID == spec.id && receiptKind == spec.requiredReceiptKind && self.modelID == modelID && self.modelGeneration == modelGeneration && !receiptID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}
public struct LabsEvidenceScope: Codable, Equatable, Hashable, Sendable {
    public let principalID, stepID, modelID: String
    public let modelGeneration: UInt64
    public let campaignID: LabsCampaignTrackID
    public let verifiedAtMs: Int64
    public init(principalID: String, campaignID: LabsCampaignTrackID, stepID: String, modelID: String, modelGeneration: UInt64 = 0, verifiedAtMs: Int64) {
        (self.principalID, self.campaignID, self.stepID, self.modelID, self.modelGeneration, self.verifiedAtMs) = (principalID, campaignID, stepID, modelID, modelGeneration, verifiedAtMs)
    }
    public func matches(principalID: String, campaignID: LabsCampaignTrackID, stepID: String, modelID: String, modelGeneration: UInt64) -> Bool {
        self.principalID == principalID && self.campaignID == campaignID && self.stepID == stepID && self.modelID == modelID && self.modelGeneration == modelGeneration
    }
}
public struct VerifiedTrainingReceipt: Codable, Equatable, Hashable, Sendable {
    public let jobID, artifactSHA256: String
    public let scope: LabsEvidenceScope
    public let phase: LabsJobPhase
    public let qualityMetricScore: Double?
    public init(jobID: String, scope: LabsEvidenceScope, phase: LabsJobPhase, artifactSHA256: String, qualityMetricScore: Double? = nil) {
        (self.jobID, self.scope, self.phase, self.artifactSHA256, self.qualityMetricScore) = (jobID, scope, phase, artifactSHA256, qualityMetricScore)
    }
}
public struct VerifiedBoardOutcomeReceipt: Codable, Equatable, Hashable, Sendable {
    public let boardSessionID: String
    public let scope: LabsEvidenceScope
    public let boardKind: LabsBoardKind
    public let outcome: LabsBoardOutcome
    public let plyCount: Int
    public init(boardSessionID: String, scope: LabsEvidenceScope, boardKind: LabsBoardKind, outcome: LabsBoardOutcome, plyCount: Int) {
        (self.boardSessionID, self.scope, self.boardKind, self.outcome, self.plyCount) = (boardSessionID, scope, boardKind, outcome, plyCount)
    }
}
public struct LabsArenaCounts: Codable, Equatable, Hashable, Sendable {
    public let wins, draws, losses, unresolvedCount: Int
    public var isValid: Bool {
        guard wins >= 0, draws >= 0, losses >= 0, unresolvedCount >= 0 else { return false }
        let (wd, o1) = wins.addingReportingOverflow(draws)
        guard !o1 else { return false }
        let (res, o2) = wd.addingReportingOverflow(losses)
        return !o2 && !res.addingReportingOverflow(unresolvedCount).overflow
    }
    public var resolvedCount: Int { isValid ? wins + draws + losses : 0 }
    public var totalPositions: Int { isValid ? wins + draws + losses + unresolvedCount : 0 }
    public init(wins: Int, draws: Int, losses: Int, unresolvedCount: Int) { (self.wins, self.draws, self.losses, self.unresolvedCount) = (wins, draws, losses, unresolvedCount) }
}
public struct VerifiedArenaOutcomeReceipt: Codable, Equatable, Hashable, Sendable {
    public let arenaRunID: String
    public let scope: LabsEvidenceScope
    public let boardKind: LabsBoardKind
    public let counts: LabsArenaCounts
    public let aborted: Bool
    public init(arenaRunID: String, scope: LabsEvidenceScope, boardKind: LabsBoardKind, counts: LabsArenaCounts, aborted: Bool) {
        (self.arenaRunID, self.scope, self.boardKind, self.counts, self.aborted) = (arenaRunID, scope, boardKind, counts, aborted)
    }
}
public struct VerifiedDiagnosticReceipt: Codable, Equatable, Hashable, Sendable {
    public let evidenceID: String
    public let receiptKind: LabsReceiptKind
    public let scope: LabsEvidenceScope
    public let phase: LabsJobPhase
    public let qualityMetricScore: Double?
    public init(evidenceID: String, receiptKind: LabsReceiptKind, scope: LabsEvidenceScope, phase: LabsJobPhase, qualityMetricScore: Double? = nil) {
        (self.evidenceID, self.receiptKind, self.scope, self.phase, self.qualityMetricScore) = (evidenceID, receiptKind, scope, phase, qualityMetricScore)
    }
}
public enum LabsVerifiedServerEvidence: Codable, Equatable, Hashable, Sendable {
    case training(VerifiedTrainingReceipt)
    case boardOutcome(VerifiedBoardOutcomeReceipt)
    case arenaOutcome(VerifiedArenaOutcomeReceipt)
    case diagnostic(VerifiedDiagnosticReceipt)

    public var receiptID: String {
        switch self { case .training(let r): r.jobID; case .boardOutcome(let r): r.boardSessionID; case .arenaOutcome(let r): r.arenaRunID; case .diagnostic(let r): r.evidenceID }
    }
    public var receiptKind: LabsReceiptKind {
        switch self { case .training: .trainingJob; case .boardOutcome: .boardSession; case .arenaOutcome: .arenaRun; case .diagnostic(let r): r.receiptKind }
    }
    public var scope: LabsEvidenceScope {
        switch self { case .training(let r): r.scope; case .boardOutcome(let r): r.scope; case .arenaOutcome(let r): r.scope; case .diagnostic(let r): r.scope }
    }
    public var qualityMetricScore: Double? {
        switch self { case .training(let r): r.qualityMetricScore; case .diagnostic(let r): r.qualityMetricScore; case .boardOutcome, .arenaOutcome: nil }
    }

    public func validate(
        spec: LabsCampaignStepSpec, request: LabsStepRecordRequest,
        principalID: String, modelID: String, modelGeneration: UInt64
    ) -> LabsReceiptTerminalStatus {
        guard receiptKind == spec.requiredReceiptKind, request.receiptKind == spec.requiredReceiptKind,
              request.campaignID == spec.trackID, request.stepID == spec.id,
              !receiptID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, receiptID == request.receiptID,
              scope.matches(principalID: principalID, campaignID: spec.trackID, stepID: spec.id, modelID: modelID, modelGeneration: modelGeneration) else {
            return .mismatched
        }
        return validateVariant(expectedKind: spec.requiredReceiptKind, expectedBoard: spec.expectedBoardKind)
    }
    private func validateVariant(expectedKind: LabsReceiptKind, expectedBoard: LabsBoardKind?) -> LabsReceiptTerminalStatus {
        switch self {
        case .training(let r): return expectedKind == .trainingJob ? Self.validateTraining(r) : .mismatched
        case .boardOutcome(let r): return expectedKind == .boardSession ? Self.validateBoard(r, expectedBoard: expectedBoard) : .mismatched
        case .arenaOutcome(let r): return expectedKind == .arenaRun ? Self.validateArena(r, expectedBoard: expectedBoard) : .mismatched
        case .diagnostic(let r): return Self.validateDiagnostic(r, expectedKind: expectedKind)
        }
    }
    private static func validateTraining(_ r: VerifiedTrainingReceipt) -> LabsReceiptTerminalStatus {
        if r.phase == .cancelled { return .cancelled }
        let hasArtifact = !r.artifactSHA256.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return r.phase == .succeeded && hasArtifact ? .succeeded : .failed
    }
    private static func validateBoard(_ r: VerifiedBoardOutcomeReceipt, expectedBoard: LabsBoardKind?) -> LabsReceiptTerminalStatus {
        guard expectedBoard == nil || r.boardKind == expectedBoard else { return .mismatched }
        return r.plyCount > 0 && r.outcome.isTerminal ? .succeeded : .failed
    }
    private static func validateArena(_ r: VerifiedArenaOutcomeReceipt, expectedBoard: LabsBoardKind?) -> LabsReceiptTerminalStatus {
        guard expectedBoard == nil || r.boardKind == expectedBoard, r.counts.isValid else { return .mismatched }
        return r.aborted ? .cancelled : (r.counts.resolvedCount > 0 ? .succeeded : .failed)
    }
    private static func validateDiagnostic(_ r: VerifiedDiagnosticReceipt, expectedKind: LabsReceiptKind) -> LabsReceiptTerminalStatus {
        let allowed = expectedKind == .compressionMeasurement || expectedKind == .surgeryInspection || expectedKind == .auditEvaluation
        guard allowed, r.receiptKind == expectedKind else { return .mismatched }
        return r.phase == .cancelled ? .cancelled : (r.phase == .succeeded ? .succeeded : .failed)
    }
}

public struct LabsStepRecordResponse: Codable, Equatable, Hashable, Sendable {
    public let campaignID: LabsCampaignTrackID
    public let stepID, receiptID: String
    public let awardedXP, totalXP: UInt64
    public let duplicateNoOp: Bool
    public let verifiedStatus: LabsReceiptTerminalStatus
    public let completedStepIDs: [String]
    public init(request: LabsStepRecordRequest, awardedXP: UInt64, totalXP: UInt64, duplicateNoOp: Bool, verifiedStatus: LabsReceiptTerminalStatus, completedStepIDs: [String]) {
        (self.campaignID, self.stepID, self.receiptID, self.awardedXP, self.totalXP, self.duplicateNoOp, self.verifiedStatus, self.completedStepIDs) = (request.campaignID, request.stepID, request.receiptID, awardedXP, totalXP, duplicateNoOp, verifiedStatus, completedStepIDs.sorted())
    }
}
public enum LabsArenaGameResult: String, Codable, Equatable, Hashable, Sendable { case win, draw, loss, unresolved }
public struct LabsArenaPositionOutcome: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { positionID }
    public let positionID: String
    public let result: LabsArenaGameResult
    public let reason: String?
    public let plies: Int
    public init(positionID: String, result: LabsArenaGameResult, reason: String? = nil, plies: Int) { (self.positionID, self.result, self.reason, self.plies) = (positionID, result, reason, plies) }
}
public struct LabsArenaLimits: Codable, Equatable, Hashable, Sendable {
    public let maxPlies, moveTimeMs: Int
    public init(maxPlies: Int = 80, moveTimeMs: Int = 250) { (self.maxPlies, self.moveTimeMs) = (maxPlies, moveTimeMs) }
}
public struct LabsArenaRunRequest: Codable, Equatable, Hashable, Sendable {
    public static let allowedJSONKeys: Set<String> = ["campaignID", "boardKind", "candidateModelID", "baselineModelID", "positionIDs", "limits"]
    public let campaignID: LabsCampaignTrackID
    public let boardKind: LabsBoardKind
    public let candidateModelID, baselineModelID: String
    public let positionIDs: [String]
    public let limits: LabsArenaLimits
    public init(campaignID: LabsCampaignTrackID = .loraDoraBTX, boardKind: LabsBoardKind, candidateModelID: String, baselineModelID: String, positionIDs: [String], limits: LabsArenaLimits = LabsArenaLimits()) {
        (self.campaignID, self.boardKind, self.candidateModelID, self.baselineModelID, self.positionIDs, self.limits) = (campaignID, boardKind, candidateModelID, baselineModelID, positionIDs, limits)
    }
}
public struct LabsArenaScoreboard: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { runID }
    public let runID, candidateModelID, baselineModelID: String
    public let boardKind: LabsBoardKind
    public let counts: LabsArenaCounts
    public let aborted: Bool
    public let positions: [LabsArenaPositionOutcome]

    public var wins: Int { counts.wins }
    public var draws: Int { counts.draws }
    public var losses: Int { counts.losses }
    public var unresolvedCount: Int { counts.unresolvedCount }
    public var totalPositions: Int { counts.totalPositions }
    public var resolvedCount: Int { counts.resolvedCount }
    public var winRateOverResolved: Double? { resolvedCount > 0 ? (Double(wins) + 0.5 * Double(draws)) / Double(resolvedCount) : nil }

    public init(
        runID: String, boardKind: LabsBoardKind, candidateModelID: String,
        baselineModelID: String, positions: [LabsArenaPositionOutcome], aborted: Bool = false
    ) {
        (self.runID, self.boardKind, self.candidateModelID, self.baselineModelID) = (runID, boardKind, candidateModelID, baselineModelID)
        (self.positions, self.aborted) = (positions, aborted)
        self.counts = Self.computeCounts(positions)
    }

    public func recomputed() -> LabsArenaScoreboard {
        LabsArenaScoreboard(runID: runID, boardKind: boardKind, candidateModelID: candidateModelID, baselineModelID: baselineModelID, positions: positions, aborted: aborted)
    }

    public func matches(request: LabsArenaRunRequest) -> Bool {
        let reqSet = Set(request.positionIDs)
        let resIDs = positions.map(\.positionID)
        guard boardKind == request.boardKind, candidateModelID == request.candidateModelID, baselineModelID == request.baselineModelID,
              counts.isValid, counts == Self.computeCounts(positions), reqSet.count == request.positionIDs.count,
              resIDs.count == reqSet.count, Set(resIDs) == reqSet else { return false }
        return positions.allSatisfy { $0.plies >= 0 && $0.plies <= request.limits.maxPlies }
    }

    private static func computeCounts(_ positions: [LabsArenaPositionOutcome]) -> LabsArenaCounts {
        LabsArenaCounts(
            wins: positions.filter { $0.result == .win }.count, draws: positions.filter { $0.result == .draw }.count,
            losses: positions.filter { $0.result == .loss }.count, unresolvedCount: positions.filter { $0.result == .unresolved }.count
        )
    }
}

public struct LabsBoardMoveRequest: Codable, Equatable, Hashable, Sendable {
    public static let allowedJSONKeys: Set<String> = ["sessionID", "kind", "move", "expectedRevision", "requestSolverReply"]
    public let sessionID: String
    public let kind: LabsBoardKind
    public let move: LabsBoardMove
    public let expectedRevision: UInt64?
    public let requestSolverReply: Bool
    public init(sessionID: String, kind: LabsBoardKind, move: LabsBoardMove, expectedRevision: UInt64? = nil, requestSolverReply: Bool = false) {
        (self.sessionID, self.kind, self.move, self.expectedRevision, self.requestSolverReply) = (sessionID, kind, move, expectedRevision, requestSolverReply)
    }
}
public struct LabsBoardMoveResponse: Codable, Equatable, Sendable {
    public let session: LabsBoardSession
    public let appliedMove: LabsBoardMove
    public let solverReply: LabsBoardMove?
    public let staleSolverReplyDropped: Bool
    public let solverError: String?
    public init(session: LabsBoardSession, appliedMove: LabsBoardMove, solverReply: LabsBoardMove? = nil, staleSolverReplyDropped: Bool = false, solverError: String? = nil) {
        (self.session, self.appliedMove, self.solverReply, self.staleSolverReplyDropped, self.solverError) = (session, appliedMove, solverReply, staleSolverReplyDropped, solverError)
    }
}
public struct LabsSimpleGraduationHandoff: Codable, Equatable, Hashable, Sendable {
    public static let simpleSelectionEndpoint = "/admin/api/simple/selection"
    public let endpointPath, modelID, targetID: String
    public let selectionKind: SimpleSelection.Kind
    public let campaignID: LabsCampaignTrackID
    public let verifiedStepIDs: [String]
    public init(selectionKind: SimpleSelection.Kind, modelID: String, targetID: String, campaignID: LabsCampaignTrackID, verifiedStepIDs: [String]) {
        (self.endpointPath, self.selectionKind, self.modelID, self.targetID, self.campaignID, self.verifiedStepIDs) = (Self.simpleSelectionEndpoint, selectionKind, modelID, targetID, campaignID, verifiedStepIDs.sorted())
    }
    public func previewRequestFields(version: String) -> [String: String] {
        ["action": "preview", "version": version, "kind": selectionKind.rawValue, "modelID": modelID, "id": targetID]
    }
}
public struct LabsCampaignProgressSummary: Codable, Equatable, Sendable {
    public let totalXP, level: UInt64
    public let completedStepIDs: [String]
    public let trackAvailability: [LabsCampaignTrackAvailability]
    public init(totalXP: UInt64, completedStepIDs: [String], trackAvailability: [LabsCampaignTrackAvailability]) {
        (self.totalXP, self.level, self.completedStepIDs, self.trackAvailability) = (totalXP, (totalXP / 250) + 1, completedStepIDs.sorted(), trackAvailability)
    }
}
public struct LabsModelQualitySummary: Codable, Equatable, Sendable {
    public let modelID: String
    public let modelGeneration: UInt64
    public let arenaRuns: [LabsArenaScoreboard]
    public let qualityMetricsByStep: [String: Double]
    public init(modelID: String, modelGeneration: UInt64 = 0, arenaRuns: [LabsArenaScoreboard], qualityMetricsByStep: [String: Double]) {
        (self.modelID, self.modelGeneration, self.arenaRuns, self.qualityMetricsByStep) = (modelID, modelGeneration, arenaRuns, qualityMetricsByStep)
    }
}
public struct LabsRibbonPartitionKey: Codable, Equatable, Hashable, Sendable {
    public let principalID, sessionID, modelID: String
    public let modelGeneration: UInt64
    public init(principalID: String, sessionID: String, modelID: String, modelGeneration: UInt64) { (self.principalID, self.sessionID, self.modelID, self.modelGeneration) = (principalID, sessionID, modelID, modelGeneration) }
}
public struct LabsRibbonPartitionState: Sendable, Equatable {
    public private(set) var activePartition: LabsRibbonPartitionKey?
    public private(set) var subscriptionEpoch: UInt64 = 0
    public private(set) var lastIntervalID: UInt64 = 0
    public private(set) var currentFeed: TokenRoutingRibbonFeed?
    public private(set) var droppedStaleCount: Int = 0
    public init() {}
    public mutating func setActivePartition(_ partition: LabsRibbonPartitionKey) { (activePartition, lastIntervalID, currentFeed) = (partition, 0, nil); subscriptionEpoch &+= 1 }
    public mutating func reset() { (activePartition, lastIntervalID, currentFeed) = (nil, 0, nil); subscriptionEpoch &+= 1 }
    @discardableResult
    public mutating func ingest(_ feed: TokenRoutingRibbonFeed, principalID: String, subscriptionEpoch: UInt64) -> Bool {
        guard let active = activePartition, subscriptionEpoch == self.subscriptionEpoch,
              !feed.principalID.isEmpty, feed.principalID == active.principalID, principalID == active.principalID,
              !feed.sessionID.isEmpty, feed.sessionID == active.sessionID,
              feed.modelID == active.modelID, feed.modelGeneration == active.modelGeneration,
              currentFeed == nil || feed.intervalID >= lastIntervalID else {
            droppedStaleCount += 1; return false
        }
        (lastIntervalID, currentFeed) = (feed.intervalID, feed); return true
    }
}
public struct LabsCampaignStateSnapshot: Codable, Equatable, Sendable {
    public let principal: LabsServerPrincipal
    public let progress: LabsCampaignProgressSummary
    public let activeBoard: LabsBoardSession?
    public let modelQuality: LabsModelQualitySummary
    public let routingFeed: TokenRoutingRibbonFeed?
    public let graduationTarget: LabsSimpleGraduationHandoff?

    public var totalXP: UInt64 { progress.totalXP }
    public var level: UInt64 { progress.level }
    public var completedStepIDs: [String] { progress.completedStepIDs }
    public var trackAvailability: [LabsCampaignTrackAvailability] { progress.trackAvailability }
    public var journal: [LabsJournalEntry] { activeBoard?.journal ?? [] }

    public init(
        principal: LabsServerPrincipal, progress: LabsCampaignProgressSummary, activeBoard: LabsBoardSession?,
        modelQuality: LabsModelQualitySummary, routingFeed: TokenRoutingRibbonFeed?, graduationTarget: LabsSimpleGraduationHandoff?
    ) {
        (self.principal, self.progress, self.activeBoard) = (principal, progress, activeBoard)
        (self.modelQuality, self.routingFeed, self.graduationTarget) = (modelQuality, routingFeed, graduationTarget)
    }
}
public enum LabsCampaignError: Error, Equatable, Sendable {
    case hostUnavailable(String), unknownStep(String), prerequisiteNotMet([String])
    case receiptRejected(LabsReceiptTerminalStatus), invalidRequest(String), boardFailure(LabsBoardError), accountRevoked
}
public protocol LabsCampaignHost: Sendable {
    func trackAvailability(principalID: String) async -> [LabsCampaignTrackAvailability]
    func activeModelID() async -> String
    func activeModelGeneration() async -> UInt64
    func verifyTerminalReceipt(request: LabsStepRecordRequest, principalID: String, modelID: String) async throws(LabsCampaignError) -> LabsVerifiedServerEvidence
    func computeSolverReply(session: LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)?
    func runLocalArena(request: LabsArenaRunRequest, principalID: String) async throws(LabsCampaignError) -> LabsArenaScoreboard
    func latestRoutingFeed(principalID: String) async -> TokenRoutingRibbonFeed?
}
public struct UnavailableLabsCampaignHost: LabsCampaignHost {
    public init() {}
    public func trackAvailability(principalID: String) async -> [LabsCampaignTrackAvailability] {
        LabsCampaignTrackID.allCases.map { .init(trackID: $0, available: false, unavailableReason: "labs_campaign_host_unavailable") }
    }
    public func activeModelID() async -> String { "local" }
    public func activeModelGeneration() async -> UInt64 { 0 }
    public func verifyTerminalReceipt(request: LabsStepRecordRequest, principalID: String, modelID: String) async throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        throw .hostUnavailable("labs_campaign_host_unavailable")
    }
    public func computeSolverReply(session: LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)? { nil }
    public func runLocalArena(request: LabsArenaRunRequest, principalID: String) async throws(LabsCampaignError) -> LabsArenaScoreboard {
        throw .hostUnavailable("labs_arena_host_unavailable")
    }
    public func latestRoutingFeed(principalID: String) async -> TokenRoutingRibbonFeed? { nil }
}
public actor LabsCampaignStateActor {
    private struct ModelEvidenceKey: Hashable, Sendable { let modelID: String; let modelGeneration: UInt64 }
    private struct ModelLedger: Sendable {
        var completedStepKeys: Set<String> = [], completedStepIDs: Set<String> = []
        var verifiedReceiptByStep: [String: String] = [:]
        var arenaRuns: [LabsArenaScoreboard] = []
        var qualityMetricsByStep: [String: Double] = [:]
    }
    private struct PrincipalLedger: Sendable {
        var totalXP: UInt64 = 0
        var awardedStepKeys: Set<String> = []
        var consumedReceiptOwners: [String: String] = [:]
        var modelLedgers: [ModelEvidenceKey: ModelLedger] = [:]
        var boardsBySessionID: [String: LabsBoardSession] = [:]; var activeSessionID: String?
        var offModelArenaRuns: [LabsArenaScoreboard] = []; var ribbonPartition = LabsRibbonPartitionState()
    }
    private struct SolverApplyContext: Sendable {
        let sessionID, principalID: String
        let postRevision: UInt64
        let fallback: LabsBoardSession
        let applied: LabsBoardMove
    }
    private let host: any LabsCampaignHost
    private var ledgers: [String: PrincipalLedger] = [:]

    public init(host: any LabsCampaignHost = UnavailableLabsCampaignHost()) { self.host = host }

    public func snapshot(principal: LabsServerPrincipal) async -> LabsCampaignStateSnapshot {
        let preModel = await captureModelKey()
        let preEpoch = preparePartition(principal: principal, modelKey: preModel)
        let availability = await host.trackAvailability(principalID: principal.principalID)
        let incoming = await host.latestRoutingFeed(principalID: principal.principalID)
        let postModel = await captureModelKey()
        let activeKey = postModel == preModel ? preModel : postModel
        var ledger = ledgers[principal.principalID] ?? PrincipalLedger()
        let targetPartition = LabsRibbonPartitionKey(principalID: principal.principalID, sessionID: principal.serverSessionID, modelID: activeKey.modelID, modelGeneration: activeKey.modelGeneration)
        if ledger.ribbonPartition.activePartition != targetPartition { ledger.ribbonPartition.setActivePartition(targetPartition) }
        if postModel == preModel, let incoming { _ = ledger.ribbonPartition.ingest(incoming, principalID: principal.principalID, subscriptionEpoch: preEpoch) }
        ledgers[principal.principalID] = ledger
        let modelLedger = ledger.modelLedgers[activeKey] ?? ModelLedger()
        let progress = LabsCampaignProgressSummary(totalXP: ledger.totalXP, completedStepIDs: Array(modelLedger.completedStepIDs), trackAvailability: availability)
        let quality = LabsModelQualitySummary(modelID: activeKey.modelID, modelGeneration: activeKey.modelGeneration, arenaRuns: modelLedger.arenaRuns, qualityMetricsByStep: modelLedger.qualityMetricsByStep)
        return LabsCampaignStateSnapshot(principal: principal, progress: progress, activeBoard: ledger.activeSessionID.flatMap { ledger.boardsBySessionID[$0] }, modelQuality: quality, routingFeed: ledger.ribbonPartition.currentFeed, graduationTarget: graduationHandoff(for: modelLedger, modelKey: activeKey))
    }

    public func installBoard(_ session: LabsBoardSession, principal: LabsServerPrincipal) {
        var ledger = ledgers[principal.principalID] ?? PrincipalLedger()
        ledger.boardsBySessionID[session.sessionID] = session
        ledger.activeSessionID = session.sessionID
        ledgers[principal.principalID] = ledger
    }

    public func applyBoardMove(_ request: LabsBoardMoveRequest, principal: LabsServerPrincipal) async throws(LabsCampaignError) -> LabsBoardMoveResponse {
        guard !request.sessionID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw .invalidRequest("empty_session_id") }
        var ledger = ledgers[principal.principalID] ?? PrincipalLedger()
        var session = ledger.boardsBySessionID[request.sessionID] ?? LabsBoardSession(sessionID: request.sessionID, kind: request.kind)
        guard session.kind == request.kind else { throw .boardFailure(.invalidBoard) }
        let applied: LabsBoardMove
        do { applied = try session.applyMove(request.move, expectedRevision: request.expectedRevision) } catch let failure { throw .boardFailure(failure) }
        let context = SolverApplyContext(sessionID: request.sessionID, principalID: principal.principalID, postRevision: session.revision, fallback: session, applied: applied)
        ledger.boardsBySessionID[request.sessionID] = session
        ledger.activeSessionID = request.sessionID
        ledgers[principal.principalID] = ledger
        guard request.requestSolverReply, !session.current.outcome.isTerminal else { return LabsBoardMoveResponse(session: session, appliedMove: applied) }
        do { return applySolverReply(try await host.computeSolverReply(session: session), context: context) } catch let failure {
            let current = ledgers[context.principalID]?.boardsBySessionID[context.sessionID] ?? context.fallback
            return LabsBoardMoveResponse(session: current, appliedMove: context.applied, solverError: Self.solverErrorCode(failure))
        }
    }

    public func runArena(_ request: LabsArenaRunRequest, principal: LabsServerPrincipal) async throws(LabsCampaignError) -> LabsArenaScoreboard {
        let nonBlank = request.positionIDs.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        guard !request.positionIDs.isEmpty, nonBlank, Set(request.positionIDs).count == request.positionIDs.count,
              request.limits.maxPlies > 0, request.limits.moveTimeMs > 0,
              !request.candidateModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !request.baselineModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw .invalidRequest("invalid_arena_parameters") }
        let preModel = await captureModelKey()
        let raw = try await host.runLocalArena(request: request, principalID: principal.principalID)
        guard await captureModelKey() == preModel else { throw .receiptRejected(.stale) }
        let scoreboard = raw.recomputed()
        guard raw.counts.isValid, scoreboard.matches(request: request) else { throw .invalidRequest("arena_result_mismatch") }
        var ledger = ledgers[principal.principalID] ?? PrincipalLedger()
        if scoreboard.candidateModelID == preModel.modelID {
            var modelLedger = ledger.modelLedgers[preModel] ?? ModelLedger()
            modelLedger.arenaRuns.append(scoreboard)
            ledger.modelLedgers[preModel] = modelLedger
        } else { ledger.offModelArenaRuns.append(scoreboard) }
        ledgers[principal.principalID] = ledger
        return scoreboard
    }

    public func recordVerifiedStep(_ request: LabsStepRecordRequest, principal: LabsServerPrincipal) async throws(LabsCampaignError) -> LabsStepRecordResponse {
        let receiptID = request.receiptID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !receiptID.isEmpty else { throw .invalidRequest("empty_receipt_id") }
        guard let spec = LabsCampaignTrackCatalog.step(id: request.stepID), spec.trackID == request.campaignID else { throw .unknownStep(request.stepID) }
        guard spec.requiredReceiptKind == request.receiptKind else { throw .invalidRequest("receipt_kind_mismatch") }
        let trimmed = LabsStepRecordRequest(campaignID: request.campaignID, stepID: spec.id, receiptKind: request.receiptKind, receiptID: receiptID)
        let preModel = await captureModelKey()
        let stepKey = "\(spec.trackID.rawValue):\(spec.id)"
        let preLedger = ledgers[principal.principalID] ?? PrincipalLedger()
        let preModelLedger = preLedger.modelLedgers[preModel] ?? ModelLedger()
        if let existing = preModelLedger.verifiedReceiptByStep[stepKey] {
            guard existing == receiptID else { throw .receiptRejected(.mismatched) }
            return LabsStepRecordResponse(request: trimmed, awardedXP: 0, totalXP: preLedger.totalXP, duplicateNoOp: true, verifiedStatus: .succeeded, completedStepIDs: Array(preModelLedger.completedStepIDs))
        }
        let missing = spec.prerequisites.filter { !preModelLedger.completedStepIDs.contains($0) }
        guard missing.isEmpty else { throw .prerequisiteNotMet(missing) }
        let evidence = try await host.verifyTerminalReceipt(request: trimmed, principalID: principal.principalID, modelID: preModel.modelID)
        guard await captureModelKey() == preModel else { throw .receiptRejected(.stale) }
        return try commitEvidence(evidence, request: trimmed, spec: spec, principalID: principal.principalID, modelKey: preModel)
    }

    private func captureModelKey() async -> ModelEvidenceKey {
        ModelEvidenceKey(modelID: await host.activeModelID(), modelGeneration: await host.activeModelGeneration())
    }
    private func preparePartition(principal: LabsServerPrincipal, modelKey: ModelEvidenceKey) -> UInt64 {
        var ledger = ledgers[principal.principalID] ?? PrincipalLedger()
        let partition = LabsRibbonPartitionKey(principalID: principal.principalID, sessionID: principal.serverSessionID, modelID: modelKey.modelID, modelGeneration: modelKey.modelGeneration)
        if ledger.ribbonPartition.activePartition != partition { ledger.ribbonPartition.setActivePartition(partition) }
        ledgers[principal.principalID] = ledger
        return ledger.ribbonPartition.subscriptionEpoch
    }
    private static func solverErrorCode(_ error: LabsCampaignError) -> String {
        switch error {
        case .hostUnavailable(let reason): reason; case .invalidRequest(let reason): reason
        case .accountRevoked: "account_revoked"; case .unknownStep: "unknown_step"
        case .prerequisiteNotMet: "prerequisite_not_met"; case .receiptRejected: "receipt_rejected"
        case .boardFailure: "board_failure"
        }
    }
    private func applySolverReply(_ reply: (expectedRevision: UInt64, move: LabsBoardMove)?, context: SolverApplyContext) -> LabsBoardMoveResponse {
        var fresh = ledgers[context.principalID] ?? PrincipalLedger()
        guard var current = fresh.boardsBySessionID[context.sessionID] else { return LabsBoardMoveResponse(session: context.fallback, appliedMove: context.applied, staleSolverReplyDropped: reply != nil) }
        guard let reply else { return LabsBoardMoveResponse(session: current, appliedMove: context.applied) }
        guard current.revision == context.postRevision, reply.expectedRevision == context.postRevision else { return LabsBoardMoveResponse(session: current, appliedMove: context.applied, staleSolverReplyDropped: true) }
        do {
            let solverMove = try current.applyMove(reply.move, expectedRevision: context.postRevision)
            fresh.boardsBySessionID[context.sessionID] = current
            ledgers[context.principalID] = fresh
            return LabsBoardMoveResponse(session: current, appliedMove: context.applied, solverReply: solverMove)
        } catch { return LabsBoardMoveResponse(session: current, appliedMove: context.applied, staleSolverReplyDropped: true) }
    }
    private func commitEvidence(
        _ evidence: LabsVerifiedServerEvidence, request: LabsStepRecordRequest,
        spec: LabsCampaignStepSpec, principalID: String, modelKey: ModelEvidenceKey
    ) throws(LabsCampaignError) -> LabsStepRecordResponse {
        let status = evidence.validate(spec: spec, request: request, principalID: principalID, modelID: modelKey.modelID, modelGeneration: modelKey.modelGeneration)
        guard status == .succeeded else { throw .receiptRejected(status) }
        var ledger = ledgers[principalID] ?? PrincipalLedger()
        var modelLedger = ledger.modelLedgers[modelKey] ?? ModelLedger()
        let stepKey = "\(spec.trackID.rawValue):\(spec.id)"
        let owner = "\(modelKey.modelID)#\(modelKey.modelGeneration):\(stepKey)"
        if let existing = modelLedger.verifiedReceiptByStep[stepKey] {
            guard existing == request.receiptID else { throw .receiptRejected(.mismatched) }
            return LabsStepRecordResponse(request: request, awardedXP: 0, totalXP: ledger.totalXP, duplicateNoOp: true, verifiedStatus: .succeeded, completedStepIDs: Array(modelLedger.completedStepIDs))
        }
        guard spec.prerequisites.allSatisfy({ modelLedger.completedStepIDs.contains($0) }) else { throw .prerequisiteNotMet(spec.prerequisites.filter { !modelLedger.completedStepIDs.contains($0) }) }
        guard ledger.consumedReceiptOwners[request.receiptID] == nil else { throw .receiptRejected(.stale) }
        ledger.consumedReceiptOwners[request.receiptID] = owner
        modelLedger.verifiedReceiptByStep[stepKey] = request.receiptID
        modelLedger.completedStepKeys.insert(stepKey)
        modelLedger.completedStepIDs.insert(spec.id)
        if let score = evidence.qualityMetricScore, score.isFinite { modelLedger.qualityMetricsByStep[spec.id] = score }
        let awarded = ledger.awardedStepKeys.insert(stepKey).inserted ? spec.rewardXP : 0
        if awarded > 0 { ledger.totalXP = LabsQuestEngineCore.saturatingAddXP(ledger.totalXP, awarded) }
        ledger.modelLedgers[modelKey] = modelLedger
        ledgers[principalID] = ledger
        return LabsStepRecordResponse(request: request, awardedXP: awarded, totalXP: ledger.totalXP, duplicateNoOp: false, verifiedStatus: .succeeded, completedStepIDs: Array(modelLedger.completedStepIDs))
    }
    private func graduationHandoff(for modelLedger: ModelLedger, modelKey: ModelEvidenceKey) -> LabsSimpleGraduationHandoff? {
        let required = LabsCampaignTrackCatalog.steps(in: .grandmastersForge).map(\.id)
        guard required.allSatisfy({ modelLedger.completedStepIDs.contains($0) }) else { return nil }
        return LabsSimpleGraduationHandoff(selectionKind: .compose, modelID: HuggingFaceHub.isRepoId(modelKey.modelID) ? modelKey.modelID : "local", targetID: "labs-grandmastersForge-macaq-4bit", campaignID: .grandmastersForge, verifiedStepIDs: required)
    }
}
