import BasaltCore
import BasaltServer
import Foundation

enum LabsSolverMovePicker {
    static func pickMove(session: LabsBoardSession) -> LabsBoardMove? {
        guard !session.current.outcome.isTerminal else { return nil }
        let legal = session.legalMoves()
        guard !legal.isEmpty else { return nil }
        switch session.kind {
        case .chess:
            return bestMove(in: legal) { scoreChess($0, in: session.current) }
        case .draughts:
            return bestMove(in: legal) { scoreDraughts($0, in: session.current) }
        case .connect4:
            return bestMove(in: legal) { scoreConnect4($0) }
        case .othello:
            return bestMove(in: legal) { scoreOthello($0) }
        case .nim:
            return pickNimMove(legal: legal, in: session.current)
        case .hex:
            return bestMove(in: legal) { scoreHex($0) }
        }
    }

    private static func bestMove(in legal: [LabsBoardMove], score: (LabsBoardMove) -> Int) -> LabsBoardMove? {
        var best = legal[0]
        var bestScore = score(best)
        for move in legal.dropFirst() {
            let candidateScore = score(move)
            if candidateScore > bestScore || (candidateScore == bestScore && isBefore(move, best)) {
                best = move
                bestScore = candidateScore
            }
        }
        return best
    }

    private static func isBefore(_ lhs: LabsBoardMove, _ rhs: LabsBoardMove) -> Bool {
        if lhs.notation != rhs.notation { return lhs.notation < rhs.notation }
        let lf = lhs.from ?? LabsBoardCoord(row: -1, col: -1)
        let rf = rhs.from ?? LabsBoardCoord(row: -1, col: -1)
        if lf != rf { return lf < rf }
        return lhs.to < rhs.to
    }

    private static func scoreChess(_ move: LabsBoardMove, in snapshot: LabsBoardSnapshot) -> Int {
        var total = 0
        if let promotion = move.promotion?.lowercased() {
            total += chessPromotionValue(promotion)
        }
        if let target = snapshot.piece(at: move.to), target.side != snapshot.sideToMove {
            total += chessPieceValue(target.piece.uppercased()) * 10
        }
        let centerDist = abs(move.to.row * 2 - 7) + abs(move.to.col * 2 - 7)
        total += 14 - centerDist
        return total
    }

    private static func chessPieceValue(_ piece: String) -> Int {
        switch piece {
        case "Q": 90
        case "R": 50
        case "B", "N": 30
        case "P": 10
        case "K": 1000
        default: 0
        }
    }

    private static func chessPromotionValue(_ promotion: String) -> Int {
        switch promotion {
        case "q": 900
        case "r": 500
        case "b", "n": 300
        default: 100
        }
    }

    private static func scoreDraughts(_ move: LabsBoardMove, in snapshot: LabsBoardSnapshot) -> Int {
        var total = move.notation.contains("x") ? 200 : 0
        let promotionRow = snapshot.sideToMove == .first ? 0 : 9
        if move.to.row == promotionRow {
            total += 100
        }
        let centerDist = abs(move.to.row * 2 - 9) + abs(move.to.col * 2 - 9)
        total += 18 - centerDist
        return total
    }

    private static func scoreConnect4(_ move: LabsBoardMove) -> Int {
        10 - abs(move.to.col - 3) * 2
    }

    private static func scoreOthello(_ move: LabsBoardMove) -> Int {
        let r = move.to.row
        let c = move.to.col
        if (r == 0 || r == 7) && (c == 0 || c == 7) { return 100 }
        if (r == 1 || r == 6) && (c == 1 || c == 6) { return -20 }
        if r == 0 || r == 7 || c == 0 || c == 7 { return 20 }
        return 14 - (abs(r * 2 - 7) + abs(c * 2 - 7))
    }

    private static func scoreHex(_ move: LabsBoardMove) -> Int {
        12 - (abs(move.to.row - 3) + abs(move.to.col - 3))
    }

    private static func pickNimMove(legal: [LabsBoardMove], in snapshot: LabsBoardSnapshot) -> LabsBoardMove? {
        var heaps = [Int](repeating: 0, count: LabsBoardKind.nim.rows)
        for piece in snapshot.pieces where piece.row >= 0 && piece.row < heaps.count {
            heaps[piece.row] += 1
        }
        let nimSum = heaps.reduce(0, ^)
        if nimSum != 0 {
            for row in 0 ..< heaps.count {
                let target = heaps[row] ^ nimSum
                if target < heaps[row],
                   let winning = legal.first(where: { $0.to.row == row && $0.to.col == target }) {
                    return winning
                }
            }
        }
        return bestMove(in: legal) { move in
            let size = (move.to.row >= 0 && move.to.row < heaps.count) ? heaps[move.to.row] : 0
            return size * 100 + move.to.col
        }
    }
}

private enum LabsLocalArenaEngine {
    static let maxPositions = 64
    static let maxAllowedPlies = 200
    static let maxMoveTimeMs = 5_000
    static let heuristicCandidateID = "heuristic-solver"
    static let heuristicBaselineIDs: Set<String> = ["heuristic-baseline", "first-legal"]

    struct ArenaBudget: Sendable {
        let deadline: ContinuousClock.Instant
        let now: @Sendable () -> ContinuousClock.Instant

        init(moveTimeMs: Int, now: @escaping @Sendable () -> ContinuousClock.Instant) {
            let clampedMs = min(max(moveTimeMs, 1), maxMoveTimeMs)
            self.deadline = now() + .milliseconds(clampedMs)
            self.now = now
        }

        func check() throws(LabsCampaignError) {
            do {
                try Task.checkCancellation()
            } catch {
                throw .receiptRejected(.cancelled)
            }
            guard now() < deadline else {
                throw .invalidRequest("arena_deadline_exceeded")
            }
        }
    }

    static func isHeuristicPair(candidate: String, baseline: String) -> Bool {
        candidate == heuristicCandidateID && heuristicBaselineIDs.contains(baseline)
    }

    static func validate(request: LabsArenaRunRequest, principalID: String) -> String? {
        guard !principalID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return "empty_principal_id" }
        guard !request.positionIDs.isEmpty, request.positionIDs.count <= maxPositions else { return "invalid_position_count" }
        guard request.positionIDs.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }),
              Set(request.positionIDs).count == request.positionIDs.count else { return "invalid_position_ids" }
        guard request.limits.maxPlies > 0, request.limits.maxPlies <= maxAllowedPlies,
              request.limits.moveTimeMs > 0 else { return "invalid_arena_limits" }
        guard !request.candidateModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !request.baselineModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return "empty_model_id" }
        return nil
    }

    static func run(
        request: LabsArenaRunRequest,
        runID: String,
        budget: ArenaBudget
    ) throws(LabsCampaignError) -> LabsArenaScoreboard {
        var outcomes: [LabsArenaPositionOutcome] = []
        outcomes.reserveCapacity(request.positionIDs.count)
        for (index, positionID) in request.positionIDs.enumerated() {
            try budget.check()
            let result = try playPosition(
                positionID: positionID,
                index: index,
                boardKind: request.boardKind,
                maxPlies: request.limits.maxPlies,
                budget: budget
            )
            outcomes.append(result)
        }
        return LabsArenaScoreboard(
            runID: runID,
            boardKind: request.boardKind,
            candidateModelID: request.candidateModelID,
            baselineModelID: request.baselineModelID,
            positions: outcomes,
            aborted: false
        )
    }

    private static func playPosition(
        positionID: String,
        index: Int,
        boardKind: LabsBoardKind,
        maxPlies: Int,
        budget: ArenaBudget
    ) throws(LabsCampaignError) -> LabsArenaPositionOutcome {
        var session = LabsBoardSession(sessionID: "arena:\(positionID)", kind: boardKind)
        let candidateSide: LabsBoardSide = index.isMultiple(of: 2) ? .first : .second
        let seed = stableHash(positionID)
        if maxPlies > 1, !session.current.outcome.isTerminal {
            let opening = session.legalMoves()
            if !opening.isEmpty {
                let pick = opening[Int(seed % UInt64(opening.count))]
                _ = try? session.applyMove(pick, expectedRevision: session.revision)
            }
        }
        while !session.current.outcome.isTerminal, session.current.ply < maxPlies {
            try budget.check()
            let move: LabsBoardMove?
            if session.current.sideToMove == candidateSide {
                move = LabsSolverMovePicker.pickMove(session: session)
            } else {
                move = session.legalMoves().first
            }
            guard let chosen = move else { break }
            do {
                _ = try session.applyMove(chosen, expectedRevision: session.revision)
            } catch {
                return LabsArenaPositionOutcome(positionID: positionID, result: .unresolved, reason: "move_error", plies: session.current.ply)
            }
        }
        return outcome(positionID: positionID, session: session, candidateSide: candidateSide)
    }

    private static func outcome(
        positionID: String,
        session: LabsBoardSession,
        candidateSide: LabsBoardSide
    ) -> LabsArenaPositionOutcome {
        let status = session.current.status
        switch status.outcome {
        case .firstWon:
            return LabsArenaPositionOutcome(
                positionID: positionID,
                result: candidateSide == .first ? .win : .loss,
                reason: status.terminalReason,
                plies: session.current.ply
            )
        case .secondWon:
            return LabsArenaPositionOutcome(
                positionID: positionID,
                result: candidateSide == .second ? .win : .loss,
                reason: status.terminalReason,
                plies: session.current.ply
            )
        case .draw, .stalemate:
            return LabsArenaPositionOutcome(
                positionID: positionID,
                result: .draw,
                reason: status.terminalReason,
                plies: session.current.ply
            )
        case .ongoing:
            return LabsArenaPositionOutcome(
                positionID: positionID,
                result: .unresolved,
                reason: "ply_limit",
                plies: session.current.ply
            )
        }
    }

    private static func stableHash(_ value: String) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in value.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return hash
    }
}

actor LiveLabsCampaignHost: LabsCampaignHost {
    private static let maxStoredReceipts = 256

    private struct ModelObservationIdentity: Equatable {
        let modelID: String
        let modelPath: String
        let modelEpoch: Int
        let modelInfo: String
        let loaded: Bool
        let adapterNames: [String]
        let dkeOverlayNames: [String]
    }

    private struct ObservedBoardReceipt {
        let ownerPrincipalID: String?
        let modelID: String
        let modelGeneration: UInt64
        let boardKind: LabsBoardKind
        let outcome: LabsBoardOutcome
        let plyCount: Int
        let verifiedAtMs: Int64
    }

    private struct ObservedArenaReceipt {
        let ownerPrincipalID: String
        let campaignID: LabsCampaignTrackID
        let modelID: String
        let modelGeneration: UInt64
        let candidateModelID: String
        let baselineModelID: String
        let boardKind: LabsBoardKind
        let counts: LabsArenaCounts
        let aborted: Bool
        let verifiedAtMs: Int64
    }

    private let orchestrator: any ModelOrchestrating
    private let masterPrincipalID: String?
    private let clockMs: @Sendable () -> Int64
    private let arenaNow: @Sendable () -> ContinuousClock.Instant
    private var lastObservedIdentity: ModelObservationIdentity?
    private var modelGeneration: UInt64 = 0
    private var boardReceipts: [String: ObservedBoardReceipt] = [:]
    private var boardReceiptOrder: [String] = []
    private var arenaReceipts: [String: ObservedArenaReceipt] = [:]
    private var arenaReceiptOrder: [String] = []

    var arenaReceiptCount: Int { arenaReceipts.count }

    init(
        orchestrator: any ModelOrchestrating,
        masterPrincipalID: String? = nil,
        clockMs: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000.0) },
        arenaNow: @escaping @Sendable () -> ContinuousClock.Instant = { ContinuousClock.now }
    ) {
        self.orchestrator = orchestrator
        let trimmedPrincipal = masterPrincipalID?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.masterPrincipalID = (trimmedPrincipal?.isEmpty == false) ? trimmedPrincipal : nil
        self.clockMs = clockMs
        self.arenaNow = arenaNow
    }

    func trackAvailability(principalID: String) async -> [LabsCampaignTrackAvailability] {
        _ = principalID
        let loaded = await readCoherentModelState().loaded
        return LabsCampaignTrackID.allCases.map { trackID in
            if trackID == .grandmastersForge {
                return LabsCampaignTrackAvailability(trackID: trackID, available: true)
            }
            return LabsCampaignTrackAvailability(
                trackID: trackID,
                available: false,
                unavailableReason: loaded ? "model_track_host_not_wired" : "model_not_loaded"
            )
        }
    }

    func activeModelID() async -> String {
        await readCoherentModelState().modelID
    }

    func activeModelGeneration() async -> UInt64 {
        await readCoherentModelState().generation
    }

    func computeSolverReply(session: LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)? {
        let model = await readCoherentModelState()
        guard let move = LabsSolverMovePicker.pickMove(session: session) else {
            recordBoardReceipt(session: session, model: model)
            return nil
        }
        var simulated = session
        guard (try? simulated.applyMove(move, expectedRevision: session.revision)) != nil else {
            return nil
        }
        recordBoardReceipt(session: simulated, model: model)
        return (expectedRevision: session.revision, move: move)
    }

    func runLocalArena(request: LabsArenaRunRequest, principalID: String) async throws(LabsCampaignError) -> LabsArenaScoreboard {
        if let reason = LabsLocalArenaEngine.validate(request: request, principalID: principalID) {
            throw .invalidRequest(reason)
        }
        guard LabsLocalArenaEngine.isHeuristicPair(
            candidate: request.candidateModelID,
            baseline: request.baselineModelID
        ) else {
            throw .hostUnavailable("model_arena_not_wired")
        }
        let budget = LabsLocalArenaEngine.ArenaBudget(moveTimeMs: request.limits.moveTimeMs, now: arenaNow)
        let model = await readCoherentModelState()
        try budget.check()
        let runID = "arena-\(UUID().uuidString.lowercased())"
        let scoreboard = try LabsLocalArenaEngine.run(request: request, runID: runID, budget: budget)
        let receipt = ObservedArenaReceipt(
            ownerPrincipalID: principalID,
            campaignID: request.campaignID,
            modelID: model.modelID,
            modelGeneration: model.generation,
            candidateModelID: request.candidateModelID,
            baselineModelID: request.baselineModelID,
            boardKind: request.boardKind,
            counts: scoreboard.counts,
            aborted: scoreboard.aborted,
            verifiedAtMs: clockMs()
        )
        storeArenaReceipt(receipt, id: runID)
        return scoreboard
    }

    func verifyTerminalReceipt(
        request: LabsStepRecordRequest,
        principalID: String,
        modelID: String
    ) async throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        let receiptID = request.receiptID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !receiptID.isEmpty else { throw .receiptRejected(.mismatched) }
        let model = await readCoherentModelState()
        guard modelID == model.modelID else { throw .receiptRejected(.mismatched) }
        guard let spec = LabsCampaignTrackCatalog.step(id: request.stepID),
              spec.trackID == request.campaignID,
              spec.requiredReceiptKind == request.receiptKind else {
            throw .receiptRejected(.mismatched)
        }
        switch request.receiptKind {
        case .boardSession:
            return try verifyBoardReceipt(id: receiptID, spec: spec, principalID: principalID, model: model)
        case .arenaRun:
            return try verifyArenaReceipt(id: receiptID, spec: spec, principalID: principalID, model: model)
        case .trainingJob, .compressionMeasurement, .surgeryInspection, .auditEvaluation:
            throw .receiptRejected(.unavailable)
        }
    }

    func latestRoutingFeed(principalID: String) async -> TokenRoutingRibbonFeed? {
        _ = principalID
        return nil
    }
}

extension LiveLabsCampaignHost {
    private struct CoherentModelState {
        let modelID: String
        let generation: UInt64
        let loaded: Bool
    }

    private func verifyBoardReceipt(
        id: String, spec: LabsCampaignStepSpec, principalID: String, model: CoherentModelState
    ) throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        guard let record = boardReceipts[id], let owner = record.ownerPrincipalID, owner == principalID,
              record.modelID == model.modelID, record.modelGeneration == model.generation,
              spec.expectedBoardKind == nil || spec.expectedBoardKind == record.boardKind else {
            throw .receiptRejected(.mismatched)
        }
        guard record.plyCount > 0, record.outcome.isTerminal else { throw .receiptRejected(.failed) }
        let scope = LabsEvidenceScope(
            principalID: principalID, campaignID: spec.trackID, stepID: spec.id,
            modelID: model.modelID, modelGeneration: model.generation, verifiedAtMs: record.verifiedAtMs
        )
        return .boardOutcome(VerifiedBoardOutcomeReceipt(
            boardSessionID: id, scope: scope, boardKind: record.boardKind,
            outcome: record.outcome, plyCount: record.plyCount
        ))
    }

    private func verifyArenaReceipt(
        id: String, spec: LabsCampaignStepSpec, principalID: String, model: CoherentModelState
    ) throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        guard let record = arenaReceipts[id], record.ownerPrincipalID == principalID,
              record.campaignID == spec.trackID, record.modelID == model.modelID,
              record.modelGeneration == model.generation,
              LabsLocalArenaEngine.isHeuristicPair(
                  candidate: record.candidateModelID,
                  baseline: record.baselineModelID
              ),
              spec.expectedBoardKind == nil || spec.expectedBoardKind == record.boardKind,
              record.counts.isValid else {
            throw .receiptRejected(.mismatched)
        }
        guard !record.aborted else { throw .receiptRejected(.cancelled) }
        guard record.counts.resolvedCount > 0 else { throw .receiptRejected(.failed) }
        let scope = LabsEvidenceScope(
            principalID: principalID, campaignID: spec.trackID, stepID: spec.id,
            modelID: model.modelID, modelGeneration: model.generation, verifiedAtMs: record.verifiedAtMs
        )
        return .arenaOutcome(VerifiedArenaOutcomeReceipt(
            arenaRunID: id, scope: scope, boardKind: record.boardKind,
            counts: record.counts, aborted: record.aborted
        ))
    }

    private func recordBoardReceipt(session: LabsBoardSession, model: CoherentModelState) {
        let sessionID = session.sessionID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !sessionID.isEmpty else { return }
        let receipt = ObservedBoardReceipt(
            ownerPrincipalID: masterPrincipalID, modelID: model.modelID, modelGeneration: model.generation,
            boardKind: session.kind, outcome: session.current.outcome,
            plyCount: session.current.ply, verifiedAtMs: clockMs()
        )
        Self.insertBounded(receipt, id: sessionID, map: &boardReceipts, order: &boardReceiptOrder)
    }

    private func storeArenaReceipt(_ receipt: ObservedArenaReceipt, id: String) {
        Self.insertBounded(receipt, id: id, map: &arenaReceipts, order: &arenaReceiptOrder)
    }

    private static func insertBounded<Value>(_ value: Value, id: String, map: inout [String: Value], order: inout [String]) {
        if map[id] == nil {
            order.append(id)
            if order.count > maxStoredReceipts { map.removeValue(forKey: order.removeFirst()) }
        }
        map[id] = value
    }

    private static func makeModelState(from identity: ModelObservationIdentity, generation: UInt64) -> CoherentModelState {
        let sanitized = LiveProObservabilityHost.sanitizeDisplayModelID(modelID: identity.modelID, modelPath: identity.modelPath)
        return CoherentModelState(modelID: sanitized.isEmpty ? "local" : sanitized, generation: generation, loaded: identity.loaded)
    }

    private func captureModelIdentity() async -> ModelObservationIdentity {
        ModelObservationIdentity(
            modelID: await orchestrator.currentModelId, modelPath: await orchestrator.modelPath,
            modelEpoch: await orchestrator.modelEpoch, modelInfo: await orchestrator.modelInfo,
            loaded: await orchestrator.isLoaded, adapterNames: await orchestrator.adapterNames,
            dkeOverlayNames: await orchestrator.dkeOverlayNames
        )
    }

    private func readCoherentModelState() async -> CoherentModelState {
        for _ in 0 ..< 3 {
            let before = await captureModelIdentity()
            let after = await captureModelIdentity()
            if before == after {
                if lastObservedIdentity != after {
                    lastObservedIdentity = after
                    modelGeneration &+= 1
                }
                return Self.makeModelState(from: after, generation: modelGeneration)
            }
        }
        if let last = lastObservedIdentity {
            return Self.makeModelState(from: last, generation: modelGeneration)
        }
        return CoherentModelState(modelID: "local", generation: modelGeneration, loaded: false)
    }
}
