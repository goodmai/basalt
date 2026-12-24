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
    static let maxSeriesTimeMs = 30_000
    static let heuristicCandidateID = "heuristic-solver"
    static let heuristicBaselineIDs: Set<String> = ["heuristic-baseline", "first-legal"]

    struct ArenaBudget: Sendable {
        let moveLimit: Duration
        let seriesDeadline: ContinuousClock.Instant
        let now: @Sendable () -> ContinuousClock.Instant

        init(
            moveTimeMs: Int,
            maxPlies: Int,
            positionCount: Int,
            now: @escaping @Sendable () -> ContinuousClock.Instant
        ) {
            let clampedMoveMs = min(max(moveTimeMs, 1), maxMoveTimeMs)
            let cappedPlies = min(max(maxPlies, 1), maxAllowedPlies)
            let cappedPositions = min(max(positionCount, 1), maxPositions)
            let seriesLimitMs = min(max(clampedMoveMs * cappedPlies * cappedPositions, clampedMoveMs), maxSeriesTimeMs)
            self.moveLimit = .milliseconds(clampedMoveMs)
            self.seriesDeadline = now() + .milliseconds(seriesLimitMs)
            self.now = now
        }

        func check() throws(LabsCampaignError) {
            try checkCancellation()
            guard now() < seriesDeadline else {
                throw .invalidRequest("arena_deadline_exceeded")
            }
        }

        func checkMove(startedAt: ContinuousClock.Instant) throws(LabsCampaignError) {
            try checkCancellation()
            let current = now()
            guard current < seriesDeadline, current - startedAt < moveLimit else {
                throw .invalidRequest("arena_deadline_exceeded")
            }
        }

        private func checkCancellation() throws(LabsCampaignError) {
            do {
                try Task.checkCancellation()
            } catch {
                throw .receiptRejected(.cancelled)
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
            let moveStart = budget.now()
            let move: LabsBoardMove?
            if session.current.sideToMove == candidateSide {
                move = LabsSolverMovePicker.pickMove(session: session)
            } else {
                move = session.legalMoves().first
            }
            guard let chosen = move else {
                try budget.checkMove(startedAt: moveStart)
                break
            }
            do {
                _ = try session.applyMove(chosen, expectedRevision: session.revision)
            } catch {
                try budget.checkMove(startedAt: moveStart)
                return LabsArenaPositionOutcome(positionID: positionID, result: .unresolved, reason: "move_error", plies: session.current.ply)
            }
            try budget.checkMove(startedAt: moveStart)
        }
        return outcome(positionID: positionID, session: session, candidateSide: candidateSide)
    }

    private static func outcome(
        positionID: String,
        session: LabsBoardSession,
        candidateSide: LabsBoardSide
    ) -> LabsArenaPositionOutcome {
        let status = session.current.status
        let (result, reason): (LabsArenaGameResult, String?) = switch status.outcome {
        case .firstWon: (candidateSide == .first ? .win : .loss, status.terminalReason)
        case .secondWon: (candidateSide == .second ? .win : .loss, status.terminalReason)
        case .draw, .stalemate: (.draw, status.terminalReason)
        case .ongoing: (.unresolved, "ply_limit")
        }
        return LabsArenaPositionOutcome(positionID: positionID, result: result, reason: reason, plies: session.current.ply)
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
    typealias ArenaModelEvaluator = @Sendable (
        _ request: LabsArenaRunRequest,
        _ principalID: String,
        _ runID: String,
        _ seriesDeadline: ContinuousClock.Instant
    ) async throws(LabsCampaignError) -> [LabsArenaPositionOutcome]

    struct ModelObservationIdentity: Equatable, Sendable {
        let modelID: String
        let modelPath: String
        let modelEpoch: Int
        let modelInfo: String
        let loaded: Bool
        let adapterNames: [String]
        let dkeOverlayNames: [String]
    }

    private let orchestrator: any ModelOrchestrating
    private let masterPrincipalID: String?
    private let modelArenaEvaluator: ArenaModelEvaluator?
    private let bridge: BridgeConfig
    private var lastObservedIdentity: ModelObservationIdentity?
    private var modelGeneration: UInt64 = 0
    private var receiptLedger = LabsServerReceiptLedger()

    init(
        orchestrator: any ModelOrchestrating,
        masterPrincipalID: String? = nil,
        modelArenaEvaluator: ArenaModelEvaluator? = nil,
        bridge: BridgeConfig
    ) {
        self.orchestrator = orchestrator
        let trimmedPrincipal = masterPrincipalID?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.masterPrincipalID = (trimmedPrincipal?.isEmpty == false) ? trimmedPrincipal : nil
        self.modelArenaEvaluator = modelArenaEvaluator
        self.bridge = bridge
    }

    init(
        orchestrator: any ModelOrchestrating,
        masterPrincipalID: String? = nil,
        clockMs: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000.0) },
        arenaNow: @escaping @Sendable () -> ContinuousClock.Instant = { ContinuousClock.now },
        modelArenaEvaluator: ArenaModelEvaluator? = nil,
        identityOverride: (@Sendable () async -> ModelObservationIdentity)? = nil
    ) {
        self.init(
            orchestrator: orchestrator,
            masterPrincipalID: masterPrincipalID,
            modelArenaEvaluator: modelArenaEvaluator,
            bridge: BridgeConfig(clockMs: clockMs, arenaNow: arenaNow, identityOverride: identityOverride)
        )
    }

    func trackAvailability(principalID: String) async -> [LabsCampaignTrackAvailability] {
        _ = principalID
        let loaded = await readCoherentModelState().loaded
        let unavailable = loaded ? "model_track_host_not_wired" : "model_not_loaded"
        return LabsCampaignTrackID.allCases.map { trackID in
            let wired = trackID == .grandmastersForge
                || (loaded && trackID == .compressionAlchemy && bridge.compressionHostAvailable)
                || (loaded && trackID == .surgeonAndShield && bridge.surgeonHostAvailable)
            return LabsCampaignTrackAvailability(trackID: trackID, available: wired, unavailableReason: wired ? nil : unavailable)
        }
    }

    func activeModelID() async -> String {
        await readCoherentModelState().modelID
    }

    func activeModelGeneration() async -> UInt64 {
        await readCoherentModelState().generation
    }

    func computeSolverReply(session: LabsBoardSession) async throws(LabsCampaignError) -> (expectedRevision: UInt64, move: LabsBoardMove)? {
        let model = await readStrictCoherentModelState()
        guard let move = LabsSolverMovePicker.pickMove(session: session) else {
            if let model { recordBoardReceipt(session: session, model: model) }
            return nil
        }
        var simulated = session
        guard (try? simulated.applyMove(move, expectedRevision: session.revision)) != nil else {
            return nil
        }
        if let model { recordBoardReceipt(session: simulated, model: model) }
        return (expectedRevision: session.revision, move: move)
    }

    func runLocalArena(request: LabsArenaRunRequest, principalID: String) async throws(LabsCampaignError) -> LabsArenaScoreboard {
        if let reason = LabsLocalArenaEngine.validate(request: request, principalID: principalID) {
            throw .invalidRequest(reason)
        }
        let budget = LabsLocalArenaEngine.ArenaBudget(moveTimeMs: request.limits.moveTimeMs, maxPlies: request.limits.maxPlies, positionCount: request.positionIDs.count, now: bridge.arenaNow)
        let runID = "arena-\(UUID().uuidString.lowercased())"
        if LabsLocalArenaEngine.isHeuristicPair(candidate: request.candidateModelID, baseline: request.baselineModelID) {
            try budget.check()
            let scoreboard = try LabsLocalArenaEngine.run(request: request, runID: runID, budget: budget)
            try budget.check()
            return scoreboard
        }
        guard let evaluator = modelArenaEvaluator else { throw .hostUnavailable("model_arena_not_wired") }
        guard resolvedOwnerPrincipal(principalID) != nil else { throw .receiptRejected(.mismatched) }
        guard let preModel = await readStrictCoherentModelState() else { throw .receiptRejected(.stale) }
        guard preModel.loaded else { throw .hostUnavailable("model_not_loaded") }
        guard request.candidateModelID.trimmingCharacters(in: .whitespacesAndNewlines) == preModel.modelID else { throw .receiptRejected(.mismatched) }
        try budget.check()
        let scoreboard = try await evaluateModelArena(evaluator: evaluator, request: request, principalID: principalID, runID: runID, seriesDeadline: budget.seriesDeadline)
        try budget.check()
        guard let postModel = await readStrictCoherentModelState(),
              postModel.loaded, postModel.modelID == preModel.modelID, postModel.generation == preModel.generation else { throw .receiptRejected(.stale) }
        try budget.check()
        recordArenaReceipt(scoreboard: scoreboard, principalID: principalID, model: postModel)
        return scoreboard
    }
    func verifyTerminalReceipt(request: LabsStepRecordRequest, principalID: String, modelID: String) async throws(LabsCampaignError) -> LabsVerifiedServerEvidence {
        guard let model = await readStrictCoherentModelState() else { throw .receiptRejected(.stale) }
        guard modelID == model.modelID else { throw .receiptRejected(.mismatched) }
        guard let spec = LabsCampaignTrackCatalog.step(id: request.stepID),
              spec.trackID == request.campaignID, spec.requiredReceiptKind == request.receiptKind else { throw .receiptRejected(.mismatched) }
        return try receiptLedger.verify(request: request, spec: spec, principalID: principalID, modelID: model.modelID, modelGeneration: model.generation)
    }

    @discardableResult
    func recordTrainingJobReceipt(
        jobID: String,
        phase: LabsJobPhase,
        artifactSHA256: String,
        qualityMetricScore: Double? = nil,
        principalID: String? = nil
    ) async -> Bool {
        guard phase.isTerminal, let owner = resolvedOwnerPrincipal(principalID),
              let model = await readStrictCoherentModelState(), model.loaded else { return false }
        return receiptLedger.recordTrainingJob(id: jobID, binding: makeBinding(owner: owner, model: model), phase: phase, artifactSHA256: artifactSHA256, qualityMetricScore: qualityMetricScore)
    }

    @discardableResult
    func recordDiagnosticReceipt(
        evidenceID: String,
        kind: LabsReceiptKind,
        phase: LabsJobPhase,
        qualityMetricScore: Double? = nil,
        principalID: String? = nil
    ) async -> Bool {
        guard phase.isTerminal, let owner = resolvedOwnerPrincipal(principalID),
              let model = await readStrictCoherentModelState(), model.loaded else { return false }
        return receiptLedger.recordDiagnostic(id: evidenceID, kind: kind, binding: makeBinding(owner: owner, model: model), phase: phase, qualityMetricScore: qualityMetricScore)
    }

    @discardableResult
    func recordCompletedTrainingJob(_ completion: TrainingJobCompletion) async -> Bool {
        let sha = completion.artifactSHA256.trimmingCharacters(in: .whitespacesAndNewlines)
        guard completion.phase.isTerminal, (completion.phase != .succeeded || !sha.isEmpty),
              let scope = await matchesActiveScope(principalID: completion.principalID, modelID: completion.expectedModelID, generation: completion.expectedModelGeneration) else { return false }
        return receiptLedger.recordTrainingJob(id: completion.jobID, binding: makeBinding(owner: scope.owner, model: scope.model), phase: completion.phase, artifactSHA256: sha, qualityMetricScore: completion.qualityMetricScore)
    }

    @discardableResult
    func recordCompletedDiagnostic(_ completion: DiagnosticCompletion) async -> Bool {
        guard completion.phase.isTerminal,
              let scope = await matchesActiveScope(principalID: completion.principalID, modelID: completion.expectedModelID, generation: completion.expectedModelGeneration) else { return false }
        return receiptLedger.recordDiagnostic(id: completion.evidenceID, kind: completion.kind, binding: makeBinding(owner: scope.owner, model: scope.model), phase: completion.phase, qualityMetricScore: completion.qualityMetricScore)
    }

    func latestRoutingFeed(principalID: String) async -> TokenRoutingRibbonFeed? {
        guard let owner = resolvedOwnerPrincipal(principalID), let provider = bridge.routingFeedProvider,
              let pre = await readStrictCoherentModelState(), let feed = await provider(),
              let post = await readStrictCoherentModelState(),
              post.modelID == pre.modelID, post.generation == pre.generation,
              feed.principalID == owner, !feed.sessionID.isEmpty,
              feed.modelID == post.modelID, feed.modelGeneration == post.generation else { return nil }
        return feed
    }
}

extension LiveLabsCampaignHost {
    struct BridgeConfig: Sendable {
        var clockMs: @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000.0) }
        var arenaNow: @Sendable () -> ContinuousClock.Instant = { ContinuousClock.now }
        var identityOverride: (@Sendable () async -> ModelObservationIdentity)? = nil
        var modelStateProvider: (@Sendable () async -> (modelID: String, generation: UInt64, loaded: Bool)?)? = nil
        var routingFeedProvider: (@Sendable () async -> TokenRoutingRibbonFeed?)? = nil
        var compressionHostAvailable = false
        var surgeonHostAvailable = false
    }
    struct TrainingJobCompletion: Sendable, Equatable {
        let jobID, artifactSHA256, expectedModelID: String
        let expectedModelGeneration: UInt64
        let phase: LabsJobPhase
        var qualityMetricScore: Double? = nil
        var principalID: String? = nil
    }
    struct DiagnosticCompletion: Sendable, Equatable {
        let evidenceID, expectedModelID: String
        let kind: LabsReceiptKind
        let expectedModelGeneration: UInt64
        let phase: LabsJobPhase
        var qualityMetricScore: Double? = nil
        var principalID: String? = nil
    }
    private struct CoherentModelState {
        let modelID: String
        let generation: UInt64
        let loaded: Bool
    }

    private func evaluateModelArena(
        evaluator: ArenaModelEvaluator,
        request: LabsArenaRunRequest,
        principalID: String,
        runID: String,
        seriesDeadline: ContinuousClock.Instant
    ) async throws(LabsCampaignError) -> LabsArenaScoreboard {
        let outcomes = try await evaluator(request, principalID, runID, seriesDeadline)
        let scoreboard = LabsArenaScoreboard(runID: runID, boardKind: request.boardKind, candidateModelID: request.candidateModelID, baselineModelID: request.baselineModelID, positions: outcomes, aborted: false)
        guard scoreboard.counts.isValid, scoreboard.matches(request: request) else {
            throw .invalidRequest("arena_result_mismatch")
        }
        return scoreboard
    }

    private func recordArenaReceipt(scoreboard: LabsArenaScoreboard, principalID: String, model: CoherentModelState) {
        let owner = resolvedOwnerPrincipal(principalID)
        receiptLedger.recordArenaOutcome(
            id: scoreboard.runID,
            binding: makeBinding(owner: owner, model: model),
            boardKind: scoreboard.boardKind,
            counts: scoreboard.counts,
            aborted: scoreboard.aborted
        )
    }

    private func recordBoardReceipt(session: LabsBoardSession, model: CoherentModelState) {
        receiptLedger.recordBoardOutcome(
            id: session.sessionID,
            binding: makeBinding(owner: masterPrincipalID, model: model),
            boardKind: session.kind,
            outcome: session.current.outcome,
            plyCount: session.current.ply
        )
    }

    private func resolvedOwnerPrincipal(_ candidate: String?) -> String? {
        guard let master = masterPrincipalID else { return nil }
        guard let candidate else { return master }
        return candidate.trimmingCharacters(in: .whitespacesAndNewlines) == master ? master : nil
    }

    private func matchesActiveScope(principalID: String?, modelID: String, generation: UInt64) async -> (owner: String, model: CoherentModelState)? {
        guard let owner = resolvedOwnerPrincipal(principalID), let model = await readStrictCoherentModelState(),
              model.loaded, model.modelID == modelID, model.generation == generation else { return nil }
        return (owner, model)
    }

    private func makeBinding(owner: String?, model: CoherentModelState) -> LabsReceiptBinding {
        LabsReceiptBinding(
            ownerPrincipalID: owner,
            modelID: model.modelID,
            modelGeneration: model.generation,
            verifiedAtMs: bridge.clockMs()
        )
    }

    private static func makeModelState(from identity: ModelObservationIdentity, generation: UInt64) -> CoherentModelState {
        let sanitized = LiveProObservabilityHost.sanitizeDisplayModelID(modelID: identity.modelID, modelPath: identity.modelPath)
        return CoherentModelState(modelID: sanitized.isEmpty ? "local" : sanitized, generation: generation, loaded: identity.loaded)
    }

    private func captureModelIdentity() async -> ModelObservationIdentity {
        if let identityOverride = bridge.identityOverride { return await identityOverride() }
        return ModelObservationIdentity(
            modelID: await orchestrator.currentModelId, modelPath: await orchestrator.modelPath,
            modelEpoch: await orchestrator.modelEpoch, modelInfo: await orchestrator.modelInfo,
            loaded: await orchestrator.isLoaded, adapterNames: await orchestrator.adapterNames,
            dkeOverlayNames: await orchestrator.dkeOverlayNames
        )
    }

    private func readStrictCoherentModelState() async -> CoherentModelState? {
        if let provider = bridge.modelStateProvider {
            guard let state = await provider() else { return nil }
            return CoherentModelState(modelID: state.modelID, generation: state.generation, loaded: state.loaded)
        }
        for _ in 0 ..< 3 {
            let before = await captureModelIdentity()
            let after = await captureModelIdentity()
            if before == after {
                if lastObservedIdentity != after { lastObservedIdentity = after; modelGeneration &+= 1 }
                return Self.makeModelState(from: after, generation: modelGeneration)
            }
        }
        return nil
    }

    private func readCoherentModelState() async -> CoherentModelState {
        if let coherent = await readStrictCoherentModelState() { return coherent }
        if let last = lastObservedIdentity { return Self.makeModelState(from: last, generation: modelGeneration) }
        return CoherentModelState(modelID: "local", generation: modelGeneration, loaded: false)
    }
}
