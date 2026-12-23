import BasaltCore
import BasaltServer
import Foundation

enum LabsModelArenaBaseline: Equatable, Sendable {
    case heuristicSolver
    case firstLegal
    case selfPlay
    case adapter(String)

    static func resolve(baselineID: String, candidateModelID: String, adapterNames: [String]) -> Self? {
        let trimmedBaseline = baselineID.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedCandidate = candidateModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedBaseline.isEmpty else { return nil }
        if trimmedBaseline == "heuristic-solver" { return .heuristicSolver }
        if trimmedBaseline == "heuristic-baseline" || trimmedBaseline == "first-legal" { return .firstLegal }
        if trimmedBaseline == trimmedCandidate { return .selfPlay }
        if adapterNames.contains(trimmedBaseline) { return .adapter(trimmedBaseline) }
        return nil
    }
}

enum LabsModelArenaPrompt {
    static func boardStateSummary(snapshot: LabsBoardSnapshot) -> String {
        if snapshot.kind == .nim {
            var heaps = [Int](repeating: 0, count: LabsBoardKind.nim.rows)
            for piece in snapshot.pieces where piece.row >= 0 && piece.row < heaps.count {
                heaps[piece.row] += 1
            }
            let text = heaps.enumerated().map { "h\($0.offset + 1)=\($0.element)" }.joined(separator: " ")
            return "heaps: \(text)"
        }
        let first = formatPieces(snapshot.pieces, side: .first, kind: snapshot.kind)
        let second = formatPieces(snapshot.pieces, side: .second, kind: snapshot.kind)
        if snapshot.kind == .chess || snapshot.kind == .draughts {
            return "First: \(first) | Second: \(second) | halfMoveClock: \(snapshot.halfMoveClock)"
        }
        return "First: \(first) | Second: \(second)"
    }

    private static func formatPieces(_ pieces: [LabsBoardPiece], side: LabsBoardSide, kind: LabsBoardKind) -> String {
        let items = pieces
            .filter { $0.side == side }
            .sorted { $0.coord < $1.coord }
            .map { "\($0.piece)@\($0.coord.notation(in: kind))" }
        return items.isEmpty ? "none" : items.joined(separator: ",")
    }

    static func makeRequest(
        session: LabsBoardSession,
        legalMoves: [LabsBoardMove],
        adapter: String? = nil
    ) -> GenerationRequest {
        let recent = session.moves.suffix(12).map(\.notation).joined(separator: " ")
        let historyText = recent.isEmpty ? "none" : recent
        let legalList = legalMoves.map(\.notation).filter { !$0.isEmpty }.joined(separator: ", ")
        let side = session.current.sideToMove == .first ? "first" : "second"
        let board = boardStateSummary(snapshot: session.current)
        let prompt = """
        Game: \(session.kind.displayTitle)
        Side to move: \(side)
        Ply: \(session.current.ply)
        Board: \(board)
        Recent moves: \(historyText)
        Legal moves: \(legalList)
        Reply with exactly one legal move notation from the list above and nothing else.
        """
        var request = GenerationRequest(
            prompt: prompt,
            maxTokens: 16,
            temperature: 0.0,
            topP: 1.0,
            messages: [ChatMessageInput(role: .user, text: prompt)]
        )
        request.enableThinking = false
        request.isServiceRequest = true
        request.deterministic = true
        return adapter.map { request.withAdapter($0) } ?? request
    }
}

enum LabsModelMoveParser {
    private static let separators = CharacterSet.whitespacesAndNewlines.union(
        CharacterSet(charactersIn: ".,;!?()[]{}<>\"'`")
    )
    private static let outerTrim = separators.union(CharacterSet(charactersIn: ":"))

    static func parseMove(from responseText: String, legalMoves: [LabsBoardMove]) -> LabsBoardMove? {
        let stripped = stripThinkBlocks(responseText)
        let trimmed = stripped.trimmingCharacters(in: outerTrim)
        guard !trimmed.isEmpty else { return nil }
        var byNotation: [String: LabsBoardMove] = [:]
        byNotation.reserveCapacity(legalMoves.count)
        for move in legalMoves {
            let key = move.notation.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if !key.isEmpty, byNotation[key] == nil {
                byNotation[key] = move
            }
        }
        if let exact = byNotation[trimmed.lowercased()] {
            return exact
        }
        for rawToken in stripped.components(separatedBy: separators) where !rawToken.isEmpty {
            let token = rawToken.trimmingCharacters(in: outerTrim)
            if !token.isEmpty, let matched = byNotation[token.lowercased()] {
                return matched
            }
        }
        return nil
    }

    private static func stripThinkBlocks(_ text: String) -> String {
        var result = text
        while let openRange = result.range(of: "<think>", options: .caseInsensitive) {
            if let closeRange = result.range(of: "</think>", options: .caseInsensitive, range: openRange.upperBound ..< result.endIndex) {
                result.removeSubrange(openRange.lowerBound ..< closeRange.upperBound)
            } else {
                result.removeSubrange(openRange.lowerBound ..< result.endIndex)
                break
            }
        }
        return result
    }
}

enum LiveLabsModelArenaEvaluator {
    private static let maxPositions = 64
    private static let maxAllowedPlies = 200
    private static let maxMoveTimeMs = 5_000
    private static let maxSeriesTimeMs = 30_000

    fileprivate struct Budget: Sendable {
        let moveLimit: Duration
        let seriesDeadline: ContinuousClock.Instant
        let now: @Sendable () -> ContinuousClock.Instant
        let sleepUntil: @Sendable (ContinuousClock.Instant) async throws -> Void

        init(
            limits: LabsArenaLimits,
            positionCount: Int,
            seriesDeadline hostDeadline: ContinuousClock.Instant,
            now: @escaping @Sendable () -> ContinuousClock.Instant,
            sleepUntil: @escaping @Sendable (ContinuousClock.Instant) async throws -> Void
        ) {
            let clampedMoveMs = min(max(limits.moveTimeMs, 1), maxMoveTimeMs)
            let cappedPlies = min(max(limits.maxPlies, 1), maxAllowedPlies)
            let cappedPositions = min(max(positionCount, 1), maxPositions)
            let seriesLimitMs = min(max(clampedMoveMs * cappedPlies * cappedPositions, clampedMoveMs), maxSeriesTimeMs)
            self.moveLimit = .milliseconds(clampedMoveMs)
            self.seriesDeadline = min(now() + .milliseconds(seriesLimitMs), hostDeadline)
            self.now = now
            self.sleepUntil = sleepUntil
        }

        func check() throws(LabsCampaignError) {
            if Task.isCancelled { throw .receiptRejected(.cancelled) }
            guard now() < seriesDeadline else {
                throw .invalidRequest("arena_deadline_exceeded")
            }
        }

        func isMoveTimedOut(startedAt: ContinuousClock.Instant) -> Bool {
            now() - startedAt >= moveLimit
        }
    }

    fileprivate enum GenerateRaceOutcome: Sendable {
        case response(GenerationResponse)
        case failed
        case timedOut
        case cancelled
    }

    fileprivate struct MoveStepContext: Sendable {
        let positionID: String
        let baseline: LabsModelArenaBaseline
        let candidateSide: LabsBoardSide
        let budget: Budget
    }

    fileprivate struct ModelMoveQuery: Sendable {
        let session: LabsBoardSession
        let legal: [LabsBoardMove]
        let adapter: String?
        let illegalReason: String
    }

    fileprivate enum TurnSelection: Sendable {
        case move(LabsBoardMove)
        case unresolved(String)
        case noLegalMove
    }

    static func make(
        orchestrator: any ModelOrchestrating,
        arenaNow: @escaping @Sendable () -> ContinuousClock.Instant = { ContinuousClock.now },
        sleepUntil: @escaping @Sendable (ContinuousClock.Instant) async throws -> Void = { deadline in
            try await ContinuousClock().sleep(until: deadline)
        }
    ) -> LiveLabsCampaignHost.ArenaModelEvaluator {
        { request, _, _, seriesDeadline throws(LabsCampaignError) in
            let budget = Budget(
                limits: request.limits,
                positionCount: request.positionIDs.count,
                seriesDeadline: seriesDeadline,
                now: arenaNow,
                sleepUntil: sleepUntil
            )
            try budget.check()
            let adapters = await orchestrator.adapterNames
            try budget.check()
            guard let baseline = LabsModelArenaBaseline.resolve(
                baselineID: request.baselineModelID,
                candidateModelID: request.candidateModelID,
                adapterNames: adapters
            ) else {
                throw .hostUnavailable("baseline_model_not_loaded")
            }
            var outcomes: [LabsArenaPositionOutcome] = []
            outcomes.reserveCapacity(request.positionIDs.count)
            for (index, positionID) in request.positionIDs.enumerated() {
                try budget.check()
                let ctx = MoveStepContext(
                    positionID: positionID,
                    baseline: baseline,
                    candidateSide: (request.limits.maxPlies == 1 || index.isMultiple(of: 2)) ? .first : .second,
                    budget: budget
                )
                outcomes.append(try await playPosition(request: request, context: ctx, orchestrator: orchestrator))
            }
            return outcomes
        }
    }

    private static func playPosition(
        request: LabsArenaRunRequest,
        context: MoveStepContext,
        orchestrator: any ModelOrchestrating
    ) async throws(LabsCampaignError) -> LabsArenaPositionOutcome {
        var session = LabsBoardSession(sessionID: "arena:\(context.positionID)", kind: request.boardKind)
        applyOpening(
            positionID: context.positionID,
            maxPlies: request.limits.maxPlies,
            candidateSide: context.candidateSide,
            session: &session
        )
        while !session.current.outcome.isTerminal, session.current.ply < request.limits.maxPlies {
            try context.budget.check()
            let selection = try await selectTurnMove(session: session, context: context, orchestrator: orchestrator)
            switch selection {
            case .noLegalMove:
                return mapOutcome(positionID: context.positionID, session: session, candidateSide: context.candidateSide)
            case .unresolved(let reason):
                return LabsArenaPositionOutcome(positionID: context.positionID, result: .unresolved, reason: reason, plies: session.current.ply)
            case .move(let chosen):
                do {
                    _ = try session.applyMove(chosen, expectedRevision: session.revision)
                } catch {
                    return LabsArenaPositionOutcome(positionID: context.positionID, result: .unresolved, reason: "move_error", plies: session.current.ply)
                }
            }
        }
        return mapOutcome(positionID: context.positionID, session: session, candidateSide: context.candidateSide)
    }

    private static func selectTurnMove(
        session: LabsBoardSession,
        context: MoveStepContext,
        orchestrator: any ModelOrchestrating
    ) async throws(LabsCampaignError) -> TurnSelection {
        let legal = session.legalMoves()
        guard !legal.isEmpty else { return .noLegalMove }
        if session.current.sideToMove == context.candidateSide {
            let query = ModelMoveQuery(session: session, legal: legal, adapter: nil, illegalReason: "illegal_model_move")
            return try await queryModelMove(query, budget: context.budget, orchestrator: orchestrator)
        }
        switch context.baseline {
        case .heuristicSolver:
            return LabsSolverMovePicker.pickMove(session: session).map(TurnSelection.move) ?? .noLegalMove
        case .firstLegal:
            return legal.first.map(TurnSelection.move) ?? .noLegalMove
        case .selfPlay:
            let query = ModelMoveQuery(session: session, legal: legal, adapter: nil, illegalReason: "illegal_baseline_move")
            return try await queryModelMove(query, budget: context.budget, orchestrator: orchestrator)
        case .adapter(let name):
            let query = ModelMoveQuery(session: session, legal: legal, adapter: name, illegalReason: "illegal_baseline_move")
            return try await queryModelMove(query, budget: context.budget, orchestrator: orchestrator)
        }
    }
}

private extension LiveLabsModelArenaEvaluator {
    static func raceGenerate(
        request: GenerationRequest,
        deadline: ContinuousClock.Instant,
        budget: Budget,
        orchestrator: any ModelOrchestrating
    ) async -> GenerateRaceOutcome {
        await withTaskGroup(of: GenerateRaceOutcome.self) { group in
            group.addTask {
                do {
                    return .response(try await orchestrator.generate(request: request, modelId: nil))
                } catch {
                    return Task.isCancelled ? .cancelled : .failed
                }
            }
            group.addTask {
                do {
                    try await budget.sleepUntil(deadline)
                    return .timedOut
                } catch {
                    return .cancelled
                }
            }
            let first = await group.next() ?? .cancelled
            group.cancelAll()
            while await group.next() != nil {}
            return first
        }
    }

    static func queryModelMove(
        _ query: ModelMoveQuery,
        budget: Budget,
        orchestrator: any ModelOrchestrating
    ) async throws(LabsCampaignError) -> TurnSelection {
        let startedAt = budget.now()
        let deadline = min(startedAt + budget.moveLimit, budget.seriesDeadline)
        let promptRequest = LabsModelArenaPrompt.makeRequest(session: query.session, legalMoves: query.legal, adapter: query.adapter)
        let outcome = await raceGenerate(request: promptRequest, deadline: deadline, budget: budget, orchestrator: orchestrator)
        if Task.isCancelled { throw .receiptRejected(.cancelled) }
        switch outcome {
        case .cancelled:
            throw .receiptRejected(.cancelled)
        case .timedOut:
            if budget.now() >= budget.seriesDeadline || deadline == budget.seriesDeadline {
                throw .invalidRequest("arena_deadline_exceeded")
            }
            return .unresolved("move_time_limit")
        case .failed:
            try budget.check()
            return .unresolved("model_inference_error")
        case .response(let response):
            try budget.check()
            if budget.isMoveTimedOut(startedAt: startedAt) { return .unresolved("move_time_limit") }
            guard let parsed = LabsModelMoveParser.parseMove(from: response.generatedText, legalMoves: query.legal) else {
                return .unresolved(query.illegalReason)
            }
            return .move(parsed)
        }
    }

    static func applyOpening(
        positionID: String,
        maxPlies: Int,
        candidateSide: LabsBoardSide,
        session: inout LabsBoardSession
    ) {
        let shouldSeed = maxPlies > 2 || (maxPlies == 2 && candidateSide == .second)
        guard shouldSeed, !session.current.outcome.isTerminal else { return }
        let opening = session.legalMoves()
        guard !opening.isEmpty else { return }
        let pick = opening[Int(stableHash(positionID) % UInt64(opening.count))]
        _ = try? session.applyMove(pick, expectedRevision: session.revision)
    }

    static func mapOutcome(
        positionID: String,
        session: LabsBoardSession,
        candidateSide: LabsBoardSide
    ) -> LabsArenaPositionOutcome {
        let status = session.current.status
        switch status.outcome {
        case .firstWon:
            return LabsArenaPositionOutcome(positionID: positionID, result: candidateSide == .first ? .win : .loss, reason: status.terminalReason, plies: session.current.ply)
        case .secondWon:
            return LabsArenaPositionOutcome(positionID: positionID, result: candidateSide == .second ? .win : .loss, reason: status.terminalReason, plies: session.current.ply)
        case .draw, .stalemate:
            return LabsArenaPositionOutcome(positionID: positionID, result: .draw, reason: status.terminalReason, plies: session.current.ply)
        case .ongoing:
            return LabsArenaPositionOutcome(positionID: positionID, result: .unresolved, reason: "ply_limit", plies: session.current.ply)
        }
    }

    static func stableHash(_ value: String) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in value.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return hash
    }
}
