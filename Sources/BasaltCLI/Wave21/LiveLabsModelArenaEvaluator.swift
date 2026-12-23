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
    static func makeRequest(
        session: LabsBoardSession,
        legalMoves: [LabsBoardMove],
        adapter: String? = nil
    ) -> GenerationRequest {
        let recent = session.moves.suffix(12).map(\.notation).joined(separator: " ")
        let historyText = recent.isEmpty ? "none" : recent
        let legalList = legalMoves.map(\.notation).filter { !$0.isEmpty }.joined(separator: ", ")
        let side = session.current.sideToMove == .first ? "first" : "second"
        let prompt = """
        Game: \(session.kind.displayTitle)
        Side to move: \(side)
        Ply: \(session.current.ply)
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

    private struct Budget: Sendable {
        let moveLimit: Duration
        let seriesDeadline: ContinuousClock.Instant
        let now: @Sendable () -> ContinuousClock.Instant

        init(limits: LabsArenaLimits, positionCount: Int, now: @escaping @Sendable () -> ContinuousClock.Instant) {
            let clampedMoveMs = min(max(limits.moveTimeMs, 1), maxMoveTimeMs)
            let cappedPlies = min(max(limits.maxPlies, 1), maxAllowedPlies)
            let cappedPositions = min(max(positionCount, 1), maxPositions)
            let seriesLimitMs = min(max(clampedMoveMs * cappedPlies * cappedPositions, clampedMoveMs), maxSeriesTimeMs)
            self.moveLimit = .milliseconds(clampedMoveMs)
            self.seriesDeadline = now() + .milliseconds(seriesLimitMs)
            self.now = now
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

    private struct MoveStepContext: Sendable {
        let positionID: String
        let baseline: LabsModelArenaBaseline
        let candidateSide: LabsBoardSide
        let budget: Budget
    }

    private enum TurnSelection: Sendable {
        case move(LabsBoardMove)
        case unresolved(String)
        case noLegalMove
    }

    static func make(
        orchestrator: any ModelOrchestrating,
        arenaNow: @escaping @Sendable () -> ContinuousClock.Instant = { ContinuousClock.now }
    ) -> LiveLabsCampaignHost.ArenaModelEvaluator {
        { request, _, _ throws(LabsCampaignError) in
            let adapters = await orchestrator.adapterNames
            guard let baseline = LabsModelArenaBaseline.resolve(
                baselineID: request.baselineModelID,
                candidateModelID: request.candidateModelID,
                adapterNames: adapters
            ) else {
                throw .hostUnavailable("baseline_model_not_loaded")
            }
            let budget = Budget(limits: request.limits, positionCount: request.positionIDs.count, now: arenaNow)
            var outcomes: [LabsArenaPositionOutcome] = []
            outcomes.reserveCapacity(request.positionIDs.count)
            for (index, positionID) in request.positionIDs.enumerated() {
                try budget.check()
                let ctx = MoveStepContext(
                    positionID: positionID,
                    baseline: baseline,
                    candidateSide: index.isMultiple(of: 2) ? .first : .second,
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
        applyOpening(positionID: context.positionID, maxPlies: request.limits.maxPlies, session: &session)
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
            return try await queryModelMove(
                session: session, legal: legal, adapter: nil,
                illegalReason: "illegal_model_move", budget: context.budget, orchestrator: orchestrator
            )
        }
        switch context.baseline {
        case .heuristicSolver:
            return LabsSolverMovePicker.pickMove(session: session).map(TurnSelection.move) ?? .noLegalMove
        case .firstLegal:
            return legal.first.map(TurnSelection.move) ?? .noLegalMove
        case .selfPlay:
            return try await queryModelMove(
                session: session, legal: legal, adapter: nil,
                illegalReason: "illegal_baseline_move", budget: context.budget, orchestrator: orchestrator
            )
        case .adapter(let name):
            return try await queryModelMove(
                session: session, legal: legal, adapter: name,
                illegalReason: "illegal_baseline_move", budget: context.budget, orchestrator: orchestrator
            )
        }
    }

    private static func queryModelMove(
        session: LabsBoardSession,
        legal: [LabsBoardMove],
        adapter: String?,
        illegalReason: String,
        budget: Budget,
        orchestrator: any ModelOrchestrating
    ) async throws(LabsCampaignError) -> TurnSelection {
        let startedAt = budget.now()
        let promptRequest = LabsModelArenaPrompt.makeRequest(session: session, legalMoves: legal, adapter: adapter)
        let response: GenerationResponse
        do {
            response = try await orchestrator.generate(request: promptRequest, modelId: nil)
        } catch {
            try budget.check()
            if budget.isMoveTimedOut(startedAt: startedAt) { return .unresolved("move_time_limit") }
            return .unresolved("model_inference_error")
        }
        try budget.check()
        if budget.isMoveTimedOut(startedAt: startedAt) { return .unresolved("move_time_limit") }
        guard let parsed = LabsModelMoveParser.parseMove(from: response.generatedText, legalMoves: legal) else {
            return .unresolved(illegalReason)
        }
        return .move(parsed)
    }

    private static func applyOpening(positionID: String, maxPlies: Int, session: inout LabsBoardSession) {
        guard maxPlies > 1, !session.current.outcome.isTerminal else { return }
        let opening = session.legalMoves()
        guard !opening.isEmpty else { return }
        let pick = opening[Int(stableHash(positionID) % UInt64(opening.count))]
        _ = try? session.applyMove(pick, expectedRevision: session.revision)
    }

    private static func mapOutcome(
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

    private static func stableHash(_ value: String) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in value.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return hash
    }
}
