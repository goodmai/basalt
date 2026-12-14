#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif
import Foundation

public struct PlayStrategyMatchSessionConfig: Sendable, Equatable {
    public var filter: PlayStrategyChallengeFilterConfig
    public var challengeBot: String?
    public var maxGames: Int?
    public var ratedChallenges: Bool
    public var outgoingTimeControl: PlayStrategyTimeControlSpec = PlayStrategyTimeControlSpec(initialSeconds: 180, incrementSeconds: 2)
    public var outgoingVariant: PlayStrategyVariantKey = .international
    public var outgoingChallengeTimeout: Duration = .seconds(45)
    public var scorecardPath: String?
    public var baseURLString: String = "https://playstrategy.org"

    public init(
        filter: PlayStrategyChallengeFilterConfig = PlayStrategyChallengeFilterConfig(),
        challengeBot: String? = nil,
        maxGames: Int? = nil,
        ratedChallenges: Bool = false,
        scorecardPath: String? = ".basalt/playstrategy-games.jsonl"
    ) {
        self.filter = filter
        self.challengeBot = challengeBot
        self.maxGames = maxGames
        self.ratedChallenges = ratedChallenges
        self.scorecardPath = scorecardPath
    }
}

public struct PlayStrategySessionReport: Sendable, Equatable {
    public let account: PlayStrategyAccountProfile
    public let games: [PlayStrategyScorecardEntry]
    public let acceptedChallenges: Int
    public let declinedChallenges: Int

    public init(
        account: PlayStrategyAccountProfile,
        games: [PlayStrategyScorecardEntry],
        acceptedChallenges: Int,
        declinedChallenges: Int
    ) {
        self.account = account
        self.games = games
        self.acceptedChallenges = acceptedChallenges
        self.declinedChallenges = declinedChallenges
    }
}

private struct PlayStrategyOutgoingState {
    let isOutgoingMode: Bool
    var queue: [String] = []
    var pendingChallenges: [String: String] = [:]
    var dispatchInFlight: Bool = false
    var challengesCreated: Int = 0
    var lastChallengeError: (any Error)?

    func canDispatchMore(active: Int, completed: Int, maxConcurrent: Int, targetGames: Int?) -> Bool {
        guard isOutgoingMode, !dispatchInFlight, !queue.isEmpty else { return false }
        let inFlight = active + pendingChallenges.count
        guard inFlight < max(1, maxConcurrent) else { return false }
        return targetGames.map { completed + inFlight < $0 } ?? true
    }

    func shouldFinishSession(activeGameCount: Int) -> Bool {
        isOutgoingMode && activeGameCount == 0 && !dispatchInFlight && pendingChallenges.isEmpty && queue.isEmpty
    }

    mutating func resolvePendingForGameStart(gameId: String) -> String? {
        if pendingChallenges.removeValue(forKey: gameId) != nil { return gameId }
        if gameId.count > 8 {
            let prefix = String(gameId.prefix(8))
            if pendingChallenges.removeValue(forKey: prefix) != nil { return prefix }
        }
        return nil
    }

    static func isSkippableChallengeError(_ error: any Error) -> Bool {
        guard let botError = error as? PlayStrategyBotError else { return false }
        switch botError {
        case .rateLimited: return true
        case .httpStatus(let code, _): return code == 400 || code == 404 || code == 429
        case .token, .invalidBaseURL, .notABotAccount, .malformedNDJSON,
             .invalidNotation, .invalidPosition, .illegalMove, .unsupportedVariant, .transportFailure:
            return false
        }
    }
}

public actor PlayStrategyBotRunner {
    private enum Signal: Sendable {
        case event(PlayStrategyStreamEvent)
        case eventStreamEnded(String?)
        case gameFinished(gameId: String, entry: PlayStrategyScorecardEntry?, error: String?)
        case outgoingChallengeTimedOut(challengeId: String, targetBot: String)
        case outgoingChallengeAttempted(target: String, createdId: String?, error: (any Error)?)
    }

    private struct SessionState {
        let account: PlayStrategyAccountProfile
        var outgoing: PlayStrategyOutgoingState
        var activeGames: Set<String> = []
        var completedGames: [PlayStrategyScorecardEntry] = []
        var timeoutTasks: [String: Task<Void, Never>] = [:]
        var acceptedCount: Int = 0
        var declinedCount: Int = 0
        var eventStreamEnded: Bool = false
        let targetGames: Int?
    }

    private let client: PlayStrategyBotClient
    private let moveSelector: any PlayStrategyMoveSelector
    private let config: PlayStrategyMatchSessionConfig
    private let tokenForRedaction: String
    private let sleep: @Sendable (Duration) async throws -> Void
    private let logHandler: @Sendable (String) -> Void
    private var liveActiveGameCount: Int = 0

    public init(
        client: PlayStrategyBotClient,
        moveSelector: any PlayStrategyMoveSelector,
        config: PlayStrategyMatchSessionConfig,
        tokenForRedaction: String = "",
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        logHandler: @escaping @Sendable (String) -> Void = { print($0); fflush(stdout) }
    ) {
        self.client = client
        self.moveSelector = moveSelector
        self.config = config
        self.tokenForRedaction = tokenForRedaction
        self.sleep = sleep
        self.logHandler = logHandler
    }

    public func runSession() async throws -> PlayStrategySessionReport {
        let account = try await client.verifyBotAccount()
        log("PlayStrategy BOT verified: @\(account.username) (title=\(account.title ?? "none"))")
        let outgoing = buildInitialOutgoingState()
        var session = SessionState(account: account, outgoing: outgoing, targetGames: resolvedTargetGames())
        liveActiveGameCount = 0
        defer {
            liveActiveGameCount = 0
            cancelAllTimeouts(&session.timeoutTasks)
        }
        let (signals, continuation) = AsyncStream<Signal>.makeStream()
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask { await self.pumpEvents(into: continuation) }
            scheduleNextOutgoingChallenge(session: &session, group: &group, continuation: continuation)
            for await signal in signals {
                try await processSignal(signal, session: &session, group: &group, continuation: continuation)
            }
            group.cancelAll()
        }
        if session.outgoing.isOutgoingMode && session.outgoing.challengesCreated == 0 && session.completedGames.isEmpty {
            throw session.outgoing.lastChallengeError
                ?? PlayStrategyBotError.transportFailure("No outgoing PlayStrategy challenge created")
        }
        return PlayStrategySessionReport(
            account: account,
            games: session.completedGames,
            acceptedChallenges: session.acceptedCount,
            declinedChallenges: session.declinedCount
        )
    }

    public nonisolated func playSingleGame(
        gameId: String,
        selfUsername: String
    ) async throws -> PlayStrategyScorecardEntry? {
        defer {
            await withTaskCancellationShield {
                await moveSelector.finishGame(gameId: gameId)
            }
        }
        var gameFull: PlayStrategyGameFullPayload?
        var latestState: PlayStrategyGameStatePayload?
        var lastHandledCount = -1
        var submittedUntilCount = 0
        var moveTimesMs: [Double] = []

        for try await event in await client.streamGame(gameId: gameId) {
            switch event {
            case .gameFull(let full):
                gameFull = full
                latestState = full.state
                if let ms = try await maybePlayTurn(
                    full: full, state: full.state, selfUsername: selfUsername,
                    lastHandledCount: &lastHandledCount, submittedUntilCount: &submittedUntilCount
                ) {
                    moveTimesMs.append(ms)
                }
            case .gameState(let state):
                latestState = state
                if let full = gameFull, let ms = try await maybePlayTurn(
                    full: full, state: state, selfUsername: selfUsername,
                    lastHandledCount: &lastHandledCount, submittedUntilCount: &submittedUntilCount
                ) {
                    moveTimesMs.append(ms)
                }
            case .chatLine, .opponentGone, .unknown:
                break
            }
        }
        guard let full = gameFull, let finalState = latestState else { return nil }
        return buildScorecardEntry(full: full, state: finalState, selfUsername: selfUsername, moveTimesMs: moveTimesMs)
    }

    private func currentActiveGameCount() -> Int {
        max(1, liveActiveGameCount)
    }
}

extension PlayStrategyBotRunner {
    private func processSignal(
        _ signal: Signal,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) async throws {
        switch signal {
        case .event(let ev):
            try await handleStreamEvent(ev, session: &session, group: &group, continuation: continuation)
        case .eventStreamEnded(let errMsg):
            session.eventStreamEnded = true
            if let errMsg { log("Event stream ended: \(errMsg)") }
            if session.activeGames.isEmpty && !session.outgoing.dispatchInFlight && session.outgoing.queue.isEmpty && session.outgoing.pendingChallenges.isEmpty {
                continuation.finish()
            }
        case .outgoingChallengeTimedOut(let challengeId, let targetBot):
            try await handleOutgoingChallengeTimedOut(
                id: challengeId, targetBot: targetBot, session: &session, group: &group, continuation: continuation
            )
        case .outgoingChallengeAttempted(let target, let createdId, let err):
            try handleOutgoingChallengeAttempted(
                target: target, createdId: createdId, error: err, session: &session, group: &group, continuation: continuation
            )
        case .gameFinished(let gameId, let entry, let errMsg):
            handleGameFinished(
                gameId: gameId, entry: entry, errMsg: errMsg,
                session: &session, group: &group, continuation: continuation
            )
        }
    }

    private func handleGameFinished(
        gameId: String,
        entry: PlayStrategyScorecardEntry?,
        errMsg: String?,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) {
        session.activeGames.remove(gameId)
        liveActiveGameCount = session.activeGames.count
        if let errMsg { log("Game \(gameId) error: \(errMsg)") }
        if let entry {
            session.completedGames.append(entry)
            recordScorecard(entry)
        }
        let exhaustedStream = session.eventStreamEnded && session.activeGames.isEmpty
            && !session.outgoing.dispatchInFlight && session.outgoing.queue.isEmpty
        if let targetGames = session.targetGames, session.completedGames.count >= targetGames {
            continuation.finish()
        } else if exhaustedStream {
            continuation.finish()
        } else {
            advanceOutgoingOrFinish(session: &session, group: &group, continuation: continuation)
        }
    }

    private func pumpEvents(into continuation: AsyncStream<Signal>.Continuation) async {
        do {
            for try await event in await client.streamEvents() {
                if Task.isCancelled { break }
                continuation.yield(.event(event))
            }
            continuation.yield(.eventStreamEnded(nil))
        } catch is CancellationError {
            continuation.yield(.eventStreamEnded(nil))
        } catch {
            continuation.yield(.eventStreamEnded(PlayStrategySecretRedactor.redact("\(error)", token: tokenForRedaction)))
        }
    }

    private func handleStreamEvent(
        _ event: PlayStrategyStreamEvent,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) async throws {
        switch event {
        case .challenge(let ch):
            if ch.challenger.id.lowercased() == session.account.id.lowercased() { return }
            let decision = PlayStrategyChallengePolicy.evaluate(
                challenge: ch,
                activeGameCount: session.activeGames.count + session.outgoing.pendingChallenges.count,
                selfUsername: session.account.username,
                config: config.filter
            )
            switch decision {
            case .accept:
                try await client.acceptChallenge(id: ch.id)
                session.acceptedCount += 1
                log("Accepted challenge \(ch.id) from @\(ch.challenger.name) (\(ch.variant.key))")
            case .decline(let reason):
                try await client.declineChallenge(id: ch.id, reason: reason)
                session.declinedCount += 1
                log("Declined challenge \(ch.id) from @\(ch.challenger.name) (reason=\(reason))")
            }
        case .challengeCanceled(let ch):
            handleOutgoingChallengeEnded(
                id: ch.id, reason: "canceled", session: &session, group: &group, continuation: continuation
            )
        case .challengeDeclined(let ch):
            handleOutgoingChallengeEnded(
                id: ch.id, reason: "declined", session: &session, group: &group, continuation: continuation
            )
        case .gameStart(let game):
            launchGameTask(game: game, session: &session, group: &group, continuation: continuation)
        case .gameFinish, .unknown:
            break
        }
    }

    private func launchGameTask(
        game: PlayStrategyGameSummary,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) {
        let gameId = game.resolvedGameId
        guard !gameId.isEmpty, !session.activeGames.contains(gameId) else { return }
        if let matchedId = session.outgoing.resolvePendingForGameStart(gameId: gameId) {
            session.timeoutTasks.removeValue(forKey: matchedId)?.cancel()
        }
        session.activeGames.insert(gameId)
        liveActiveGameCount = session.activeGames.count
        log("Starting PlayStrategy game \(config.baseURLString)/\(gameId)")
        let username = session.account.username
        group.addTask {
            do {
                let entry = try await self.playSingleGame(gameId: gameId, selfUsername: username)
                continuation.yield(.gameFinished(gameId: gameId, entry: entry, error: nil))
            } catch {
                let safeErr = PlayStrategySecretRedactor.redact("\(error)", token: self.tokenForRedaction)
                continuation.yield(.gameFinished(gameId: gameId, entry: nil, error: safeErr))
            }
        }
    }
}

extension PlayStrategyBotRunner {
    private func resolvedChallengeBots() -> [String] {
        (config.challengeBot ?? "")
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    private func resolvedTargetGames() -> Int? {
        if let maxGames = config.maxGames { return max(1, maxGames) }
        let targets = resolvedChallengeBots()
        return targets.isEmpty ? nil : targets.count
    }

    private func buildInitialOutgoingState() -> PlayStrategyOutgoingState {
        let targets = resolvedChallengeBots()
        guard !targets.isEmpty else {
            return PlayStrategyOutgoingState(isOutgoingMode: false)
        }
        return PlayStrategyOutgoingState(isOutgoingMode: true, queue: targets)
    }

    private func scheduleNextOutgoingChallenge(
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) {
        guard session.outgoing.canDispatchMore(
            active: session.activeGames.count,
            completed: session.completedGames.count,
            maxConcurrent: config.filter.maxConcurrentGames,
            targetGames: session.targetGames
        ) else { return }
        let target = session.outgoing.queue.removeFirst()
        session.outgoing.dispatchInFlight = true
        let req = PlayStrategyChallengeCreateRequest(
            rated: config.ratedChallenges,
            clockLimitSeconds: config.outgoingTimeControl.initialSeconds,
            clockIncrementSeconds: config.outgoingTimeControl.incrementSeconds,
            variant: config.outgoingVariant
        )
        let client = self.client
        group.addTask {
            do {
                let created = try await client.createChallenge(username: target, options: req)
                continuation.yield(.outgoingChallengeAttempted(target: target, createdId: created.id, error: nil))
            } catch {
                continuation.yield(.outgoingChallengeAttempted(target: target, createdId: nil, error: error))
            }
        }
    }

    private func handleOutgoingChallengeAttempted(
        target: String,
        createdId: String?,
        error: (any Error)?,
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) throws {
        session.outgoing.dispatchInFlight = false
        if let createdId {
            session.outgoing.pendingChallenges[createdId] = target
            session.outgoing.challengesCreated += 1
            log("Challenged @\(target) (id=\(createdId), \(config.outgoingVariant.apiVariantKey) \(config.outgoingTimeControl.label))")
            scheduleChallengeTimeout(id: createdId, targetBot: target, session: &session, continuation: continuation)
        } else if let error {
            guard PlayStrategyOutgoingState.isSkippableChallengeError(error) else { throw error }
            session.outgoing.lastChallengeError = error
            log("Skipping @\(target): \(PlayStrategySecretRedactor.redact("\(error)", token: tokenForRedaction))")
        }
        advanceOutgoingOrFinish(session: &session, group: &group, continuation: continuation)
    }

    private func handleOutgoingChallengeEnded(
        id: String, reason: String, session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>, continuation: AsyncStream<Signal>.Continuation
    ) {
        guard let targetBot = session.outgoing.pendingChallenges.removeValue(forKey: id) else { return }
        session.timeoutTasks.removeValue(forKey: id)?.cancel()
        log("Outgoing challenge \(id) to @\(targetBot) was \(reason)")
        advanceOutgoingOrFinish(session: &session, group: &group, continuation: continuation)
    }

    private func handleOutgoingChallengeTimedOut(
        id: String, targetBot: String, session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>, continuation: AsyncStream<Signal>.Continuation
    ) async throws {
        guard session.outgoing.pendingChallenges.removeValue(forKey: id) != nil else { return }
        session.timeoutTasks.removeValue(forKey: id)?.cancel()
        log("Outgoing challenge \(id) to @\(targetBot) timed out")
        await cancelChallengeBestEffort(id: id, targetBot: targetBot)
        guard !Task.isCancelled else { continuation.finish(); return }
        advanceOutgoingOrFinish(session: &session, group: &group, continuation: continuation)
    }

    private func advanceOutgoingOrFinish(
        session: inout SessionState,
        group: inout ThrowingTaskGroup<Void, Error>,
        continuation: AsyncStream<Signal>.Continuation
    ) {
        scheduleNextOutgoingChallenge(session: &session, group: &group, continuation: continuation)
        if session.outgoing.shouldFinishSession(activeGameCount: session.activeGames.count) {
            continuation.finish()
        }
    }

    private func cancelChallengeBestEffort(id: String, targetBot: String) async {
        do {
            try await client.cancelChallenge(id: id)
        } catch is CancellationError {
            return
        } catch {
            log("Cancel challenge \(id) to @\(targetBot) failed: \(PlayStrategySecretRedactor.redact("\(error)", token: tokenForRedaction))")
        }
    }

    private func scheduleChallengeTimeout(
        id: String, targetBot: String, session: inout SessionState, continuation: AsyncStream<Signal>.Continuation
    ) {
        let timeout = config.outgoingChallengeTimeout
        guard timeout > .zero else {
            continuation.yield(.outgoingChallengeTimedOut(challengeId: id, targetBot: targetBot))
            return
        }
        let sleeper = self.sleep
        session.timeoutTasks[id]?.cancel()
        session.timeoutTasks[id] = Task {
            do { try await sleeper(timeout) } catch { return }
            if !Task.isCancelled {
                continuation.yield(.outgoingChallengeTimedOut(challengeId: id, targetBot: targetBot))
            }
        }
    }

    private func cancelAllTimeouts(_ timeoutTasks: inout [String: Task<Void, Never>]) {
        for task in timeoutTasks.values { task.cancel() }
        timeoutTasks.removeAll()
    }
}

extension PlayStrategyBotRunner {
    private nonisolated func maybePlayTurn(
        full: PlayStrategyGameFullPayload,
        state: PlayStrategyGameStatePayload,
        selfUsername: String,
        lastHandledCount: inout Int,
        submittedUntilCount: inout Int
    ) async throws -> Double? {
        guard state.isOngoing else { return nil }
        guard let variant = full.variant.variantKey else {
            throw PlayStrategyBotError.unsupportedVariant(full.variant.key)
        }
        let moveCount = state.atomicMoveCount
        guard moveCount != lastHandledCount, moveCount >= submittedUntilCount else { return nil }
        let botIsWhite = isWhitePlayer(full: full, selfUsername: selfUsername)
        let activeCount = await currentActiveGameCount()
        var request = PlayStrategyMoveRequest(
            gameId: full.id,
            variant: variant,
            initialFen: full.resolvedInitialFen,
            state: state,
            clockConfig: full.clock,
            botIsWhite: botIsWhite
        )
        request.activeGameCount = max(1, activeCount)
        guard let plan = try await moveSelector.selectMoves(for: request), !plan.wireMoves.isEmpty else {
            lastHandledCount = moveCount
            return nil
        }
        lastHandledCount = moveCount
        submittedUntilCount = moveCount + plan.wireMoves.count
        for wireMove in plan.wireMoves {
            try await client.submitMove(gameId: full.id, move: wireMove)
        }
        log("Game \(full.id) variant=\(variant.rawValue) moves=\(plan.wireMoves.joined(separator: ",")) (\(String(format: "%.1f", plan.elapsedMs))ms)")
        return plan.elapsedMs
    }

    private nonisolated func isWhitePlayer(full: PlayStrategyGameFullPayload, selfUsername: String) -> Bool {
        let lower = selfUsername.lowercased()
        return full.white.id?.lowercased() == lower || full.white.name?.lowercased() == lower
    }

    private nonisolated func buildScorecardEntry(
        full: PlayStrategyGameFullPayload,
        state: PlayStrategyGameStatePayload,
        selfUsername: String,
        moveTimesMs: [Double]
    ) -> PlayStrategyScorecardEntry {
        let botIsWhite = isWhitePlayer(full: full, selfUsername: selfUsername)
        let opponent = botIsWhite ? full.black : full.white
        let result: String
        if state.status == "aborted" || state.status == "noStart" {
            result = "aborted"
        } else if let winner = state.winner {
            let whiteWon = winner.lowercased() == "white" || winner.lowercased() == "p1"
            result = (whiteWon == botIsWhite) ? "win" : "loss"
        } else {
            result = "draw"
        }
        var entry = PlayStrategyScorecardEntry(
            gameId: full.id,
            variant: full.variant.key,
            botColor: botIsWhite ? "white" : "black",
            opponent: opponent.name ?? opponent.id ?? "unknown",
            result: result,
            status: state.status
        )
        entry.url = "\(config.baseURLString)/\(full.id)"
        entry.rated = full.rated ?? false
        entry.opponentIsBot = opponent.isBot
        entry.plies = state.moveList.count
        entry.avgMoveMs = moveTimesMs.isEmpty ? 0 : moveTimesMs.reduce(0, +) / Double(moveTimesMs.count)
        entry.maxMoveMs = moveTimesMs.max() ?? 0
        return entry
    }

    private func recordScorecard(_ entry: PlayStrategyScorecardEntry) {
        guard let path = config.scorecardPath, !path.isEmpty else { return }
        do {
            try PlayStrategyScorecardWriter.append(entry: entry, to: path, redactToken: tokenForRedaction)
            log("Scorecard recorded: \(entry.url) result=\(entry.result) status=\(entry.status)")
        } catch {
            log("Scorecard write warning: \(PlayStrategySecretRedactor.redact("\(error)", token: tokenForRedaction))")
        }
    }

    private nonisolated func log(_ message: String) {
        logHandler(PlayStrategySecretRedactor.redact(message, token: tokenForRedaction))
    }
}
