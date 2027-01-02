import BasaltEnvs
import Foundation

public enum UCIChessEngineFamily: String, Sendable, Codable, CaseIterable {
    case stockfish, lc0, maia, berserk, koivisto, ethereal, clover, weiss
    case fairyStockfish = "fairy-stockfish"
    case custom

    public var defaultBinaryNames: [String] {
        switch self {
        case .stockfish: ["stockfish"]
        case .lc0, .maia: ["lc0"]
        case .berserk: ["berserk"]
        case .koivisto: ["koivisto"]
        case .ethereal: ["ethereal"]
        case .clover: ["clover", "Clover"]
        case .weiss: ["weiss"]
        case .fairyStockfish: ["fairy-stockfish", "fairy_stockfish"]
        case .custom: []
        }
    }

    public func defaultArguments(weightsPath: String? = nil, backend: String? = nil) -> [String] {
        guard self == .lc0 || self == .maia else { return [] }
        var args = ["--backend=\(backend ?? "metal")"]
        if let weightsPath, !weightsPath.isEmpty { args.append("--weights=\(weightsPath)") }
        return args
    }
}

public struct UCIChessEngineDescriptor: Sendable, Codable, Equatable {
    public let family: UCIChessEngineFamily
    public let binaryName: String
    public let executablePath: String
    public let defaultArguments: [String]

    public init(family: UCIChessEngineFamily, binaryName: String, executablePath: String, defaultArguments: [String] = []) {
        self.family = family
        self.binaryName = binaryName
        self.executablePath = executablePath
        self.defaultArguments = defaultArguments
    }
}

public enum UCIChessEngineRegistry: Sendable {
    public static let defaultSearchDirectories: [String] = ["~/.basalt/engines", "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]

    public static func discover(
        searchDirectories: [String] = defaultSearchDirectories,
        policy: UCIChessSandboxPolicy = UCIChessSandboxPolicy()
    ) -> [UCIChessEngineDescriptor] {
        var found: [UCIChessEngineDescriptor] = []
        var seenResolvedPaths: Set<String> = []
        for family in UCIChessEngineFamily.allCases where family != .custom {
            for binName in family.defaultBinaryNames {
                for dir in searchDirectories {
                    let expandedDir = (dir as NSString).expandingTildeInPath
                    let candidate = URL(fileURLWithPath: expandedDir).appending(path: binName).path
                    guard let verified = try? policy.validateExecutable(at: candidate) else { continue }
                    guard seenResolvedPaths.insert(verified).inserted else { continue }
                    found.append(UCIChessEngineDescriptor(family: family, binaryName: binName, executablePath: verified, defaultArguments: family.defaultArguments()))
                }
            }
        }
        return found
    }
}

public enum UCITacticalRelabelBridge: Sendable {
    public static func toRelabelResult(
        _ best: UCIChessBestMove,
        position: Chess,
        temperatureCp: Double = 100.0
    ) -> TacticalRelabelResult {
        let temp = max(1.0, temperatureCp)
        var scoresByMove: [String: Double] = [:]
        for line in best.multiPVLines.values {
            guard let move = line.pv.first,
                  (try? position.action(uci: Substring(move))) != nil,
                  let sc = line.score
            else { continue }
            scoresByMove[move] = Double(sc.centipawnEquivalent())
        }
        let bestMove = best.bestMove ?? best.primaryInfo?.pv.first ?? ""
        let bestCp = Float(best.primaryInfo?.score?.centipawnEquivalent() ?? 0)
        let depth = best.primaryInfo?.depth ?? 0
        guard !scoresByMove.isEmpty else {
            let fallback: [String: Float] = bestMove.isEmpty ? [:] : [bestMove: 1.0]
            return TacticalRelabelResult(bestUCI: bestMove, scoreCentipawns: bestCp, softPolicy: fallback, completedDepth: depth)
        }
        let maxScore = scoresByMove.values.max() ?? 0
        var weights: [String: Double] = [:]
        var sum = 0.0
        for (move, sc) in scoresByMove {
            let w = exp((sc - maxScore) / temp)
            weights[move] = w
            sum += w
        }
        let norm = max(1e-12, sum)
        let policy = weights.mapValues { Float($0 / norm) }
        return TacticalRelabelResult(bestUCI: bestMove, scoreCentipawns: bestCp, softPolicy: policy, completedDepth: depth)
    }
}

public struct HybridNeuralUCIMoveSelector: LichessMoveSelector {
    private let primary: any LichessMoveSelector
    private let oracle: ExternalUCIChessEngine
    private let blunderGuardCp: Float?

    public init(
        primary: any LichessMoveSelector,
        oracle: ExternalUCIChessEngine,
        blunderGuardCp: Float? = 150.0
    ) {
        self.primary = primary
        self.oracle = oracle
        self.blunderGuardCp = blunderGuardCp
    }

    public func selectMove(for request: LichessMoveRequest) async throws -> LichessMoveChoice {
        let primaryChoice = try await primary.selectMove(for: request)
        guard let guardThreshold = blunderGuardCp else { return primaryChoice }
        let oracleChoice = try await oracle.selectMove(for: request)
        if oracleChoice.searchScoreCp - primaryChoice.searchScoreCp >= guardThreshold {
            return LichessMoveChoice(
                uci: oracleChoice.uci,
                elapsedMs: primaryChoice.elapsedMs + oracleChoice.elapsedMs,
                searchScoreCp: oracleChoice.searchScoreCp,
                depthBin: oracleChoice.depthBin,
                usedPreSearchOverride: true
            )
        }
        return primaryChoice
    }

    public func finishGame(gameId: String) async {
        await primary.finishGame(gameId: gameId)
        await oracle.finishGame(gameId: gameId)
    }
}

public struct ChessArenaMatchConfig: Sendable, Codable, Equatable {
    public var engineAName: String
    public var engineBName: String
    public var maxBoards: Int
    public var maxPlies: Int = 200
    public var sprt: SPRTConfig
    public var stopOnSPRTDecision: Bool = true
    public var isChess960: Bool
    public var timeControl: LichessTimeControlSpec = LichessTimeControlSpec(initialSeconds: 60, incrementSeconds: 0)

    public init(
        engineAName: String = "Basalt",
        engineBName: String = "Stockfish",
        maxBoards: Int = 2,
        sprt: SPRTConfig = SPRTConfig(),
        isChess960: Bool = false
    ) {
        self.engineAName = engineAName
        self.engineBName = engineBName
        self.maxBoards = max(1, min(10, maxBoards))
        self.sprt = sprt
        self.isChess960 = isChess960
    }
}

public struct ChessArenaOpeningSeed: Sendable, Codable, Equatable {
    public let id: String
    public let fen: String
    public let isChess960: Bool

    public init(id: String, fen: String, isChess960: Bool = false) {
        self.id = id
        self.fen = fen
        self.isChess960 = isChess960
    }

    public static func defaultOpenings(count: Int, isChess960: Bool = false, seed: UInt64 = 2026) -> [ChessArenaOpeningSeed] {
        let total = max(1, count)
        var rng = EnvRNG(seed: seed)
        var out: [ChessArenaOpeningSeed] = []
        out.reserveCapacity(total)
        for index in 0 ..< total {
            if isChess960 {
                let frcIdx = (index * 37 + Int(rng.next() % 960)) % 960
                let pos = (try? Chess(fischerRandomIndex: frcIdx)) ?? Chess()
                out.append(ChessArenaOpeningSeed(id: "frc_\(frcIdx)_\(index)", fen: pos.fen, isChess960: true))
            } else {
                var pos = Chess()
                let plies = (index % 3) * 2
                for _ in 0 ..< plies where pos.outcome == .ongoing {
                    guard let action = pos.legalMask.randomAction(using: &rng) else { break }
                    _ = try? pos.step(action)
                }
                out.append(ChessArenaOpeningSeed(id: "open_\(index)", fen: pos.fen, isChess960: false))
            }
        }
        return out
    }
}

public struct ChessArenaGameRecord: Sendable, Codable, Equatable {
    public let openingId: String
    public let pairIndex: Int
    public let aIsWhite: Bool
    public let whiteName: String
    public let blackName: String
    public let initialFEN: String
    public let movesUCI: [String]
    public let resultForA: MatchGameResult
    public let termination: String
    public let illegalMovesA: Int
    public let illegalMovesB: Int
    public let timeoutsA: Int
    public let timeoutsB: Int
    public let meanElapsedMsA: Double
    public let meanElapsedMsB: Double

    public var pgnResult: String {
        switch resultForA {
        case .win: aIsWhite ? "1-0" : "0-1"
        case .loss: aIsWhite ? "0-1" : "1-0"
        case .draw: "1/2-1/2"
        }
    }

    public func toPGN(event: String = "Basalt SPRT Arena") -> String {
        var lines = [
            "[Event \"\(event)\"]",
            "[Site \"Basalt Local\"]",
            "[Round \"\(pairIndex + 1)\"]",
            "[White \"\(whiteName)\"]",
            "[Black \"\(blackName)\"]",
            "[Result \"\(pgnResult)\"]",
            "[FEN \"\(initialFEN)\"]",
            "[SetUp \"1\"]",
            "[Termination \"\(termination)\"]",
            "",
        ]
        var body: [String] = []
        for (idx, uci) in movesUCI.enumerated() {
            if idx % 2 == 0 { body.append("\((idx / 2) + 1).") }
            body.append(uci)
        }
        body.append(pgnResult)
        lines.append(body.joined(separator: " "))
        return lines.joined(separator: "\n")
    }
}

public struct ChessArenaScoreboard: Sendable, Codable, Equatable {
    public private(set) var games: [ChessArenaGameRecord] = []
    public private(set) var pairs: [PairedGameOutcome] = []
    public private(set) var winsA: Int = 0
    public private(set) var draws: Int = 0
    public private(set) var lossesA: Int = 0
    public private(set) var pentanomial: [Int] = [0, 0, 0, 0, 0]
    public private(set) var illegalMovesA: Int = 0
    public private(set) var illegalMovesB: Int = 0
    public private(set) var timeoutsA: Int = 0
    public private(set) var timeoutsB: Int = 0

    public init() {}

    public var totalGames: Int { winsA + draws + lossesA }

    public var scoreRateA: Double {
        let total = max(1, totalGames)
        return (Double(winsA) + 0.5 * Double(draws)) / Double(total)
    }

    public mutating func recordPair(whiteGame: ChessArenaGameRecord, blackGame: ChessArenaGameRecord) {
        games.append(whiteGame)
        games.append(blackGame)
        applyResult(whiteGame)
        applyResult(blackGame)
        let pair = PairedGameOutcome(
            openingId: whiteGame.openingId,
            asWhite: whiteGame.resultForA,
            asBlack: blackGame.resultForA,
            illegalMoves: whiteGame.illegalMovesA + whiteGame.illegalMovesB + blackGame.illegalMovesA + blackGame.illegalMovesB,
            timeouts: whiteGame.timeoutsA + whiteGame.timeoutsB + blackGame.timeoutsA + blackGame.timeoutsB
        )
        pairs.append(pair)
        pentanomial[min(4, max(0, pair.pentanomialBucket))] += 1
    }

    public func evaluateSPRT(config: SPRTConfig) -> SPRTResult {
        if config.usePentanomial, !pairs.isEmpty {
            return SPRTCalculator.evaluatePentanomial(counts: pentanomial, config: config)
        }
        return SPRTCalculator.evaluateTrinomial(wins: winsA, draws: draws, losses: lossesA, config: config)
    }

    public func toPGN(event: String = "Basalt SPRT Arena") -> String {
        games.map { $0.toPGN(event: event) }.joined(separator: "\n\n")
    }

    public func toNDJSON() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        var rows: [String] = []
        rows.reserveCapacity(games.count)
        for game in games {
            let data = try encoder.encode(game)
            rows.append(String(decoding: data, as: UTF8.self))
        }
        return rows.joined(separator: "\n")
    }

    private mutating func applyResult(_ game: ChessArenaGameRecord) {
        switch game.resultForA {
        case .win: winsA += 1
        case .draw: draws += 1
        case .loss: lossesA += 1
        }
        illegalMovesA += game.illegalMovesA
        illegalMovesB += game.illegalMovesB
        timeoutsA += game.timeoutsA
        timeoutsB += game.timeoutsB
    }
}

public struct ChessArenaMatchReport: Sendable, Codable, Equatable {
    public let config: ChessArenaMatchConfig
    public let scoreboard: ChessArenaScoreboard
    public let sprt: SPRTResult
    public let stoppedEarly: Bool
}

public enum ChessSPRTArena: Sendable {
    public static func runMatch(
        engineA: any LichessMoveSelector,
        engineB: any LichessMoveSelector,
        openings: [ChessArenaOpeningSeed],
        config: ChessArenaMatchConfig = ChessArenaMatchConfig()
    ) async throws -> ChessArenaMatchReport {
        _ = try validatedTimeControlMilliseconds(config.timeControl)
        var scoreboard = ChessArenaScoreboard()
        var nextIndex = 0
        var stoppedEarly = false
        let maxInFlight = config.maxBoards
        try await withThrowingTaskGroup(of: (ChessArenaGameRecord, ChessArenaGameRecord).self) { group in
            while nextIndex < openings.count, nextIndex < maxInFlight {
                let idx = nextIndex
                let opening = openings[idx]
                group.addTask {
                    try await playPair(pairIndex: idx, opening: opening, engineA: engineA, engineB: engineB, config: config)
                }
                nextIndex += 1
            }
            while let pair = try await group.next() {
                scoreboard.recordPair(whiteGame: pair.0, blackGame: pair.1)
                let sprt = scoreboard.evaluateSPRT(config: config.sprt)
                if config.stopOnSPRTDecision, sprt.status != .continueRunning {
                    stoppedEarly = true
                    group.cancelAll()
                    break
                }
                if nextIndex < openings.count {
                    let idx = nextIndex
                    let opening = openings[idx]
                    group.addTask {
                        try await playPair(pairIndex: idx, opening: opening, engineA: engineA, engineB: engineB, config: config)
                    }
                    nextIndex += 1
                }
            }
        }
        let finalSPRT = scoreboard.evaluateSPRT(config: config.sprt)
        return ChessArenaMatchReport(config: config, scoreboard: scoreboard, sprt: finalSPRT, stoppedEarly: stoppedEarly)
    }

    private static func playPair(
        pairIndex: Int,
        opening: ChessArenaOpeningSeed,
        engineA: any LichessMoveSelector,
        engineB: any LichessMoveSelector,
        config: ChessArenaMatchConfig
    ) async throws -> (ChessArenaGameRecord, ChessArenaGameRecord) {
        let whiteGame = try await playGame(
            pairIndex: pairIndex, opening: opening, aIsWhite: true,
            engineA: engineA, engineB: engineB, config: config
        )
        let blackGame = try await playGame(
            pairIndex: pairIndex, opening: opening, aIsWhite: false,
            engineA: engineA, engineB: engineB, config: config
        )
        return (whiteGame, blackGame)
    }
}

private extension ChessSPRTArena {
    struct GameContext {
        let gameId: String
        let opening: ChessArenaOpeningSeed
        let pairIndex: Int
        let aIsWhite: Bool
        let config: ChessArenaMatchConfig
    }

    static func playGame(
        pairIndex: Int,
        opening: ChessArenaOpeningSeed,
        aIsWhite: Bool,
        engineA: any LichessMoveSelector,
        engineB: any LichessMoveSelector,
        config: ChessArenaMatchConfig
    ) async throws -> ChessArenaGameRecord {
        let gameId = "\(opening.id)_p\(pairIndex)_\(aIsWhite ? "w" : "b")"
        defer {
            await withTaskCancellationShield {
                await engineA.finishGame(gameId: gameId)
                await engineB.finishGame(gameId: gameId)
            }
        }
        let ctx = GameContext(gameId: gameId, opening: opening, pairIndex: pairIndex, aIsWhite: aIsWhite, config: config)
        var position = try Chess(fen: opening.fen, isChess960: opening.isChess960)
        var movesUCI: [String] = []
        var timings = MoveTimings()
        var ply = 0
        while position.outcome == .ongoing, ply < config.maxPlies {
            try Task.checkCancellation()
            let aToMove = position.whiteToMove == aIsWhite
            let selector = aToMove ? engineA : engineB
            let request = try makeRequest(gameId: gameId, position: position, movesUCI: movesUCI, aIsWhite: aIsWhite, config: config, ply: ply)
            switch await selectAndApplyMove(selector: selector, request: request, position: &position) {
            case .moved(let uci, let ms):
                movesUCI.append(uci)
                if aToMove { timings.a.append(ms) } else { timings.b.append(ms) }
                ply += 1
            case .forfeit(let reason, let isTimeout):
                return forfeitRecord(ctx: ctx, movesUCI: movesUCI, aFaulted: aToMove, reason: reason, isTimeout: isTimeout, timings: timings)
            }
        }
        return completedRecord(ctx: ctx, position: position, movesUCI: movesUCI, timings: timings)
    }

    enum MoveOutcome {
        case moved(String, Double)
        case forfeit(reason: String, isTimeout: Bool)
    }

    struct FaultCounts { let illA, illB, tmoA, tmoB: Int }
    struct MoveTimings { var a: [Double] = [], b: [Double] = [] }

    static func selectAndApplyMove(
        selector: any LichessMoveSelector,
        request: LichessMoveRequest,
        position: inout Chess
    ) async -> MoveOutcome {
        do {
            let choice = try await selector.selectMove(for: request)
            let action = try position.action(uci: Substring(choice.uci))
            let canonical = position.uci(forAction: action) ?? choice.uci
            _ = try position.step(action)
            return .moved(canonical, choice.elapsedMs)
        } catch let err as UCIChessError {
            if case .timeout = err { return .forfeit(reason: "timeout", isTimeout: true) }
            return .forfeit(reason: "illegal_move", isTimeout: false)
        } catch {
            return .forfeit(reason: "illegal_move", isTimeout: false)
        }
    }
}

extension ChessSPRTArena {
    static func validatedTimeControlMilliseconds(
        _ timeControl: LichessTimeControlSpec
    ) throws -> (initialMs: Int, incrementMs: Int) {
        guard timeControl.initialSeconds >= 0, timeControl.incrementSeconds >= 0 else {
            throw UCIChessError.protocolViolation("Negative time control: \(timeControl.label)")
        }
        let (rawInitMs, initOverflow) = timeControl.initialSeconds.multipliedReportingOverflow(by: 1_000)
        let (rawIncMs, incOverflow) = timeControl.incrementSeconds.multipliedReportingOverflow(by: 1_000)
        guard !initOverflow, !incOverflow else {
            throw UCIChessError.protocolViolation("Time control overflows milliseconds: \(timeControl.label)")
        }
        return (max(100, rawInitMs), rawIncMs)
    }

    static func makeRequest(
        gameId: String,
        position: Chess,
        movesUCI: [String],
        aIsWhite: Bool,
        config: ChessArenaMatchConfig,
        ply: Int
    ) throws -> LichessMoveRequest {
        let (initMs, incMs) = try validatedTimeControlMilliseconds(config.timeControl)
        let state = LichessGameStatePayload(
            moves: movesUCI.joined(separator: " "),
            wtime: initMs,
            btime: initMs,
            winc: incMs,
            binc: incMs,
            status: "started"
        )
        let clock = LichessGameClock(initial: initMs, increment: incMs)
        var req = LichessMoveRequest(
            gameId: gameId,
            position: position,
            state: state,
            clockConfig: clock,
            botIsWhite: aIsWhite,
            ply: ply
        )
        req.activeGameCount = config.maxBoards
        req.positionHistoryHashes = [position.zobristHash]
        return req
    }
}

private extension ChessSPRTArena {

    static func forfeitRecord(
        ctx: GameContext,
        movesUCI: [String],
        aFaulted: Bool,
        reason: String,
        isTimeout: Bool,
        timings: MoveTimings
    ) -> ChessArenaGameRecord {
        let fault = FaultCounts(
            illA: (aFaulted && !isTimeout) ? 1 : 0,
            illB: (!aFaulted && !isTimeout) ? 1 : 0,
            tmoA: (aFaulted && isTimeout) ? 1 : 0,
            tmoB: (!aFaulted && isTimeout) ? 1 : 0
        )
        return buildRecord(ctx: ctx, movesUCI: movesUCI, result: aFaulted ? .loss : .win, termination: reason, fault: fault, timings: timings)
    }

    static func completedRecord(
        ctx: GameContext,
        position: Chess,
        movesUCI: [String],
        timings: MoveTimings
    ) -> ChessArenaGameRecord {
        let outcome: (result: MatchGameResult, reason: String)
        switch position.outcome {
        case .sideToMoveLost:
            outcome = ((!position.whiteToMove == ctx.aIsWhite) ? .win : .loss, "checkmate")
        case .draw:
            outcome = (.draw, "draw")
        case .solved:
            outcome = ((position.whiteToMove == ctx.aIsWhite) ? .win : .loss, "solved")
        case .ongoing:
            outcome = (.draw, "max_plies")
        }
        return buildRecord(ctx: ctx, movesUCI: movesUCI, result: outcome.result, termination: outcome.reason, fault: FaultCounts(illA: 0, illB: 0, tmoA: 0, tmoB: 0), timings: timings)
    }

    static func buildRecord(
        ctx: GameContext,
        movesUCI: [String],
        result: MatchGameResult,
        termination: String,
        fault: FaultCounts,
        timings: MoveTimings
    ) -> ChessArenaGameRecord {
        ChessArenaGameRecord(
            openingId: ctx.opening.id,
            pairIndex: ctx.pairIndex,
            aIsWhite: ctx.aIsWhite,
            whiteName: ctx.aIsWhite ? ctx.config.engineAName : ctx.config.engineBName,
            blackName: ctx.aIsWhite ? ctx.config.engineBName : ctx.config.engineAName,
            initialFEN: ctx.opening.fen,
            movesUCI: movesUCI,
            resultForA: result,
            termination: termination,
            illegalMovesA: fault.illA,
            illegalMovesB: fault.illB,
            timeoutsA: fault.tmoA,
            timeoutsB: fault.tmoB,
            meanElapsedMsA: mean(timings.a),
            meanElapsedMsB: mean(timings.b)
        )
    }

    static func mean(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        return values.reduce(0, +) / Double(values.count)
    }
}
