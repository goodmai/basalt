import BasaltEnvs
import Foundation

public struct PlayStrategyUCIReply: Sendable, Equatable {
    public let lines: [String]
    public let shouldQuit: Bool

    public init(lines: [String] = [], shouldQuit: Bool = false) {
        self.lines = lines
        self.shouldQuit = shouldQuit
    }
}

public struct PlayStrategyUCIGoParams: Sendable, Equatable {
    public var wtimeMs: Int?
    public var btimeMs: Int?
    public var movetimeMs: Int?
    public var depth: Int?

    public init(wtimeMs: Int? = nil, btimeMs: Int? = nil, movetimeMs: Int? = nil, depth: Int? = nil) {
        self.wtimeMs = wtimeMs
        self.btimeMs = btimeMs
        self.movetimeMs = movetimeMs
        self.depth = depth
    }

    public static func parse(tokens: [Substring]) -> PlayStrategyUCIGoParams {
        var params = PlayStrategyUCIGoParams()
        var idx = 0
        while idx + 1 < tokens.count {
            let key = tokens[idx].lowercased()
            if let val = Int(tokens[idx + 1]) {
                switch key {
                case "wtime": params.wtimeMs = max(0, val); idx += 2; continue
                case "btime": params.btimeMs = max(0, val); idx += 2; continue
                case "movetime": params.movetimeMs = max(1, val); idx += 2; continue
                case "depth": params.depth = max(1, val); idx += 2; continue
                default: break
                }
            }
            idx += 1
        }
        return params
    }
}

public struct PlayStrategyUCIBridge: Sendable {
    public static let supportedUCIVariants: [String] = [
        "international", "english", "russian", "brazilian", "backgammon", "nackgammon",
    ]

    public private(set) var variant: PlayStrategyVariantKey
    public private(set) var initialFen: String = "startpos"
    public private(set) var moves: [String] = []
    public var options: PlayStrategySolverOptions
    private var draughtsTable = DraughtsTranspositionTable()
    private var backgammonTable = BackgammonTranspositionTable()

    public init(
        variant: PlayStrategyVariantKey = .international,
        options: PlayStrategySolverOptions = PlayStrategySolverOptions()
    ) {
        self.variant = variant
        self.options = options
    }

    public mutating func handleLine(_ rawLine: String) -> PlayStrategyUCIReply {
        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return PlayStrategyUCIReply() }
        let tokens = trimmed.split(whereSeparator: \.isWhitespace)
        guard let cmd = tokens.first?.lowercased() else { return PlayStrategyUCIReply() }
        switch cmd {
        case "uci":
            return uciIdentifyReply()
        case "isready":
            return PlayStrategyUCIReply(lines: ["readyok"])
        case "setoption":
            handleSetOption(tokens: Array(tokens.dropFirst()))
            return PlayStrategyUCIReply()
        case "ucinewgame":
            resetPosition()
            return PlayStrategyUCIReply()
        case "position":
            handlePosition(tokens: Array(tokens.dropFirst()))
            return PlayStrategyUCIReply()
        case "go":
            return handleGo(params: PlayStrategyUCIGoParams.parse(tokens: Array(tokens.dropFirst())))
        case "quit", "stop":
            return PlayStrategyUCIReply(shouldQuit: cmd == "quit")
        default:
            return PlayStrategyUCIReply()
        }
    }

    public mutating func runStdio(
        readLineHandler: () -> String? = { Swift.readLine() },
        writeLineHandler: (String) -> Void = {
            print($0)
            fflush(stdout)
        }
    ) {
        while let line = readLineHandler() {
            let reply = handleLine(line)
            for outLine in reply.lines {
                writeLineHandler(outLine)
            }
            if reply.shouldQuit { break }
        }
    }

    private func uciIdentifyReply() -> PlayStrategyUCIReply {
        let vars = Self.supportedUCIVariants.map { "var \($0)" }.joined(separator: " ")
        return PlayStrategyUCIReply(lines: [
            "id name Basalt PlayStrategy Solver",
            "id author goodmai",
            "option name UCI_Variant type combo default international \(vars)",
            "uciok",
        ])
    }

    private mutating func resetPosition() {
        initialFen = "startpos"
        moves = []
        draughtsTable = DraughtsTranspositionTable()
        backgammonTable = BackgammonTranspositionTable()
    }

    private mutating func handleSetOption(tokens: [Substring]) {
        guard let nameIdx = tokens.firstIndex(where: { $0.lowercased() == "name" }),
              let valueIdx = tokens.firstIndex(where: { $0.lowercased() == "value" }),
              nameIdx + 1 < valueIdx,
              valueIdx + 1 < tokens.count
        else { return }
        let optionName = tokens[(nameIdx + 1) ..< valueIdx].map { String($0) }.joined(separator: " ").lowercased()
        let optionValue = tokens[(valueIdx + 1)...].map { String($0) }.joined(separator: " ")
        if optionName == "uci_variant", let parsed = PlayStrategyVariantKey.parse(optionValue) {
            variant = parsed
            resetPosition()
        }
    }

    private mutating func handlePosition(tokens: [Substring]) {
        guard let first = tokens.first?.lowercased() else { return }
        let movesIdx = tokens.firstIndex { $0.lowercased() == "moves" }
        if first == "startpos" {
            initialFen = "startpos"
        } else if first == "fen" {
            let fenEnd = movesIdx ?? tokens.count
            if fenEnd > 1 {
                initialFen = tokens[1 ..< fenEnd].map(String.init).joined(separator: " ")
            } else {
                initialFen = "startpos"
            }
        }
        if let movesIdx, movesIdx + 1 < tokens.count {
            moves = tokens[(movesIdx + 1)...].map(String.init)
        } else {
            moves = []
        }
    }

    private mutating func handleGo(params: PlayStrategyUCIGoParams) -> PlayStrategyUCIReply {
        do {
            let best: String
            switch variant.canonical {
            case .international:
                best = try computeDraughts100BestMove(params: params)
            case .english:
                best = try computeCheckersBestMove(params: params)
            case .backgammon, .nackgammon:
                best = try computeBackgammonBestMove()
            default:
                return PlayStrategyUCIReply(lines: ["info string unsupported variant \(variant.rawValue)", "bestmove (none)"])
            }
            return PlayStrategyUCIReply(lines: ["bestmove \(best)"])
        } catch {
            return PlayStrategyUCIReply(lines: ["info string error \(error)", "bestmove (none)"])
        }
    }
}

extension PlayStrategyUCIBridge {
    private mutating func computeDraughts100BestMove(params: PlayStrategyUCIGoParams) throws -> String {
        let (position, hashes) = try PlayStrategyDraughtsCodec.reconstructDraughts100(
            initialFen: initialFen, moves: moves
        )
        guard position.outcome == .ongoing else { return "(none)" }
        let cfg = searchConfig(params: params, whiteToMove: position.firstPlayerToMove)
        var cursor = position
        var actions: [Int] = []
        for _ in 0 ..< 24 {
            let res = DraughtsDeepSearch.search(
                cursor, config: cfg, historyHashes: hashes, table: &draughtsTable, nnue: options.draughtsNNUE
            )
            guard let act = res.bestAction else { break }
            actions.append(act)
            let step = try cursor.step(act)
            if step.sideToMoveChanged { break }
        }
        guard !actions.isEmpty else { return "(none)" }
        return try PlayStrategyDraughtsCodec.encodeTurn(from: position, actions: actions).uci
    }

    private mutating func computeCheckersBestMove(params: PlayStrategyUCIGoParams) throws -> String {
        let (position, hashes) = try PlayStrategyDraughtsCodec.reconstructCheckers(
            initialFen: initialFen, moves: moves, blackMovesFirst: true
        )
        guard position.outcome == .ongoing else { return "(none)" }
        let cfg = searchConfig(params: params, whiteToMove: position.firstPlayerToMove)
        var cursor = position
        var actions: [Int] = []
        for _ in 0 ..< 16 {
            let res = DraughtsDeepSearch.search(
                cursor, config: cfg, historyHashes: hashes, table: &draughtsTable, nnue: options.draughtsNNUE
            )
            guard let act = res.bestAction else { break }
            actions.append(act)
            let step = try cursor.step(act)
            if step.sideToMoveChanged { break }
        }
        guard !actions.isEmpty else { return "(none)" }
        return try PlayStrategyDraughtsCodec.encodeTurn(from: position, actions: actions).uci
    }

    private mutating func computeBackgammonBestMove() throws -> String {
        let replay = try PlayStrategyBackgammonCodec.reconstruct(
            variant: variant, initialFen: initialFen, moves: moves
        )
        let cfg = BackgammonSearchConfig(plyDepth: options.backgammonPlies)
        let plan = try PlayStrategyBackgammonCodec.remainingTurnMoves(
            for: replay, config: cfg, table: &backgammonTable
        )
        return plan.first ?? "(none)"
    }

    private func searchConfig(params: PlayStrategyUCIGoParams, whiteToMove: Bool) -> DraughtsSearchConfig {
        let maxDepth = params.depth ?? options.draughtsMaxDepth
        let timeMs: Int
        if let explicitMoveTime = params.movetimeMs {
            timeMs = max(10, explicitMoveTime)
        } else if let remaining = whiteToMove ? params.wtimeMs : params.btimeMs {
            timeMs = max(20, min(options.draughtsTimeLimitMs, remaining / 30))
        } else {
            timeMs = options.draughtsTimeLimitMs
        }
        return DraughtsSearchConfig(
            maxDepth: max(1, min(30, maxDepth)),
            minDepth: 1,
            timeLimit: .milliseconds(timeMs)
        )
    }
}
