import Foundation

public struct SolverUCIEngineInfo: Codable, Sendable, Equatable {
    public var family: String
    public var binaryName: String
    public var executablePath: String
    public var defaultArguments: [String]

    enum CodingKeys: String, CodingKey {
        case family
        case binaryName = "binary_name"
        case executablePath = "executable_path"
        case defaultArguments = "default_arguments"
    }

    public init(
        family: String,
        binaryName: String,
        executablePath: String,
        defaultArguments: [String] = []
    ) {
        self.family = family
        self.binaryName = binaryName
        self.executablePath = executablePath
        self.defaultArguments = defaultArguments
    }
}

public struct SolverChessEnginesResponse: Codable, Sendable, Equatable {
    public var engines: [SolverUCIEngineInfo]

    public init(engines: [SolverUCIEngineInfo]) {
        self.engines = engines
    }
}

public struct SolverChessAnalyzeRequest: Codable, Sendable, Equatable {
    public static let multiPVRange = 1 ... 32
    public static let depthRange = 1 ... 64
    public static let movetimeRangeMs = 5 ... 300_000
    public static let maxMovesCount = 512

    public var fen: String
    public var movesUCI: [String]
    public var multiPV: Int
    public var depth: Int?
    public var movetimeMs: Int?
    public var engine: String?
    public var chess960: Bool

    enum CodingKeys: String, CodingKey {
        case fen
        case movesUCI = "moves_uci"
        case multiPV = "multi_pv"
        case depth
        case movetimeMs = "movetime_ms"
        case engine
        case chess960
    }

    public init(
        fen: String = "startpos",
        movesUCI: [String] = [],
        multiPV: Int = 1,
        depth: Int? = 12,
        movetimeMs: Int? = nil,
        engine: String? = nil
    ) {
        self.fen = fen
        self.movesUCI = movesUCI
        self.multiPV = multiPV
        self.depth = depth
        self.movetimeMs = movetimeMs
        self.engine = engine
        self.chess960 = false
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.fen = try c.decodeIfPresent(String.self, forKey: .fen) ?? "startpos"
        self.movesUCI = try c.decodeIfPresent([String].self, forKey: .movesUCI) ?? []
        self.multiPV = try c.decodeIfPresent(Int.self, forKey: .multiPV) ?? 1
        self.depth = try c.decodeIfPresent(Int.self, forKey: .depth)
        self.movetimeMs = try c.decodeIfPresent(Int.self, forKey: .movetimeMs)
        self.engine = try c.decodeIfPresent(String.self, forKey: .engine)
        self.chess960 = try c.decodeIfPresent(Bool.self, forKey: .chess960) ?? false
    }

    public func withChess960(_ enabled: Bool) -> SolverChessAnalyzeRequest {
        var copy = self
        copy.chess960 = enabled
        return copy
    }

    public func validate() throws(BasaltError) {
        try Self.validateFEN(fen)
        guard Self.multiPVRange.contains(multiPV) else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: multi_pv must be in \(Self.multiPVRange)")
        }
        if let depth, !Self.depthRange.contains(depth) {
            throw .invalidRequestStructure(details: "solver.chess.analyze: depth must be in \(Self.depthRange)")
        }
        if let movetimeMs, !Self.movetimeRangeMs.contains(movetimeMs) {
            throw .invalidRequestStructure(details: "solver.chess.analyze: movetime_ms must be in \(Self.movetimeRangeMs)")
        }
        guard movesUCI.count <= Self.maxMovesCount else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: moves_uci exceeds \(Self.maxMovesCount) moves")
        }
        for move in movesUCI {
            guard Self.isValidUCISyntax(move) else {
                throw .invalidRequestStructure(details: "solver.chess.analyze: invalid UCI move '\(move)'")
            }
        }
    }

    public static func validateFEN(_ rawFEN: String) throws(BasaltError) {
        let trimmed = rawFEN.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: fen cannot be empty")
        }
        if trimmed.lowercased() == "startpos" { return }
        let fields = trimmed.split(whereSeparator: \.isWhitespace)
        guard fields.count == 4 || fields.count == 6 else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: invalid FEN field count")
        }
        try validateBoardPlacement(fields[0])
        guard fields[1] == "w" || fields[1] == "b" else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: invalid FEN side to move '\(fields[1])'")
        }
    }

    private static func validateBoardPlacement(_ placement: Substring) throws(BasaltError) {
        let ranks = placement.split(separator: "/", omittingEmptySubsequences: false)
        guard ranks.count == 8 else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: FEN board must have 8 ranks")
        }
        var whiteKings = 0
        var blackKings = 0
        for rank in ranks {
            var files = 0
            for ch in rank {
                if let digit = ch.wholeNumberValue, (1 ... 8).contains(digit) {
                    files += digit
                } else if "pnbrqkPNBRQK".contains(ch) {
                    files += 1
                    if ch == "K" { whiteKings += 1 }
                    if ch == "k" { blackKings += 1 }
                } else {
                    throw .invalidRequestStructure(details: "solver.chess.analyze: invalid FEN piece '\(ch)'")
                }
            }
            guard files == 8 else {
                throw .invalidRequestStructure(details: "solver.chess.analyze: FEN rank '\(rank)' does not sum to 8 files")
            }
        }
        guard whiteKings == 1, blackKings == 1 else {
            throw .invalidRequestStructure(details: "solver.chess.analyze: FEN must contain exactly one white king and one black king")
        }
    }

    private static func isValidUCISyntax(_ raw: String) -> Bool {
        let bytes = Array(raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().utf8)
        guard bytes.count == 4 || bytes.count == 5 else { return false }
        let fileRange: ClosedRange<UInt8> = 97 ... 104
        let rankRange: ClosedRange<UInt8> = 49 ... 56
        guard fileRange.contains(bytes[0]),
              rankRange.contains(bytes[1]),
              fileRange.contains(bytes[2]),
              rankRange.contains(bytes[3]) else { return false }
        if bytes.count == 5 {
            return [113, 114, 98, 110].contains(bytes[4])
        }
        return true
    }
}

public struct SolverChessAnalyzeLine: Codable, Sendable, Equatable {
    public static let maxCentipawns = 100_000

    public var multiPV: Int
    public var depth: Int
    public var scoreCp: Int?
    public var mateIn: Int?
    public var nodes: Int?
    public var pv: [String]

    enum CodingKeys: String, CodingKey {
        case multiPV = "multi_pv"
        case depth
        case scoreCp = "score_cp"
        case mateIn = "mate_in"
        case nodes
        case pv
    }

    public init(
        multiPV: Int = 1,
        depth: Int = 0,
        scoreCp: Int? = nil,
        mateIn: Int? = nil,
        nodes: Int? = nil,
        pv: [String] = []
    ) {
        self.multiPV = multiPV
        self.depth = depth
        self.scoreCp = scoreCp
        self.mateIn = mateIn
        self.nodes = nodes
        self.pv = pv
    }

    public func validate(maxMultiPV: Int) throws(BasaltError) {
        guard (1 ... maxMultiPV).contains(multiPV) else {
            throw .modelInferenceError(details: "solver.chess.analyze: multi_pv \(multiPV) out of range 1...\(maxMultiPV)")
        }
        guard depth >= 0 else {
            throw .modelInferenceError(details: "solver.chess.analyze: negative line depth \(depth)")
        }
        if let scoreCp, abs(scoreCp) > Self.maxCentipawns {
            throw .modelInferenceError(details: "solver.chess.analyze: score_cp \(scoreCp) out of bounds")
        }
        if let mateIn, mateIn == 0 {
            throw .modelInferenceError(details: "solver.chess.analyze: mate_in cannot be 0")
        }
    }
}

public struct SolverChessAnalyzeResponse: Codable, Sendable, Equatable {
    public var fen: String
    public var engineName: String
    public var bestMove: String?
    public var ponderMove: String?
    public var lines: [SolverChessAnalyzeLine]
    public var isChess960: Bool

    enum CodingKeys: String, CodingKey {
        case fen
        case engineName = "engine_name"
        case bestMove = "best_move"
        case ponderMove = "ponder_move"
        case lines
        case isChess960 = "is_chess960"
    }

    public init(
        fen: String,
        engineName: String,
        bestMove: String?,
        ponderMove: String? = nil,
        lines: [SolverChessAnalyzeLine] = [],
        isChess960: Bool = false
    ) {
        self.fen = fen
        self.engineName = engineName
        self.bestMove = bestMove
        self.ponderMove = ponderMove
        self.lines = lines
        self.isChess960 = isChess960
    }

    public func validateLines(maxMultiPV: Int) throws(BasaltError) {
        var seenPVs: Set<Int> = []
        for line in lines {
            try line.validate(maxMultiPV: maxMultiPV)
            guard seenPVs.insert(line.multiPV).inserted else {
                throw .modelInferenceError(details: "solver.chess.analyze: duplicate multi_pv \(line.multiPV)")
            }
        }
    }
}

public struct SolverChessGauntletRequest: Codable, Sendable, Equatable {
    public static let pairsRange = 1 ... 500
    public static let boardsRange = 1 ... 10
    public static let movetimeRangeMs = 5 ... 60_000

    public var engineA: String
    public var engineB: String
    public var pairs: Int
    public var boards: Int
    public var movetimeMs: Int
    public var chess960: Bool
    public var elo0: Double
    public var elo1: Double

    enum CodingKeys: String, CodingKey {
        case engineA = "engine_a"
        case engineB = "engine_b"
        case pairs
        case boards
        case movetimeMs = "movetime_ms"
        case chess960
        case elo0
        case elo1
    }

    public init(
        engineA: String = "basalt",
        engineB: String,
        pairs: Int = 4,
        boards: Int = 2,
        movetimeMs: Int = 50,
        chess960: Bool = false
    ) {
        self.engineA = engineA
        self.engineB = engineB
        self.pairs = pairs
        self.boards = boards
        self.movetimeMs = movetimeMs
        self.chess960 = chess960
        self.elo0 = 0.0
        self.elo1 = 10.0
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.engineA = try c.decodeIfPresent(String.self, forKey: .engineA) ?? "basalt"
        self.engineB = try c.decode(String.self, forKey: .engineB)
        self.pairs = try c.decodeIfPresent(Int.self, forKey: .pairs) ?? 4
        self.boards = try c.decodeIfPresent(Int.self, forKey: .boards) ?? 2
        self.movetimeMs = try c.decodeIfPresent(Int.self, forKey: .movetimeMs) ?? 50
        self.chess960 = try c.decodeIfPresent(Bool.self, forKey: .chess960) ?? false
        self.elo0 = try c.decodeIfPresent(Double.self, forKey: .elo0) ?? 0.0
        self.elo1 = try c.decodeIfPresent(Double.self, forKey: .elo1) ?? 10.0
    }

    public func validate() throws(BasaltError) {
        let trimmedA = engineA.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedB = engineB.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedA.isEmpty, !trimmedB.isEmpty else {
            throw .invalidRequestStructure(details: "solver.chess.gauntlet: engine_a and engine_b must be non-empty")
        }
        guard Self.pairsRange.contains(pairs) else {
            throw .invalidRequestStructure(details: "solver.chess.gauntlet: pairs must be in \(Self.pairsRange)")
        }
        guard Self.boardsRange.contains(boards) else {
            throw .invalidRequestStructure(details: "solver.chess.gauntlet: boards must be in \(Self.boardsRange)")
        }
        guard Self.movetimeRangeMs.contains(movetimeMs) else {
            throw .invalidRequestStructure(details: "solver.chess.gauntlet: movetime_ms must be in \(Self.movetimeRangeMs)")
        }
        guard elo0.isFinite, elo1.isFinite, elo1 > elo0 else {
            throw .invalidRequestStructure(details: "solver.chess.gauntlet: elo1 must be finite and greater than elo0")
        }
    }
}

public struct SolverChessGauntletResponse: Codable, Sendable, Equatable {
    public var engineA: String
    public var engineB: String
    public var winsA: Int
    public var draws: Int
    public var lossesA: Int
    public var eloDelta: Double
    public var llr: Double
    public var sprtStatus: String
    public var stoppedEarly: Bool
    public var totalGames: Int

    enum CodingKeys: String, CodingKey {
        case engineA = "engine_a"
        case engineB = "engine_b"
        case winsA = "wins_a"
        case draws
        case lossesA = "losses_a"
        case eloDelta = "elo_delta"
        case llr
        case sprtStatus = "sprt_status"
        case stoppedEarly = "stopped_early"
        case totalGames = "total_games"
    }

    public init(
        engineA: String,
        engineB: String,
        winsA: Int,
        draws: Int,
        lossesA: Int,
        sprtStatus: String
    ) {
        self.engineA = engineA
        self.engineB = engineB
        self.winsA = winsA
        self.draws = draws
        self.lossesA = lossesA
        self.eloDelta = 0
        self.llr = 0
        self.sprtStatus = sprtStatus
        self.stoppedEarly = false
        self.totalGames = winsA + draws + lossesA
    }

    public func withMetrics(eloDelta: Double, llr: Double, stoppedEarly: Bool) -> SolverChessGauntletResponse {
        var copy = self
        copy.eloDelta = eloDelta.isFinite ? eloDelta : 0
        copy.llr = llr.isFinite ? llr : 0
        copy.stoppedEarly = stoppedEarly
        return copy
    }
}

public protocol SolverChessServiceProvider: Sendable {
    func listEngines() async throws -> [SolverUCIEngineInfo]
    func analyze(_ request: SolverChessAnalyzeRequest) async throws -> SolverChessAnalyzeResponse
    func runGauntlet(_ request: SolverChessGauntletRequest) async throws -> SolverChessGauntletResponse
}
