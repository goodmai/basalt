import BasaltEnvs
import Foundation

public struct ReplayOpeningDedupConfig: Sendable, Codable, Equatable {
    public var maxPly: Int
    public var maxFrequency: Int

    public init(maxPly: Int = 12, maxFrequency: Int = 3) {
        self.maxPly = max(0, maxPly)
        self.maxFrequency = max(1, maxFrequency)
    }

    public static let standard = ReplayOpeningDedupConfig()
}

public struct LichessReplayIngestFilter: Sendable, Codable, Equatable {
    public static let defaultDomains: Set<SolverReplayDomain> = [.chess, .chess960]

    public var minRating: Int
    public var allowedTimeControls: Set<String>
    public var allowedDomains: Set<SolverReplayDomain>
    public var minPly: Int
    public var maxOpeningPly: Int
    public var maxOpeningPlyFrequency: Int
    public var maxInputBytes: Int

    public init(
        minRating: Int = 0,
        allowedTimeControls: Set<String> = [],
        allowedDomains: Set<SolverReplayDomain> = LichessReplayIngestFilter.defaultDomains,
        minPly: Int = 0,
        openingDedup: ReplayOpeningDedupConfig = .standard,
        maxInputBytes: Int = 32 * 1024 * 1024
    ) {
        self.minRating = max(0, minRating)
        self.allowedTimeControls = Set(allowedTimeControls.map { $0.lowercased() })
        self.allowedDomains = allowedDomains
        self.minPly = max(0, minPly)
        self.maxOpeningPly = openingDedup.maxPly
        self.maxOpeningPlyFrequency = openingDedup.maxFrequency
        self.maxInputBytes = max(1024, maxInputBytes)
    }
}

public struct LichessIngestStats: Sendable, Codable, Equatable {
    public var gamesParsed: Int = 0
    public var gamesAccepted: Int = 0
    public var gamesFilteredByRating: Int = 0
    public var gamesFilteredByTimeControl: Int = 0
    public var gamesDuplicateId: Int = 0
    public var positionsEmitted: Int = 0
    public var positionsDeduplicated: Int = 0

    public init() {}
}

public struct LichessIngestBatch: Sendable, Equatable {
    public let records: [SolverReplayRecord]
    public let stats: LichessIngestStats
}

private struct LichessExportGamePayload: Decodable {
    struct Players: Decodable {
        struct Side: Decodable {
            let rating: Int?
        }
        let white: Side?
        let black: Side?
    }
    struct Clock: Decodable {
        let initial: Int?
        let increment: Int?
    }
    struct AnalysisEntry: Decodable {
        let eval: Int?
        let mate: Int?
        let best: String?
    }

    let id: String
    let variant: String?
    let perf: String?
    let speed: String?
    let clock: Clock?
    let players: Players?
    let winner: String?
    let initialFen: String?
    let moves: String?
    let analysis: [AnalysisEntry]?
}

private struct ParsedGameInput {
    let gameId: String
    let domain: SolverReplayDomain
    let initialFen: String?
    let moveTokens: [String]
    let evalCpByPly: [Int: Float]
    let bestUCIByPly: [Int: String]
    let winner: String?
    let whiteRating: Int?
    let blackRating: Int?
    let timeControlLabels: [String]
    let primaryTimeControl: String?
    let source: SolverReplaySource
}

private struct DeduplicationState {
    var seenGameIds: Set<String> = []
    var seenHashes: [UInt64: Int] = [:]
}

public enum NDJSONPGNIngestor {
    public static func ingestNDJSON(
        _ text: String,
        filter: LichessReplayIngestFilter = LichessReplayIngestFilter()
    ) throws(SolverReplayError) -> LichessIngestBatch {
        let bytes = text.utf8.count
        guard bytes <= filter.maxInputBytes else {
            throw .inputTooLarge(bytes, limit: filter.maxInputBytes)
        }
        var stats = LichessIngestStats()
        var dedup = DeduplicationState()
        var records: [SolverReplayRecord] = []
        let decoder = JSONDecoder()
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
            let payload: LichessExportGamePayload
            do {
                payload = try decoder.decode(LichessExportGamePayload.self, from: data)
            } catch {
                throw .malformedJSON(error.localizedDescription)
            }
            let game = convertNDJSONGame(payload)
            try processGame(game, filter: filter, dedup: &dedup, stats: &stats, out: &records)
        }
        return LichessIngestBatch(records: records, stats: stats)
    }

    public static func ingestPGN(
        _ text: String,
        filter: LichessReplayIngestFilter = LichessReplayIngestFilter()
    ) throws(SolverReplayError) -> LichessIngestBatch {
        let bytes = text.utf8.count
        guard bytes <= filter.maxInputBytes else {
            throw .inputTooLarge(bytes, limit: filter.maxInputBytes)
        }
        let parsedGames = parsePGNGames(text)
        var stats = LichessIngestStats()
        var dedup = DeduplicationState()
        var records: [SolverReplayRecord] = []
        for game in parsedGames {
            try processGame(game, filter: filter, dedup: &dedup, stats: &stats, out: &records)
        }
        return LichessIngestBatch(records: records, stats: stats)
    }
}

public typealias LichessReplayIngestor = NDJSONPGNIngestor

extension NDJSONPGNIngestor {
    private static func convertNDJSONGame(_ payload: LichessExportGamePayload) -> ParsedGameInput {
        let variantLower = (payload.variant ?? "standard").lowercased()
        let domain: SolverReplayDomain = variantLower == "chess960" ? .chess960 : .chess
        var evalMap: [Int: Float] = [:]
        var bestMap: [Int: String] = [:]
        if let analysis = payload.analysis {
            for (ply, entry) in analysis.enumerated() {
                if let cp = entry.eval {
                    evalMap[ply] = Float(cp)
                } else if let mate = entry.mate {
                    evalMap[ply] = mate >= 0 ? 1500 : -1500
                }
                if let best = entry.best, !best.isEmpty {
                    bestMap[ply] = best
                }
            }
        }
        var labels: [String] = []
        if let speed = payload.speed { labels.append(speed.lowercased()) }
        if let perf = payload.perf { labels.append(perf.lowercased()) }
        let clockStr: String? = payload.clock.flatMap { c in
            guard let ini = c.initial, let inc = c.increment else { return nil }
            return "\(ini)+\(inc)"
        }
        if let clockStr { labels.append(clockStr.lowercased()) }
        let tokens = (payload.moves ?? "").split(whereSeparator: \.isWhitespace).map(String.init)
        return ParsedGameInput(
            gameId: payload.id,
            domain: domain,
            initialFen: payload.initialFen,
            moveTokens: tokens,
            evalCpByPly: evalMap,
            bestUCIByPly: bestMap,
            winner: payload.winner,
            whiteRating: payload.players?.white?.rating,
            blackRating: payload.players?.black?.rating,
            timeControlLabels: labels,
            primaryTimeControl: payload.speed ?? clockStr ?? payload.perf,
            source: .lichessNDJSON
        )
    }

    private static func processGame(
        _ game: ParsedGameInput,
        filter: LichessReplayIngestFilter,
        dedup: inout DeduplicationState,
        stats: inout LichessIngestStats,
        out: inout [SolverReplayRecord]
    ) throws(SolverReplayError) {
        stats.gamesParsed += 1
        guard filter.allowedDomains.contains(game.domain) else { return }
        if !dedup.seenGameIds.insert(game.gameId).inserted {
            stats.gamesDuplicateId += 1
            return
        }
        if !passesRatingFilter(game, minRating: filter.minRating) {
            stats.gamesFilteredByRating += 1
            return
        }
        if !passesTimeControlFilter(game, allowed: filter.allowedTimeControls) {
            stats.gamesFilteredByTimeControl += 1
            return
        }
        stats.gamesAccepted += 1
        try replayGameMoves(game, filter: filter, dedup: &dedup, stats: &stats, out: &out)
    }

    private static func passesRatingFilter(_ game: ParsedGameInput, minRating: Int) -> Bool {
        guard minRating > 0 else { return true }
        let ratings = [game.whiteRating, game.blackRating].compactMap { $0 }
        guard let lowest = ratings.min() else { return false }
        return lowest >= minRating
    }

    private static func passesTimeControlFilter(_ game: ParsedGameInput, allowed: Set<String>) -> Bool {
        guard !allowed.isEmpty else { return true }
        return game.timeControlLabels.contains(where: { allowed.contains($0) })
    }
}

extension NDJSONPGNIngestor {
    private static func replayGameMoves(
        _ game: ParsedGameInput,
        filter: LichessReplayIngestFilter,
        dedup: inout DeduplicationState,
        stats: inout LichessIngestStats,
        out: inout [SolverReplayRecord]
    ) throws(SolverReplayError) {
        var board = try initialChessBoard(domain: game.domain, fen: game.initialFen)
        var lastScoreBySide: [Bool: Float] = [:]
        for (ply, token) in game.moveTokens.enumerated() {
            guard let move = ChessSANResolver.resolveMove(token: token, in: board) else {
                throw .invalidMove("Illegal or unparseable move '\(token)' at ply \(ply) in game \(game.gameId)")
            }
            let moverWhite = board.whiteToMove
            let rawWhiteEval = game.evalCpByPly[ply]
            let moverEval = rawWhiteEval.map { moverWhite ? $0 : -$0 }
            let prevScore = lastScoreBySide[moverWhite]
            if let moverEval { lastScoreBySide[moverWhite] = moverEval }
            if ply >= filter.minPly {
                emitPositionIfNovel(
                    board: board,
                    playedUCI: board.uciString(for: move),
                    context: EmitContext(game: game, ply: ply, moverEval: moverEval, prevScore: prevScore, filter: filter),
                    dedup: &dedup,
                    stats: &stats,
                    out: &out
                )
            }
            board = board.applyingSearchMove(move)
        }
    }

    private struct EmitContext {
        let game: ParsedGameInput
        let ply: Int
        let moverEval: Float?
        let prevScore: Float?
        let filter: LichessReplayIngestFilter
    }

    private static func emitPositionIfNovel(
        board: Chess,
        playedUCI: String,
        context: EmitContext,
        dedup: inout DeduplicationState,
        stats: inout LichessIngestStats,
        out: inout [SolverReplayRecord]
    ) {
        let zobrist = board.fastZobristHash
        let cap = context.ply <= context.filter.maxOpeningPly ? context.filter.maxOpeningPlyFrequency : 1
        let seen = dedup.seenHashes[zobrist, default: 0]
        guard seen < cap else {
            stats.positionsDeduplicated += 1
            return
        }
        dedup.seenHashes[zobrist] = seen + 1
        let moverWhite = board.whiteToMove
        let pos = SolverReplayPosition(
            fen: board.fen,
            zobristHash: zobrist,
            ply: context.ply,
            sideToMoveWhite: moverWhite,
            playedUCI: playedUCI,
            bestUCI: context.game.bestUCIByPly[context.ply] ?? playedUCI
        )
        let evalInfo = SolverReplayEvalInfo(
            searchScoreCp: context.moverEval ?? 0,
            prevScoreCp: context.prevScore,
            outcomeWDL: SolverReplayWDL.fromOutcome(winner: context.game.winner, moverIsWhite: moverWhite)
        )
        let meta = SolverReplayGameMeta(
            source: context.game.source,
            whiteRating: context.game.whiteRating,
            blackRating: context.game.blackRating,
            timeControl: context.game.primaryTimeControl,
            needsRelabel: context.moverEval == nil
        )
        out.append(SolverReplayRecord(
            gameId: context.game.gameId,
            domain: context.game.domain,
            position: pos,
            eval: evalInfo,
            meta: meta
        ))
        stats.positionsEmitted += 1
    }

    private static func initialChessBoard(
        domain: SolverReplayDomain,
        fen: String?
    ) throws(SolverReplayError) -> Chess {
        guard let fen, !fen.isEmpty, fen.lowercased() != "startpos" else {
            return Chess()
        }
        do {
            return try Chess(fen: fen, isChess960: domain == .chess960)
        } catch {
            throw .malformedPGN("Invalid initial FEN '\(fen)': \(error)")
        }
    }
}

extension NDJSONPGNIngestor {
    private static func parsePGNGames(_ text: String) -> [ParsedGameInput] {
        var games: [ParsedGameInput] = []
        var headers: [String: String] = [:]
        var moveLines: [String] = []
        var inMoves = false

        func flushCurrent() {
            guard !headers.isEmpty || !moveLines.isEmpty else { return }
            games.append(buildPGNGame(headers: headers, movetext: moveLines.joined(separator: " "), index: games.count))
            headers.removeAll(keepingCapacity: true)
            moveLines.removeAll(keepingCapacity: true)
            inMoves = false
        }

        for rawLine in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            if line.hasPrefix("[") && line.hasSuffix("]") {
                if inMoves { flushCurrent() }
                if let (key, val) = parseTagPair(line) {
                    headers[key] = val
                }
            } else {
                inMoves = true
                moveLines.append(line)
            }
        }
        flushCurrent()
        return games
    }

    private static func parseTagPair(_ line: String) -> (String, String)? {
        let inner = line.dropFirst().dropLast().trimmingCharacters(in: .whitespaces)
        guard let firstQuote = inner.firstIndex(of: "\""),
            let lastQuote = inner.lastIndex(of: "\""),
            firstQuote < lastQuote
        else { return nil }
        let key = inner[..<firstQuote].trimmingCharacters(in: .whitespaces)
        let val = String(inner[inner.index(after: firstQuote) ..< lastQuote])
        return key.isEmpty ? nil : (key, val)
    }

    private static func buildPGNGame(
        headers: [String: String],
        movetext: String,
        index: Int
    ) -> ParsedGameInput {
        let parsedMoves = extractPGNTokensAndEvals(movetext)
        let variantStr = (headers["Variant"] ?? "Standard").lowercased()
        let domain: SolverReplayDomain = variantStr.contains("960") || variantStr.contains("fischer")
            ? .chess960 : .chess
        let siteId = headers["Site"].flatMap { s -> String? in
            let comp = s.split(separator: "/").last.map(String.init)
            return (comp?.isEmpty == false) ? comp : nil
        }
        let gameId = headers["GameId"] ?? siteId ?? "pgn_\(index)"
        let tc = headers["TimeControl"]
        var labels: [String] = []
        if let tc { labels.append(tc.lowercased()) }
        if let event = headers["Event"]?.lowercased() {
            for speed in ["bullet", "blitz", "rapid", "classical"] where event.contains(speed) {
                labels.append(speed)
            }
        }
        return ParsedGameInput(
            gameId: gameId,
            domain: domain,
            initialFen: headers["FEN"],
            moveTokens: parsedMoves.tokens,
            evalCpByPly: parsedMoves.evalCpByPly,
            bestUCIByPly: [:],
            winner: headers["Result"],
            whiteRating: headers["WhiteElo"].flatMap(Int.init),
            blackRating: headers["BlackElo"].flatMap(Int.init),
            timeControlLabels: labels,
            primaryTimeControl: tc,
            source: .pgn
        )
    }

    private static func extractPGNTokensAndEvals(
        _ movetext: String
    ) -> (tokens: [String], evalCpByPly: [Int: Float]) {
        var tokens: [String] = []
        var evals: [Int: Float] = [:]
        var idx = movetext.startIndex
        var parenDepth = 0
        while idx < movetext.endIndex {
            let ch = movetext[idx]
            if ch == "(" {
                parenDepth += 1
                idx = movetext.index(after: idx)
            } else if ch == ")" {
                parenDepth = max(0, parenDepth - 1)
                idx = movetext.index(after: idx)
            } else if ch == "{" {
                let start = movetext.index(after: idx)
                let end = movetext[start...].firstIndex(of: "}") ?? movetext.endIndex
                if parenDepth == 0 && !tokens.isEmpty {
                    if let cp = parseCommentEval(String(movetext[start ..< end])) {
                        evals[tokens.count - 1] = cp
                    }
                }
                idx = end < movetext.endIndex ? movetext.index(after: end) : movetext.endIndex
            } else if ch.isWhitespace {
                idx = movetext.index(after: idx)
            } else {
                let start = idx
                while idx < movetext.endIndex, !movetext[idx].isWhitespace,
                    !"{}()".contains(movetext[idx]) {
                    idx = movetext.index(after: idx)
                }
                if parenDepth == 0 {
                    appendPGNMoveWord(String(movetext[start ..< idx]), into: &tokens)
                }
            }
        }
        return (tokens, evals)
    }

    private static func appendPGNMoveWord(_ raw: String, into tokens: inout [String]) {
        guard !raw.isEmpty, !raw.hasPrefix("$") else { return }
        if raw == "1-0" || raw == "0-1" || raw == "1/2-1/2" || raw == "*" { return }
        var cleaned = raw
        if let dotIdx = cleaned.lastIndex(of: ".") {
            cleaned = String(cleaned[cleaned.index(after: dotIdx)...])
        }
        guard !cleaned.isEmpty else { return }
        if cleaned.allSatisfy(\.isNumber) { return }
        tokens.append(cleaned)
    }

    private static func parseCommentEval(_ comment: String) -> Float? {
        guard let range = comment.range(of: "[%eval ") else { return nil }
        let tail = comment[range.upperBound...]
        guard let end = tail.firstIndex(of: "]") else { return nil }
        let valStr = tail[..<end].trimmingCharacters(in: .whitespaces)
        if valStr.hasPrefix("#") {
            let mateVal = Int(valStr.dropFirst()) ?? 1
            return mateVal >= 0 ? 1500 : -1500
        }
        guard let pawns = Float(valStr) else { return nil }
        return pawns * 100.0
    }
}
