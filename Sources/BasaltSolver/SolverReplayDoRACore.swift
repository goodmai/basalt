import BasaltEnvs
import Foundation

public enum SolverReplayGameKind: String, Sendable, Codable, Equatable, CaseIterable {
    case chess
    case draughts
    case narde
}

public struct SolverReplaySample: Sendable, Codable, Equatable {
    public let gameId: String
    public let gameKind: SolverReplayGameKind
    public let ply: Int
    public let stateToken: String
    public let actionToken: String
    public let outcomeValue: Double
    public var evalCentipawns: Double?
    public var stateHash: UInt64

    enum CodingKeys: String, CodingKey {
        case gameId = "game_id"
        case gameKind = "game_kind"
        case ply
        case stateToken = "state_token"
        case actionToken = "action_token"
        case outcomeValue = "outcome_value"
        case evalCentipawns = "eval_centipawns"
        case stateHash = "state_hash"
    }

    public init(
        gameId: String,
        gameKind: SolverReplayGameKind,
        ply: Int,
        stateToken: String,
        actionToken: String,
        outcomeValue: Double
    ) {
        self.gameId = gameId
        self.gameKind = gameKind
        self.ply = max(0, ply)
        self.stateToken = stateToken
        self.actionToken = actionToken
        self.outcomeValue = outcomeValue.isFinite ? max(0, min(1, outcomeValue)) : 0.5
        self.evalCentipawns = nil
        self.stateHash = 0
    }

    public func withAnnotations(evalCentipawns: Double?, stateHash: UInt64) -> SolverReplaySample {
        var copy = self
        copy.evalCentipawns = evalCentipawns.flatMap { $0.isFinite ? $0 : nil }
        copy.stateHash = stateHash
        return copy
    }
}

public struct SolverReplayBatchMetrics: Sendable, Codable, Equatable {
    public let gameKind: SolverReplayGameKind
    public let gamesParsed: Int
    public let gamesAccepted: Int
    public let samplesExtracted: Int
    public let uniquePositions: Int
    public let doraBatchCount: Int
    public let meanPliesPerGame: Double
    public private(set) var dryRun: Bool
    public private(set) var totalInputBytes: Int

    enum CodingKeys: String, CodingKey {
        case gameKind = "game_kind"
        case gamesParsed = "games_parsed"
        case gamesAccepted = "games_accepted"
        case samplesExtracted = "samples_extracted"
        case uniquePositions = "unique_positions"
        case doraBatchCount = "dora_batch_count"
        case meanPliesPerGame = "mean_plies_per_game"
        case dryRun = "dry_run"
        case totalInputBytes = "total_input_bytes"
    }

    public init(
        gameKind: SolverReplayGameKind,
        gamesParsed: Int,
        gamesAccepted: Int,
        samplesExtracted: Int,
        uniquePositions: Int,
        doraBatchCount: Int
    ) {
        self.gameKind = gameKind
        self.gamesParsed = max(0, gamesParsed)
        self.gamesAccepted = max(0, gamesAccepted)
        self.samplesExtracted = max(0, samplesExtracted)
        self.uniquePositions = max(0, uniquePositions)
        self.doraBatchCount = max(0, doraBatchCount)
        self.meanPliesPerGame = gamesAccepted > 0 ? Double(samplesExtracted) / Double(gamesAccepted) : 0
        self.dryRun = false
        self.totalInputBytes = 0
    }

    public func withRunContext(dryRun: Bool, totalInputBytes: Int) -> SolverReplayBatchMetrics {
        var copy = self
        copy.dryRun = dryRun
        copy.totalInputBytes = max(0, totalInputBytes)
        return copy
    }
}

public struct SolverReplayDoRABatch: Sendable, Codable, Equatable {
    public let batchIndex: Int
    public let gameKind: SolverReplayGameKind
    public let samples: [SolverReplaySample]
    public let meanOutcome: Double

    enum CodingKeys: String, CodingKey {
        case batchIndex = "batch_index"
        case gameKind = "game_kind"
        case samples
        case meanOutcome = "mean_outcome"
    }

    public init(batchIndex: Int, gameKind: SolverReplayGameKind, samples: [SolverReplaySample]) {
        self.batchIndex = batchIndex
        self.gameKind = gameKind
        self.samples = samples
        if samples.isEmpty {
            self.meanOutcome = 0.5
        } else {
            let total = samples.reduce(0.0) { $0 + $1.outcomeValue }
            self.meanOutcome = total / Double(samples.count)
        }
    }
}

public struct SolverReplayPrepResult: Sendable, Codable, Equatable {
    public let metrics: SolverReplayBatchMetrics
    public let samples: [SolverReplaySample]
    public let batches: [SolverReplayDoRABatch]

    public init(metrics: SolverReplayBatchMetrics, samples: [SolverReplaySample], batches: [SolverReplayDoRABatch]) {
        self.metrics = metrics
        self.samples = samples
        self.batches = batches
    }
}

public enum SolverReplayDoRACore: Sendable {
    public static let maxInputBytes = 32 * 1024 * 1024

    public static func prepareReplay(
        game: SolverReplayGameKind,
        text: String,
        batchSize: Int = 64,
        dryRun: Bool = false
    ) throws(SolverReplayError) -> SolverReplayPrepResult {
        let bytes = text.utf8.count
        guard bytes <= maxInputBytes else {
            throw .inputTooLarge(bytes, limit: maxInputBytes)
        }
        let parsed: (gamesParsed: Int, gamesAccepted: Int, samples: [SolverReplaySample])
        switch game {
        case .chess:
            parsed = try parseChessPGN(text)
        case .draughts:
            parsed = try parseDraughtsPDN(text)
        case .narde:
            parsed = try parseNardeFIBS(text)
        }
        let uniqueCount = Set(parsed.samples.map(\.stateHash)).count
        let batches = dryRun ? [] : buildDoRABatches(parsed.samples, gameKind: game, batchSize: batchSize)
        let batchTotal = dryRun ? expectedBatchCount(sampleCount: parsed.samples.count, batchSize: batchSize) : batches.count
        let metrics = SolverReplayBatchMetrics(
            gameKind: game,
            gamesParsed: parsed.gamesParsed,
            gamesAccepted: parsed.gamesAccepted,
            samplesExtracted: parsed.samples.count,
            uniquePositions: uniqueCount,
            doraBatchCount: batchTotal
        ).withRunContext(dryRun: dryRun, totalInputBytes: bytes)
        return SolverReplayPrepResult(metrics: metrics, samples: dryRun ? [] : parsed.samples, batches: batches)
    }

    public static func buildDoRABatches(
        _ samples: [SolverReplaySample],
        gameKind: SolverReplayGameKind,
        batchSize: Int = 64
    ) -> [SolverReplayDoRABatch] {
        guard !samples.isEmpty else { return [] }
        let stride = max(1, batchSize)
        var out: [SolverReplayDoRABatch] = []
        var offset = 0
        var batchIdx = 0
        while offset < samples.count {
            let end = min(samples.count, offset + stride)
            out.append(SolverReplayDoRABatch(
                batchIndex: batchIdx,
                gameKind: gameKind,
                samples: Array(samples[offset ..< end])
            ))
            offset = end
            batchIdx += 1
        }
        return out
    }

    private static func expectedBatchCount(sampleCount: Int, batchSize: Int) -> Int {
        guard sampleCount > 0 else { return 0 }
        let stride = max(1, batchSize)
        return (sampleCount + stride - 1) / stride
    }
}

private extension SolverReplayDoRACore {
    static func parseChessPGN(_ text: String) throws(SolverReplayError) -> (Int, Int, [SolverReplaySample]) {
        let filter = LichessReplayIngestFilter(
            minRating: 0,
            allowedTimeControls: [],
            allowedDomains: [.chess, .chess960],
            minPly: 0,
            openingDedup: ReplayOpeningDedupConfig(maxPly: 12, maxFrequency: 64)
        )
        let batch = try NDJSONPGNIngestor.ingestPGN(text, filter: filter)
        let samples = batch.records.map { rec in
            let cp: Double? = rec.meta.needsRelabel ? nil : Double(rec.eval.searchScoreCp)
            return SolverReplaySample(
                gameId: rec.gameId,
                gameKind: .chess,
                ply: rec.ply,
                stateToken: rec.fen,
                actionToken: rec.playedUCI,
                outcomeValue: Double(rec.eval.outcomeWDL.expectedScore)
            ).withAnnotations(evalCentipawns: cp, stateHash: rec.zobristHash)
        }
        return (batch.stats.gamesParsed, batch.stats.gamesAccepted, samples)
    }

    static func parseDraughtsPDN(_ text: String) throws(SolverReplayError) -> (Int, Int, [SolverReplaySample]) {
        let games = splitTagGames(text, defaultPrefix: "pdn")
        var samples: [SolverReplaySample] = []
        var accepted = 0
        for game in games {
            let tokens = extractPDNTokens(game.body)
            guard !tokens.isEmpty else { continue }
            var pos: Draughts100
            if let fen = game.headers["FEN"] {
                do {
                    pos = try PlayStrategyDraughtsCodec.parseDraughts100InitialPosition(fen)
                } catch {
                    throw .malformedPGN("Invalid PDN FEN '\(fen)': \(error)")
                }
            } else {
                pos = Draughts100()
            }
            let whiteOutcome = outcomeScore(forResult: game.headers["Result"])
            for (ply, token) in tokens.enumerated() {
                let stateToken = pos.pdn
                let hash = DraughtsDeepSearch.repetitionHash(for: pos)
                let val = pos.firstPlayerToMove ? whiteOutcome : (1.0 - whiteOutcome)
                pos = try applyPDNMove(token, to: pos, gameId: game.gameId, ply: ply)
                samples.append(SolverReplaySample(
                    gameId: game.gameId,
                    gameKind: .draughts,
                    ply: ply,
                    stateToken: stateToken,
                    actionToken: token,
                    outcomeValue: val
                ).withAnnotations(evalCentipawns: nil, stateHash: hash))
            }
            accepted += 1
        }
        return (games.count, accepted, samples)
    }

    static func applyPDNMove(
        _ token: String,
        to pos: Draughts100,
        gameId: String,
        ply: Int
    ) throws(SolverReplayError) -> Draughts100 {
        if token.contains("x") {
            let parts = token.split(separator: "x", omittingEmptySubsequences: false).compactMap { Int($0) }
            guard parts.count >= 2 else {
                throw .invalidMove("Invalid PDN capture '\(token)' at ply \(ply) in \(gameId)")
            }
            if parts.count == 2 {
                if let next = findDraughtsPDNCapture(pos: pos, from: parts[0], target: parts[1], enforceOrigin: true) {
                    return next
                }
                throw .invalidMove("Illegal PDN capture '\(token)' at ply \(ply) in \(gameId)")
            }
            var cur = pos
            var ended = false
            for idx in 0 ..< (parts.count - 1) {
                let hop = "\(parts[idx])x\(parts[idx + 1])"
                guard let action = cur.legalMovesPDN.first(where: { $0.notation == hop })?.action,
                      let step = try? cur.step(action) else {
                    throw .invalidMove("Illegal PDN capture hop '\(hop)' at ply \(ply) in \(gameId)")
                }
                ended = step.sideToMoveChanged
            }
            guard ended else {
                throw .invalidMove("Incomplete PDN capture '\(token)' at ply \(ply) in \(gameId)")
            }
            return cur
        }
        var next = pos
        guard let action = next.legalMovesPDN.first(where: { $0.notation == token })?.action,
              let step = try? next.step(action),
              step.sideToMoveChanged else {
            throw .invalidMove("Illegal PDN move '\(token)' at ply \(ply) in \(gameId)")
        }
        return next
    }

    static func findDraughtsPDNCapture(
        pos: Draughts100,
        from origin: Int,
        target: Int,
        enforceOrigin: Bool
    ) -> Draughts100? {
        for item in pos.legalMovesPDN where item.notation.contains("x") {
            let parts = item.notation.split(separator: "x").compactMap { Int($0) }
            guard parts.count == 2 else { continue }
            if enforceOrigin && parts[0] != origin { continue }
            var next = pos
            guard let step = try? next.step(item.action) else { continue }
            if step.sideToMoveChanged {
                if parts[1] == target { return next }
            } else if let nested = findDraughtsPDNCapture(pos: next, from: parts[1], target: target, enforceOrigin: false) {
                return nested
            }
        }
        return nil
    }
}

private extension SolverReplayDoRACore {
    struct RawTaggedGame {
        let gameId: String
        let headers: [String: String]
        let body: String
    }

    static func splitTagGames(_ text: String, defaultPrefix: String) -> [RawTaggedGame] {
        var games: [RawTaggedGame] = []
        var headers: [String: String] = [:]
        var bodyLines: [String] = []
        var inBody = false

        func flush() {
            guard !headers.isEmpty || !bodyLines.isEmpty else { return }
            let id = headers["GameId"] ?? headers["Site"].flatMap { $0.split(separator: "/").last.map(String.init) } ?? "\(defaultPrefix)_\(games.count)"
            games.append(RawTaggedGame(gameId: id, headers: headers, body: bodyLines.joined(separator: "\n")))
            headers.removeAll(keepingCapacity: true)
            bodyLines.removeAll(keepingCapacity: true)
            inBody = false
        }

        for rawLine in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty {
                if inBody && !bodyLines.isEmpty { flush() }
                continue
            }
            if line.hasPrefix("["), line.hasSuffix("]"), let pair = parseTagPair(line) {
                if inBody { flush() }
                headers[pair.0] = pair.1
            } else {
                inBody = true
                bodyLines.append(line)
            }
        }
        flush()
        return games
    }

    static func parseTagPair(_ line: String) -> (String, String)? {
        let inner = line.dropFirst().dropLast().trimmingCharacters(in: .whitespaces)
        guard let firstQuote = inner.firstIndex(of: "\""),
              let lastQuote = inner.lastIndex(of: "\""),
              firstQuote < lastQuote else { return nil }
        let key = inner[..<firstQuote].trimmingCharacters(in: .whitespaces)
        let val = String(inner[inner.index(after: firstQuote) ..< lastQuote])
        return key.isEmpty ? nil : (key, val)
    }

    static func extractPDNTokens(_ movetext: String) -> [String] {
        var tokens: [String] = []
        var idx = movetext.startIndex
        var parenDepth = 0
        while idx < movetext.endIndex {
            let ch = movetext[idx]
            if ch == "(" { parenDepth += 1; idx = movetext.index(after: idx) }
            else if ch == ")" { parenDepth = max(0, parenDepth - 1); idx = movetext.index(after: idx) }
            else if ch == "{" {
                let start = movetext.index(after: idx)
                let end = movetext[start...].firstIndex(of: "}") ?? movetext.endIndex
                idx = end < movetext.endIndex ? movetext.index(after: end) : movetext.endIndex
            } else if ch.isWhitespace {
                idx = movetext.index(after: idx)
            } else {
                let start = idx
                while idx < movetext.endIndex, !movetext[idx].isWhitespace, !"{}()".contains(movetext[idx]) {
                    idx = movetext.index(after: idx)
                }
                if parenDepth == 0 {
                    appendPDNWord(String(movetext[start ..< idx]), into: &tokens)
                }
            }
        }
        return tokens
    }

    static func appendPDNWord(_ raw: String, into tokens: inout [String]) {
        guard !raw.isEmpty, !raw.hasPrefix("$") else { return }
        let results: Set<String> = ["1-0", "0-1", "1/2-1/2", "2-0", "0-2", "1-1", "*"]
        if results.contains(raw) { return }
        var cleaned = raw
        if let dotIdx = cleaned.lastIndex(of: ".") {
            cleaned = String(cleaned[cleaned.index(after: dotIdx)...])
        }
        guard !cleaned.isEmpty, !cleaned.allSatisfy(\.isNumber) else { return }
        tokens.append(cleaned)
    }

    static func outcomeScore(forResult raw: String?) -> Double {
        switch raw?.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "1-0", "2-0": 1.0
        case "0-1", "0-2": 0.0
        default: 0.5
        }
    }
}

private extension SolverReplayDoRACore {
    static func parseNardeFIBS(_ text: String) throws(SolverReplayError) -> (Int, Int, [SolverReplaySample]) {
        let games = splitTagGames(text, defaultPrefix: "fibs")
        var samples: [SolverReplaySample] = []
        var accepted = 0
        for game in games {
            let variantRaw = (game.headers["Variant"] ?? "short").lowercased()
            let variant: BackgammonVariant = variantRaw.contains("long") ? .longNarde : .shortBackgammon
            var env = BackgammonNardeEnv(variant: variant)
            let turns = extractFIBSTurns(from: game.body)
            guard !turns.isEmpty else { continue }
            let whiteOutcome = outcomeScore(forResult: game.headers["Result"])
            for (ply, turn) in turns.enumerated() {
                let roll: BackgammonDiceRoll
                do {
                    roll = try BackgammonDiceRoll(die1: turn.d1, die2: turn.d2)
                } catch {
                    throw .invalidMove("Invalid FIBS roll \(turn.d1)\(turn.d2) in \(game.gameId)")
                }
                let matched = try matchFIBSTransition(env: env, roll: roll, moveText: turn.movesText, gameId: game.gameId, ply: ply)
                let val = env.sideToMove == .white ? whiteOutcome : (1.0 - whiteOutcome)
                let stateToken = PlayStrategyBackgammonCodec.formatFEN(env)
                let actionToken = "\(turn.d1)\(turn.d2): \(matched.move.notation)"
                samples.append(SolverReplaySample(
                    gameId: game.gameId,
                    gameKind: .narde,
                    ply: ply,
                    stateToken: stateToken,
                    actionToken: actionToken,
                    outcomeValue: val
                ).withAnnotations(evalCentipawns: nil, stateHash: env.zobristHash))
                env = matched.nextEnv
            }
            accepted += 1
        }
        return (games.count, accepted, samples)
    }

    static func extractFIBSTurns(from body: String) -> [(d1: Int, d2: Int, movesText: String)] {
        guard let rx = try? NSRegularExpression(pattern: #"\b([1-6])([1-6]):"#) else { return [] }
        var turns: [(Int, Int, String)] = []
        for rawLine in body.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty || line.hasPrefix(";") || line.hasPrefix("#") { continue }
            let nsLine = line as NSString
            let matches = rx.matches(in: line, range: NSRange(location: 0, length: nsLine.length))
            guard !matches.isEmpty else { continue }
            for (idx, m) in matches.enumerated() {
                let d1 = Int(nsLine.substring(with: m.range(at: 1))) ?? 1
                let d2 = Int(nsLine.substring(with: m.range(at: 2))) ?? 1
                let startLoc = m.range.location + m.range.length
                let endLoc = idx + 1 < matches.count ? matches[idx + 1].range.location : nsLine.length
                let rawMoves = nsLine.substring(with: NSRange(location: startLoc, length: max(0, endLoc - startLoc)))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                turns.append((d1, d2, rawMoves))
            }
        }
        return turns
    }

    static func matchFIBSTransition(
        env: BackgammonNardeEnv,
        roll: BackgammonDiceRoll,
        moveText: String,
        gameId: String,
        ply: Int
    ) throws(SolverReplayError) -> BackgammonTransition {
        let transitions = env.legalTransitions(for: roll)
        let expanded = try expandFIBSSteps(moveText, gameId: gameId, ply: ply)
        if expanded.isEmpty {
            if let pass = transitions.first(where: { $0.move.isPass }) {
                return pass
            }
            throw .invalidMove("Illegal pass/Cannot Move at ply \(ply) in \(gameId)")
        }
        for tr in transitions {
            let cand = tr.move.steps.map { (Int($0.from), Int($0.to)) }
            if cand.count == expanded.count && zip(cand, expanded).allSatisfy({ $0.0 == $1.0 && $0.1 == $1.1 }) {
                return tr
            }
        }
        let sortedExpanded = expanded.sorted { $0.0 != $1.0 ? $0.0 > $1.0 : $0.1 > $1.1 }
        for tr in transitions {
            let cand = tr.move.steps.map { (Int($0.from), Int($0.to)) }.sorted { $0.0 != $1.0 ? $0.0 > $1.0 : $0.1 > $1.1 }
            if cand.count == sortedExpanded.count && zip(cand, sortedExpanded).allSatisfy({ $0.0 == $1.0 && $0.1 == $1.1 }) {
                return tr
            }
        }
        throw .invalidMove("Illegal FIBS move '\(moveText)' at ply \(ply) in \(gameId)")
    }

    static func expandFIBSSteps(_ moveText: String, gameId: String, ply: Int) throws(SolverReplayError) -> [(Int, Int)] {
        let lower = moveText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower.isEmpty || lower == "cannot move" || lower == "pass" { return [] }
        var pairs: [(Int, Int)] = []
        for rawWord in lower.split(whereSeparator: \.isWhitespace) {
            var word = String(rawWord)
            if word.hasPrefix("wins") { break }
            if word.hasSuffix("*") { word.removeLast() }
            var repeatCount = 1
            if let open = word.lastIndex(of: "("), word.hasSuffix(")"), open < word.index(before: word.endIndex) {
                let inner = word[word.index(after: open) ..< word.index(before: word.endIndex)]
                if let count = Int(inner), count >= 1 && count <= 4 {
                    repeatCount = count
                    word = String(word[..<open])
                }
            }
            let hops = word.split(separator: "/").map(String.init)
            guard hops.count >= 2 else {
                throw .invalidMove("Malformed FIBS step '\(rawWord)' at ply \(ply) in \(gameId)")
            }
            var pts: [Int] = []
            pts.reserveCapacity(hops.count)
            for hop in hops {
                pts.append(try parseFIBSPoint(hop, gameId: gameId, ply: ply))
            }
            for _ in 0 ..< repeatCount {
                for i in 0 ..< (pts.count - 1) {
                    pairs.append((pts[i], pts[i + 1]))
                }
            }
        }
        return pairs
    }

    static func parseFIBSPoint(_ token: String, gameId: String, ply: Int) throws(SolverReplayError) -> Int {
        if token == "bar" { return 25 }
        if token == "off" { return 0 }
        guard let v = Int(token), (1 ... 24).contains(v) else {
            throw .invalidMove("Invalid FIBS point '\(token)' at ply \(ply) in \(gameId)")
        }
        return v
    }
}
