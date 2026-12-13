import Foundation

public enum SolverReplayDomain: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case chess
    case chess960
    case draughts100
    case nardeShort = "narde_short"
    case nardeLong = "narde_long"
}

public enum SolverReplaySource: String, Sendable, Codable, Equatable, Hashable {
    case liveLichess = "live_lichess"
    case lichessNDJSON = "lichess_ndjson"
    case pgn
    case anchorCorpus = "anchor_corpus"
}

public enum SolverReplayError: Error, Sendable, Equatable {
    case inputTooLarge(Int, limit: Int)
    case malformedJSON(String)
    case malformedPGN(String)
    case invalidMove(String)
    case ioFailure(String)
    case pathViolation(String)
}

public struct SolverReplayWDL: Sendable, Codable, Equatable {
    public let win: Float
    public let draw: Float
    public let loss: Float

    public init(win: Float, draw: Float, loss: Float) {
        let w = max(0, win.isFinite ? win : 0)
        let d = max(0, draw.isFinite ? draw : 0)
        let l = max(0, loss.isFinite ? loss : 0)
        let sum = w + d + l
        if sum > 1e-6 {
            self.win = w / sum
            self.draw = d / sum
            self.loss = l / sum
        } else {
            self.win = 0
            self.draw = 1
            self.loss = 0
        }
    }

    public static let evenDraw = SolverReplayWDL(win: 0, draw: 1, loss: 0)

    public var expectedScore: Float { win + 0.5 * draw }

    public static func fromCentipawns(_ cp: Float) -> SolverReplayWDL {
        let clamped = max(-2000, min(2000, cp.isFinite ? cp : 0))
        let winProb = Float(1.0 / (1.0 + exp(Double(-clamped) / 290.0)))
        let drawProb = Float(0.32 * exp(-Double(clamped * clamped) / 140_000.0))
        let w = max(0, winProb - 0.5 * drawProb)
        let l = max(0, (1.0 - winProb) - 0.5 * drawProb)
        return SolverReplayWDL(win: w, draw: drawProb, loss: l)
    }

    public static func fromOutcome(winner: String?, moverIsWhite: Bool) -> SolverReplayWDL {
        guard let winner else { return SolverReplayWDL(win: 0, draw: 1, loss: 0) }
        let normalized = winner.lowercased()
        if normalized == "white" || normalized == "1-0" {
            return moverIsWhite ? SolverReplayWDL(win: 1, draw: 0, loss: 0) : SolverReplayWDL(win: 0, draw: 0, loss: 1)
        }
        if normalized == "black" || normalized == "0-1" {
            return moverIsWhite ? SolverReplayWDL(win: 0, draw: 0, loss: 1) : SolverReplayWDL(win: 1, draw: 0, loss: 0)
        }
        return SolverReplayWDL(win: 0, draw: 1, loss: 0)
    }
}

public struct SolverReplayEvalInfo: Sendable, Codable, Equatable {
    public var searchScoreCp: Float
    public var prevScoreCp: Float?
    public var neuralPrior: Float?
    public var neuralWDL: SolverReplayWDL?
    public var outcomeWDL: SolverReplayWDL
    public var softPolicy: [String: Float]?

    public init(
        searchScoreCp: Float = 0,
        prevScoreCp: Float? = nil,
        neuralPrior: Float? = nil,
        neuralWDL: SolverReplayWDL? = nil,
        outcomeWDL: SolverReplayWDL = .evenDraw,
        softPolicy: [String: Float]? = nil
    ) {
        self.searchScoreCp = searchScoreCp.isFinite ? searchScoreCp : 0
        self.prevScoreCp = prevScoreCp.flatMap { $0.isFinite ? $0 : nil }
        self.neuralPrior = neuralPrior.flatMap { $0.isFinite ? max(0, min(1, $0)) : nil }
        self.neuralWDL = neuralWDL
        self.outcomeWDL = outcomeWDL
        self.softPolicy = softPolicy
    }
}

public struct SolverReplayGameMeta: Sendable, Codable, Equatable {
    public var source: SolverReplaySource
    public var whiteRating: Int?
    public var blackRating: Int?
    public var timeControl: String?
    public var needsRelabel: Bool

    public init(
        source: SolverReplaySource = .liveLichess,
        whiteRating: Int? = nil,
        blackRating: Int? = nil,
        timeControl: String? = nil,
        needsRelabel: Bool = false
    ) {
        self.source = source
        self.whiteRating = whiteRating
        self.blackRating = blackRating
        self.timeControl = timeControl
        self.needsRelabel = needsRelabel
    }
}

public struct SolverReplayPosition: Sendable, Codable, Equatable {
    public let fen: String
    public let zobristHash: UInt64
    public let ply: Int
    public let sideToMoveWhite: Bool
    public let playedUCI: String
    public var bestUCI: String

    public init(
        fen: String,
        zobristHash: UInt64,
        ply: Int,
        sideToMoveWhite: Bool,
        playedUCI: String,
        bestUCI: String
    ) {
        self.fen = fen
        self.zobristHash = zobristHash
        self.ply = max(0, ply)
        self.sideToMoveWhite = sideToMoveWhite
        self.playedUCI = playedUCI
        self.bestUCI = bestUCI
    }
}

public struct SolverReplayRecord: Sendable, Codable, Equatable {
    public let gameId: String
    public let domain: SolverReplayDomain
    public var position: SolverReplayPosition
    public var eval: SolverReplayEvalInfo
    public var meta: SolverReplayGameMeta

    public init(
        gameId: String,
        domain: SolverReplayDomain,
        position: SolverReplayPosition,
        eval: SolverReplayEvalInfo,
        meta: SolverReplayGameMeta
    ) {
        self.gameId = gameId
        self.domain = domain
        self.position = position
        self.eval = eval
        self.meta = meta
    }

    public var fen: String { position.fen }
    public var zobristHash: UInt64 { position.zobristHash }
    public var ply: Int { position.ply }
    public var sideToMoveWhite: Bool { position.sideToMoveWhite }
    public var playedUCI: String { position.playedUCI }
    public var bestUCI: String {
        get { position.bestUCI }
        set { position.bestUCI = newValue }
    }
}

public enum SolverReplayJSONL {
    public static func encode(_ records: [SolverReplayRecord]) throws(SolverReplayError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var output = Data()
        for record in records {
            do {
                let line = try encoder.encode(record)
                output.append(line)
                output.append(0x0A)
            } catch {
                throw .malformedJSON(error.localizedDescription)
            }
        }
        return output
    }

    public static func decode(
        _ data: Data,
        maxBytes: Int = 32 * 1024 * 1024
    ) throws(SolverReplayError) -> [SolverReplayRecord] {
        guard data.count <= maxBytes else {
            throw .inputTooLarge(data.count, limit: maxBytes)
        }
        guard let text = String(data: data, encoding: .utf8) else {
            throw .malformedJSON("Replay JSONL is not valid UTF-8")
        }
        let decoder = JSONDecoder()
        var out: [SolverReplayRecord] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let lineData = trimmed.data(using: .utf8) else { continue }
            do {
                out.append(try decoder.decode(SolverReplayRecord.self, from: lineData))
            } catch {
                throw .malformedJSON(error.localizedDescription)
            }
        }
        return out
    }
}

public actor LichessReplayCapture {
    private var buffers: [String: [SolverReplayRecord]] = [:]
    private var flushedTotal: Int = 0
    private let outputURL: URL?

    public init(outputURL: URL? = nil) {
        self.outputURL = outputURL
    }

    public func recordPosition(_ record: SolverReplayRecord) {
        buffers[record.gameId, default: []].append(record)
    }

    public func bufferedCount(gameId: String) -> Int {
        buffers[gameId]?.count ?? 0
    }

    public var activeGameCount: Int { buffers.count }
    public var totalFlushedCount: Int { flushedTotal }

    public func finishGame(gameId: String) throws(SolverReplayError) -> [SolverReplayRecord] {
        guard let records = buffers.removeValue(forKey: gameId), !records.isEmpty else {
            return []
        }
        if let url = outputURL {
            let payload = try SolverReplayJSONL.encode(records)
            try withTaskCancellationShield { () throws(SolverReplayError) in
                try Self.appendPayload(payload, to: url)
            }
        }
        flushedTotal += records.count
        return records
    }

    private static func appendPayload(_ data: Data, to url: URL) throws(SolverReplayError) {
        let fm = FileManager.default
        let dir = url.deletingLastPathComponent()
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            if fm.fileExists(atPath: url.path) {
                let handle = try FileHandle(forWritingTo: url)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: data)
            } else {
                try data.write(to: url, options: [.atomic])
            }
        } catch {
            throw .ioFailure(error.localizedDescription)
        }
    }
}
