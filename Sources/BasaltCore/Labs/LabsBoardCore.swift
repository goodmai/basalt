import BasaltEnvs
import Foundation

public enum LabsBoardKind: String, CaseIterable, Codable, Equatable, Hashable, Identifiable, Sendable {
    case chess, draughts, hex, othello, nim, connect4

    public var id: String { rawValue }
    public var requiresOrigin: Bool { self == .chess || self == .draughts }
    public var rows: Int { switch self { case .chess, .othello: 8; case .draughts: 10; case .hex: 7; case .nim: 4; case .connect4: 6 } }
    public var columns: Int { switch self { case .chess, .othello: 8; case .draughts: 10; case .hex, .nim, .connect4: 7 } }

    public var displayTitle: String {
        switch self {
        case .chess: "Chess"
        case .draughts: "Draughts"
        case .hex: "Hex"
        case .othello: "Othello"
        case .nim: "Nim"
        case .connect4: "Connect 4"
        }
    }
}

public enum LabsBoardSide: String, Codable, Equatable, Hashable, Sendable {
    case first, second
    public var opponent: LabsBoardSide { self == .first ? .second : .first }
}

public struct LabsBoardCoord: Codable, Equatable, Hashable, Comparable, Sendable {
    public let row: Int
    public let col: Int

    public init(row: Int, col: Int) { (self.row, self.col) = (row, col) }

    public static func < (lhs: LabsBoardCoord, rhs: LabsBoardCoord) -> Bool {
        lhs.row != rhs.row ? lhs.row < rhs.row : lhs.col < rhs.col
    }

    public func isInside(_ kind: LabsBoardKind) -> Bool {
        row >= 0 && row < kind.rows && col >= 0 && col < kind.columns
    }

    public func notation(in kind: LabsBoardKind) -> String {
        let file = Unicode.Scalar(97 + max(0, min(25, col))).map(Character.init) ?? "a"
        return "\(file)\(kind.rows - row)"
    }
}

public struct LabsBoardPiece: Codable, Equatable, Hashable, Sendable {
    public let row: Int
    public let col: Int
    public let side: LabsBoardSide
    public let piece: String

    public init(row: Int, col: Int, side: LabsBoardSide, piece: String) {
        (self.row, self.col, self.side, self.piece) = (row, col, side, piece)
    }

    public var coord: LabsBoardCoord { LabsBoardCoord(row: row, col: col) }
}

public struct LabsBoardMove: Codable, Equatable, Hashable, Sendable {
    public let from: LabsBoardCoord?
    public let to: LabsBoardCoord
    public let promotion: String?
    public let notation: String

    public init(from: LabsBoardCoord? = nil, to: LabsBoardCoord, promotion: String? = nil, notation: String = "") {
        (self.from, self.to, self.promotion, self.notation) = (from, to, promotion, notation)
    }
}

public enum LabsBoardOutcome: String, Codable, Equatable, Hashable, Sendable {
    case ongoing, firstWon, secondWon, draw, stalemate
    public var isTerminal: Bool { self != .ongoing }
}
public struct LabsBoardStatus: Codable, Equatable, Hashable, Sendable {
    public let outcome: LabsBoardOutcome
    public let terminalReason: String?
    public init(outcome: LabsBoardOutcome = .ongoing, terminalReason: String? = nil) {
        (self.outcome, self.terminalReason) = (outcome, terminalReason)
    }
}
public enum LabsBoardError: Error, Equatable, Sendable {
    case invalidBoard, gameAlreadyFinished
    case illegalMove(reason: String)
    case invalidReplayIndex(Int), emptyJournalField(String)
    case staleSession(expected: UInt64, actual: UInt64)
}
public enum LabsBoardKey: String, Codable, Equatable, Hashable, Sendable {
    case up, down, left, right, w, a, s, d, enter, escape, stepBack, stepForward, replayStart, replayEnd
}

public struct LabsJournalEntry: Codable, Equatable, Hashable, Identifiable, Sendable {
    public var id: String { "\(campaignID):\(stepID)" }
    public let campaignID: String
    public let stepID: String
    public let hypothesis: String
    public let runSummary: String
    public let takeaway: String
    public let updatedAtMs: Int64

    public init(
        campaignID: String, stepID: String, hypothesis: String,
        runSummary: String, takeaway: String, updatedAtMs: Int64
    ) {
        (self.campaignID, self.stepID) = (campaignID, stepID)
        (self.hypothesis, self.runSummary, self.takeaway, self.updatedAtMs) = (hypothesis, runSummary, takeaway, updatedAtMs)
    }
}

public struct LabsBoardEnvState: Codable, Equatable, Hashable, Sendable {
    public let initialEncoding: String
    public let actions: [Int]

    public init(initialEncoding: String, actions: [Int] = []) {
        (self.initialEncoding, self.actions) = (initialEncoding, actions)
    }
}

public struct LabsBoardSnapshot: Codable, Equatable, Hashable, Sendable {
    public let kind: LabsBoardKind
    public let sideToMove: LabsBoardSide
    public let pieces: [LabsBoardPiece]
    public let ply: Int
    public let halfMoveClock: Int
    public let status: LabsBoardStatus
    public private(set) var envState: LabsBoardEnvState?
    public var outcome: LabsBoardOutcome { status.outcome }
    public var terminalReason: String? { status.terminalReason }
    public init(
        kind: LabsBoardKind, sideToMove: LabsBoardSide, pieces: [LabsBoardPiece],
        ply: Int = 0, halfMoveClock: Int = 0, status: LabsBoardStatus = LabsBoardStatus()
    ) {
        (self.kind, self.sideToMove) = (kind, sideToMove)
        self.pieces = pieces.sorted { $0.coord < $1.coord }
        (self.ply, self.halfMoveClock, self.status, self.envState) = (ply, halfMoveClock, status, nil)
    }
    public func withEnvState(_ state: LabsBoardEnvState?) -> LabsBoardSnapshot {
        var copy = self; copy.envState = state; return copy
    }
    public func piece(at coord: LabsBoardCoord) -> LabsBoardPiece? {
        pieces.first { $0.row == coord.row && $0.col == coord.col }
    }
}

public struct LabsBoardSession: Codable, Equatable, Sendable {
    public let sessionID: String
    public let kind: LabsBoardKind
    public private(set) var revision: UInt64
    public private(set) var current: LabsBoardSnapshot
    public private(set) var history: [LabsBoardSnapshot]
    public private(set) var moves: [LabsBoardMove]
    public private(set) var replayIndex: Int
    public private(set) var cursor: LabsBoardCoord
    public private(set) var selectedOrigin: LabsBoardCoord?
    public private(set) var journal: [LabsJournalEntry]

    public init(sessionID: String, kind: LabsBoardKind) {
        self.init(sessionID: sessionID, initial: LabsBoardRules.initialSnapshot(for: kind))
    }

    public init(sessionID: String, initial: LabsBoardSnapshot) {
        let evaluated = LabsBoardRules.evaluateOutcome(initial)
        (self.sessionID, self.kind, self.revision) = (sessionID, evaluated.kind, 0)
        (self.current, self.history, self.moves, self.replayIndex) = (evaluated, [evaluated], [], 0)
        self.cursor = LabsBoardCoord(row: evaluated.kind.rows / 2, col: evaluated.kind.columns / 2)
        (self.selectedOrigin, self.journal) = (nil, [])
    }

    public var isReplaying: Bool { replayIndex != history.count - 1 }
    public func displayedSnapshot() -> LabsBoardSnapshot { history[max(0, min(history.count - 1, replayIndex))] }
    public func legalMoves() -> [LabsBoardMove] { LabsBoardRules.legalMoves(for: current) }
    public mutating func moveCursor(to coord: LabsBoardCoord) { if coord.isInside(kind) { cursor = coord } }

    public mutating func seekReplay(to index: Int) throws(LabsBoardError) {
        guard index >= 0 && index < history.count else { throw .invalidReplayIndex(index) }
        (replayIndex, selectedOrigin) = (index, nil)
    }

    @discardableResult
    public mutating func applyMove(_ move: LabsBoardMove, expectedRevision: UInt64? = nil) throws(LabsBoardError) -> LabsBoardMove {
        if let expectedRevision, expectedRevision != revision {
            throw .staleSession(expected: expectedRevision, actual: revision)
        }
        guard !current.outcome.isTerminal else { throw .gameAlreadyFinished }
        let (next, canonical) = try LabsBoardRules.apply(move, to: current)
        current = next
        history.append(next)
        moves.append(canonical)
        revision += 1
        (replayIndex, selectedOrigin) = (history.count - 1, nil)
        return canonical
    }

    @discardableResult
    public mutating func handleKey(_ key: LabsBoardKey) throws(LabsBoardError) -> LabsBoardMove? {
        switch key {
        case .up, .w: cursor = LabsBoardCoord(row: max(0, cursor.row - 1), col: cursor.col)
        case .down, .s: cursor = LabsBoardCoord(row: min(kind.rows - 1, cursor.row + 1), col: cursor.col)
        case .left, .a: cursor = LabsBoardCoord(row: cursor.row, col: max(0, cursor.col - 1))
        case .right, .d: cursor = LabsBoardCoord(row: cursor.row, col: min(kind.columns - 1, cursor.col + 1))
        case .escape: (selectedOrigin, replayIndex) = (nil, history.count - 1)
        case .stepBack: (replayIndex, selectedOrigin) = (max(0, replayIndex - 1), nil)
        case .stepForward: (replayIndex, selectedOrigin) = (min(history.count - 1, replayIndex + 1), nil)
        case .replayStart: (replayIndex, selectedOrigin) = (0, nil)
        case .replayEnd: (replayIndex, selectedOrigin) = (history.count - 1, nil)
        case .enter: return try handleEnterKey()
        }
        return nil
    }

    @discardableResult
    public mutating func recordJournalEntry(
        campaignID: String, stepID: String,
        hypothesis: String, runSummary: String, takeaway: String, timestampMs: Int64
    ) throws(LabsBoardError) -> LabsJournalEntry {
        let h = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        let r = runSummary.trimmingCharacters(in: .whitespacesAndNewlines)
        let t = takeaway.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !h.isEmpty else { throw .emptyJournalField("hypothesis") }
        guard !r.isEmpty else { throw .emptyJournalField("runSummary") }
        guard !t.isEmpty else { throw .emptyJournalField("takeaway") }
        let entry = LabsJournalEntry(campaignID: campaignID, stepID: stepID, hypothesis: h, runSummary: r, takeaway: t, updatedAtMs: timestampMs)
        if let idx = journal.firstIndex(where: { $0.id == entry.id }) { journal[idx] = entry } else { journal.append(entry) }
        return entry
    }

    public mutating func planEnterMove() throws(LabsBoardError) -> LabsBoardMove? {
        if isReplaying { (replayIndex, selectedOrigin) = (history.count - 1, nil); return nil }
        guard !current.outcome.isTerminal else { throw .gameAlreadyFinished }
        if !kind.requiresOrigin {
            let move = LabsBoardMove(from: nil, to: cursor)
            guard legalMoves().contains(where: { $0.to == move.to }) else {
                throw .illegalMove(reason: "illegal_\(kind.rawValue)_move")
            }
            return move
        }
        if let origin = selectedOrigin {
            if origin == cursor { selectedOrigin = nil; return nil }
            guard let matched = legalMoves().first(where: { $0.from == origin && $0.to == cursor }) else {
                throw .illegalMove(reason: "illegal_\(kind.rawValue)_move")
            }
            selectedOrigin = nil
            return matched
        }
        guard let piece = current.piece(at: cursor), piece.side == current.sideToMove else {
            throw .illegalMove(reason: "no_friendly_piece_at_cursor")
        }
        selectedOrigin = cursor
        return nil
    }

    private mutating func handleEnterKey() throws(LabsBoardError) -> LabsBoardMove? {
        if isReplaying { (replayIndex, selectedOrigin) = (history.count - 1, nil); return nil }
        if !kind.requiresOrigin { return try applyMove(LabsBoardMove(from: nil, to: cursor)) }
        if let origin = selectedOrigin {
            if origin == cursor { selectedOrigin = nil; return nil }
            return try applyMove(LabsBoardMove(from: origin, to: cursor))
        }
        guard let piece = current.piece(at: cursor), piece.side == current.sideToMove else {
            throw .illegalMove(reason: "no_friendly_piece_at_cursor")
        }
        selectedOrigin = cursor
        return nil
    }
}

enum LabsBoardRules {
    static func initialSnapshot(for kind: LabsBoardKind) -> LabsBoardSnapshot {
        switch kind {
        case .chess: chessInitial(); case .draughts: draughtsInitial()
        case .hex: LabsBoardSnapshot(kind: .hex, sideToMove: .first, pieces: [])
        case .othello: othelloInitial(); case .nim: nimInitial()
        case .connect4: LabsBoardSnapshot(kind: .connect4, sideToMove: .first, pieces: [])
        }
    }
    static func apply(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        guard move.to.isInside(s.kind) else { throw .illegalMove(reason: "destination_out_of_bounds") }
        switch s.kind {
        case .chess: return try applyChess(move, to: s); case .draughts: return try applyDraughts(move, to: s)
        case .hex: return try applyHex(move, to: s); case .othello: return try applyOthello(move, to: s)
        case .nim: return try applyNim(move, to: s); case .connect4: return try applyConnect4(move, to: s)
        }
    }
    static func legalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] {
        guard !s.outcome.isTerminal else { return [] }
        switch s.kind {
        case .chess: return chessLegalMoves(for: s); case .draughts: return draughtsLegalMoves(for: s)
        case .hex: return hexLegalMoves(for: s); case .othello: return othelloLegalMoves(for: s, side: s.sideToMove)
        case .nim: return nimLegalMoves(for: s); case .connect4: return connect4LegalMoves(for: s)
        }
    }
    static func evaluateOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot {
        guard !s.outcome.isTerminal else { return s }
        switch s.kind {
        case .chess: return evaluateChessOutcome(s); case .draughts: return evaluateDraughtsOutcome(s)
        case .hex: return evaluateHexOutcome(s); case .othello: return evaluateOthelloOutcome(s)
        case .nim: return s; case .connect4: return evaluateConnect4Outcome(s)
        }
    }

    static func makeMove(from: LabsBoardCoord, to: LabsBoardCoord, promotion: String?, kind: LabsBoardKind) -> LabsBoardMove {
        LabsBoardMove(from: from, to: to, promotion: promotion, notation: "\(from.notation(in: kind))\(to.notation(in: kind))\(promotion?.lowercased() ?? "")")
    }

    static func withOutcome(_ s: LabsBoardSnapshot, outcome: LabsBoardOutcome, reason: String) -> LabsBoardSnapshot {
        LabsBoardSnapshot(kind: s.kind, sideToMove: s.sideToMove, pieces: s.pieces, ply: s.ply, halfMoveClock: s.halfMoveClock, status: LabsBoardStatus(outcome: outcome, terminalReason: reason))
    }
}

private enum LabsEnvBoardAdapter {
    static let chessPieceNames = ["", "P", "N", "B", "R", "Q", "K"]

    static func chessInitial() -> LabsBoardSnapshot {
        let env = Chess()
        return chessSnapshot(from: env, envState: LabsBoardEnvState(initialEncoding: env.fen), ply: 0)
    }

    static func applyChess(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        guard let from = move.from, from.isInside(.chess) else { throw .illegalMove(reason: "chess_origin_required") }
        let initial = s.envState?.initialEncoding ?? synthesizeChessFEN(from: s)
        let priorActions = s.envState?.actions ?? []
        var env = try reconstructChess(initial: initial, actions: priorActions)
        let matches = env.legalMovesUCI.compactMap { entry -> (Int, LabsBoardMove)? in
            guard let parsed = chessMove(fromUCI: entry.uci), parsed.from == from, parsed.to == move.to else { return nil }
            return (entry.action, parsed)
        }
        let chosen = move.promotion.map { req in matches.first { $0.1.promotion?.lowercased() == req.lowercased() } } ?? (matches.first { $0.1.promotion == "q" } ?? matches.first)
        guard let (action, canonical) = chosen else { throw .illegalMove(reason: "illegal_chess_move") }
        do { _ = try env.step(action) } catch { throw .illegalMove(reason: "illegal_chess_move") }
        return (chessSnapshot(from: env, envState: LabsBoardEnvState(initialEncoding: initial, actions: priorActions + [action]), ply: s.ply + 1), canonical)
    }
    static func chessLegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] {
        guard let env = try? reconstructChess(initial: s.envState?.initialEncoding ?? synthesizeChessFEN(from: s), actions: s.envState?.actions ?? []) else { return [] }
        return env.legalMovesUCI.compactMap { chessMove(fromUCI: $0.uci) }
    }
    static func evaluateChessOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot {
        let initial = s.envState?.initialEncoding ?? synthesizeChessFEN(from: s)
        let actions = s.envState?.actions ?? []
        guard let env = try? reconstructChess(initial: initial, actions: actions) else { return s }
        return chessSnapshot(from: env, envState: LabsBoardEnvState(initialEncoding: initial, actions: actions), ply: s.ply)
    }
    static func reconstructChess(initial: String, actions: [Int]) throws(LabsBoardError) -> Chess {
        var env: Chess
        do { env = try Chess(fen: initial) } catch { throw .invalidBoard }
        for action in actions { do { _ = try env.step(action) } catch { throw .invalidBoard } }
        return env
    }

    static func chessSnapshot(from env: Chess, envState: LabsBoardEnvState, ply: Int) -> LabsBoardSnapshot {
        let pieces: [LabsBoardPiece] = (0..<64).compactMap { sq in
            guard let bp = env.boardPiece(atAbsoluteSquare: sq) else { return nil }
            let idx = Int(bp.kind)
            guard idx > 0, idx < chessPieceNames.count else { return nil }
            return LabsBoardPiece(row: 7 - (sq / 8), col: sq % 8, side: bp.isWhite ? .first : .second, piece: chessPieceNames[idx])
        }
        return LabsBoardSnapshot(kind: .chess, sideToMove: env.whiteToMove ? .first : .second, pieces: pieces, ply: ply, halfMoveClock: Int(env.halfmoveClock), status: chessStatus(for: env)).withEnvState(envState)
    }
    private static func chessStatus(for env: Chess) -> LabsBoardStatus {
        switch env.outcome {
        case .ongoing, .solved: return LabsBoardStatus()
        case .sideToMoveLost: return LabsBoardStatus(outcome: env.whiteToMove ? .secondWon : .firstWon, terminalReason: "checkmate")
        case .draw:
            if !env.hasAnyLegalMove && !env.isChecked { return LabsBoardStatus(outcome: .stalemate, terminalReason: "stalemate") }
            if Int(env.halfmoveClock) >= Chess.drawAfterHalfmoves { return LabsBoardStatus(outcome: .draw, terminalReason: "fifty_move_rule") }
            if env.repetitions >= Chess.drawAfterRepetitions { return LabsBoardStatus(outcome: .draw, terminalReason: "threefold_repetition") }
            return LabsBoardStatus(outcome: .draw, terminalReason: "insufficient_material")
        }
    }

    static func chessMove(fromUCI uci: String) -> LabsBoardMove? {
        let bytes = Array(uci.utf8)
        guard bytes.count == 4 || bytes.count == 5 else { return nil }
        let (fc, fr, tc, tr) = (Int(bytes[0]) - 97, 7 - (Int(bytes[1]) - 49), Int(bytes[2]) - 97, 7 - (Int(bytes[3]) - 49))
        guard (0..<8).contains(fc), (0..<8).contains(fr), (0..<8).contains(tc), (0..<8).contains(tr) else { return nil }
        return LabsBoardMove(from: LabsBoardCoord(row: fr, col: fc), to: LabsBoardCoord(row: tr, col: tc), promotion: bytes.count == 5 ? String(UnicodeScalar(bytes[4])) : nil, notation: uci)
    }
    static func synthesizeChessFEN(from s: LabsBoardSnapshot) -> String {
        let ranks = (0..<8).map { row -> String in
            var (line, empty) = ("", 0)
            for col in 0..<8 {
                if let p = s.piece(at: LabsBoardCoord(row: row, col: col)) {
                    if empty > 0 { line.append(String(empty)); empty = 0 }
                    line.append(p.side == .first ? p.piece.uppercased() : p.piece.lowercased())
                } else { empty += 1 }
            }
            return empty > 0 ? line + String(empty) : line
        }
        return "\(ranks.joined(separator: "/")) \(s.sideToMove == .first ? "w" : "b") - - \(max(0, s.halfMoveClock)) \(max(1, s.ply / 2 + 1))"
    }
}

private extension LabsEnvBoardAdapter {
    static func draughtsInitial() -> LabsBoardSnapshot {
        let env = Draughts100()
        return draughtsSnapshot(from: env, envState: LabsBoardEnvState(initialEncoding: env.pdn), ply: 0)
    }
    static func applyDraughts(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        guard let from = move.from, from.isInside(.draughts) else { throw .illegalMove(reason: "draughts_origin_required") }
        let initial = s.envState?.initialEncoding ?? synthesizeDraughtsPDN(from: s)
        let priorActions = s.envState?.actions ?? []
        var env = try reconstructDraughts(initial: initial, actions: priorActions)
        guard let (action, canonical) = env.legalMovesPDN.compactMap({ entry -> (Int, LabsBoardMove)? in
            guard let (f, t) = draughtsCoords(fromPDNMove: entry.notation), f == from, t == move.to else { return nil }
            return (entry.action, LabsBoardMove(from: f, to: t, notation: entry.notation))
        }).first else { throw .illegalMove(reason: "illegal_draughts_move") }
        do { _ = try env.step(action) } catch { throw .illegalMove(reason: "illegal_draughts_move") }
        return (draughtsSnapshot(from: env, envState: LabsBoardEnvState(initialEncoding: initial, actions: priorActions + [action]), ply: s.ply + 1), canonical)
    }
    static func draughtsLegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] {
        guard let env = try? reconstructDraughts(initial: s.envState?.initialEncoding ?? synthesizeDraughtsPDN(from: s), actions: s.envState?.actions ?? []) else { return [] }
        return env.legalMovesPDN.compactMap { entry in
            guard let (f, t) = draughtsCoords(fromPDNMove: entry.notation) else { return nil }
            return LabsBoardMove(from: f, to: t, notation: entry.notation)
        }
    }
    static func evaluateDraughtsOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot {
        let initial = s.envState?.initialEncoding ?? synthesizeDraughtsPDN(from: s)
        let actions = s.envState?.actions ?? []
        guard let env = try? reconstructDraughts(initial: initial, actions: actions) else { return s }
        return draughtsSnapshot(from: env, envState: LabsBoardEnvState(initialEncoding: initial, actions: actions), ply: s.ply)
    }
    static func reconstructDraughts(initial: String, actions: [Int]) throws(LabsBoardError) -> Draughts100 {
        var env: Draughts100
        do { env = try Draughts100(pdn: initial) } catch { throw .invalidBoard }
        for action in actions { do { _ = try env.step(action) } catch { throw .invalidBoard } }
        return env
    }
    static func draughtsSnapshot(from env: Draughts100, envState: LabsBoardEnvState, ply: Int) -> LabsBoardSnapshot {
        let pieces: [LabsBoardPiece] = (1...50).compactMap { pdnSq in
            guard let dp = env.displayPiece(atPDNSquare: pdnSq), !dp.isCapturedMidTurn,
                  let coord = Draughts100.coordinates(pdnSquare: pdnSq) else { return nil }
            return LabsBoardPiece(row: coord.row, col: coord.col, side: dp.isWhite ? .first : .second, piece: dp.isKing ? "K" : "M")
        }
        return LabsBoardSnapshot(kind: .draughts, sideToMove: env.firstPlayerToMove ? .first : .second, pieces: pieces, ply: ply, halfMoveClock: Int(env.quietPlies), status: draughtsStatus(for: env)).withEnvState(envState)
    }
    private static func draughtsStatus(for env: Draughts100) -> LabsBoardStatus {
        switch env.outcome {
        case .ongoing, .solved: return LabsBoardStatus()
        case .sideToMoveLost: return LabsBoardStatus(outcome: env.firstPlayerToMove ? .secondWon : .firstWon, terminalReason: "no_legal_moves")
        case .draw: return LabsBoardStatus(outcome: .draw, terminalReason: env.repetitions >= Draughts100.drawAfterRepetitions ? "threefold_repetition" : "quiet_plies_draw")
        }
    }
    static func draughtsCoords(fromPDNMove notation: String) -> (LabsBoardCoord, LabsBoardCoord)? {
        let parts = notation.split { $0 == "x" || $0 == "-" }
        guard parts.count == 2, let fromPDN = Int(parts[0]), let toPDN = Int(parts[1]),
              let f = Draughts100.coordinates(pdnSquare: fromPDN), let t = Draughts100.coordinates(pdnSquare: toPDN) else { return nil }
        return (LabsBoardCoord(row: f.row, col: f.col), LabsBoardCoord(row: t.row, col: t.col))
    }
    static func synthesizeDraughtsPDN(from s: LabsBoardSnapshot) -> String {
        let white = s.pieces.filter { $0.side == .first }.compactMap { p in Draughts100.pdnSquare(fromCoordinates: p.row, col: p.col).map { p.piece == "K" ? "K\($0)" : "\($0)" } }
        let black = s.pieces.filter { $0.side == .second }.compactMap { p in Draughts100.pdnSquare(fromCoordinates: p.row, col: p.col).map { p.piece == "K" ? "K\($0)" : "\($0)" } }
        return "\(s.sideToMove == .first ? "W" : "B"):W\(white.joined(separator: ",")):B\(black.joined(separator: ","))"
    }
}

private extension LabsBoardRules {
    static func chessInitial() -> LabsBoardSnapshot { LabsEnvBoardAdapter.chessInitial() }
    static func applyChess(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) { try LabsEnvBoardAdapter.applyChess(move, to: s) }
    static func evaluateChessOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot { LabsEnvBoardAdapter.evaluateChessOutcome(s) }
    static func chessLegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] { LabsEnvBoardAdapter.chessLegalMoves(for: s) }
    static func draughtsInitial() -> LabsBoardSnapshot { LabsEnvBoardAdapter.draughtsInitial() }
    static func applyDraughts(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) { try LabsEnvBoardAdapter.applyDraughts(move, to: s) }
    static func evaluateDraughtsOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot { LabsEnvBoardAdapter.evaluateDraughtsOutcome(s) }
    static func draughtsLegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] { LabsEnvBoardAdapter.draughtsLegalMoves(for: s) }

    static func applyHex(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        guard s.piece(at: move.to) == nil else { throw .illegalMove(reason: "hex_cell_occupied") }
        let pieces = s.pieces + [LabsBoardPiece(row: move.to.row, col: move.to.col, side: s.sideToMove, piece: s.sideToMove == .first ? "X" : "O")]
        return (evaluateHexOutcome(LabsBoardSnapshot(kind: .hex, sideToMove: s.sideToMove.opponent, pieces: pieces, ply: s.ply + 1)), LabsBoardMove(from: nil, to: move.to, notation: move.to.notation(in: .hex)))
    }

    static func hexLegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] {
        (0..<7).flatMap { r in (0..<7).compactMap { c in
            let coord = LabsBoardCoord(row: r, col: c)
            return s.piece(at: coord) == nil ? LabsBoardMove(from: nil, to: coord, notation: coord.notation(in: .hex)) : nil
        }}
    }

    static func evaluateHexOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot {
        if hexConnected(side: .first, in: s) { return withOutcome(s, outcome: .firstWon, reason: "hex_bridge_connected") }
        if hexConnected(side: .second, in: s) { return withOutcome(s, outcome: .secondWon, reason: "hex_bridge_connected") }
        return s
    }

    static func hexConnected(side: LabsBoardSide, in s: LabsBoardSnapshot) -> Bool {
        let owned = Set(s.pieces.filter { $0.side == side }.map(\.coord))
        var queue = owned.filter { side == .first ? $0.row == 0 : $0.col == 0 }
        var visited = Set(queue)
        let dirs = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]
        while let current = queue.popFirst() {
            if (side == .first && current.row == 6) || (side == .second && current.col == 6) { return true }
            for (dr, dc) in dirs {
                let next = LabsBoardCoord(row: current.row + dr, col: current.col + dc)
                if owned.contains(next) && visited.insert(next).inserted { queue.insert(next) }
            }
        }
        return false
    }
}

private extension LabsBoardRules {
    static func othelloInitial() -> LabsBoardSnapshot {
        LabsBoardSnapshot(kind: .othello, sideToMove: .first, pieces: [
            LabsBoardPiece(row: 3, col: 3, side: .second, piece: "O"), LabsBoardPiece(row: 3, col: 4, side: .first, piece: "X"),
            LabsBoardPiece(row: 4, col: 3, side: .first, piece: "X"), LabsBoardPiece(row: 4, col: 4, side: .second, piece: "O"),
        ])
    }

    static func othelloFlips(at coord: LabsBoardCoord, side: LabsBoardSide, in s: LabsBoardSnapshot) -> [LabsBoardCoord] {
        guard s.piece(at: coord) == nil else { return [] }
        let dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        var all: [LabsBoardCoord] = []
        for (dr, dc) in dirs {
            var line: [LabsBoardCoord] = []
            var (r, c) = (coord.row + dr, coord.col + dc)
            while r >= 0 && r < 8 && c >= 0 && c < 8 {
                let next = LabsBoardCoord(row: r, col: c)
                guard let piece = s.piece(at: next) else { line.removeAll(); break }
                if piece.side == side { all.append(contentsOf: line); break }
                line.append(next)
                (r, c) = (r + dr, c + dc)
            }
        }
        return all
    }

    static func othelloLegalMoves(for s: LabsBoardSnapshot, side: LabsBoardSide) -> [LabsBoardMove] {
        (0..<8).flatMap { r in (0..<8).compactMap { c in
            let coord = LabsBoardCoord(row: r, col: c)
            return othelloFlips(at: coord, side: side, in: s).isEmpty ? nil : LabsBoardMove(from: nil, to: coord, notation: coord.notation(in: .othello))
        }}
    }

    static func applyOthello(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        let flips = Set(othelloFlips(at: move.to, side: s.sideToMove, in: s))
        guard !flips.isEmpty else { throw .illegalMove(reason: "othello_no_flips") }
        let sym = s.sideToMove == .first ? "X" : "O"
        var pieces = s.pieces.map { flips.contains($0.coord) ? LabsBoardPiece(row: $0.row, col: $0.col, side: s.sideToMove, piece: sym) : $0 }
        pieces.append(LabsBoardPiece(row: move.to.row, col: move.to.col, side: s.sideToMove, piece: sym))
        return (evaluateOthelloOutcome(LabsBoardSnapshot(kind: .othello, sideToMove: s.sideToMove.opponent, pieces: pieces, ply: s.ply + 1)), LabsBoardMove(from: nil, to: move.to, notation: move.to.notation(in: .othello)))
    }

    static func evaluateOthelloOutcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot {
        if !othelloLegalMoves(for: s, side: s.sideToMove).isEmpty { return s }
        let passed = LabsBoardSnapshot(kind: .othello, sideToMove: s.sideToMove.opponent, pieces: s.pieces, ply: s.ply)
        if !othelloLegalMoves(for: passed, side: passed.sideToMove).isEmpty { return passed }
        let first = s.pieces.filter { $0.side == .first }.count
        let second = s.pieces.filter { $0.side == .second }.count
        return first != second
            ? withOutcome(s, outcome: first > second ? .firstWon : .secondWon, reason: "disc_majority")
            : withOutcome(s, outcome: .draw, reason: "equal_discs")
    }

    static func nimInitial() -> LabsBoardSnapshot {
        var pieces: [LabsBoardPiece] = []
        for (row, size) in [1, 3, 5, 7].enumerated() {
            for col in 0..<size { pieces.append(LabsBoardPiece(row: row, col: col, side: .first, piece: "S")) }
        }
        return LabsBoardSnapshot(kind: .nim, sideToMove: .first, pieces: pieces)
    }

    static func nimLegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] {
        s.pieces.map { LabsBoardMove(from: nil, to: $0.coord, notation: "h\($0.row + 1):\($0.col)") }
    }

    static func applyNim(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        guard s.piece(at: move.to) != nil else { throw .illegalMove(reason: "nim_empty_cell") }
        let rem = s.pieces.filter { $0.row != move.to.row || $0.col < move.to.col }
        let status = rem.isEmpty ? LabsBoardStatus(outcome: s.sideToMove == .first ? .firstWon : .secondWon, terminalReason: "last_stone_taken") : LabsBoardStatus()
        return (LabsBoardSnapshot(kind: .nim, sideToMove: s.sideToMove.opponent, pieces: rem, ply: s.ply + 1, status: status), LabsBoardMove(from: nil, to: move.to, notation: "h\(move.to.row + 1):\(move.to.col)"))
    }

    static func connect4LegalMoves(for s: LabsBoardSnapshot) -> [LabsBoardMove] {
        (0..<7).compactMap { col in connect4DropRow(col: col, in: s).map { LabsBoardMove(from: nil, to: LabsBoardCoord(row: $0, col: col), notation: "c\(col + 1)") } }
    }

    static func applyConnect4(_ move: LabsBoardMove, to s: LabsBoardSnapshot) throws(LabsBoardError) -> (LabsBoardSnapshot, LabsBoardMove) {
        guard let dropRow = connect4DropRow(col: move.to.col, in: s) else { throw .illegalMove(reason: "connect4_column_full") }
        let landed = LabsBoardCoord(row: dropRow, col: move.to.col)
        let pieces = s.pieces + [LabsBoardPiece(row: landed.row, col: landed.col, side: s.sideToMove, piece: s.sideToMove == .first ? "X" : "O")]
        return (evaluateConnect4Outcome(LabsBoardSnapshot(kind: .connect4, sideToMove: s.sideToMove.opponent, pieces: pieces, ply: s.ply + 1)), LabsBoardMove(from: nil, to: landed, notation: "c\(landed.col + 1)"))
    }

    static func connect4DropRow(col: Int, in s: LabsBoardSnapshot) -> Int? {
        for row in stride(from: 5, through: 0, by: -1) where s.piece(at: LabsBoardCoord(row: row, col: col)) == nil { return row }
        return nil
    }

    static func evaluateConnect4Outcome(_ s: LabsBoardSnapshot) -> LabsBoardSnapshot {
        let dirs = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for p in s.pieces {
            for (dr, dc) in dirs where (0..<4).allSatisfy({ s.piece(at: LabsBoardCoord(row: p.row + dr * $0, col: p.col + dc * $0))?.side == p.side }) {
                return withOutcome(s, outcome: p.side == .first ? .firstWon : .secondWon, reason: "four_in_a_row")
            }
        }
        return s.pieces.count == 42 ? withOutcome(s, outcome: .draw, reason: "board_full") : s
    }
}
