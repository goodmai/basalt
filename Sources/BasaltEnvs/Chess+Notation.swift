extension Chess {
    public init(fen: String) throws(EnvError) {
        let fields = fen.split(separator: " ")
        guard fields.count >= 4 else { throw .malformed("FEN needs at least 4 fields: \(fen)") }
        var squares = InlineArray<64, UInt8>(repeating: 0)
        let ranks = fields[0].split(separator: "/")
        guard ranks.count == 8 else { throw .malformed("FEN needs 8 ranks: \(fen)") }
        for (row, rank) in ranks.enumerated() {
            var file = 0
            for character in rank {
                if let skip = character.wholeNumberValue {
                    file += skip
                    continue
                }
                guard file < 8, let piece = Self.piece(for: character) else { throw .malformed("bad FEN rank: \(rank)") }
                squares[(7 - row) * 8 + file] = piece
                file += 1
            }
            guard file == 8 else { throw .malformed("bad FEN rank: \(rank)") }
        }
        var rights: UInt8 = 0
        for (index, letter) in "KQkq".enumerated() where fields[2].contains(letter) { rights |= 1 << UInt8(index) }
        var enPassant: Int8 = -1
        if fields[3] != "-" {
            guard let square = Self.square(named: fields[3]) else { throw .malformed("bad en passant square: \(fields[3])") }
            enPassant = Int8(square)
        }
        let clock = fields.count > 4 ? UInt8(clamping: Int(fields[4]) ?? 0) : 0
        guard fields[1] == "w" || fields[1] == "b" else { throw .malformed("bad side to move: \(fields[1])") }
        var position = Chess(
            board: squares, castling: rights, enPassantSquare: enPassant, halfmoveClock: clock, whiteToMove: true)
        if fields[1] == "b" {
            position.flip()
            position.historyCount = 0
            position.recordPosition()
            position.outcome = position.evaluateOutcome()
        }
        self = position
    }

    static func piece(for character: Character) -> UInt8? {
        guard let index = "pnbrqk".firstIndex(of: Character(character.lowercased())) else { return nil }
        let piece = UInt8("pnbrqk".distance(from: "pnbrqk".startIndex, to: index)) + 1
        return character.isUppercase ? piece : piece + ChessPiece.opponent
    }

    static func square(named name: Substring) -> Int? {
        let scalars = Array(name.utf8)
        guard scalars.count >= 2, (97 ... 104).contains(scalars[0]), (49 ... 56).contains(scalars[1]) else { return nil }
        return Int(scalars[1] - 49) * 8 + Int(scalars[0] - 97)
    }

    public func action(uci: Substring) throws(EnvError) -> Int {
        guard uci.count >= 4, let from = Self.square(named: uci.prefix(2)),
            let to = Self.square(named: uci.dropFirst(2).prefix(2))
        else { throw .malformed("bad UCI move: \(uci)") }
        var promotion: UInt8 = 0
        if uci.count > 4 {
            guard let piece = Self.piece(for: Character(uci.dropFirst(4).prefix(1).uppercased())) else {
                throw .malformed("bad UCI promotion: \(uci)")
            }
            promotion = piece
        }
        let mirror = whiteToMove ? 0 : 56
        let moves = legalMoves()
        for index in 0 ..< moves.count {
            let move = moves[index]
            if Int(move.from) == from ^ mirror, Int(move.to) == to ^ mirror, move.promotion == promotion {
                return move.action
            }
        }
        throw .illegalAction(-1)
    }
}

public struct ChessPuzzle: Sendable {
    public let identifier: String
    public let start: Chess
    public let solution: [Int]
    public let mateIn: Int

    public var distance: Int { solution.count }

    public init(csvLine: Substring) throws(EnvError) {
        let fields = csvLine.split(separator: ",", omittingEmptySubsequences: false)
        guard fields.count >= 8 else { throw .malformed("puzzle line needs 8 fields") }
        let moves = fields[2].split(separator: " ")
        guard let mate = fields[7].split(separator: " ").compactMap(Self.mateLength).first else {
            throw .malformed("puzzle \(fields[0]) has no mateIn theme")
        }
        let longest = Self.themes.upperBound - 1
        guard moves.count % 2 == 0, mate == longest ? moves.count >= 2 * mate : moves.count == 2 * mate else {
            throw .malformed("puzzle \(fields[0]) has \(moves.count) moves for mate in \(mate)")
        }
        var position = try Chess(fen: String(fields[1]))
        _ = try position.step(try position.action(uci: moves[0]))
        let begin = position
        var actions: [Int] = []
        var last = EnvOutcome.ongoing
        for move in moves.dropFirst() {
            let action = try position.action(uci: move)
            actions.append(action)
            last = try position.step(action).outcome
        }
        guard last == .won else { throw .malformed("puzzle \(fields[0]) does not end in checkmate") }
        identifier = String(fields[0])
        start = begin
        solution = actions
        mateIn = moves.count / 2
    }

    static let themes = 1 ..< 6

    private static func mateLength(_ theme: Substring) -> Int? {
        guard theme.hasPrefix("mateIn"), let length = Int(theme.dropFirst(6)), themes.contains(length) else { return nil }
        return length
    }
}
