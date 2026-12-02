extension Chess {
    public var fen: String {
        let mirror = whiteToMove ? 0 : 56
        var rows: [String] = []
        rows.reserveCapacity(8)
        for rank in stride(from: 7, through: 0, by: -1) {
            var line = ""
            var empty = 0
            for file in 0 ..< 8 {
                let piece = board[(rank * 8 + file) ^ mirror]
                if piece == 0 {
                    empty += 1
                    continue
                }
                if empty > 0 {
                    line += String(empty)
                    empty = 0
                }
                line.append(Self.fenCharacter(for: piece, whitePerspective: whiteToMove))
            }
            if empty > 0 { line += String(empty) }
            rows.append(line)
        }
        let side = whiteToMove ? "w" : "b"
        let rights = Self.fenCastling(castling: castling, whitePerspective: whiteToMove)
        let ep: String
        if enPassantSquare >= 0 {
            ep = Self.squareName(Int(enPassantSquare) ^ mirror)
        } else {
            ep = "-"
        }
        return "\(rows.joined(separator: "/")) \(side) \(rights) \(ep) \(halfmoveClock) 1"
    }

    public func uci(forAction action: Int) -> String? {
        let moves = legalMoves()
        let mirror = whiteToMove ? 0 : 56
        for index in 0 ..< moves.count where moves[index].action == action {
            let move = moves[index]
            var result = Self.squareName(Int(move.from) ^ mirror) + Self.squareName(Int(move.to) ^ mirror)
            if move.promotion > 0 {
                result.append(Self.fenCharacter(for: move.promotion, whitePerspective: false))
            }
            return result
        }
        return nil
    }

    public var legalMovesUCI: [(action: Int, uci: String)] {
        let moves = legalMoves()
        let mirror = whiteToMove ? 0 : 56
        var result: [(action: Int, uci: String)] = []
        result.reserveCapacity(moves.count)
        for index in 0 ..< moves.count {
            let move = moves[index]
            var uci = Self.squareName(Int(move.from) ^ mirror) + Self.squareName(Int(move.to) ^ mirror)
            if move.promotion > 0 {
                uci.append(Self.fenCharacter(for: move.promotion, whitePerspective: false))
            }
            result.append((move.action, uci))
        }
        return result
    }

    public func boardPiece(atAbsoluteSquare square: Int) -> (kind: UInt8, isWhite: Bool)? {
        guard (0 ..< 64).contains(square) else { return nil }
        let internalSquare = whiteToMove ? square : (square ^ 56)
        let raw = board[internalSquare]
        guard raw > 0 else { return nil }
        let isOwn = raw <= ChessPiece.king
        let kind = isOwn ? raw : raw - ChessPiece.opponent
        let isWhite = whiteToMove ? isOwn : !isOwn
        return (kind, isWhite)
    }

    private static func fenCharacter(for rawPiece: UInt8, whitePerspective: Bool) -> Character {
        let isOwn = rawPiece <= ChessPiece.king
        let kind = isOwn ? rawPiece : rawPiece - ChessPiece.opponent
        let isUpper = whitePerspective ? isOwn : !isOwn
        let base: Character
        switch kind {
        case ChessPiece.pawn: base = "p"
        case ChessPiece.knight: base = "n"
        case ChessPiece.bishop: base = "b"
        case ChessPiece.rook: base = "r"
        case ChessPiece.queen: base = "q"
        default: base = "k"
        }
        return isUpper ? Character(base.uppercased()) : base
    }

    private static func fenCastling(castling: UInt8, whitePerspective: Bool) -> String {
        let whiteBits = whitePerspective ? (castling & 3) : ((castling >> 2) & 3)
        let blackBits = whitePerspective ? ((castling >> 2) & 3) : (castling & 3)
        var text = ""
        if whiteBits & 1 != 0 { text.append("K") }
        if whiteBits & 2 != 0 { text.append("Q") }
        if blackBits & 1 != 0 { text.append("k") }
        if blackBits & 2 != 0 { text.append("q") }
        return text.isEmpty ? "-" : text
    }

    public static func squareName(_ square: Int) -> String {
        let file = Character(UnicodeScalar(97 + (square % 8))!)
        let rank = Character(UnicodeScalar(49 + (square / 8))!)
        return "\(file)\(rank)"
    }

    public static func verifyMateLine(fen: String, solutionUCI: [String]) -> Int? {
        guard !solutionUCI.isEmpty, solutionUCI.count % 2 == 1 else { return nil }
        guard var position = try? Chess(fen: fen) else { return nil }
        var lastOutcome = EnvOutcome.ongoing
        for uci in solutionUCI {
            guard let action = try? position.action(uci: Substring(uci)),
                  let result = try? position.step(action) else { return nil }
            lastOutcome = result.outcome
        }
        guard lastOutcome == .sideToMoveLost else { return nil }
        return (solutionUCI.count + 1) / 2
    }
}

public struct VerifiedChessPuzzle: Sendable, Codable, Equatable {
    public let id: String
    public let game: String
    public let sideToMove: String
    public let mateIn: Int
    public let rating: Int
    public let fen: String
    public let solutionUCI: [String]
    public let solutionNotation: String

    enum CodingKeys: String, CodingKey {
        case id, game, fen, rating
        case sideToMove = "side_to_move"
        case mateIn = "mate_in"
        case solutionUCI = "solution_uci"
        case solutionNotation = "solution_notation"
    }

    public init(id: String, mateIn: Int, rating: Int, fen: String, solutionUCI: [String]) {
        self.id = id
        self.game = "chess"
        self.sideToMove = "white"
        self.mateIn = mateIn
        self.rating = rating
        self.fen = fen
        self.solutionUCI = solutionUCI
        self.solutionNotation = solutionUCI.joined(separator: " ")
    }
}
