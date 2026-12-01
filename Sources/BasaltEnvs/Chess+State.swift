extension Chess {
    mutating func play(_ move: ChessMove) {
        let piece = board[Int(move.from)]
        let captures = board[Int(move.to)] != 0 || move.kind == .enPassant
        Self.apply(move, to: &board)
        if piece == ChessPiece.king { castling &= ~3 }
        if move.from == 7 { castling &= ~1 }
        if move.from == 0 { castling &= ~2 }
        if move.to == 63 { castling &= ~4 }
        if move.to == 56 { castling &= ~8 }
        enPassantSquare = move.kind == .doublePush ? Int8(move.from) + 8 : -1
        if piece == ChessPiece.pawn || captures {
            halfmoveClock = 0
            historyCount = 0
        } else {
            halfmoveClock = min(halfmoveClock + 1, 250)
        }
        flip()
        recordPosition()
    }

    mutating func flip() {
        for rank in 0 ..< 4 {
            for file in 0 ..< 8 {
                let low = rank * 8 + file
                let high = (7 - rank) * 8 + file
                let lower = Self.recolored(board[low])
                board[low] = Self.recolored(board[high])
                board[high] = lower
            }
        }
        castling = (castling & 3) << 2 | castling >> 2
        if enPassantSquare >= 0 { enPassantSquare ^= 56 }
        whiteToMove.toggle()
    }

    static func recolored(_ piece: UInt8) -> UInt8 {
        guard piece != 0 else { return 0 }
        return piece > ChessPiece.opponent ? piece - ChessPiece.opponent : piece + ChessPiece.opponent
    }

    var positionHash: UInt64 {
        let keys = ChessGeometry.hashKeys
        var hash = whiteToMove ? keys[64 * 13 + 25] : 0
        for square in 0 ..< 64 where board[square] != 0 {
            hash ^= keys[square * 13 + Int(board[square])]
        }
        hash ^= keys[64 * 13 + Int(castling)]
        if enPassantSquare >= 0, canCaptureEnPassant { hash ^= keys[64 * 13 + 16 + Int(enPassantSquare) % 8] }
        return hash
    }

    private var canCaptureEnPassant: Bool {
        let target = Int(enPassantSquare)
        let file = target % 8
        return (file > 0 && board[target - 9] == ChessPiece.pawn) || (file < 7 && board[target - 7] == ChessPiece.pawn)
    }

    mutating func recordPosition() {
        guard historyCount < 100 else { return }
        history[historyCount] = positionHash
        historyCount += 1
    }

    var hasInsufficientMaterial: Bool {
        var minors = 0
        for square in 0 ..< 64 {
            let piece = board[square] > ChessPiece.opponent ? board[square] - ChessPiece.opponent : board[square]
            switch piece {
            case 0, ChessPiece.king: continue
            case ChessPiece.knight, ChessPiece.bishop: minors += 1
            default: return false
            }
        }
        return minors <= 1
    }

    func evaluateOutcome() -> EnvOutcome {
        if !hasLegalMove { return isInCheck ? .won : .draw }
        let drawn =
            Int(halfmoveClock) >= Self.drawAfterHalfmoves || repetitions >= Self.drawAfterRepetitions
            || hasInsufficientMaterial
        return drawn ? .draw : .ongoing
    }
}
