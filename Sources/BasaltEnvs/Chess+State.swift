extension Chess {
    mutating func play(_ move: ChessMove) {
        let piece = board[Int(move.from)]
        let isCastle = move.kind == .castleKingSide || move.kind == .castleQueenSide
        let captures = (!isCastle && board[Int(move.to)] != 0) || move.kind == .enPassant
        Self.apply(move, to: &board)
        if piece == ChessPiece.king { castling &= ~3 }
        if move.from == castlingFiles[0] { castling &= ~1 }
        if move.from == castlingFiles[1] { castling &= ~2 }
        if !isCastle {
            if move.to == 56 + castlingFiles[2] { castling &= ~4 }
            if move.to == 56 + castlingFiles[3] { castling &= ~8 }
        }
        enPassantSquare = move.kind == .doublePush ? Int8(move.from) + 8 : -1
        if piece == ChessPiece.pawn || captures {
            halfmoveClock = 0
            historyCount = 0
        } else {
            halfmoveClock = halfmoveClock < 250 ? halfmoveClock + 1 : 250
        }
        flip()
        if enPassantSquare >= 0, !hasLegalEnPassant { enPassantSquare = -1 }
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
        let f0 = castlingFiles[0]
        let f1 = castlingFiles[1]
        castlingFiles[0] = castlingFiles[2]
        castlingFiles[1] = castlingFiles[3]
        castlingFiles[2] = f0
        castlingFiles[3] = f1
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
        if enPassantSquare >= 0 { hash ^= keys[64 * 13 + 16 + Int(enPassantSquare) % 8] }
        return hash
    }

    mutating func recordPosition() {
        guard historyCount < 101 else { return }
        history[historyCount] = positionHash
        historyCount += 1
    }

    var hasInsufficientMaterial: Bool {
        var knights = 0
        var darkBishops = 0
        var lightBishops = 0
        for square in 0 ..< 64 {
            let piece = board[square] > ChessPiece.opponent ? board[square] - ChessPiece.opponent : board[square]
            switch piece {
            case 0, ChessPiece.king: continue
            case ChessPiece.knight: knights += 1
            case ChessPiece.bishop:
                if (square / 8 + square % 8) % 2 == 0 {
                    darkBishops += 1
                } else {
                    lightBishops += 1
                }
            default: return false
            }
        }
        return knights + darkBishops + lightBishops <= 1 || (knights == 0 && (darkBishops == 0 || lightBishops == 0))
    }

    public func isTactical(_ action: Int) -> Bool {
        guard let target = ChessMove.target(ofAction: action) else { return false }
        let piece = board[action / 73]
        guard Self.isOwn(piece) else { return false }
        let pawnEvent = piece == ChessPiece.pawn && (target / 8 == 7 || target == Int(enPassantSquare))
        return Self.isOpponent(board[target]) || pawnEvent
    }

    func evaluateOutcome() -> EnvOutcome {
        if !hasLegalMove { return isInCheck ? .sideToMoveLost : .draw }
        let drawn =
            Int(halfmoveClock) >= Self.drawAfterHalfmoves || repetitions >= Self.drawAfterRepetitions
            || hasInsufficientMaterial
        return drawn ? .draw : .ongoing
    }
}
