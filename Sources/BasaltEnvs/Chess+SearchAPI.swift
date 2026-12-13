public struct ChessSearchMoves: Sendable {
    public var moves: InlineArray<256, ChessMove>
    public private(set) var count: Int

    public init() {
        self.moves = InlineArray(repeating: ChessMove(from: 0, to: 0, promotion: 0, kind: .quiet))
        self.count = 0
    }

    public var isEmpty: Bool { count == 0 }

    public subscript(index: Int) -> ChessMove {
        get { moves[index] }
        set { moves[index] = newValue }
    }

    public mutating func append(_ move: ChessMove) {
        guard count < 256 else { return }
        moves[count] = move
        count += 1
    }

    public mutating func swapAt(_ i: Int, _ j: Int) {
        let tmp = moves[i]
        moves[i] = moves[j]
        moves[j] = tmp
    }
}

extension Chess {
    public var fastZobristHash: UInt64 {
        historyCount > 0 ? history[historyCount - 1] : positionHash
    }

    public var isRuleDraw: Bool {
        Int(halfmoveClock) >= Self.drawAfterHalfmoves || hasInsufficientMaterial
    }

    public var hasAnyLegalMove: Bool {
        hasLegalMove
    }

    public func allSearchMoves() -> ChessSearchMoves {
        let pseudo = pseudoMoves()
        let king = kingSquare
        var out = ChessSearchMoves()
        for index in 0 ..< pseudo.count {
            let move = pseudo[index]
            if isLegalSearchMove(move, king: king) {
                out.append(move)
            }
        }
        return out
    }

    public func tacticalSearchMoves() -> ChessSearchMoves {
        let king = kingSquare
        var out = ChessSearchMoves()
        for sq in 0 ..< 64 {
            let piece = board[sq]
            guard piece != 0 && piece <= ChessPiece.king else { continue }
            switch piece {
            case ChessPiece.pawn: addPawnTacticals(from: sq, king: king, to: &out)
            case ChessPiece.knight: addLeapCaptures(ChessGeometry.knightOffsets, from: sq, king: king, to: &out)
            case ChessPiece.bishop: addSlideCaptures(from: sq, diagonal: true, straight: false, king: king, to: &out)
            case ChessPiece.rook: addSlideCaptures(from: sq, diagonal: false, straight: true, king: king, to: &out)
            case ChessPiece.queen: addSlideCaptures(from: sq, diagonal: true, straight: true, king: king, to: &out)
            case ChessPiece.king: addLeapCaptures(ChessGeometry.directions, from: sq, king: king, to: &out)
            default: break
            }
        }
        return out
    }

    public func applyingSearchMove(_ move: ChessMove) -> Chess {
        var next = self
        next.play(move)
        return next
    }

    public func applyingNullMove() -> Chess {
        var next = self
        next.enPassantSquare = -1
        next.flip()
        next.historyCount = 0
        next.recordPosition()
        return next
    }

    public func isCaptureOrPromotion(_ move: ChessMove) -> Bool {
        if move.promotion != 0 || move.kind == .enPassant { return true }
        if move.kind == .castleKingSide || move.kind == .castleQueenSide { return false }
        return Self.isOpponent(board[Int(move.to)])
    }

    public func capturedPieceKind(for move: ChessMove) -> UInt8 {
        if move.kind == .enPassant { return ChessPiece.pawn }
        if move.kind == .castleKingSide || move.kind == .castleQueenSide { return 0 }
        let target = board[Int(move.to)]
        return target > ChessPiece.opponent ? target - ChessPiece.opponent : 0
    }

    public func uciString(for move: ChessMove) -> String {
        let mirror = whiteToMove ? 0 : 56
        let targetSquare: Int
        if !isChess960 && (move.kind == .castleKingSide || move.kind == .castleQueenSide) {
            targetSquare = move.kind == .castleKingSide ? 6 : 2
        } else {
            targetSquare = Int(move.to)
        }
        var result = Self.squareName(Int(move.from) ^ mirror) + Self.squareName(targetSquare ^ mirror)
        if move.promotion > 0 {
            result.append(Self.fenCharacter(for: move.promotion, whitePerspective: false))
        }
        return result
    }
}

extension Chess {
    private func addPawnTacticals(from sq: Int, king: Int, to out: inout ChessSearchMoves) {
        let rank = sq >> 3
        let file = sq & 7
        guard rank < 7 else { return }
        if rank == 6 && board[sq + 8] == 0 {
            appendLegalPromos(from: sq, to: sq + 8, king: king, out: &out)
        }
        if file > 0 { tryPawnCapture(from: sq, target: sq + 7, rank: rank, king: king, out: &out) }
        if file < 7 { tryPawnCapture(from: sq, target: sq + 9, rank: rank, king: king, out: &out) }
    }

    private func tryPawnCapture(from sq: Int, target: Int, rank: Int, king: Int, out: inout ChessSearchMoves) {
        if Self.isOpponent(board[target]) {
            if rank == 6 {
                appendLegalPromos(from: sq, to: target, king: king, out: &out)
            } else {
                let move = ChessMove(from: UInt8(sq), to: UInt8(target), promotion: 0, kind: .quiet)
                if isLegalSearchMove(move, king: king) { out.append(move) }
            }
        } else if board[target] == 0 && target == Int(enPassantSquare) {
            let move = ChessMove(from: UInt8(sq), to: UInt8(target), promotion: 0, kind: .enPassant)
            if isLegalSearchMove(move, king: king) { out.append(move) }
        }
    }

    private func appendLegalPromos(from sq: Int, to target: Int, king: Int, out: inout ChessSearchMoves) {
        let queenMove = ChessMove(from: UInt8(sq), to: UInt8(target), promotion: ChessPiece.queen, kind: .quiet)
        guard isLegalSearchMove(queenMove, king: king) else { return }
        out.append(queenMove)
        out.append(ChessMove(from: UInt8(sq), to: UInt8(target), promotion: ChessPiece.knight, kind: .quiet))
    }

    private func addLeapCaptures(
        _ offsets: [ChessGeometry.Offset],
        from sq: Int,
        king: Int,
        to out: inout ChessSearchMoves
    ) {
        for offset in offsets {
            guard let target = ChessGeometry.square(sq, offset), Self.isOpponent(board[target]) else { continue }
            let move = ChessMove(from: UInt8(sq), to: UInt8(target), promotion: 0, kind: .quiet)
            if isLegalSearchMove(move, king: king) { out.append(move) }
        }
    }

    private func addSlideCaptures(
        from sq: Int,
        diagonal: Bool,
        straight: Bool,
        king: Int,
        to out: inout ChessSearchMoves
    ) {
        for (index, dir) in ChessGeometry.directions.enumerated() where index % 2 == 1 ? diagonal : straight {
            for dist in 1 ..< 8 {
                guard let target = ChessGeometry.square(sq, dir, times: dist) else { break }
                let occupied = board[target]
                if occupied == 0 { continue }
                if Self.isOpponent(occupied) {
                    let move = ChessMove(from: UInt8(sq), to: UInt8(target), promotion: 0, kind: .quiet)
                    if isLegalSearchMove(move, king: king) { out.append(move) }
                }
                break
            }
        }
    }

    private func isLegalSearchMove(_ move: ChessMove, king: Int) -> Bool {
        var next = board
        Self.apply(move, to: &next)
        let kingAfter: Int
        switch move.kind {
        case .castleKingSide: kingAfter = 6
        case .castleQueenSide: kingAfter = 2
        default: kingAfter = Int(move.from) == king ? Int(move.to) : king
        }
        return kingAfter >= 0 && !Self.isAttacked(kingAfter, in: next)
    }
}
