extension Chess {
    static func isOpponent(_ piece: UInt8) -> Bool { piece > ChessPiece.opponent }

    static func isOwn(_ piece: UInt8) -> Bool { piece != 0 && piece <= ChessPiece.opponent }

    static func isAttacked(_ square: Int, in board: borrowing InlineArray<64, UInt8>) -> Bool {
        let file = square % 8
        if square < 56 {
            if file > 0, board[square + 7] == ChessPiece.pawn + ChessPiece.opponent { return true }
            if file < 7, board[square + 9] == ChessPiece.pawn + ChessPiece.opponent { return true }
        }
        for offset in ChessGeometry.knightOffsets {
            if let target = ChessGeometry.square(square, offset), board[target] == ChessPiece.knight + ChessPiece.opponent {
                return true
            }
        }
        for (index, direction) in ChessGeometry.directions.enumerated()
        where isAttackedAlong(direction, diagonal: index % 2 == 1, from: square, in: board) {
            return true
        }
        return false
    }

    private static func isAttackedAlong(
        _ direction: ChessGeometry.Offset, diagonal: Bool, from square: Int, in board: borrowing InlineArray<64, UInt8>
    ) -> Bool {
        let slider = (diagonal ? ChessPiece.bishop : ChessPiece.rook) + ChessPiece.opponent
        for distance in 1 ..< 8 {
            guard let target = ChessGeometry.square(square, direction, times: distance) else { return false }
            let piece = board[target]
            guard piece != 0 else { continue }
            if piece == slider || piece == ChessPiece.queen + ChessPiece.opponent { return true }
            return distance == 1 && piece == ChessPiece.king + ChessPiece.opponent
        }
        return false
    }

    static func apply(_ move: ChessMove, to board: inout InlineArray<64, UInt8>) {
        let from = Int(move.from)
        let to = Int(move.to)
        let piece = board[from]
        board[from] = 0
        switch move.kind {
        case .enPassant: board[to - 8] = 0
        case .castleKingSide:
            board[7] = 0
            board[5] = ChessPiece.rook
        case .castleQueenSide:
            board[0] = 0
            board[3] = ChessPiece.rook
        case .quiet, .doublePush: break
        }
        board[to] = move.promotion != 0 ? move.promotion : piece
    }

    var kingSquare: Int {
        for square in 0 ..< 64 where board[square] == ChessPiece.king { return square }
        return -1
    }

    var isInCheck: Bool {
        let king = kingSquare
        return king >= 0 && Self.isAttacked(king, in: board)
    }

    private func isSafe(_ move: ChessMove, king: Int) -> Bool {
        var next = board
        Self.apply(move, to: &next)
        let kingAfter = Int(move.from) == king ? Int(move.to) : king
        return kingAfter >= 0 && !Self.isAttacked(kingAfter, in: next)
    }

    func legalMoves() -> ChessMoveList {
        var moves = pseudoMoves()
        let king = kingSquare
        moves.retain { isSafe($0, king: king) }
        return moves
    }

    var hasLegalEnPassant: Bool {
        let moves = pseudoMoves()
        let king = kingSquare
        for index in 0 ..< moves.count where moves[index].kind == .enPassant && isSafe(moves[index], king: king) {
            return true
        }
        return false
    }

    var hasLegalMove: Bool {
        let moves = pseudoMoves()
        let king = kingSquare
        for index in 0 ..< moves.count where isSafe(moves[index], king: king) { return true }
        return false
    }

    func pseudoMoves() -> ChessMoveList {
        var moves = ChessMoveList()
        for square in 0 ..< 64 {
            switch board[square] {
            case ChessPiece.pawn: addPawnMoves(from: square, to: &moves)
            case ChessPiece.knight: addLeaps(ChessGeometry.knightOffsets, from: square, to: &moves)
            case ChessPiece.bishop: addSlides(from: square, diagonal: true, straight: false, to: &moves)
            case ChessPiece.rook: addSlides(from: square, diagonal: false, straight: true, to: &moves)
            case ChessPiece.queen: addSlides(from: square, diagonal: true, straight: true, to: &moves)
            case ChessPiece.king:
                addLeaps(ChessGeometry.directions, from: square, to: &moves)
                addCastles(to: &moves)
            default: break
            }
        }
        return moves
    }

    private func addLeaps(_ offsets: [ChessGeometry.Offset], from square: Int, to moves: inout ChessMoveList) {
        for offset in offsets {
            guard let target = ChessGeometry.square(square, offset), !Self.isOwn(board[target]) else { continue }
            moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: 0, kind: .quiet))
        }
    }

    private func addSlides(from square: Int, diagonal: Bool, straight: Bool, to moves: inout ChessMoveList) {
        for (index, direction) in ChessGeometry.directions.enumerated() where index % 2 == 1 ? diagonal : straight {
            for distance in 1 ..< 8 {
                guard let target = ChessGeometry.square(square, direction, times: distance),
                    !Self.isOwn(board[target])
                else { break }
                moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: 0, kind: .quiet))
                if board[target] != 0 { break }
            }
        }
    }

    private func addPawnAdvance(from square: Int, to target: Int, kind: ChessMove.Kind, moves: inout ChessMoveList) {
        guard target / 8 == 7 else {
            moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: 0, kind: kind))
            return
        }
        for promotion in [ChessPiece.queen, ChessPiece.knight, ChessPiece.bishop, ChessPiece.rook] {
            moves.append(ChessMove(from: UInt8(square), to: UInt8(target), promotion: promotion, kind: .quiet))
        }
    }

    private func addPawnMoves(from square: Int, to moves: inout ChessMoveList) {
        let rank = square / 8
        let file = square % 8
        guard rank < 7 else { return }
        if board[square + 8] == 0 {
            addPawnAdvance(from: square, to: square + 8, kind: .quiet, moves: &moves)
            if rank == 1, board[square + 16] == 0 {
                addPawnAdvance(from: square, to: square + 16, kind: .doublePush, moves: &moves)
            }
        }
        for target in [file > 0 ? square + 7 : -1, file < 7 ? square + 9 : -1] where target >= 0 {
            if Self.isOpponent(board[target]) {
                addPawnAdvance(from: square, to: target, kind: .quiet, moves: &moves)
            } else if target == Int(enPassantSquare) {
                addPawnAdvance(from: square, to: target, kind: .enPassant, moves: &moves)
            }
        }
    }

    private func addCastles(to moves: inout ChessMoveList) {
        guard castling & 3 != 0, board[4] == ChessPiece.king, !Self.isAttacked(4, in: board) else { return }
        if castling & 1 != 0, board[7] == ChessPiece.rook, board[5] == 0, board[6] == 0,
            !Self.isAttacked(5, in: board)
        {
            moves.append(ChessMove(from: 4, to: 6, promotion: 0, kind: .castleKingSide))
        }
        if castling & 2 != 0, board[0] == ChessPiece.rook, board[1] == 0, board[2] == 0, board[3] == 0,
            !Self.isAttacked(3, in: board)
        {
            moves.append(ChessMove(from: 4, to: 2, promotion: 0, kind: .castleQueenSide))
        }
    }
}
