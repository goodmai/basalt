public struct ChessSquareChange: Sendable, Equatable {
    public let square: Int
    public let piece: UInt8

    public init(square: Int, piece: UInt8) {
        self.square = square
        self.piece = piece
    }
}

public struct ChessBoardDelta: Sendable, Equatable {
    public let removals: [ChessSquareChange]
    public let additions: [ChessSquareChange]

    public init(removals: [ChessSquareChange], additions: [ChessSquareChange]) {
        self.removals = removals
        self.additions = additions
    }
}

public struct ChessFastDelta: Sendable {
    public var removals: InlineArray<2, ChessSquareChange>
    public var removalCount: Int
    public var additions: InlineArray<2, ChessSquareChange>
    public var additionCount: Int

    public init() {
        let empty = ChessSquareChange(square: 0, piece: 0)
        self.removals = InlineArray(repeating: empty)
        self.removalCount = 0
        self.additions = InlineArray(repeating: empty)
        self.additionCount = 0
    }

    public mutating func addRemoval(_ change: ChessSquareChange) {
        removals[removalCount] = change
        removalCount += 1
    }

    public mutating func addAddition(_ change: ChessSquareChange) {
        additions[additionCount] = change
        additionCount += 1
    }
}

extension Chess {
    public func boardDelta(forAction action: Int) -> ChessBoardDelta? {
        let moves = legalMoves()
        for index in 0 ..< moves.count where moves[index].action == action {
            return delta(for: moves[index])
        }
        return nil
    }

    public func fastDelta(for move: ChessMove) -> ChessFastDelta {
        let from = Int(move.from)
        let to = Int(move.to)
        let moving = board[from]
        var out = ChessFastDelta()
        out.addRemoval(ChessSquareChange(square: absoluteSquare(from), piece: absolutePiece(moving)))
        switch move.kind {
        case .enPassant:
            let capSq = to - 8
            out.addRemoval(ChessSquareChange(square: absoluteSquare(capSq), piece: absolutePiece(board[capSq])))
            out.addAddition(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(moving)))
        case .castleKingSide, .castleQueenSide:
            let kingDest = move.kind == .castleKingSide ? 6 : 2
            let rookDest = move.kind == .castleKingSide ? 5 : 3
            out.addRemoval(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(ChessPiece.rook)))
            out.addAddition(ChessSquareChange(square: absoluteSquare(kingDest), piece: absolutePiece(ChessPiece.king)))
            out.addAddition(ChessSquareChange(square: absoluteSquare(rookDest), piece: absolutePiece(ChessPiece.rook)))
        case .quiet, .doublePush:
            if board[to] != 0 {
                out.addRemoval(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(board[to])))
            }
            let landed = move.promotion != 0 ? move.promotion : moving
            out.addAddition(ChessSquareChange(square: absoluteSquare(to), piece: absolutePiece(landed)))
        }
        return out
    }

    private func delta(for move: ChessMove) -> ChessBoardDelta {
        let fast = fastDelta(for: move)
        var removals: [ChessSquareChange] = []
        removals.reserveCapacity(fast.removalCount)
        for i in 0 ..< fast.removalCount { removals.append(fast.removals[i]) }
        var additions: [ChessSquareChange] = []
        additions.reserveCapacity(fast.additionCount)
        for i in 0 ..< fast.additionCount { additions.append(fast.additions[i]) }
        return ChessBoardDelta(removals: removals, additions: additions)
    }

    private func absoluteSquare(_ square: Int) -> Int {
        whiteToMove ? square : (square ^ 56)
    }

    private func absolutePiece(_ rawPiece: UInt8) -> UInt8 {
        whiteToMove ? rawPiece : Self.recolored(rawPiece)
    }
}
