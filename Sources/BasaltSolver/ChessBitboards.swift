import BasaltEnvs
import Foundation

public enum ChessBitboardTables {
    private static let notFileA: UInt64 = 0xFEFE_FEFE_FEFE_FEFE
    private static let notFileH: UInt64 = 0x7F7F_7F7F_7F7F_7F7F
    private static let notFileAB: UInt64 = 0xFCFC_FCFC_FCFC_FCFC
    private static let notFileGH: UInt64 = 0x3F3F_3F3F_3F3F_3F3F

    public static let knightAttacks: InlineArray<64, UInt64> = {
        var table = InlineArray<64, UInt64>(repeating: 0)
        for sq in 0 ..< 64 {
            let b = UInt64(1) << sq
            table[sq] = ((b & notFileH) << 17)
                | ((b & notFileA) << 15)
                | ((b & notFileGH) << 10)
                | ((b & notFileAB) << 6)
                | ((b & notFileA) >> 17)
                | ((b & notFileH) >> 15)
                | ((b & notFileAB) >> 10)
                | ((b & notFileGH) >> 6)
        }
        return table
    }()

    public static let kingAttacks: InlineArray<64, UInt64> = {
        var table = InlineArray<64, UInt64>(repeating: 0)
        for sq in 0 ..< 64 {
            let b = UInt64(1) << sq
            let lr = ((b & notFileH) << 1) | ((b & notFileA) >> 1)
            let row = b | lr
            table[sq] = lr | (row << 8) | (row >> 8)
        }
        return table
    }()

    public static let ownPawnAttacks: InlineArray<64, UInt64> = {
        var table = InlineArray<64, UInt64>(repeating: 0)
        for sq in 0 ..< 64 {
            let b = UInt64(1) << sq
            table[sq] = ((b & notFileA) << 7) | ((b & notFileH) << 9)
        }
        return table
    }()

    public static let oppPawnAttacks: InlineArray<64, UInt64> = {
        var table = InlineArray<64, UInt64>(repeating: 0)
        for sq in 0 ..< 64 {
            let b = UInt64(1) << sq
            table[sq] = ((b & notFileH) >> 7) | ((b & notFileA) >> 9)
        }
        return table
    }()

    private static let rayNE: InlineArray<64, UInt64> = buildRay(df: 1, dr: 1)
    private static let rayNW: InlineArray<64, UInt64> = buildRay(df: -1, dr: 1)
    private static let raySE: InlineArray<64, UInt64> = buildRay(df: 1, dr: -1)
    private static let raySW: InlineArray<64, UInt64> = buildRay(df: -1, dr: -1)
    private static let rayE: InlineArray<64, UInt64> = buildRay(df: 1, dr: 0)
    private static let rayW: InlineArray<64, UInt64> = buildRay(df: -1, dr: 0)
    private static let rayN: InlineArray<64, UInt64> = buildRay(df: 0, dr: 1)
    private static let rayS: InlineArray<64, UInt64> = buildRay(df: 0, dr: -1)

    private static func buildRay(df: Int, dr: Int) -> InlineArray<64, UInt64> {
        var table = InlineArray<64, UInt64>(repeating: 0)
        for sq in 0 ..< 64 {
            var mask: UInt64 = 0
            var f = (sq & 7) + df
            var r = (sq >> 3) + dr
            while (0 ..< 8).contains(f) && (0 ..< 8).contains(r) {
                mask |= UInt64(1) << (r * 8 + f)
                f += df
                r += dr
            }
            table[sq] = mask
        }
        return table
    }

    @inline(__always)
    public static func bishopAttacks(square: Int, occupancy: UInt64) -> UInt64 {
        positiveRay(rayNE[square], occ: occupancy)
            | positiveRay(rayNW[square], occ: occupancy)
            | negativeRay(raySE[square], occ: occupancy)
            | negativeRay(raySW[square], occ: occupancy)
    }

    @inline(__always)
    public static func rookAttacks(square: Int, occupancy: UInt64) -> UInt64 {
        positiveRay(rayE[square], occ: occupancy)
            | negativeRay(rayW[square], occ: occupancy)
            | positiveRay(rayN[square], occ: occupancy)
            | negativeRay(rayS[square], occ: occupancy)
    }

    @inline(__always)
    private static func positiveRay(_ ray: UInt64, occ: UInt64) -> UInt64 {
        let blockers = ray & occ
        guard blockers != 0 else { return ray }
        let first = blockers.trailingZeroBitCount
        let bit = UInt64(1) << first
        return ray & (bit | (bit &- 1))
    }

    @inline(__always)
    private static func negativeRay(_ ray: UInt64, occ: UInt64) -> UInt64 {
        let blockers = ray & occ
        guard blockers != 0 else { return ray }
        let first = 63 - blockers.leadingZeroBitCount
        let keepMask = ~((UInt64(1) << first) &- 1)
        return ray & keepMask
    }
}

public struct ChessBitboardState: Sendable {
    public var pieces = InlineArray<13, UInt64>(repeating: 0)
    public var ownOcc: UInt64 = 0
    public var oppOcc: UInt64 = 0
    public var allOcc: UInt64 = 0
    public var pieceCount: Int = 0

    public init(board: InlineArray<64, UInt8>) {
        for sq in 0 ..< 64 {
            let pc = board[sq]
            guard pc != 0 else { continue }
            let bit = UInt64(1) << sq
            pieces[Int(pc)] |= bit
            if pc <= ChessPiece.king { ownOcc |= bit } else { oppOcc |= bit }
            allOcc |= bit
            pieceCount += 1
        }
    }

    public func attackers(to sq: Int, occupancy: UInt64) -> UInt64 {
        let diag = ChessBitboardTables.bishopAttacks(square: sq, occupancy: occupancy)
        let ortho = ChessBitboardTables.rookAttacks(square: sq, occupancy: occupancy)
        let queens = pieces[Int(ChessPiece.queen)] | pieces[Int(ChessPiece.queen + ChessPiece.opponent)]
        let bishops = pieces[Int(ChessPiece.bishop)] | pieces[Int(ChessPiece.bishop + ChessPiece.opponent)] | queens
        let rooks = pieces[Int(ChessPiece.rook)] | pieces[Int(ChessPiece.rook + ChessPiece.opponent)] | queens
        let knights = pieces[Int(ChessPiece.knight)] | pieces[Int(ChessPiece.knight + ChessPiece.opponent)]
        let kings = pieces[Int(ChessPiece.king)] | pieces[Int(ChessPiece.king + ChessPiece.opponent)]
        return (ChessBitboardTables.oppPawnAttacks[sq] & pieces[Int(ChessPiece.pawn)])
            | (ChessBitboardTables.ownPawnAttacks[sq] & pieces[Int(ChessPiece.pawn + ChessPiece.opponent)])
            | (ChessBitboardTables.knightAttacks[sq] & knights)
            | (diag & bishops)
            | (ortho & rooks)
            | (ChessBitboardTables.kingAttacks[sq] & kings)
    }

    public func staticExchangeEvaluation(board: InlineArray<64, UInt8>, move: ChessMove) -> Int32 {
        let from = Int(move.from)
        let to = Int(move.to)
        var gain = InlineArray<32, Int32>(repeating: 0)
        var depth = 0
        var occ = allOcc ^ (UInt64(1) << from)
        let initialTarget = move.kind == .enPassant ? ChessPiece.pawn : (board[to] > ChessPiece.opponent ? board[to] - ChessPiece.opponent : 0)
        var attackedValue = Chess.pieceCentipawns(kind: move.promotion != 0 ? move.promotion : board[from])
        gain[0] = Chess.pieceCentipawns(kind: initialTarget)
            + (move.promotion != 0 ? (attackedValue - Chess.pieceCentipawns(kind: ChessPiece.pawn)) : 0)
        if move.kind == .enPassant { occ ^= UInt64(1) << (to - 8) }
        var stmIsOwn = false
        var diagSliders = pieces[Int(ChessPiece.bishop)] | pieces[Int(ChessPiece.bishop + ChessPiece.opponent)]
            | pieces[Int(ChessPiece.queen)] | pieces[Int(ChessPiece.queen + ChessPiece.opponent)]
        var orthoSliders = pieces[Int(ChessPiece.rook)] | pieces[Int(ChessPiece.rook + ChessPiece.opponent)]
            | pieces[Int(ChessPiece.queen)] | pieces[Int(ChessPiece.queen + ChessPiece.opponent)]
        var allAtk = attackers(to: to, occupancy: occ) & occ
        while depth < 31 {
            let sideOcc = stmIsOwn ? (ownOcc & occ) : (oppOcc & occ)
            let sideAtk = allAtk & sideOcc
            guard let next = leastValuableAttacker(sideAtk: sideAtk, stmIsOwn: stmIsOwn) else { break }
            depth += 1
            gain[depth] = attackedValue - gain[depth - 1]
            if max(-gain[depth - 1], gain[depth]) < 0 { break }
            attackedValue = next.value
            let bit = UInt64(1) << next.square
            occ ^= bit
            diagSliders &= ~bit
            orthoSliders &= ~bit
            allAtk |= (ChessBitboardTables.bishopAttacks(square: to, occupancy: occ) & diagSliders)
                | (ChessBitboardTables.rookAttacks(square: to, occupancy: occ) & orthoSliders)
            allAtk &= occ
            stmIsOwn.toggle()
        }
        while depth > 0 {
            gain[depth - 1] = -max(-gain[depth - 1], gain[depth])
            depth -= 1
        }
        return gain[0]
    }

    private func leastValuableAttacker(sideAtk: UInt64, stmIsOwn: Bool) -> (square: Int, value: Int32)? {
        let base = stmIsOwn ? 0 : Int(ChessPiece.opponent)
        for kind in ChessPiece.pawn ... ChessPiece.king {
            let candidates = sideAtk & pieces[base + Int(kind)]
            if candidates != 0 {
                let value = kind == ChessPiece.king ? Int32(20_000) : Chess.pieceCentipawns(kind: kind)
                return (candidates.trailingZeroBitCount, value)
            }
        }
        return nil
    }
}
