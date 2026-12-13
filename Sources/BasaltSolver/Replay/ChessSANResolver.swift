import BasaltEnvs
import Foundation

public enum ChessSANResolver {
    public static func resolveMove(token rawToken: String, in position: Chess) -> ChessMove? {
        let token = stripAnnotations(rawToken)
        guard !token.isEmpty else { return nil }
        if let uciAction = try? position.action(uci: Substring(token)) {
            let moves = position.allSearchMoves()
            for i in 0 ..< moves.count where moves[i].action == uciAction {
                return moves[i]
            }
        }
        let moves = position.allSearchMoves()
        if token == "O-O" || token == "0-0" {
            return firstCastle(kind: .castleKingSide, in: moves)
        }
        if token == "O-O-O" || token == "0-0-0" {
            return firstCastle(kind: .castleQueenSide, in: moves)
        }
        return matchStandardSAN(token, position: position, moves: moves)
    }

    private static func stripAnnotations(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while let last = s.last, "+#!?".contains(last) {
            s.removeLast()
        }
        return s
    }

    private static func firstCastle(kind: ChessMove.Kind, in moves: ChessSearchMoves) -> ChessMove? {
        for i in 0 ..< moves.count where moves[i].kind == kind {
            return moves[i]
        }
        return nil
    }

    private static func matchStandardSAN(
        _ token: String,
        position: Chess,
        moves: ChessSearchMoves
    ) -> ChessMove? {
        var core = token.replacingOccurrences(of: "x", with: "")
        var promo: UInt8 = 0
        if let eqIdx = core.firstIndex(of: "=") {
            let promoChar = core[core.index(after: eqIdx)...].first
            promo = pieceCode(promoChar)
            core = String(core[..<eqIdx])
        } else if let last = core.last, "QRBN".contains(last), core.count >= 3 {
            promo = pieceCode(last)
            core.removeLast()
        }
        guard core.count >= 2 else { return nil }
        let destStr = String(core.suffix(2))
        guard let destAbs = parseSquare(destStr) else { return nil }
        let prefix = String(core.dropLast(2))
        let piece: UInt8
        let disambig: String
        if let first = prefix.first, "NBRQK".contains(first) {
            piece = pieceCode(first)
            disambig = String(prefix.dropFirst())
        } else {
            piece = ChessPiece.pawn
            disambig = prefix
        }
        let mirror = position.whiteToMove ? 0 : 56
        let targetInternal = destAbs ^ mirror
        return findMatchingMove(
            moves: moves,
            position: position,
            spec: SANSpec(piece: piece, target: targetInternal, promo: promo, disambig: disambig, mirror: mirror)
        )
    }

    private struct SANSpec {
        let piece: UInt8
        let target: Int
        let promo: UInt8
        let disambig: String
        let mirror: Int
    }

    private static func findMatchingMove(
        moves: ChessSearchMoves,
        position: Chess,
        spec: SANSpec
    ) -> ChessMove? {
        for i in 0 ..< moves.count {
            let m = moves[i]
            guard Int(m.to) == spec.target, m.promotion == spec.promo else { continue }
            guard position.board[Int(m.from)] == spec.piece else { continue }
            let fromAbs = Int(m.from) ^ spec.mirror
            if matchesDisambiguation(spec.disambig, fromAbs: fromAbs) {
                return m
            }
        }
        return nil
    }

    private static func matchesDisambiguation(_ disambig: String, fromAbs: Int) -> Bool {
        guard !disambig.isEmpty else { return true }
        let file = fromAbs & 7
        let rank = fromAbs >> 3
        for ch in disambig {
            if let ascii = ch.asciiValue, (97 ... 104).contains(ascii) {
                if Int(ascii - 97) != file { return false }
            } else if let ascii = ch.asciiValue, (49 ... 56).contains(ascii) {
                if Int(ascii - 49) != rank { return false }
            }
        }
        return true
    }

    private static func pieceCode(_ ch: Character?) -> UInt8 {
        switch ch {
        case "N": ChessPiece.knight
        case "B": ChessPiece.bishop
        case "R": ChessPiece.rook
        case "Q": ChessPiece.queen
        case "K": ChessPiece.king
        default: ChessPiece.pawn
        }
    }

    private static func parseSquare(_ text: String) -> Int? {
        let bytes = Array(text.utf8)
        guard bytes.count == 2, (97 ... 104).contains(bytes[0]), (49 ... 56).contains(bytes[1]) else {
            return nil
        }
        return Int(bytes[1] - 49) * 8 + Int(bytes[0] - 97)
    }
}
