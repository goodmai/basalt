import BasaltEnvs
import Foundation

public enum Lc0BoardEncoder: Sendable {
    public static let planeCount = 112
    public static let boardSquares = 64
    public static let policyMoveCount = 1858

    public static let uciMoveList: [String] = {
        var moves: [String] = []
        moves.reserveCapacity(policyMoveCount)
        for fromSq in 0 ..< 64 {
            let r0 = fromSq / 8, c0 = fromSq % 8
            for toSq in 0 ..< 64 where toSq != fromSq {
                let dr = toSq / 8 - r0, dc = toSq % 8 - c0
                let isSlide = dr == 0 || dc == 0 || abs(dr) == abs(dc)
                let isKnight = abs(dr) * abs(dc) == 2
                if isSlide || isKnight {
                    moves.append(Chess.squareName(fromSq) + Chess.squareName(toSq))
                }
            }
        }
        for fromSq in 48 ..< 56 {
            let file = fromSq % 8
            for df in -1 ... 1 where (0 ..< 8).contains(file + df) {
                let target = Chess.squareName(fromSq) + Chess.squareName(fromSq + 8 + df)
                for suffix in ["n", "b", "r"] {
                    moves.append(target + suffix)
                }
            }
        }
        return moves
    }()

    private static let uciLookup: [String: Int] = {
        var table: [String: Int] = [:]
        table.reserveCapacity(uciMoveList.count)
        for (idx, uci) in uciMoveList.enumerated() {
            table[uci] = idx
        }
        return table
    }()

    private static let slideDirections: [(dr: Int, dc: Int)] = [
        (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1),
    ]

    private static let knightOffsets: [(dr: Int, dc: Int)] = [
        (2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1),
    ]

    public static func index(forUCI uci: String) -> Int? {
        let lower = uci.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower.count == 5, lower.last == "q" {
            return uciLookup[String(lower.dropLast())]
        }
        return uciLookup[lower]
    }

    public static func index(forUCI uci: String, whiteToMove: Bool) -> Int? {
        if whiteToMove { return index(forUCI: uci) }
        guard let parsed = parseUCIMove(uci) else { return nil }
        let flippedFrom = (7 - parsed.from / 8) * 8 + (parsed.from % 8)
        let flippedTo = (7 - parsed.to / 8) * 8 + (parsed.to % 8)
        let suffix: String
        switch parsed.promotion {
        case ChessPiece.knight: suffix = "n"
        case ChessPiece.bishop: suffix = "b"
        case ChessPiece.rook: suffix = "r"
        default: suffix = ""
        }
        return uciLookup[Chess.squareName(flippedFrom) + Chess.squareName(flippedTo) + suffix]
    }

    public static func encodePlanesCHW(position: Chess, recentHistoryFirst: [Chess] = []) -> [Float] {
        var planes = [Float](repeating: 0, count: planeCount * boardSquares)
        writeBoardPlanes(position: position, basePlane: 0, samePerspective: true, into: &planes)
        for idx in 0 ..< min(7, recentHistoryFirst.count) {
            let hist = recentHistoryFirst[idx]
            let same = hist.whiteToMove == position.whiteToMove
            writeBoardPlanes(position: hist, basePlane: (idx + 1) * 13, samePerspective: same, into: &planes)
        }
        writeAuxPlanes(position: position, into: &planes)
        return planes
    }

    public static func convPolicyChannel(
        fromSquare: Int, toSquare: Int, promotion: UInt8, whiteToMove: Bool
    ) -> Int? {
        guard (0 ..< 64).contains(fromSquare), (0 ..< 64).contains(toSquare), fromSquare != toSquare else { return nil }
        let rFrom = whiteToMove ? (fromSquare / 8) : (7 - fromSquare / 8)
        let rTo = whiteToMove ? (toSquare / 8) : (7 - toSquare / 8)
        return canonicalConvChannel(dr: rTo - rFrom, dc: (toSquare % 8) - (fromSquare % 8), promotion: promotion)
    }

    private static func canonicalConvChannel(dr: Int, dc: Int, promotion: UInt8) -> Int? {
        if promotion >= ChessPiece.knight, promotion <= ChessPiece.rook {
            return (dr == 1 && (-1 ... 1).contains(dc)) ? (64 + Int(promotion - ChessPiece.knight) * 3 + (dc + 1)) : nil
        }
        if let kIdx = knightOffsets.firstIndex(where: { $0.dr == dr && $0.dc == dc }) { return 56 + kIdx }
        guard dr == 0 || dc == 0 || abs(dr) == abs(dc),
              let dirIdx = slideDirections.firstIndex(where: { $0.dr == dr.signum() && $0.dc == dc.signum() }) else {
            return nil
        }
        let dist = max(abs(dr), abs(dc))
        return (1 ... 7).contains(dist) ? (dirIdx * 7 + (dist - 1)) : nil
    }

    public static func parseUCIMove(_ uci: String) -> (from: Int, to: Int, promotion: UInt8)? {
        let bytes = Array(uci.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().utf8)
        guard bytes.count == 4 || bytes.count == 5 else { return nil }
        guard (97 ... 104).contains(bytes[0]), (49 ... 56).contains(bytes[1]),
              (97 ... 104).contains(bytes[2]), (49 ... 56).contains(bytes[3]) else { return nil }
        let fromSq = Int(bytes[1] - 49) * 8 + Int(bytes[0] - 97)
        let toSq = Int(bytes[3] - 49) * 8 + Int(bytes[2] - 97)
        var promo: UInt8 = 0
        if bytes.count == 5 {
            switch bytes[4] {
            case 110: promo = ChessPiece.knight
            case 98: promo = ChessPiece.bishop
            case 114: promo = ChessPiece.rook
            case 113: promo = ChessPiece.queen
            default: return nil
            }
        }
        return (fromSq, toSq, promo)
    }
}

extension Lc0BoardEncoder {
    private static func writeBoardPlanes(
        position: Chess, basePlane: Int, samePerspective: Bool, into planes: inout [Float]
    ) {
        for sq in 0 ..< 64 {
            let raw = position.board[samePerspective ? sq : (sq ^ 56)]
            guard raw > 0 else { continue }
            let isOwnRaw = raw <= ChessPiece.king
            let kind = isOwnRaw ? raw : raw - ChessPiece.opponent
            let isSTM = samePerspective ? isOwnRaw : !isOwnRaw
            let planeOffset = Int(kind - 1) + (isSTM ? 0 : 6)
            planes[(basePlane + planeOffset) * 64 + sq] = 1.0
        }
        if position.repetitions >= 2 {
            let repBase = (basePlane + 12) * 64
            for sq in 0 ..< 64 { planes[repBase + sq] = 1.0 }
        }
    }

    private static func writeAuxPlanes(position: Chess, into planes: inout [Float]) {
        fillPlane(104, value: (position.castling & 2) != 0 ? 1.0 : 0.0, into: &planes)
        fillPlane(105, value: (position.castling & 1) != 0 ? 1.0 : 0.0, into: &planes)
        fillPlane(106, value: (position.castling & 8) != 0 ? 1.0 : 0.0, into: &planes)
        fillPlane(107, value: (position.castling & 4) != 0 ? 1.0 : 0.0, into: &planes)
        fillPlane(108, value: position.whiteToMove ? 0.0 : 1.0, into: &planes)
        fillPlane(109, value: Float(position.halfmoveClock) / 99.0, into: &planes)
        fillPlane(111, value: 1.0, into: &planes)
    }

    private static func fillPlane(_ plane: Int, value: Float, into planes: inout [Float]) {
        guard value != 0 else { return }
        let base = plane * 64
        for sq in 0 ..< 64 { planes[base + sq] = value }
    }
}

extension Lc0BoardEncoder {
    public static func legalPolicyLogitsFromConvNHWC(
        _ logits: [Float], channels: Int, position: Chess
    ) throws(NativeChessModelError) -> [(action: Int, uci: String, logit: Float)] {
        let legal = position.legalMovesUCI
        guard !legal.isEmpty else { throw .noLegalMoves }
        guard logits.count >= 64 * channels else {
            throw .invalidTensor("Conv policy logits count \(logits.count) < \(64 * channels)")
        }
        return legal.map { item in
            guard let parsed = parseUCIMove(item.uci),
                  let ch = convPolicyChannel(
                      fromSquare: parsed.from, toSquare: parsed.to,
                      promotion: parsed.promotion, whiteToMove: position.whiteToMove
                  ), ch < channels else {
                return (item.action, item.uci, -1e9)
            }
            let rCanon = position.whiteToMove ? (parsed.from / 8) : (7 - parsed.from / 8)
            let idx = (rCanon * 8 + (parsed.from % 8)) * channels + ch
            return (item.action, item.uci, logits[idx])
        }
    }

    public static func legalPolicyLogitsFrom1858(
        _ logits: [Float], position: Chess
    ) throws(NativeChessModelError) -> [(action: Int, uci: String, logit: Float)] {
        let legal = position.legalMovesUCI
        guard !legal.isEmpty else { throw .noLegalMoves }
        guard logits.count >= policyMoveCount else {
            throw .invalidTensor("Policy1858 logits count \(logits.count) < \(policyMoveCount)")
        }
        return legal.map { item in
            let idx = index(forUCI: item.uci, whiteToMove: position.whiteToMove)
            return (item.action, item.uci, idx.map { logits[$0] } ?? -1e9)
        }
    }

    public static func legalPolicyLogitsFromAttention(
        logits64x64: [Float], promOffsets: [Float], position: Chess
    ) throws(NativeChessModelError) -> [(action: Int, uci: String, logit: Float)] {
        let legal = position.legalMovesUCI
        guard !legal.isEmpty else { throw .noLegalMoves }
        guard logits64x64.count >= 4096 else {
            throw .invalidTensor("Attention policy 64x64 logits count \(logits64x64.count) < 4096")
        }
        return legal.map { item in
            guard let parsed = parseUCIMove(item.uci) else { return (item.action, item.uci, -1e9) }
            let fromCanon = position.whiteToMove ? parsed.from : (parsed.from ^ 56)
            let toCanon = position.whiteToMove ? parsed.to : (parsed.to ^ 56)
            var logit = logits64x64[fromCanon * 64 + toCanon]
            if let pSlot = promotionSlot(parsed.promotion) {
                let promIdx = (toCanon % 8) * 4 + pSlot
                if promIdx < promOffsets.count { logit += promOffsets[promIdx] }
            }
            return (item.action, item.uci, logit)
        }
    }

    private static func promotionSlot(_ promo: UInt8) -> Int? {
        switch promo {
        case ChessPiece.queen: 0
        case ChessPiece.rook: 1
        case ChessPiece.bishop: 2
        case ChessPiece.knight: 3
        default: nil
        }
    }

    public static func softmaxPolicyAndBest(
        logits: [(action: Int, uci: String, logit: Float)],
        temperature: Float,
        seed: UInt64?
    ) throws(NativeChessModelError) -> (policyByAction: [Int: Float], bestUCI: String) {
        guard !logits.isEmpty else { throw .noLegalMoves }
        let temp = temperature > 1e-6 ? temperature : 1.0
        let maxLogit = logits.map(\.logit).max() ?? 0
        var weights = [Float](repeating: 0, count: logits.count)
        var sum: Float = 0
        for idx in 0 ..< logits.count {
            let scaled = (logits[idx].logit - maxLogit) / temp
            let w = Foundation.exp(max(-60.0, min(60.0, scaled)))
            weights[idx] = w
            sum += w
        }
        let invSum = sum > 0 ? 1.0 / sum : 1.0 / Float(logits.count)
        var policy: [Int: Float] = [:]
        policy.reserveCapacity(logits.count)
        var bestIdx = 0
        var bestLogit = -Float.infinity
        for idx in 0 ..< logits.count {
            policy[logits[idx].action] = weights[idx] * invSum
            if logits[idx].logit > bestLogit {
                bestLogit = logits[idx].logit
                bestIdx = idx
            }
        }
        if temperature > 1e-6, let seed {
            var state = seed ^ 0x9e3779b97f4a7c15
            state = (state ^ (state >> 30)) &* 0xbf58476d1ce4e5b9
            state = (state ^ (state >> 27)) &* 0x94d049bb133111eb
            let u = Float((state ^ (state >> 31)) & 0x00ff_ffff) / Float(0x0100_0000)
            var cdf: Float = 0
            for idx in 0 ..< logits.count {
                cdf += weights[idx] * invSum
                if u <= cdf {
                    bestIdx = idx
                    break
                }
            }
        }
        return (policy, logits[bestIdx].uci)
    }
}
