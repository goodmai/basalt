import BasaltEnvs

public enum ChessTacticalEvaluator {
    struct EvalAccum {
        var mg: Int32 = 0
        var eg: Int32 = 0
        var phase: Int32 = 0
        var ownBishops: Int = 0
        var oppBishops: Int = 0
        var ownKingSq: Int = 4
        var oppKingSq: Int = 60
        var ownPawnFiles = InlineArray<8, UInt8>(repeating: 0)
        var oppPawnFiles = InlineArray<8, UInt8>(repeating: 0)
        var ownPawnFileCount = InlineArray<8, Int8>(repeating: 0)
        var oppPawnFileCount = InlineArray<8, Int8>(repeating: 0)
        var ownRookFileCount = InlineArray<8, Int8>(repeating: 0)
        var oppRookFileCount = InlineArray<8, Int8>(repeating: 0)
    }

    public static func gamePhase(position: Chess) -> Int {
        var phase: Int32 = 0
        for sq in 0 ..< 64 {
            let raw = position.board[sq]
            guard raw > 0 else { continue }
            let kind = raw <= ChessPiece.king ? raw : raw - ChessPiece.opponent
            phase += ChessPeSTOTables.phaseWeights[Int(kind)]
        }
        return Int(min(24, phase))
    }

    public static func evaluateCentipawns(position: Chess) -> Int32 {
        var acc = EvalAccum()
        scanPieces(board: position.board, into: &acc)
        applyBishopPair(into: &acc)
        applyPawnAndRookStructure(into: &acc)
        applyKingShield(into: &acc)
        let mgPhase = min(Int32(24), acc.phase)
        let egPhase = Int32(24) - mgPhase
        var score = (acc.mg * mgPhase + acc.eg * egPhase) / 24
        if mgPhase <= 8 {
            score += mopUpBonus(score: score, ownKingSq: acc.ownKingSq, oppKingSq: acc.oppKingSq)
        }
        return score
    }

    private static func scanPieces(board: borrowing InlineArray<64, UInt8>, into acc: inout EvalAccum) {
        for sq in 0 ..< 64 {
            let raw = board[sq]
            guard raw > 0 else { continue }
            let isOwn = raw <= ChessPiece.king
            let kind = isOwn ? raw : raw - ChessPiece.opponent
            let kindIdx = Int(kind)
            let pestoSq = isOwn ? (sq ^ 56) : sq
            let pst = ChessPeSTOTables.pstScores(kind: kind, pestoSquare: pestoSq)
            let mgVal = ChessPeSTOTables.mgValues[kindIdx] + pst.mg
            let egVal = ChessPeSTOTables.egValues[kindIdx] + pst.eg
            acc.phase += ChessPeSTOTables.phaseWeights[kindIdx]
            if isOwn {
                acc.mg += mgVal
                acc.eg += egVal
                recordOwnMetadata(kind: kind, sq: sq, into: &acc)
            } else {
                acc.mg -= mgVal
                acc.eg -= egVal
                recordOppMetadata(kind: kind, sq: sq, into: &acc)
            }
        }
    }

    private static func recordOwnMetadata(kind: UInt8, sq: Int, into acc: inout EvalAccum) {
        switch kind {
        case ChessPiece.pawn:
            let file = sq & 7
            acc.ownPawnFiles[file] |= UInt8(1 << (sq >> 3))
            acc.ownPawnFileCount[file] += 1
        case ChessPiece.bishop:
            acc.ownBishops += 1
        case ChessPiece.rook:
            acc.ownRookFileCount[sq & 7] += 1
        case ChessPiece.king:
            acc.ownKingSq = sq
        default:
            break
        }
    }

    private static func recordOppMetadata(kind: UInt8, sq: Int, into acc: inout EvalAccum) {
        switch kind {
        case ChessPiece.pawn:
            let file = sq & 7
            acc.oppPawnFiles[file] |= UInt8(1 << (sq >> 3))
            acc.oppPawnFileCount[file] += 1
        case ChessPiece.bishop:
            acc.oppBishops += 1
        case ChessPiece.rook:
            acc.oppRookFileCount[sq & 7] += 1
        case ChessPiece.king:
            acc.oppKingSq = sq
        default:
            break
        }
    }

    private static func applyBishopPair(into acc: inout EvalAccum) {
        if acc.ownBishops >= 2 {
            acc.mg += 35
            acc.eg += 35
        }
        if acc.oppBishops >= 2 {
            acc.mg -= 35
            acc.eg -= 35
        }
    }
}

extension ChessTacticalEvaluator {
    private static func applyPawnAndRookStructure(into acc: inout EvalAccum) {
        for file in 0 ..< 8 {
            scoreFilePawns(file: file, into: &acc)
            scoreFilePassedPawns(file: file, into: &acc)
            scoreFileRooks(file: file, into: &acc)
        }
    }

    private static func scoreFilePawns(file: Int, into acc: inout EvalAccum) {
        let ownCount = Int32(acc.ownPawnFileCount[file])
        if ownCount > 1 {
            acc.mg -= (ownCount - 1) * 12
            acc.eg -= (ownCount - 1) * 20
        }
        let oppCount = Int32(acc.oppPawnFileCount[file])
        if oppCount > 1 {
            acc.mg += (oppCount - 1) * 12
            acc.eg += (oppCount - 1) * 20
        }
        if ownCount > 0 && isIsolated(file: file, counts: acc.ownPawnFileCount) {
            acc.mg -= ownCount * 12
            acc.eg -= ownCount * 16
        }
        if oppCount > 0 && isIsolated(file: file, counts: acc.oppPawnFileCount) {
            acc.mg += oppCount * 12
            acc.eg += oppCount * 16
        }
    }

    private static func scoreFilePassedPawns(file: Int, into acc: inout EvalAccum) {
        var ownBits = acc.ownPawnFiles[file]
        while ownBits != 0 {
            let rank = ownBits.trailingZeroBitCount
            ownBits &= ownBits &- 1
            let aheadMask: UInt8 = rank < 7 ? (UInt8(0xFF) &<< (rank + 1)) : 0
            if isClearAhead(file: file, mask: aheadMask, enemyFiles: acc.oppPawnFiles) {
                acc.mg += ChessPeSTOTables.passedPawnMG[rank]
                acc.eg += ChessPeSTOTables.passedPawnEG[rank]
            }
        }
        var oppBits = acc.oppPawnFiles[file]
        while oppBits != 0 {
            let rank = oppBits.trailingZeroBitCount
            oppBits &= oppBits &- 1
            let aheadMask: UInt8 = rank > 0 ? UInt8((1 << rank) - 1) : 0
            if isClearAhead(file: file, mask: aheadMask, enemyFiles: acc.ownPawnFiles) {
                let oppAdvance = 7 - rank
                acc.mg -= ChessPeSTOTables.passedPawnMG[oppAdvance]
                acc.eg -= ChessPeSTOTables.passedPawnEG[oppAdvance]
            }
        }
    }

    private static func scoreFileRooks(file: Int, into acc: inout EvalAccum) {
        let ownRooks = Int32(acc.ownRookFileCount[file])
        if ownRooks > 0 && acc.ownPawnFileCount[file] == 0 {
            let isOpen = acc.oppPawnFileCount[file] == 0
            acc.mg += ownRooks * (isOpen ? 22 : 12)
            acc.eg += ownRooks * (isOpen ? 12 : 6)
        }
        let oppRooks = Int32(acc.oppRookFileCount[file])
        if oppRooks > 0 && acc.oppPawnFileCount[file] == 0 {
            let isOpen = acc.ownPawnFileCount[file] == 0
            acc.mg -= oppRooks * (isOpen ? 22 : 12)
            acc.eg -= oppRooks * (isOpen ? 12 : 6)
        }
    }

    private static func applyKingShield(into acc: inout EvalAccum) {
        acc.mg += kingShieldScore(kingSq: acc.ownKingSq, pawnFiles: acc.ownPawnFiles, isOwn: true)
        acc.mg -= kingShieldScore(kingSq: acc.oppKingSq, pawnFiles: acc.oppPawnFiles, isOwn: false)
    }

    private static func kingShieldScore(
        kingSq: Int,
        pawnFiles: borrowing InlineArray<8, UInt8>,
        isOwn: Bool
    ) -> Int32 {
        let rank = kingSq >> 3
        let file = kingSq & 7
        guard isOwn ? rank <= 1 : rank >= 6 else { return 0 }
        guard file <= 2 || file >= 5 else { return 0 }
        let nearRank = isOwn ? rank + 1 : rank - 1
        let farRank = isOwn ? rank + 2 : rank - 2
        let nearBit = UInt8(1 << nearRank)
        let farBit = UInt8(1 << farRank)
        var bonus: Int32 = 0
        for f in max(0, file - 1) ... min(7, file + 1) {
            if (pawnFiles[f] & nearBit) != 0 {
                bonus += 14
            } else if (pawnFiles[f] & farBit) != 0 {
                bonus += 7
            } else {
                bonus -= 14
            }
        }
        return bonus
    }

    private static func mopUpBonus(score: Int32, ownKingSq: Int, oppKingSq: Int) -> Int32 {
        guard abs(score) >= 200 else { return 0 }
        let winningOwn = score > 0
        let winKing = winningOwn ? ownKingSq : oppKingSq
        let loseKing = winningOwn ? oppKingSq : ownKingSq
        let lf = loseKing & 7
        let lr = loseKing >> 3
        let wf = winKing & 7
        let wr = winKing >> 3
        let centerDist = Int32(max(3 - lf, lf - 4) + max(3 - lr, lr - 4))
        let kingDist = Int32(abs(wf - lf) + abs(wr - lr))
        let bonus = centerDist * 35 + (14 - kingDist) * 14
        return winningOwn ? bonus : -bonus
    }

    private static func isIsolated(file: Int, counts: borrowing InlineArray<8, Int8>) -> Bool {
        let left = file > 0 ? counts[file - 1] : 0
        let right = file < 7 ? counts[file + 1] : 0
        return left == 0 && right == 0
    }

    private static func isClearAhead(
        file: Int,
        mask: UInt8,
        enemyFiles: borrowing InlineArray<8, UInt8>
    ) -> Bool {
        for f in max(0, file - 1) ... min(7, file + 1) {
            if (enemyFiles[f] & mask) != 0 { return false }
        }
        return true
    }
}
