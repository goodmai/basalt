import BasaltEnvs
import Foundation

public struct HalfKAAccumSlot: Sendable {
    var whiteAcc = InlineArray<32, SIMD8<Int16>>(repeating: .zero)
    var blackAcc = InlineArray<32, SIMD8<Int16>>(repeating: .zero)
    var whiteKing: Int = 0
    var blackKing: Int = 0
    var pieceCount: Int = 0
    var whiteValid: Bool = false
    var blackValid: Bool = false
    var whiteNeedsRefresh: Bool = false
    var blackNeedsRefresh: Bool = false
    var parentIndex: Int = -1
    var pendingDelta = ChessFastDelta()
    var hasPendingDelta: Bool = false
}

public struct HalfKAAccumStack: Sendable {
    private var slots: [HalfKAAccumSlot]

    public init(maxPly: Int = 72) {
        self.slots = [HalfKAAccumSlot](repeating: HalfKAAccumSlot(), count: max(8, maxPly))
    }

    public mutating func reset(rootPosition: Chess, nnue: TrainedChessNNUE) {
        var slot = HalfKAAccumSlot()
        let isWhite = rootPosition.whiteToMove
        var pieceCount = 0
        for sq in 0 ..< 64 {
            let pc = rootPosition.board[sq]
            guard pc != 0 else { continue }
            pieceCount += 1
            let absSq = isWhite ? sq : (sq ^ 56)
            if pc == ChessPiece.king {
                if isWhite { slot.whiteKing = absSq } else { slot.blackKing = absSq }
            } else if pc == ChessPiece.king + ChessPiece.opponent {
                if isWhite { slot.blackKing = absSq } else { slot.whiteKing = absSq }
            }
        }
        slot.pieceCount = pieceCount
        nnue.rebuildPerspective(
            board: rootPosition.board, isWhiteToMove: isWhite,
            kingSquare: slot.whiteKing, whitePerspective: true, into: &slot.whiteAcc)
        nnue.rebuildPerspective(
            board: rootPosition.board, isWhiteToMove: isWhite,
            kingSquare: slot.blackKing, whitePerspective: false, into: &slot.blackAcc)
        slot.whiteValid = true
        slot.blackValid = true
        slots[0] = slot
    }

    public mutating func pushChild(ply: Int, delta: ChessFastDelta) {
        guard ply > 0, ply < slots.count else { return }
        let parent = slots[ply - 1]
        var child = HalfKAAccumSlot()
        child.whiteKing = parent.whiteKing
        child.blackKing = parent.blackKing
        child.pieceCount = parent.pieceCount - delta.removalCount + delta.additionCount
        child.parentIndex = ply - 1
        child.pendingDelta = delta
        child.hasPendingDelta = true
        for i in 0 ..< delta.removalCount {
            let rem = delta.removals[i]
            if rem.piece == ChessPiece.king { child.whiteNeedsRefresh = true }
            if rem.piece == ChessPiece.king + ChessPiece.opponent { child.blackNeedsRefresh = true }
        }
        for i in 0 ..< delta.additionCount {
            let add = delta.additions[i]
            if add.piece == ChessPiece.king {
                child.whiteKing = add.square
                child.whiteNeedsRefresh = true
            } else if add.piece == ChessPiece.king + ChessPiece.opponent {
                child.blackKing = add.square
                child.blackNeedsRefresh = true
            }
        }
        slots[ply] = child
    }

    public mutating func pushNullMove(ply: Int) {
        guard ply > 0, ply < slots.count else { return }
        let parent = slots[ply - 1]
        var child = HalfKAAccumSlot()
        child.whiteKing = parent.whiteKing
        child.blackKing = parent.blackKing
        child.pieceCount = parent.pieceCount
        child.parentIndex = ply - 1
        child.hasPendingDelta = false
        slots[ply] = child
    }

    public mutating func evaluateCentipawns(
        ply: Int,
        position: Chess,
        bitboards: ChessBitboardState,
        nnue: TrainedChessNNUE
    ) -> Int32 {
        guard ply >= 0, ply < slots.count else {
            return nnue.evaluateCentipawns(position: position)
        }
        ensureValid(ply: ply, whitePerspective: true, position: position, nnue: nnue)
        ensureValid(ply: ply, whitePerspective: false, position: position, nnue: nnue)
        let bucket = PhaseBucket.index(pieceCount: max(1, slots[ply].pieceCount))
        let halfKASum: Int64
        if position.whiteToMove {
            halfKASum = nnue.scoreHalfKA(stm: slots[ply].whiteAcc, nstm: slots[ply].blackAcc, bucket: bucket)
        } else {
            halfKASum = nnue.scoreHalfKA(stm: slots[ply].blackAcc, nstm: slots[ply].whiteAcc, bucket: bucket)
        }
        let threatsSum = nnue.evaluateBitboardThreats(
            board: position.board,
            whiteToMove: position.whiteToMove,
            bitboards: bitboards,
            bucket: bucket
        )
        let cp = ((halfKASum + threatsSum) * Int64(nnue.scale)) / Int64(nnue.qa * nnue.qb)
        return Int32(max(-15_000, min(15_000, cp)))
    }
}

extension HalfKAAccumStack {
    private mutating func ensureValid(
        ply: Int,
        whitePerspective: Bool,
        position: Chess,
        nnue: TrainedChessNNUE
    ) {
        if whitePerspective ? slots[ply].whiteValid : slots[ply].blackValid { return }
        var cursor = ply
        var needsRebuild = false
        while cursor > 0 {
            let isValid = whitePerspective ? slots[cursor].whiteValid : slots[cursor].blackValid
            if isValid { break }
            if whitePerspective ? slots[cursor].whiteNeedsRefresh : slots[cursor].blackNeedsRefresh {
                needsRebuild = true
                break
            }
            cursor = slots[cursor].parentIndex
        }
        if needsRebuild || cursor < 0 {
            let kingSq = whitePerspective ? slots[ply].whiteKing : slots[ply].blackKing
            if whitePerspective {
                nnue.rebuildPerspective(
                    board: position.board, isWhiteToMove: position.whiteToMove,
                    kingSquare: kingSq, whitePerspective: true, into: &slots[ply].whiteAcc)
                slots[ply].whiteValid = true
            } else {
                nnue.rebuildPerspective(
                    board: position.board, isWhiteToMove: position.whiteToMove,
                    kingSquare: kingSq, whitePerspective: false, into: &slots[ply].blackAcc)
                slots[ply].blackValid = true
            }
            return
        }
        var cur = cursor + 1
        while cur <= ply {
            applyFromParent(ply: cur, whitePerspective: whitePerspective, nnue: nnue)
            cur += 1
        }
    }

    private mutating func applyFromParent(
        ply: Int,
        whitePerspective: Bool,
        nnue: TrainedChessNNUE
    ) {
        let parentIdx = slots[ply].parentIndex
        let kingSq = whitePerspective ? slots[ply].whiteKing : slots[ply].blackKing
        let delta = slots[ply].pendingDelta
        let hasDelta = slots[ply].hasPendingDelta
        if whitePerspective {
            var acc = slots[parentIdx].whiteAcc
            if hasDelta { nnue.applyFastDelta(delta, kingSquare: kingSq, whitePerspective: true, acc: &acc) }
            slots[ply].whiteAcc = acc
            slots[ply].whiteValid = true
        } else {
            var acc = slots[parentIdx].blackAcc
            if hasDelta { nnue.applyFastDelta(delta, kingSquare: kingSq, whitePerspective: false, acc: &acc) }
            slots[ply].blackAcc = acc
            slots[ply].blackValid = true
        }
    }
}

private struct BitboardThreatPair {
    let attPc: UInt8
    let vicPc: UInt8
    let attSq: Int
    let vicSq: Int
}

private struct BitboardThreatAccum {
    var stm = InlineArray<4, SIMD8<Int16>>(repeating: .zero)
    var nstm = InlineArray<4, SIMD8<Int16>>(repeating: .zero)
}

extension TrainedChessNNUE {
    func rebuildPerspective(
        board: InlineArray<64, UInt8>,
        isWhiteToMove: Bool,
        kingSquare: Int,
        whitePerspective: Bool,
        into acc: inout InlineArray<32, SIMD8<Int16>>
    ) {
        for v in 0 ..< 32 { acc[v] = halfKA.featureBias[v] }
        let bucket = ChessHalfKAv2Accumulator.kingBucketIndex(kingSquare: kingSquare, whitePerspective: whitePerspective)
        let flipToPersp = (isWhiteToMove != whitePerspective)
        halfKA.featureWeights.withUnsafeBufferPointer { weights in
            for sq in 0 ..< 64 {
                let raw = board[sq]
                guard raw != 0 else { continue }
                let pc = flipToPersp ? (raw > ChessPiece.opponent ? raw - ChessPiece.opponent : raw + ChessPiece.opponent) : raw
                guard pc != ChessPiece.king else { continue }
                let plane = Int(pc <= ChessPiece.queen ? pc - 1 : pc - 2)
                let viewSq = flipToPersp ? (sq ^ 56) : sq
                let osq = bucket.mirrorX ? (viewSq ^ 7) : viewSq
                let base = ((bucket.bucket * 11 + plane) * 64 + osq) * 32
                for v in 0 ..< 32 { acc[v] &+= weights[base + v] }
            }
        }
    }

    func applyFastDelta(
        _ delta: ChessFastDelta,
        kingSquare: Int,
        whitePerspective: Bool,
        acc: inout InlineArray<32, SIMD8<Int16>>
    ) {
        let bucket = ChessHalfKAv2Accumulator.kingBucketIndex(kingSquare: kingSquare, whitePerspective: whitePerspective)
        halfKA.featureWeights.withUnsafeBufferPointer { weights in
            for i in 0 ..< delta.removalCount {
                let change = delta.removals[i]
                if let base = featureBase(change: change, bucket: bucket, whitePerspective: whitePerspective) {
                    for v in 0 ..< 32 { acc[v] &-= weights[base + v] }
                }
            }
            for i in 0 ..< delta.additionCount {
                let change = delta.additions[i]
                if let base = featureBase(change: change, bucket: bucket, whitePerspective: whitePerspective) {
                    for v in 0 ..< 32 { acc[v] &+= weights[base + v] }
                }
            }
        }
    }

    private func featureBase(
        change: ChessSquareChange,
        bucket: (bucket: Int, mirrorX: Bool),
        whitePerspective: Bool
    ) -> Int? {
        let raw = change.piece
        let pc = whitePerspective ? raw : (raw > ChessPiece.opponent ? raw - ChessPiece.opponent : raw + ChessPiece.opponent)
        guard pc >= 1, pc <= 12, pc != ChessPiece.king else { return nil }
        let plane = Int(pc <= ChessPiece.queen ? pc - 1 : pc - 2)
        let viewSq = whitePerspective ? change.square : (change.square ^ 56)
        let osq = bucket.mirrorX ? (viewSq ^ 7) : viewSq
        return ((bucket.bucket * 11 + plane) * 64 + osq) * 32
    }

    func scoreHalfKA(
        stm: borrowing InlineArray<32, SIMD8<Int16>>,
        nstm: borrowing InlineArray<32, SIMD8<Int16>>,
        bucket: Int
    ) -> Int64 {
        let zero = SIMD8<Int32>(repeating: 0)
        let maxVal = SIMD8<Int32>(repeating: qa)
        var acc = Int64(0)
        let stmRowBase = bucket * 64
        let nstmRowBase = stmRowBase + 32
        for v in 0 ..< 32 {
            let s = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[v])))
            let sProd = (s &* s) &* SIMD8<Int32>(truncatingIfNeeded: halfKA.outputWeights[stmRowBase + v])
            for lane in 0 ..< 8 { acc += Int64(sProd[lane]) }

            let n = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[v])))
            let nProd = (n &* n) &* SIMD8<Int32>(truncatingIfNeeded: halfKA.outputWeights[nstmRowBase + v])
            for lane in 0 ..< 8 { acc += Int64(nProd[lane]) }
        }
        return (acc / Int64(qa)) + Int64(halfKA.outputBias[bucket])
    }
}

extension TrainedChessNNUE {
    func evaluateBitboardThreats(
        board: InlineArray<64, UInt8>,
        whiteToMove: Bool,
        bitboards: ChessBitboardState,
        bucket: Int
    ) -> Int64 {
        var accum = BitboardThreatAccum()
        for v in 0 ..< 4 {
            let b = threats.featureBias[v]
            accum.stm[v] = b
            accum.nstm[v] = b
        }
        var count = 0
        let occ = bitboards.allOcc
        threats.featureWeights.withUnsafeBufferPointer { weights in
            var remaining = occ
            while remaining != 0 && count < 64 {
                let sq = whiteToMove ? remaining.trailingZeroBitCount : nextReversedRankSquare(remaining)
                remaining &= ~(UInt64(1) << sq)
                let pc = board[sq]
                var targets = attackMask(piece: pc, square: sq, occ: occ) & occ
                while targets != 0 && count < 64 {
                    let tsq = targets.trailingZeroBitCount
                    targets &= targets - 1
                    let pair = BitboardThreatPair(attPc: pc, vicPc: board[tsq], attSq: sq, vicSq: tsq)
                    accumulateSingleThreat(pair, weights: weights, accum: &accum)
                    count += 1
                }
            }
        }
        return scoreThreats(stm: accum.stm, nstm: accum.nstm, bucket: bucket)
    }

    private func nextReversedRankSquare(_ remaining: UInt64) -> Int {
        for rank in stride(from: 7, through: 0, by: -1) {
            let row = (remaining >> (rank * 8)) & 0xFF
            if row != 0 {
                return rank * 8 + row.trailingZeroBitCount
            }
        }
        return remaining.trailingZeroBitCount
    }

    private func attackMask(piece: UInt8, square: Int, occ: UInt64) -> UInt64 {
        let isOwn = piece <= ChessPiece.king
        let kind = isOwn ? piece : piece - ChessPiece.opponent
        switch kind {
        case ChessPiece.pawn:
            return isOwn ? ChessBitboardTables.ownPawnAttacks[square] : ChessBitboardTables.oppPawnAttacks[square]
        case ChessPiece.knight:
            return ChessBitboardTables.knightAttacks[square]
        case ChessPiece.bishop:
            return ChessBitboardTables.bishopAttacks(square: square, occupancy: occ)
        case ChessPiece.rook:
            return ChessBitboardTables.rookAttacks(square: square, occupancy: occ)
        case ChessPiece.queen:
            return ChessBitboardTables.bishopAttacks(square: square, occupancy: occ)
                | ChessBitboardTables.rookAttacks(square: square, occupancy: occ)
        default:
            return ChessBitboardTables.kingAttacks[square]
        }
    }

    private func accumulateSingleThreat(
        _ pair: BitboardThreatPair,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        accum: inout BitboardThreatAccum
    ) {
        let dr = (pair.vicSq >> 3) - (pair.attSq >> 3)
        let df = abs((pair.vicSq & 7) - (pair.attSq & 7))
        let cheb = max(abs(dr), df) > 2 ? 1 : 0
        let stmBase = (((Int(pair.attPc - 1) * 12 + Int(pair.vicPc - 1)) * 4) + ((dr > 0 ? 2 : 0) + cheb)) * 4
        for v in 0 ..< 4 { accum.stm[v] &+= weights[stmBase + v] }

        let oppAtt = pair.attPc > ChessPiece.opponent ? pair.attPc - ChessPiece.opponent : pair.attPc + ChessPiece.opponent
        let oppVic = pair.vicPc > ChessPiece.opponent ? pair.vicPc - ChessPiece.opponent : pair.vicPc + ChessPiece.opponent
        let nstmBase = (((Int(oppAtt - 1) * 12 + Int(oppVic - 1)) * 4) + ((-dr > 0 ? 2 : 0) + cheb)) * 4
        for v in 0 ..< 4 { accum.nstm[v] &+= weights[nstmBase + v] }
    }

    private func scoreThreats(
        stm: borrowing InlineArray<4, SIMD8<Int16>>,
        nstm: borrowing InlineArray<4, SIMD8<Int16>>,
        bucket: Int
    ) -> Int64 {
        let zero = SIMD8<Int32>(repeating: 0)
        let maxVal = SIMD8<Int32>(repeating: qa)
        var acc = Int64(0)
        let stmRowBase = bucket * 8
        let nstmRowBase = stmRowBase + 4
        for v in 0 ..< 4 {
            let s = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[v])))
            let sProd = (s &* s) &* SIMD8<Int32>(truncatingIfNeeded: threats.outputWeights[stmRowBase + v])
            for lane in 0 ..< 8 { acc += Int64(sProd[lane]) }

            let n = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[v])))
            let nProd = (n &* n) &* SIMD8<Int32>(truncatingIfNeeded: threats.outputWeights[nstmRowBase + v])
            for lane in 0 ..< 8 { acc += Int64(nProd[lane]) }
        }
        return (acc / Int64(qa)) + Int64(threats.outputBias[bucket])
    }
}
