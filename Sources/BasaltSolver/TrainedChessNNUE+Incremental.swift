import BasaltEnvs
import Foundation

public struct HalfKAAccumSlot: Sendable {
    var whiteKing: Int = 0
    var blackKing: Int = 0
    var pieceCount: Int = 0
    var whiteAccSlot: Int = 0
    var blackAccSlot: Int = 0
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
    private var whiteAccs: [SIMD8<Int16>]
    private var blackAccs: [SIMD8<Int16>]

    public init(maxPly: Int = 72) {
        let count = max(8, maxPly)
        self.slots = [HalfKAAccumSlot](repeating: HalfKAAccumSlot(), count: count)
        self.whiteAccs = [SIMD8<Int16>](repeating: .zero, count: count * 32)
        self.blackAccs = [SIMD8<Int16>](repeating: .zero, count: count * 32)
    }

    public mutating func reset(rootPosition: Chess, nnue: TrainedChessNNUE) {
        let isWhite = rootPosition.whiteToMove
        var whiteKing = 0
        var blackKing = 0
        var pieceCount = 0
        for sq in 0 ..< 64 {
            let pc = rootPosition.board[sq]
            guard pc != 0 else { continue }
            pieceCount += 1
            let absSq = isWhite ? sq : (sq ^ 56)
            if pc == ChessPiece.king {
                if isWhite { whiteKing = absSq } else { blackKing = absSq }
            } else if pc == ChessPiece.king + ChessPiece.opponent {
                if isWhite { blackKing = absSq } else { whiteKing = absSq }
            }
        }
        slots[0] = HalfKAAccumSlot(
            whiteKing: whiteKing,
            blackKing: blackKing,
            pieceCount: pieceCount,
            whiteAccSlot: 0,
            blackAccSlot: 0,
            whiteValid: true,
            blackValid: true,
            whiteNeedsRefresh: false,
            blackNeedsRefresh: false,
            parentIndex: -1,
            pendingDelta: ChessFastDelta(),
            hasPendingDelta: false
        )
        nnue.rebuildPerspectiveSlice(
            board: rootPosition.board, isWhiteToMove: isWhite,
            kingSquare: whiteKing, whitePerspective: true, into: &whiteAccs, dstBase: 0)
        nnue.rebuildPerspectiveSlice(
            board: rootPosition.board, isWhiteToMove: isWhite,
            kingSquare: blackKing, whitePerspective: false, into: &blackAccs, dstBase: 0)
    }

    public mutating func pushChild(ply: Int, delta: ChessFastDelta) {
        guard ply > 0, ply < slots.count else { return }
        let parentWhiteKing = slots[ply - 1].whiteKing
        let parentBlackKing = slots[ply - 1].blackKing
        let parentCount = slots[ply - 1].pieceCount
        var whiteKing = parentWhiteKing
        var blackKing = parentBlackKing
        var whiteRefresh = false
        var blackRefresh = false
        for i in 0 ..< delta.removalCount {
            let rem = delta.removals[i]
            if rem.piece == ChessPiece.king { whiteRefresh = true }
            if rem.piece == ChessPiece.king + ChessPiece.opponent { blackRefresh = true }
        }
        for i in 0 ..< delta.additionCount {
            let add = delta.additions[i]
            if add.piece == ChessPiece.king {
                whiteKing = add.square
                whiteRefresh = true
            } else if add.piece == ChessPiece.king + ChessPiece.opponent {
                blackKing = add.square
                blackRefresh = true
            }
        }
        slots[ply].whiteKing = whiteKing
        slots[ply].blackKing = blackKing
        slots[ply].pieceCount = parentCount - delta.removalCount + delta.additionCount
        slots[ply].whiteAccSlot = ply
        slots[ply].blackAccSlot = ply
        slots[ply].whiteValid = false
        slots[ply].blackValid = false
        slots[ply].whiteNeedsRefresh = whiteRefresh
        slots[ply].blackNeedsRefresh = blackRefresh
        slots[ply].parentIndex = ply - 1
        slots[ply].pendingDelta = delta
        slots[ply].hasPendingDelta = true
    }

    public mutating func pushNullMove(ply: Int) {
        guard ply > 0, ply < slots.count else { return }
        let whiteKing = slots[ply - 1].whiteKing
        let blackKing = slots[ply - 1].blackKing
        let pieceCount = slots[ply - 1].pieceCount
        slots[ply].whiteKing = whiteKing
        slots[ply].blackKing = blackKing
        slots[ply].pieceCount = pieceCount
        slots[ply].whiteAccSlot = ply
        slots[ply].blackAccSlot = ply
        slots[ply].whiteValid = false
        slots[ply].blackValid = false
        slots[ply].whiteNeedsRefresh = false
        slots[ply].blackNeedsRefresh = false
        slots[ply].parentIndex = ply - 1
        slots[ply].hasPendingDelta = false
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
        let wBase = slots[ply].whiteAccSlot * 32
        let bBase = slots[ply].blackAccSlot * 32
        let halfKASum = position.whiteToMove
            ? nnue.scoreHalfKASlice(stmAccs: whiteAccs, stmBase: wBase, nstmAccs: blackAccs, nstmBase: bBase, bucket: bucket)
            : nnue.scoreHalfKASlice(stmAccs: blackAccs, stmBase: bBase, nstmAccs: whiteAccs, nstmBase: wBase, bucket: bucket)
        let threatsSum = nnue.evaluateBitboardThreats(
            board: position.board,
            whiteToMove: position.whiteToMove,
            bitboards: bitboards,
            bucket: bucket
        )
        return nnue.finalizeCentipawns(halfKASum: halfKASum, threatsSum: threatsSum)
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
            if whitePerspective ? slots[cursor].whiteValid : slots[cursor].blackValid { break }
            if whitePerspective ? slots[cursor].whiteNeedsRefresh : slots[cursor].blackNeedsRefresh {
                needsRebuild = true
                break
            }
            cursor = slots[cursor].parentIndex
        }
        if needsRebuild || cursor < 0 {
            if whitePerspective {
                nnue.rebuildPerspectiveSlice(
                    board: position.board, isWhiteToMove: position.whiteToMove,
                    kingSquare: slots[ply].whiteKing, whitePerspective: true, into: &whiteAccs, dstBase: ply * 32)
                slots[ply].whiteAccSlot = ply
                slots[ply].whiteValid = true
            } else {
                nnue.rebuildPerspectiveSlice(
                    board: position.board, isWhiteToMove: position.whiteToMove,
                    kingSquare: slots[ply].blackKing, whitePerspective: false, into: &blackAccs, dstBase: ply * 32)
                slots[ply].blackAccSlot = ply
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
        if !slots[ply].hasPendingDelta {
            if whitePerspective {
                slots[ply].whiteAccSlot = slots[parentIdx].whiteAccSlot
                slots[ply].whiteValid = true
            } else {
                slots[ply].blackAccSlot = slots[parentIdx].blackAccSlot
                slots[ply].blackValid = true
            }
            return
        }
        let delta = slots[ply].pendingDelta
        if whitePerspective {
            let srcBase = slots[parentIdx].whiteAccSlot * 32
            nnue.applyFusedFastDelta(
                delta, kingSquare: slots[ply].whiteKing, whitePerspective: true,
                accs: &whiteAccs, srcBase: srcBase, dstBase: ply * 32)
            slots[ply].whiteAccSlot = ply
            slots[ply].whiteValid = true
        } else {
            let srcBase = slots[parentIdx].blackAccSlot * 32
            nnue.applyFusedFastDelta(
                delta, kingSquare: slots[ply].blackKing, whitePerspective: false,
                accs: &blackAccs, srcBase: srcBase, dstBase: ply * 32)
            slots[ply].blackAccSlot = ply
            slots[ply].blackValid = true
        }
    }
}

private struct ResolvedFeatureDelta {
    var rem0: Int = -1
    var rem1: Int = -1
    var add0: Int = -1
    var add1: Int = -1
    var remCount: Int = 0
    var addCount: Int = 0
}

private struct PieceThreatBatch {
    let attSq: Int
    let attPc: UInt8
    let targets: UInt64
}

private struct ThreatRegState {
    var s0: SIMD8<Int16>
    var s1: SIMD8<Int16>
    var s2: SIMD8<Int16>
    var s3: SIMD8<Int16>
    var n0: SIMD8<Int16>
    var n1: SIMD8<Int16>
    var n2: SIMD8<Int16>
    var n3: SIMD8<Int16>
}

extension TrainedChessNNUE {
    func rebuildPerspectiveSlice(
        board: InlineArray<64, UInt8>,
        isWhiteToMove: Bool,
        kingSquare: Int,
        whitePerspective: Bool,
        into accs: inout [SIMD8<Int16>],
        dstBase: Int
    ) {
        let bucket = ChessHalfKAv2Accumulator.kingBucketIndex(kingSquare: kingSquare, whitePerspective: whitePerspective)
        let flipToPersp = (isWhiteToMove != whitePerspective)
        halfKA.featureBias.withUnsafeBufferPointer { bias in
            halfKA.featureWeights.withUnsafeBufferPointer { weights in
                accs.withUnsafeMutableBufferPointer { dst in
                    for v in 0 ..< 32 { dst[dstBase + v] = bias[v] }
                    for sq in 0 ..< 64 {
                        let raw = board[sq]
                        guard raw != 0 else { continue }
                        let pc = flipToPersp ? (raw > ChessPiece.opponent ? raw - ChessPiece.opponent : raw + ChessPiece.opponent) : raw
                        guard pc != ChessPiece.king else { continue }
                        let plane = Int(pc <= ChessPiece.queen ? pc - 1 : pc - 2)
                        let viewSq = flipToPersp ? (sq ^ 56) : sq
                        let osq = bucket.mirrorX ? (viewSq ^ 7) : viewSq
                        let base = ((bucket.bucket * 11 + plane) * 64 + osq) * 32
                        for v in 0 ..< 32 { dst[dstBase + v] &+= weights[base + v] }
                    }
                }
            }
        }
    }

    func applyFusedFastDelta(
        _ delta: ChessFastDelta,
        kingSquare: Int,
        whitePerspective: Bool,
        accs: inout [SIMD8<Int16>],
        srcBase: Int,
        dstBase: Int
    ) {
        let bucket = ChessHalfKAv2Accumulator.kingBucketIndex(kingSquare: kingSquare, whitePerspective: whitePerspective)
        let resolved = resolveDeltaBases(delta, bucket: bucket, whitePerspective: whitePerspective)
        halfKA.featureWeights.withUnsafeBufferPointer { w in
            accs.withUnsafeMutableBufferPointer { buf in
                switch (resolved.remCount, resolved.addCount) {
                case (1, 1):
                    let r0 = resolved.rem0
                    let a0 = resolved.add0
                    for v in 0 ..< 32 { buf[dstBase + v] = buf[srcBase + v] &- w[r0 + v] &+ w[a0 + v] }
                case (2, 1):
                    let r0 = resolved.rem0
                    let r1 = resolved.rem1
                    let a0 = resolved.add0
                    for v in 0 ..< 32 { buf[dstBase + v] = buf[srcBase + v] &- w[r0 + v] &- w[r1 + v] &+ w[a0 + v] }
                case (2, 2):
                    let r0 = resolved.rem0
                    let r1 = resolved.rem1
                    let a0 = resolved.add0
                    let a1 = resolved.add1
                    for v in 0 ..< 32 {
                        buf[dstBase + v] = buf[srcBase + v] &- w[r0 + v] &- w[r1 + v] &+ w[a0 + v] &+ w[a1 + v]
                    }
                default:
                    Self.applyGeneralDelta(resolved, weights: w, buf: buf, srcBase: srcBase, dstBase: dstBase)
                }
            }
        }
    }

    private static func applyGeneralDelta(
        _ resolved: ResolvedFeatureDelta,
        weights w: UnsafeBufferPointer<SIMD8<Int16>>,
        buf: UnsafeMutableBufferPointer<SIMD8<Int16>>,
        srcBase: Int,
        dstBase: Int
    ) {
        for v in 0 ..< 32 { buf[dstBase + v] = buf[srcBase + v] }
        if resolved.remCount >= 1 { for v in 0 ..< 32 { buf[dstBase + v] &-= w[resolved.rem0 + v] } }
        if resolved.remCount >= 2 { for v in 0 ..< 32 { buf[dstBase + v] &-= w[resolved.rem1 + v] } }
        if resolved.addCount >= 1 { for v in 0 ..< 32 { buf[dstBase + v] &+= w[resolved.add0 + v] } }
        if resolved.addCount >= 2 { for v in 0 ..< 32 { buf[dstBase + v] &+= w[resolved.add1 + v] } }
    }

    private func resolveDeltaBases(
        _ delta: ChessFastDelta,
        bucket: (bucket: Int, mirrorX: Bool),
        whitePerspective: Bool
    ) -> ResolvedFeatureDelta {
        var out = ResolvedFeatureDelta()
        for i in 0 ..< delta.removalCount {
            if let base = featureBase(change: delta.removals[i], bucket: bucket, whitePerspective: whitePerspective) {
                if out.remCount == 0 { out.rem0 = base } else { out.rem1 = base }
                out.remCount += 1
            }
        }
        for i in 0 ..< delta.additionCount {
            if let base = featureBase(change: delta.additions[i], bucket: bucket, whitePerspective: whitePerspective) {
                if out.addCount == 0 { out.add0 = base } else { out.add1 = base }
                out.addCount += 1
            }
        }
        return out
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
}

extension TrainedChessNNUE {
    func scoreHalfKASlice(
        stmAccs: [SIMD8<Int16>],
        stmBase: Int,
        nstmAccs: [SIMD8<Int16>],
        nstmBase: Int,
        bucket: Int
    ) -> Int64 {
        let stmRowBase = bucket * 64
        let nstmRowBase = stmRowBase + 32
        let acc = stmAccs.withUnsafeBufferPointer { stmBuf in
            nstmAccs.withUnsafeBufferPointer { nstmBuf in
                halfKA.outputWeights.withUnsafeBufferPointer { weights -> Int64 in
                    if qa <= 255 {
                        let zero16 = SIMD8<Int16>(repeating: 0)
                        let max16 = SIMD8<Int16>(repeating: Int16(qa))
                        var accLow = SIMD4<Int64>(repeating: 0)
                        var accHigh = SIMD4<Int64>(repeating: 0)
                        for v in 0 ..< 32 {
                            let s32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, stmBuf[stmBase + v])))
                            let sProd = (s32 &* s32) &* SIMD8<Int32>(truncatingIfNeeded: weights[stmRowBase + v])
                            accLow &+= SIMD4<Int64>(truncatingIfNeeded: sProd.lowHalf)
                            accHigh &+= SIMD4<Int64>(truncatingIfNeeded: sProd.highHalf)

                            let n32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, nstmBuf[nstmBase + v])))
                            let nProd = (n32 &* n32) &* SIMD8<Int32>(truncatingIfNeeded: weights[nstmRowBase + v])
                            accLow &+= SIMD4<Int64>(truncatingIfNeeded: nProd.lowHalf)
                            accHigh &+= SIMD4<Int64>(truncatingIfNeeded: nProd.highHalf)
                        }
                        return (accLow &+ accHigh).wrappedSum()
                    }
                    let zero = SIMD8<Int32>(repeating: 0)
                    let maxVal = SIMD8<Int32>(repeating: qa)
                    var sum = Int64(0)
                    for v in 0 ..< 32 {
                        let s = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stmBuf[stmBase + v]))))
                        sum &+= (s &* s &* SIMD8<Int64>(truncatingIfNeeded: weights[stmRowBase + v])).wrappedSum()
                        let n = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstmBuf[nstmBase + v]))))
                        sum &+= (n &* n &* SIMD8<Int64>(truncatingIfNeeded: weights[nstmRowBase + v])).wrappedSum()
                    }
                    return sum
                }
            }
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
        var regs = ThreatRegState(
            s0: threats.featureBias[0], s1: threats.featureBias[1],
            s2: threats.featureBias[2], s3: threats.featureBias[3],
            n0: threats.featureBias[0], n1: threats.featureBias[1],
            n2: threats.featureBias[2], n3: threats.featureBias[3]
        )
        var count = 0
        let occ = bitboards.allOcc
        threats.featureWeights.withUnsafeBufferPointer { weights in
            var remaining = occ
            while remaining != 0 && count < 64 {
                let sq: Int
                if whiteToMove {
                    sq = remaining.trailingZeroBitCount
                    remaining &= remaining &- 1
                } else {
                    let revRank = (63 - remaining.leadingZeroBitCount) >> 3
                    let row = (remaining >> (revRank << 3)) & 0xFF
                    sq = (revRank << 3) | row.trailingZeroBitCount
                    remaining &= ~(UInt64(1) << sq)
                }
                let pc = board[sq]
                let targets = attackMask(piece: pc, square: sq, occ: occ) & occ
                if targets != 0 {
                    let batch = PieceThreatBatch(attSq: sq, attPc: pc, targets: targets)
                    Self.accumulatePieceThreats(
                        board: board, batch: batch, weights: weights, state: &regs, count: &count)
                }
            }
        }
        return scoreThreatRegs(regs, bucket: bucket)
    }

    private static func accumulatePieceThreats(
        board: InlineArray<64, UInt8>,
        batch: PieceThreatBatch,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        state regs: inout ThreatRegState,
        count: inout Int
    ) {
        var targets = batch.targets
        let attRank = batch.attSq >> 3
        let attFile = batch.attSq & 7
        let stmAttOff = Int(batch.attPc - 1) * 12
        let oppAtt = batch.attPc > ChessPiece.opponent ? batch.attPc - ChessPiece.opponent : batch.attPc + ChessPiece.opponent
        let nstmAttOff = Int(oppAtt - 1) * 12
        while targets != 0 && count < 64 {
            let tsq = targets.trailingZeroBitCount
            targets &= targets &- 1
            let vicPc = board[tsq]
            let dr = (tsq >> 3) - attRank
            let df = abs((tsq & 7) - attFile)
            let cheb = max(abs(dr), df) > 2 ? 1 : 0
            let stmBase = ((stmAttOff + Int(vicPc - 1)) * 4 + ((dr > 0 ? 2 : 0) + cheb)) * 4
            regs.s0 &+= weights[stmBase]
            regs.s1 &+= weights[stmBase + 1]
            regs.s2 &+= weights[stmBase + 2]
            regs.s3 &+= weights[stmBase + 3]

            let oppVic = vicPc > ChessPiece.opponent ? vicPc - ChessPiece.opponent : vicPc + ChessPiece.opponent
            let nstmBase = ((nstmAttOff + Int(oppVic - 1)) * 4 + ((-dr > 0 ? 2 : 0) + cheb)) * 4
            regs.n0 &+= weights[nstmBase]
            regs.n1 &+= weights[nstmBase + 1]
            regs.n2 &+= weights[nstmBase + 2]
            regs.n3 &+= weights[nstmBase + 3]
            count += 1
        }
    }

    @inline(__always)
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
}

extension TrainedChessNNUE {
    fileprivate func scoreThreatRegs(_ regs: ThreatRegState, bucket: Int) -> Int64 {
        let stmRowBase = bucket * 8
        let nstmRowBase = stmRowBase + 4
        let acc = threats.outputWeights.withUnsafeBufferPointer { weights -> Int64 in
            if qa <= 255 {
                let zero16 = SIMD8<Int16>(repeating: 0)
                let max16 = SIMD8<Int16>(repeating: Int16(qa))
                var accLow = SIMD4<Int64>(repeating: 0)
                var accHigh = SIMD4<Int64>(repeating: 0)
                accumulateThreatLane(regs.s0, w: weights[stmRowBase], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.s1, w: weights[stmRowBase + 1], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.s2, w: weights[stmRowBase + 2], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.s3, w: weights[stmRowBase + 3], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.n0, w: weights[nstmRowBase], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.n1, w: weights[nstmRowBase + 1], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.n2, w: weights[nstmRowBase + 2], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                accumulateThreatLane(regs.n3, w: weights[nstmRowBase + 3], zero16: zero16, max16: max16, low: &accLow, high: &accHigh)
                return (accLow &+ accHigh).wrappedSum()
            }
            let sArr: InlineArray<4, SIMD8<Int16>> = [regs.s0, regs.s1, regs.s2, regs.s3]
            let nArr: InlineArray<4, SIMD8<Int16>> = [regs.n0, regs.n1, regs.n2, regs.n3]
            let zero = SIMD8<Int32>(repeating: 0)
            let maxVal = SIMD8<Int32>(repeating: qa)
            var sum = Int64(0)
            for v in 0 ..< 4 {
                let s = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: sArr[v]))))
                sum &+= (s &* s &* SIMD8<Int64>(truncatingIfNeeded: weights[stmRowBase + v])).wrappedSum()
                let n = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nArr[v]))))
                sum &+= (n &* n &* SIMD8<Int64>(truncatingIfNeeded: weights[nstmRowBase + v])).wrappedSum()
            }
            return sum
        }
        return (acc / Int64(qa)) + Int64(threats.outputBias[bucket])
    }

    @inline(__always)
    private func accumulateThreatLane(
        _ vec: SIMD8<Int16>,
        w: SIMD8<Int16>,
        zero16: SIMD8<Int16>,
        max16: SIMD8<Int16>,
        low: inout SIMD4<Int64>,
        high: inout SIMD4<Int64>
    ) {
        let clamped = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, vec)))
        let prod = (clamped &* clamped) &* SIMD8<Int32>(truncatingIfNeeded: w)
        low &+= SIMD4<Int64>(truncatingIfNeeded: prod.lowHalf)
        high &+= SIMD4<Int64>(truncatingIfNeeded: prod.highHalf)
    }
}
