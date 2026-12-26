import BasaltEnvs
import Foundation

public struct DraughtsNNUEAccumulator: Sendable, Equatable {
    public static let maxVecs = 64

    public var stm = InlineArray<64, SIMD8<Int16>>(repeating: .zero)
    public var nstm = InlineArray<64, SIMD8<Int16>>(repeating: .zero)
    public var activeVecs: Int

    public init(activeVecs: Int = 16) {
        self.activeVecs = max(1, min(Self.maxVecs, activeVecs))
    }

    public mutating func reset(bias: [SIMD8<Int16>]) {
        activeVecs = max(1, min(Self.maxVecs, bias.count))
        for v in 0 ..< activeVecs {
            stm[v] = bias[v]
            nstm[v] = bias[v]
        }
    }

    public mutating func copy(from parent: borrowing DraughtsNNUEAccumulator, vecs: Int, swapPerspectives: Bool) {
        activeVecs = vecs
        if swapPerspectives {
            for v in 0 ..< vecs {
                stm[v] = parent.nstm[v]
                nstm[v] = parent.stm[v]
            }
        } else {
            for v in 0 ..< vecs {
                stm[v] = parent.stm[v]
                nstm[v] = parent.nstm[v]
            }
        }
    }

    public mutating func addFeature(
        _ featureIndex: Int,
        toSTM: Bool,
        weights: UnsafeBufferPointer<SIMD8<Int16>>
    ) {
        let base = featureIndex * activeVecs
        if toSTM {
            for v in 0 ..< activeVecs { stm[v] &+= weights[base + v] }
        } else {
            for v in 0 ..< activeVecs { nstm[v] &+= weights[base + v] }
        }
    }

    public mutating func removeFeature(
        _ featureIndex: Int,
        fromSTM: Bool,
        weights: UnsafeBufferPointer<SIMD8<Int16>>
    ) {
        let base = featureIndex * activeVecs
        if fromSTM {
            for v in 0 ..< activeVecs { stm[v] &-= weights[base + v] }
        } else {
            for v in 0 ..< activeVecs { nstm[v] &-= weights[base + v] }
        }
    }

    public static func == (lhs: DraughtsNNUEAccumulator, rhs: DraughtsNNUEAccumulator) -> Bool {
        guard lhs.activeVecs == rhs.activeVecs else { return false }
        for v in 0 ..< lhs.activeVecs {
            if lhs.stm[v] != rhs.stm[v] || lhs.nstm[v] != rhs.nstm[v] { return false }
        }
        return true
    }
}

public struct DraughtsBoardPlanes: Sendable, Equatable {
    public let ownMen: UInt64
    public let ownKings: UInt64
    public let oppMen: UInt64
    public let oppKings: UInt64

    public init(ownMen: UInt64, ownKings: UInt64, oppMen: UInt64, oppKings: UInt64) {
        self.ownMen = ownMen
        self.ownKings = ownKings
        self.oppMen = oppMen
        self.oppKings = oppKings
    }

    public init(_ position: Draughts100) {
        self.ownMen = position.ownMen & Draughts100Geometry.boardMask
        self.ownKings = position.ownKings & Draughts100Geometry.boardMask
        self.oppMen = (position.opponentMen & ~position.capturedMask) & Draughts100Geometry.boardMask
        self.oppKings = (position.opponentKings & ~position.capturedMask) & Draughts100Geometry.boardMask
    }

    public init(_ position: Checkers) {
        self.ownMen = UInt64(position.ownMen)
        self.ownKings = UInt64(position.ownKings)
        self.oppMen = UInt64(position.opponentMen)
        self.oppKings = UInt64(position.opponentKings)
    }

    public var totalPieces: Int {
        ownMen.nonzeroBitCount + ownKings.nonzeroBitCount + oppMen.nonzeroBitCount + oppKings.nonzeroBitCount
    }
}

extension DraughtsVariantNNUE {
    public func updateAccumulator(
        parent: borrowing DraughtsNNUEAccumulator,
        from prev: DraughtsBoardPlanes,
        to next: DraughtsBoardPlanes,
        sideToMoveChanged: Bool
    ) -> DraughtsNNUEAccumulator {
        var child = DraughtsNNUEAccumulator(activeVecs: spec.hiddenVecs)
        writeUpdatedAccumulator(
            parent: parent, into: &child, from: prev, to: next, sideToMoveChanged: sideToMoveChanged
        )
        return child
    }

    public func writeUpdatedAccumulator(
        parent: borrowing DraughtsNNUEAccumulator,
        into child: inout DraughtsNNUEAccumulator,
        from prev: DraughtsBoardPlanes,
        to next: DraughtsBoardPlanes,
        sideToMoveChanged: Bool
    ) {
        child.copy(from: parent, vecs: spec.hiddenVecs, swapPerspectives: sideToMoveChanged)
        let mask = spec.boardMask
        let prevOwnMen = sideToMoveChanged ? reverseBoardBits(prev.oppMen & mask) : (prev.ownMen & mask)
        let prevOwnKings = sideToMoveChanged ? reverseBoardBits(prev.oppKings & mask) : (prev.ownKings & mask)
        let prevOppMen = sideToMoveChanged ? reverseBoardBits(prev.ownMen & mask) : (prev.oppMen & mask)
        let prevOppKings = sideToMoveChanged ? reverseBoardBits(prev.ownKings & mask) : (prev.oppKings & mask)
        featureWeights.withUnsafeBufferPointer { weights in
            applyPlaneDelta(prev: prevOwnMen, next: next.ownMen & mask, stmPlane: 0, nstmPlane: 2, weights: weights, acc: &child)
            applyPlaneDelta(prev: prevOwnKings, next: next.ownKings & mask, stmPlane: 1, nstmPlane: 3, weights: weights, acc: &child)
            applyPlaneDelta(prev: prevOppMen, next: next.oppMen & mask, stmPlane: 2, nstmPlane: 0, weights: weights, acc: &child)
            applyPlaneDelta(prev: prevOppKings, next: next.oppKings & mask, stmPlane: 3, nstmPlane: 1, weights: weights, acc: &child)
        }
    }

    private func applyPlaneDelta(
        prev: UInt64,
        next: UInt64,
        stmPlane: Int,
        nstmPlane: Int,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        acc: inout DraughtsNNUEAccumulator
    ) {
        let sqCount = spec.squareCount
        let stmOffset = stmPlane * sqCount
        let nstmOffset = nstmPlane * sqCount
        var removed = prev & ~next
        while removed != 0 {
            let sq = removed.trailingZeroBitCount
            removed &= removed - 1
            acc.removeFeature(stmOffset + sq, fromSTM: true, weights: weights)
            acc.removeFeature(nstmOffset + (sqCount - 1 - sq), fromSTM: false, weights: weights)
        }
        var added = next & ~prev
        while added != 0 {
            let sq = added.trailingZeroBitCount
            added &= added - 1
            acc.addFeature(stmOffset + sq, toSTM: true, weights: weights)
            acc.addFeature(nstmOffset + (sqCount - 1 - sq), toSTM: false, weights: weights)
        }
    }

    @inline(__always)
    func reverseBoardBits(_ bits: UInt64) -> UInt64 {
        if spec.squareCount == 50 {
            return Draughts100Geometry.reversed(bits)
        }
        var value = UInt32(truncatingIfNeeded: bits)
        value = ((value >> 1) & 0x5555_5555) | ((value & 0x5555_5555) << 1)
        value = ((value >> 2) & 0x3333_3333) | ((value & 0x3333_3333) << 2)
        value = ((value >> 4) & 0x0F0F_0F0F) | ((value & 0x0F0F_0F0F) << 4)
        return UInt64(value.byteSwapped)
    }
}

extension DraughtsVariantNNUE {
    func scoreAccumulatorsVectorized(
        stm: borrowing InlineArray<64, SIMD8<Int16>>,
        nstm: borrowing InlineArray<64, SIMD8<Int16>>,
        totalPieces: Int
    ) -> Int {
        guard totalPieces > 0 else { return 0 }
        let bucket = phaseBucket(totalPieces: totalPieces)
        let vecs = spec.hiddenVecs
        let stmRowBase = bucket * (vecs * 2)
        let nstmRowBase = stmRowBase + vecs
        let weights = outputWeights
        let sum: Int64
        if qa <= 255 {
            let zero16 = SIMD8<Int16>(repeating: 0)
            let max16 = SIMD8<Int16>(repeating: Int16(qa))
            var accLow = SIMD4<Int64>(repeating: 0)
            var accHigh = SIMD4<Int64>(repeating: 0)
            for v in 0 ..< vecs {
                let s32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, stm[v])))
                let sProd = (s32 &* s32) &* SIMD8<Int32>(truncatingIfNeeded: weights[stmRowBase + v])
                accLow &+= SIMD4<Int64>(truncatingIfNeeded: sProd.lowHalf)
                accHigh &+= SIMD4<Int64>(truncatingIfNeeded: sProd.highHalf)

                let n32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, nstm[v])))
                let nProd = (n32 &* n32) &* SIMD8<Int32>(truncatingIfNeeded: weights[nstmRowBase + v])
                accLow &+= SIMD4<Int64>(truncatingIfNeeded: nProd.lowHalf)
                accHigh &+= SIMD4<Int64>(truncatingIfNeeded: nProd.highHalf)
            }
            sum = (accLow &+ accHigh).wrappedSum()
        } else {
            let zero = SIMD8<Int32>(repeating: 0)
            let maxVal = SIMD8<Int32>(repeating: qa)
            var total = Int64(0)
            for v in 0 ..< vecs {
                let s = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[v]))))
                total &+= (s &* s &* SIMD8<Int64>(truncatingIfNeeded: weights[stmRowBase + v])).wrappedSum()
                let n = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[v]))))
                total &+= (n &* n &* SIMD8<Int64>(truncatingIfNeeded: weights[nstmRowBase + v])).wrappedSum()
            }
            sum = total
        }
        return finalizeCentipawns(sum: sum, bucket: bucket)
    }

    func evaluateSlice(
        stmBuf: [SIMD8<Int16>],
        nstmBuf: [SIMD8<Int16>],
        base: Int,
        totalPieces: Int
    ) -> Int {
        guard totalPieces > 0 else { return 0 }
        let bucket = phaseBucket(totalPieces: totalPieces)
        let vecs = spec.hiddenVecs
        let stmRowBase = bucket * (vecs * 2)
        let nstmRowBase = stmRowBase + vecs
        let sum = stmBuf.withUnsafeBufferPointer { stm in
            nstmBuf.withUnsafeBufferPointer { nstm in
                outputWeights.withUnsafeBufferPointer { weights -> Int64 in
                    if qa <= 255 {
                        let zero16 = SIMD8<Int16>(repeating: 0)
                        let max16 = SIMD8<Int16>(repeating: Int16(qa))
                        var accLow = SIMD4<Int64>(repeating: 0)
                        var accHigh = SIMD4<Int64>(repeating: 0)
                        for v in 0 ..< vecs {
                            let s32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, stm[base + v])))
                            let sProd = (s32 &* s32) &* SIMD8<Int32>(truncatingIfNeeded: weights[stmRowBase + v])
                            accLow &+= SIMD4<Int64>(truncatingIfNeeded: sProd.lowHalf)
                            accHigh &+= SIMD4<Int64>(truncatingIfNeeded: sProd.highHalf)

                            let n32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, nstm[base + v])))
                            let nProd = (n32 &* n32) &* SIMD8<Int32>(truncatingIfNeeded: weights[nstmRowBase + v])
                            accLow &+= SIMD4<Int64>(truncatingIfNeeded: nProd.lowHalf)
                            accHigh &+= SIMD4<Int64>(truncatingIfNeeded: nProd.highHalf)
                        }
                        return (accLow &+ accHigh).wrappedSum()
                    }
                    let zero = SIMD8<Int32>(repeating: 0)
                    let maxVal = SIMD8<Int32>(repeating: qa)
                    var total = Int64(0)
                    for v in 0 ..< vecs {
                        let s = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[base + v]))))
                        total &+= (s &* s &* SIMD8<Int64>(truncatingIfNeeded: weights[stmRowBase + v])).wrappedSum()
                        let n = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[base + v]))))
                        total &+= (n &* n &* SIMD8<Int64>(truncatingIfNeeded: weights[nstmRowBase + v])).wrappedSum()
                    }
                    return total
                }
            }
        }
        return finalizeCentipawns(sum: sum, bucket: bucket)
    }

    @inline(__always)
    private func finalizeCentipawns(sum: Int64, bucket: Int) -> Int {
        let qa128 = Int128(qa)
        let denom = qa128 * Int128(qb)
        let rawOut = (Int128(sum) / qa128) + Int128(outputBias[bucket])
        let cp = (rawOut * Int128(scale)) / denom
        return Int(max(Int128(-15_000), min(Int128(15_000), cp)))
    }
}

private struct DraughtsSlotMeta {
    var prevPlanes = DraughtsBoardPlanes(ownMen: 0, ownKings: 0, oppMen: 0, oppKings: 0)
    var nextPlanes = DraughtsBoardPlanes(ownMen: 0, ownKings: 0, oppMen: 0, oppKings: 0)
    var sideToMoveChanged: Bool = true
    var valid: Bool = false
}

private struct DraughtsPlaneMeta {
    let stmPlane: Int
    let nstmPlane: Int
    let sqCount: Int
    let vecs: Int
}

private struct DraughtsDualBuffers {
    let weights: UnsafeBufferPointer<SIMD8<Int16>>
    let stm: UnsafeMutableBufferPointer<SIMD8<Int16>>
    let nstm: UnsafeMutableBufferPointer<SIMD8<Int16>>
}

internal final class DraughtsIncrementalNNUE {
    let variant: DraughtsVariantNNUE
    private let vecs: Int
    private var stmBuf: [SIMD8<Int16>]
    private var nstmBuf: [SIMD8<Int16>]
    private var meta: [DraughtsSlotMeta]

    init(variant: DraughtsVariantNNUE, maxPly: Int = 96) {
        self.variant = variant
        let count = max(2, maxPly)
        self.vecs = variant.spec.hiddenVecs
        self.stmBuf = [SIMD8<Int16>](repeating: .zero, count: count * vecs)
        self.nstmBuf = [SIMD8<Int16>](repeating: .zero, count: count * vecs)
        self.meta = [DraughtsSlotMeta](repeating: DraughtsSlotMeta(), count: count)
    }

    func setRoot(_ planes: DraughtsBoardPlanes) {
        let mask = variant.spec.boardMask
        let sqCount = variant.spec.squareCount
        variant.featureBias.withUnsafeBufferPointer { bias in
            variant.featureWeights.withUnsafeBufferPointer { weights in
                stmBuf.withUnsafeMutableBufferPointer { stm in
                    nstmBuf.withUnsafeMutableBufferPointer { nstm in
                        for v in 0 ..< vecs {
                            stm[v] = bias[v]
                            nstm[v] = bias[v]
                        }
                        let bufs = DraughtsDualBuffers(weights: weights, stm: stm, nstm: nstm)
                        Self.addRootPlane(planes.ownMen & mask, meta: DraughtsPlaneMeta(stmPlane: 0, nstmPlane: 2, sqCount: sqCount, vecs: vecs), bufs: bufs)
                        Self.addRootPlane(planes.ownKings & mask, meta: DraughtsPlaneMeta(stmPlane: 1, nstmPlane: 3, sqCount: sqCount, vecs: vecs), bufs: bufs)
                        Self.addRootPlane(planes.oppMen & mask, meta: DraughtsPlaneMeta(stmPlane: 2, nstmPlane: 0, sqCount: sqCount, vecs: vecs), bufs: bufs)
                        Self.addRootPlane(planes.oppKings & mask, meta: DraughtsPlaneMeta(stmPlane: 3, nstmPlane: 1, sqCount: sqCount, vecs: vecs), bufs: bufs)
                    }
                }
            }
        }
        meta[0].valid = true
        for idx in 1 ..< meta.count { meta[idx].valid = false }
    }

    func pushChild(ply: Int, from prev: DraughtsBoardPlanes, to next: DraughtsBoardPlanes, sideToMoveChanged: Bool) {
        let nextPly = ply + 1
        guard ply >= 0, nextPly < meta.count else { return }
        meta[nextPly] = DraughtsSlotMeta(
            prevPlanes: prev,
            nextPlanes: next,
            sideToMoveChanged: sideToMoveChanged,
            valid: false
        )
    }

    func evaluate(ply: Int, planes: DraughtsBoardPlanes) -> Int {
        guard ply >= 0, ply < meta.count, meta[0].valid else {
            return variant.evaluate(
                ownMen: planes.ownMen, ownKings: planes.ownKings, oppMen: planes.oppMen, oppKings: planes.oppKings
            )
        }
        ensureValid(ply: ply)
        return variant.evaluateSlice(stmBuf: stmBuf, nstmBuf: nstmBuf, base: ply * vecs, totalPieces: planes.totalPieces)
    }
}

extension DraughtsIncrementalNNUE {
    private func ensureValid(ply: Int) {
        if meta[ply].valid { return }
        var cursor = ply
        while cursor > 0 && !meta[cursor].valid {
            cursor -= 1
        }
        var cur = cursor + 1
        while cur <= ply {
            materializeSlot(ply: cur)
            cur += 1
        }
    }

    private func materializeSlot(ply: Int) {
        let slot = meta[ply]
        let mask = variant.spec.boardMask
        let swapped = slot.sideToMoveChanged
        let prevOwnMen = swapped ? variant.reverseBoardBits(slot.prevPlanes.oppMen & mask) : (slot.prevPlanes.ownMen & mask)
        let prevOwnKings = swapped ? variant.reverseBoardBits(slot.prevPlanes.oppKings & mask) : (slot.prevPlanes.ownKings & mask)
        let prevOppMen = swapped ? variant.reverseBoardBits(slot.prevPlanes.ownMen & mask) : (slot.prevPlanes.oppMen & mask)
        let prevOppKings = swapped ? variant.reverseBoardBits(slot.prevPlanes.ownKings & mask) : (slot.prevPlanes.oppKings & mask)
        let nextOwnMen = slot.nextPlanes.ownMen & mask
        let nextOwnKings = slot.nextPlanes.ownKings & mask
        let nextOppMen = slot.nextPlanes.oppMen & mask
        let nextOppKings = slot.nextPlanes.oppKings & mask
        let srcBase = (ply - 1) * vecs
        let dstBase = ply * vecs
        let sqCount = variant.spec.squareCount
        if swapped && prevOwnMen == nextOwnMen && prevOwnKings == nextOwnKings {
            if prevOppKings == nextOppKings,
               tryFusedQuietSlide(prev: prevOppMen, next: nextOppMen, stmPlane: 2, nstmPlane: 0, srcBase: srcBase, dstBase: dstBase) {
                meta[ply].valid = true
                return
            }
            if prevOppMen == nextOppMen,
               tryFusedQuietSlide(prev: prevOppKings, next: nextOppKings, stmPlane: 3, nstmPlane: 1, srcBase: srcBase, dstBase: dstBase) {
                meta[ply].valid = true
                return
            }
        }
        variant.featureWeights.withUnsafeBufferPointer { weights in
            stmBuf.withUnsafeMutableBufferPointer { stm in
                nstmBuf.withUnsafeMutableBufferPointer { nstm in
                    if swapped {
                        for v in 0 ..< vecs {
                            stm[dstBase + v] = nstm[srcBase + v]
                            nstm[dstBase + v] = stm[srcBase + v]
                        }
                    } else {
                        for v in 0 ..< vecs {
                            stm[dstBase + v] = stm[srcBase + v]
                            nstm[dstBase + v] = nstm[srcBase + v]
                        }
                    }
                    let bufs = DraughtsDualBuffers(weights: weights, stm: stm, nstm: nstm)
                    Self.applyBufDelta(prev: prevOwnMen, next: nextOwnMen, meta: DraughtsPlaneMeta(stmPlane: 0, nstmPlane: 2, sqCount: sqCount, vecs: vecs), dstBase: dstBase, bufs: bufs)
                    Self.applyBufDelta(prev: prevOwnKings, next: nextOwnKings, meta: DraughtsPlaneMeta(stmPlane: 1, nstmPlane: 3, sqCount: sqCount, vecs: vecs), dstBase: dstBase, bufs: bufs)
                    Self.applyBufDelta(prev: prevOppMen, next: nextOppMen, meta: DraughtsPlaneMeta(stmPlane: 2, nstmPlane: 0, sqCount: sqCount, vecs: vecs), dstBase: dstBase, bufs: bufs)
                    Self.applyBufDelta(prev: prevOppKings, next: nextOppKings, meta: DraughtsPlaneMeta(stmPlane: 3, nstmPlane: 1, sqCount: sqCount, vecs: vecs), dstBase: dstBase, bufs: bufs)
                }
            }
        }
        meta[ply].valid = true
    }

    private func tryFusedQuietSlide(
        prev: UInt64,
        next: UInt64,
        stmPlane: Int,
        nstmPlane: Int,
        srcBase: Int,
        dstBase: Int
    ) -> Bool {
        let removed = prev & ~next
        let added = next & ~prev
        guard removed != 0, (removed & (removed &- 1)) == 0,
              added != 0, (added & (added &- 1)) == 0 else {
            return false
        }
        let sqCount = variant.spec.squareCount
        let remSq = removed.trailingZeroBitCount
        let addSq = added.trailingZeroBitCount
        let remStmBase = (stmPlane * sqCount + remSq) * vecs
        let addStmBase = (stmPlane * sqCount + addSq) * vecs
        let remNstmBase = (nstmPlane * sqCount + (sqCount - 1 - remSq)) * vecs
        let addNstmBase = (nstmPlane * sqCount + (sqCount - 1 - addSq)) * vecs
        variant.featureWeights.withUnsafeBufferPointer { w in
            stmBuf.withUnsafeMutableBufferPointer { stm in
                nstmBuf.withUnsafeMutableBufferPointer { nstm in
                    for v in 0 ..< vecs {
                        stm[dstBase + v] = nstm[srcBase + v] &- w[remStmBase + v] &+ w[addStmBase + v]
                        nstm[dstBase + v] = stm[srcBase + v] &- w[remNstmBase + v] &+ w[addNstmBase + v]
                    }
                }
            }
        }
        return true
    }
}

extension DraughtsIncrementalNNUE {
    private static func addRootPlane(_ bits: UInt64, meta: DraughtsPlaneMeta, bufs: DraughtsDualBuffers) {
        let stmOff = meta.stmPlane * meta.sqCount
        let nstmOff = meta.nstmPlane * meta.sqCount
        var remaining = bits
        while remaining != 0 {
            let sq = remaining.trailingZeroBitCount
            remaining &= remaining &- 1
            let sBase = (stmOff + sq) * meta.vecs
            let nBase = (nstmOff + (meta.sqCount - 1 - sq)) * meta.vecs
            for v in 0 ..< meta.vecs {
                bufs.stm[v] &+= bufs.weights[sBase + v]
                bufs.nstm[v] &+= bufs.weights[nBase + v]
            }
        }
    }

    private static func applyBufDelta(
        prev: UInt64,
        next: UInt64,
        meta: DraughtsPlaneMeta,
        dstBase: Int,
        bufs: DraughtsDualBuffers
    ) {
        let stmOff = meta.stmPlane * meta.sqCount
        let nstmOff = meta.nstmPlane * meta.sqCount
        var removed = prev & ~next
        while removed != 0 {
            let sq = removed.trailingZeroBitCount
            removed &= removed &- 1
            let sBase = (stmOff + sq) * meta.vecs
            let nBase = (nstmOff + (meta.sqCount - 1 - sq)) * meta.vecs
            for v in 0 ..< meta.vecs {
                bufs.stm[dstBase + v] &-= bufs.weights[sBase + v]
                bufs.nstm[dstBase + v] &-= bufs.weights[nBase + v]
            }
        }
        var added = next & ~prev
        while added != 0 {
            let sq = added.trailingZeroBitCount
            added &= added &- 1
            let sBase = (stmOff + sq) * meta.vecs
            let nBase = (nstmOff + (meta.sqCount - 1 - sq)) * meta.vecs
            for v in 0 ..< meta.vecs {
                bufs.stm[dstBase + v] &+= bufs.weights[sBase + v]
                bufs.nstm[dstBase + v] &+= bufs.weights[nBase + v]
            }
        }
    }
}
