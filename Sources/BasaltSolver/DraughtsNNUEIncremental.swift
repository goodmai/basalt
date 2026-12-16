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

    private func reverseBoardBits(_ bits: UInt64) -> UInt64 {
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

private final class DraughtsNNUEBox {
    var acc: DraughtsNNUEAccumulator

    init(_ acc: DraughtsNNUEAccumulator) {
        self.acc = acc
    }
}

internal struct DraughtsIncrementalNNUE {
    let variant: DraughtsVariantNNUE
    private let slots: [DraughtsNNUEBox]

    init(variant: DraughtsVariantNNUE, maxPly: Int = 96) {
        self.variant = variant
        let vecs = variant.spec.hiddenVecs
        self.slots = (0 ..< max(2, maxPly)).map { _ in
            DraughtsNNUEBox(DraughtsNNUEAccumulator(activeVecs: vecs))
        }
    }

    @inline(never)
    func setRoot(_ planes: DraughtsBoardPlanes) {
        slots[0].acc = variant.buildAccumulator(
            ownMen: planes.ownMen, ownKings: planes.ownKings, oppMen: planes.oppMen, oppKings: planes.oppKings
        )
    }

    @inline(never)
    func pushChild(ply: Int, from prev: DraughtsBoardPlanes, to next: DraughtsBoardPlanes, sideToMoveChanged: Bool) {
        let nextPly = ply + 1
        guard ply >= 0, nextPly < slots.count else { return }
        variant.writeUpdatedAccumulator(
            parent: slots[ply].acc, into: &slots[nextPly].acc, from: prev, to: next, sideToMoveChanged: sideToMoveChanged
        )
    }

    @inline(never)
    func evaluate(ply: Int, planes: DraughtsBoardPlanes) -> Int {
        guard ply >= 0, ply < slots.count else {
            return variant.evaluate(
                ownMen: planes.ownMen, ownKings: planes.ownKings, oppMen: planes.oppMen, oppKings: planes.oppKings
            )
        }
        return variant.evaluate(accumulator: slots[ply].acc, totalPieces: planes.totalPieces)
    }
}
