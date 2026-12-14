import BasaltEnvs
import Foundation

struct StockfishPositionScan {
    let whiteKing: Int
    let blackKing: Int
    let pieceCount: Int
}

struct StockfishSIMDState {
    let stm: [SIMD8<Int16>]
    let nstm: [SIMD8<Int16>]
    let stmPsqt: [Int32]
    let nstmPsqt: [Int32]
}

struct StockfishScalarState {
    let stm: [Int16]
    let nstm: [Int16]
    let stmPsqt: [Int32]
    let nstmPsqt: [Int32]
}

extension StockfishNNUENetwork {
    func scanPosition(position: Chess) -> StockfishPositionScan {
        var whiteKing = 0
        var blackKing = 0
        var pieceCount = 0
        let isWhite = position.whiteToMove
        for sq in 0 ..< 64 {
            let raw = position.board[sq]
            guard raw != 0 else { continue }
            pieceCount += 1
            let absSq = isWhite ? sq : (sq ^ 56)
            let absPc = isWhite ? raw : KingBucketNNUECore.recolored(raw)
            if absPc == ChessPiece.king { whiteKing = absSq }
            else if absPc == ChessPiece.king + ChessPiece.opponent { blackKing = absSq }
        }
        return StockfishPositionScan(whiteKing: whiteKing, blackKing: blackKing, pieceCount: pieceCount)
    }

    func bucketIndex(pieceCount: Int) -> Int {
        let clamped = max(1, pieceCount)
        return min(weights.architecture.psqtBuckets - 1, PhaseBucket.index(pieceCount: clamped))
    }

    func psqtScore(stm: [Int32], nstm: [Int32], bucket: Int, net: PackedStockfishTransformer) -> Int32 {
        let idx = min(bucket, net.psqtBuckets - 1)
        return (stm[idx] - nstm[idx]) / 2
    }

    static func rebuildPerspectiveSIMD(
        position: Chess,
        kingSquare: Int,
        whitePerspective: Bool,
        net: PackedStockfishTransformer,
        acc: inout [SIMD8<Int16>],
        psqt: inout [Int32]
    ) {
        acc = net.ftBiasVecs
        psqt = [Int32](repeating: 0, count: net.psqtBuckets)
        let vecs = net.vecCount
        let buckets = net.psqtBuckets
        let isWhite = position.whiteToMove
        net.ftWeightVecs.withUnsafeBufferPointer { wBuf in
            for sq in 0 ..< 64 {
                let raw = position.board[sq]
                guard raw != 0 else { continue }
                let absSq = isWhite ? sq : (sq ^ 56)
                let absPc = isWhite ? raw : KingBucketNNUECore.recolored(raw)
                guard let feat = featureIndex(
                    piece: absPc, square: absSq, kingSquare: kingSquare, whitePerspective: whitePerspective
                ) else { continue }
                let wBase = feat * vecs
                for v in 0 ..< vecs { acc[v] &+= wBuf[wBase + v] }
                let pBase = feat * buckets
                for b in 0 ..< buckets { psqt[b] &+= net.ftPsqtWeights[pBase + b] }
            }
        }
    }

    static func applyDeltaSIMD(
        delta: ChessFastDelta,
        kingSquare: Int,
        whitePerspective: Bool,
        net: PackedStockfishTransformer,
        acc: inout [SIMD8<Int16>],
        psqt: inout [Int32]
    ) {
        let vecs = net.vecCount
        let buckets = net.psqtBuckets
        net.ftWeightVecs.withUnsafeBufferPointer { wBuf in
            for i in 0 ..< delta.removalCount {
                let rem = delta.removals[i]
                if let feat = featureIndex(
                    piece: rem.piece, square: rem.square, kingSquare: kingSquare, whitePerspective: whitePerspective
                ) {
                    let wBase = feat * vecs
                    for v in 0 ..< vecs { acc[v] &-= wBuf[wBase + v] }
                    let pBase = feat * buckets
                    for b in 0 ..< buckets { psqt[b] &-= net.ftPsqtWeights[pBase + b] }
                }
            }
            for i in 0 ..< delta.additionCount {
                let add = delta.additions[i]
                if let feat = featureIndex(
                    piece: add.piece, square: add.square, kingSquare: kingSquare, whitePerspective: whitePerspective
                ) {
                    let wBase = feat * vecs
                    for v in 0 ..< vecs { acc[v] &+= wBuf[wBase + v] }
                    let pBase = feat * buckets
                    for b in 0 ..< buckets { psqt[b] &+= net.ftPsqtWeights[pBase + b] }
                }
            }
        }
    }

    func accumulateSIMD(
        position: Chess,
        info: StockfishPositionScan,
        net: PackedStockfishTransformer
    ) -> StockfishSIMDState {
        var whiteAcc: [SIMD8<Int16>] = []
        var blackAcc: [SIMD8<Int16>] = []
        var whitePsqt: [Int32] = []
        var blackPsqt: [Int32] = []
        Self.rebuildPerspectiveSIMD(
            position: position, kingSquare: info.whiteKing, whitePerspective: true,
            net: net, acc: &whiteAcc, psqt: &whitePsqt
        )
        Self.rebuildPerspectiveSIMD(
            position: position, kingSquare: info.blackKing, whitePerspective: false,
            net: net, acc: &blackAcc, psqt: &blackPsqt
        )
        return position.whiteToMove
            ? StockfishSIMDState(stm: whiteAcc, nstm: blackAcc, stmPsqt: whitePsqt, nstmPsqt: blackPsqt)
            : StockfishSIMDState(stm: blackAcc, nstm: whiteAcc, stmPsqt: blackPsqt, nstmPsqt: whitePsqt)
    }
}

extension StockfishNNUENetwork {
    func evaluateSIMDState(
        _ state: StockfishSIMDState,
        bucket: Int,
        net: PackedStockfishTransformer
    ) -> Int32 {
        let stack = net.stacks[min(bucket, net.stacks.count - 1)]
        let l1Input = pairwiseClippedReLUSIMD(stm: state.stm, nstm: state.nstm, ftDim: net.ftDim)
        let fc0OutCount = stack.fc0Biases.count
        var l2Out = [Int8](repeating: 0, count: stack.l2Dim)
        var fwdOut: Int32 = 0
        let chunks = stack.l1Dim / 16
        for j in 0 ..< fc0OutCount {
            let dot = dotSIMD16(input: l1Input, weights: stack.fc0WeightVecs, vecOffset: j * chunks, chunks: chunks)
            let sum = stack.fc0Biases[j] &+ dot
            if j < stack.l2Dim {
                l2Out[j] = Int8(max(0, min(127, sum >> 6)))
            } else {
                fwdOut = ((sum >> 6) * 9600) / (127 * 64)
            }
        }
        var l3Out = [Int8](repeating: 0, count: stack.l3Dim)
        for j in 0 ..< stack.l3Dim {
            let dot = dotMixedSIMD16(
                input: l2Out, weights: stack.fc1Weights,
                offset: j * stack.fc1Stride, length: stack.l2Dim
            )
            let sum = stack.fc1Biases[j] &+ dot
            l3Out[j] = Int8(max(0, min(127, sum >> 6)))
        }
        let fc2Dot = dotMixedSIMD16(
            input: l3Out, weights: stack.fc2Weights, offset: 0, length: stack.l3Dim
        )
        let psqt = psqtScore(stm: state.stmPsqt, nstm: state.nstmPsqt, bucket: bucket, net: net)
        let positional = (stack.fc2Bias &+ fc2Dot &+ fwdOut) / 16
        let cp = (Int64(psqt + positional) * 100) / 361
        return Int32(max(-15_000, min(15_000, cp)))
    }

    private func pairwiseClippedReLUSIMD(
        stm: [SIMD8<Int16>],
        nstm: [SIMD8<Int16>],
        ftDim: Int
    ) -> [Int8] {
        let halfDim = ftDim / 2
        let halfVecs = halfDim / 8
        let zero = SIMD8<Int16>.zero
        let max127 = SIMD8<Int16>(repeating: 127)
        var out = [Int8](repeating: 0, count: ftDim)
        for v in 0 ..< halfVecs {
            let sA = pointwiseMin(max127, pointwiseMax(zero, stm[v]))
            let sB = pointwiseMin(max127, pointwiseMax(zero, stm[v + halfVecs]))
            let sProd = (sA &* sB) &>> 7
            let nA = pointwiseMin(max127, pointwiseMax(zero, nstm[v]))
            let nB = pointwiseMin(max127, pointwiseMax(zero, nstm[v + halfVecs]))
            let nProd = (nA &* nB) &>> 7
            for lane in 0 ..< 8 {
                out[v * 8 + lane] = Int8(truncatingIfNeeded: sProd[lane])
                out[halfDim + v * 8 + lane] = Int8(truncatingIfNeeded: nProd[lane])
            }
        }
        return out
    }

    private func dotSIMD16(
        input: [Int8],
        weights: [SIMD16<Int8>],
        vecOffset: Int,
        chunks: Int
    ) -> Int32 {
        var sum: Int32 = 0
        for c in 0 ..< chunks {
            let b = c * 16
            let xVec = SIMD16<Int8>(
                input[b], input[b + 1], input[b + 2], input[b + 3],
                input[b + 4], input[b + 5], input[b + 6], input[b + 7],
                input[b + 8], input[b + 9], input[b + 10], input[b + 11],
                input[b + 12], input[b + 13], input[b + 14], input[b + 15]
            )
            let x16 = SIMD16<Int16>(truncatingIfNeeded: xVec)
            let w16 = SIMD16<Int16>(truncatingIfNeeded: weights[vecOffset + c])
            let prod = x16 &* w16
            let acc32 = SIMD8<Int32>(truncatingIfNeeded: prod.lowHalf)
                &+ SIMD8<Int32>(truncatingIfNeeded: prod.highHalf)
            sum &+= acc32.wrappedSum()
        }
        return sum
    }

    private func dotMixedSIMD16(
        input: [Int8],
        weights: [Int8],
        offset: Int,
        length: Int
    ) -> Int32 {
        let chunks = length / 16
        var sum: Int32 = 0
        for c in 0 ..< chunks {
            let ib = c * 16
            let wb = offset + ib
            let xVec = SIMD16<Int8>(
                input[ib], input[ib + 1], input[ib + 2], input[ib + 3],
                input[ib + 4], input[ib + 5], input[ib + 6], input[ib + 7],
                input[ib + 8], input[ib + 9], input[ib + 10], input[ib + 11],
                input[ib + 12], input[ib + 13], input[ib + 14], input[ib + 15]
            )
            let wVec = SIMD16<Int8>(
                weights[wb], weights[wb + 1], weights[wb + 2], weights[wb + 3],
                weights[wb + 4], weights[wb + 5], weights[wb + 6], weights[wb + 7],
                weights[wb + 8], weights[wb + 9], weights[wb + 10], weights[wb + 11],
                weights[wb + 12], weights[wb + 13], weights[wb + 14], weights[wb + 15]
            )
            let prod = SIMD16<Int16>(truncatingIfNeeded: xVec) &* SIMD16<Int16>(truncatingIfNeeded: wVec)
            let acc32 = SIMD8<Int32>(truncatingIfNeeded: prod.lowHalf)
                &+ SIMD8<Int32>(truncatingIfNeeded: prod.highHalf)
            sum &+= acc32.wrappedSum()
        }
        for i in (chunks * 16) ..< length {
            sum &+= Int32(input[i]) &* Int32(weights[offset + i])
        }
        return sum
    }
}

extension StockfishNNUENetwork {
    func accumulateScalar(
        position: Chess,
        info: StockfishPositionScan,
        net: StockfishNNUETransformerAndStacks
    ) -> StockfishScalarState {
        var whiteAcc = net.ftBiases
        var blackAcc = net.ftBiases
        var whitePsqt = [Int32](repeating: 0, count: net.psqtBuckets)
        var blackPsqt = [Int32](repeating: 0, count: net.psqtBuckets)
        let isWhite = position.whiteToMove
        for sq in 0 ..< 64 {
            let raw = position.board[sq]
            guard raw != 0 else { continue }
            let absSq = isWhite ? sq : (sq ^ 56)
            let absPc = isWhite ? raw : KingBucketNNUECore.recolored(raw)
            if let wf = Self.featureIndex(
                piece: absPc, square: absSq, kingSquare: info.whiteKing, whitePerspective: true
            ) {
                for i in 0 ..< net.ftDim { whiteAcc[i] &+= net.ftWeights[wf * net.ftDim + i] }
                for b in 0 ..< net.psqtBuckets { whitePsqt[b] &+= net.ftPsqtWeights[wf * net.psqtBuckets + b] }
            }
            if let bf = Self.featureIndex(
                piece: absPc, square: absSq, kingSquare: info.blackKing, whitePerspective: false
            ) {
                for i in 0 ..< net.ftDim { blackAcc[i] &+= net.ftWeights[bf * net.ftDim + i] }
                for b in 0 ..< net.psqtBuckets { blackPsqt[b] &+= net.ftPsqtWeights[bf * net.psqtBuckets + b] }
            }
        }
        return isWhite
            ? StockfishScalarState(stm: whiteAcc, nstm: blackAcc, stmPsqt: whitePsqt, nstmPsqt: blackPsqt)
            : StockfishScalarState(stm: blackAcc, nstm: whiteAcc, stmPsqt: blackPsqt, nstmPsqt: whitePsqt)
    }

    func evaluateScalarState(
        _ state: StockfishScalarState,
        bucket: Int,
        net: StockfishNNUETransformerAndStacks
    ) -> Int32 {
        let stack = net.stacks[min(bucket, net.stacks.count - 1)]
        let halfDim = net.ftDim / 2
        var l1Out = [Int8](repeating: 0, count: net.ftDim)
        for i in 0 ..< halfDim {
            let sA = max(Int32(0), min(127, Int32(state.stm[i])))
            let sB = max(Int32(0), min(127, Int32(state.stm[i + halfDim])))
            l1Out[i] = Int8((sA * sB) >> 7)
            let nA = max(Int32(0), min(127, Int32(state.nstm[i])))
            let nB = max(Int32(0), min(127, Int32(state.nstm[i + halfDim])))
            l1Out[halfDim + i] = Int8((nA * nB) >> 7)
        }
        var l2Out = [Int8](repeating: 0, count: stack.l2Dim)
        var fwdOut: Int32 = 0
        for j in 0 ..< stack.fc0OutputCount {
            var sum = stack.fc0Biases[j]
            for i in 0 ..< stack.l1Dim { sum &+= Int32(l1Out[i]) &* Int32(stack.fc0Weights[j * stack.l1Dim + i]) }
            if j < stack.l2Dim {
                l2Out[j] = Int8(max(0, min(127, sum >> 6)))
            } else {
                fwdOut = ((sum >> 6) * 9600) / (127 * 64)
            }
        }
        var l3Out = [Int8](repeating: 0, count: stack.l3Dim)
        for j in 0 ..< stack.l3Dim {
            var sum = stack.fc1Biases[j]
            for i in 0 ..< stack.l2Dim { sum &+= Int32(l2Out[i]) &* Int32(stack.fc1Weights[j * stack.fc1Stride + i]) }
            l3Out[j] = Int8(max(0, min(127, sum >> 6)))
        }
        var fc2Sum = stack.fc2Bias
        for i in 0 ..< stack.l3Dim { fc2Sum &+= Int32(l3Out[i]) &* Int32(stack.fc2Weights[i]) }
        let psqt = (state.stmPsqt[min(bucket, net.psqtBuckets - 1)] - state.nstmPsqt[min(bucket, net.psqtBuckets - 1)]) / 2
        let positional = (fc2Sum &+ fwdOut) / 16
        let cp = (Int64(psqt + positional) * 100) / 361
        return Int32(max(-15_000, min(15_000, cp)))
    }
}
