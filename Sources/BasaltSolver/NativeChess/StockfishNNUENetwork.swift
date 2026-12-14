import BasaltEnvs
import Foundation

struct PackedStockfishStack: Sendable {
    let fc0WeightVecs: [SIMD16<Int8>]
    let fc0Biases: [Int32]
    let fc1Weights: [Int8]
    let fc1Biases: [Int32]
    let fc2Weights: [Int8]
    let fc2Bias: Int32
    let l1Dim: Int
    let l2Dim: Int
    let l3Dim: Int
    let fc1Stride: Int

    init(stack: StockfishNNUELayerStack) {
        self.fc0WeightVecs = Self.packSIMD16(stack.fc0Weights)
        self.fc0Biases = stack.fc0Biases
        self.fc1Weights = stack.fc1Weights
        self.fc1Biases = stack.fc1Biases
        self.fc2Weights = stack.fc2Weights
        self.fc2Bias = stack.fc2Bias
        self.l1Dim = stack.l1Dim
        self.l2Dim = stack.l2Dim
        self.l3Dim = stack.l3Dim
        self.fc1Stride = stack.fc1Stride
    }

    private static func packSIMD16(_ values: [Int8]) -> [SIMD16<Int8>] {
        let count = values.count / 16
        var out = [SIMD16<Int8>](repeating: .zero, count: count)
        for i in 0 ..< count {
            let b = i * 16
            out[i] = SIMD16<Int8>(
                values[b], values[b + 1], values[b + 2], values[b + 3],
                values[b + 4], values[b + 5], values[b + 6], values[b + 7],
                values[b + 8], values[b + 9], values[b + 10], values[b + 11],
                values[b + 12], values[b + 13], values[b + 14], values[b + 15]
            )
        }
        return out
    }
}

struct PackedStockfishTransformer: Sendable {
    let ftDim: Int
    let vecCount: Int
    let psqtBuckets: Int
    let ftBiasVecs: [SIMD8<Int16>]
    let ftWeightVecs: [SIMD8<Int16>]
    let ftPsqtWeights: [Int32]
    let stacks: [PackedStockfishStack]

    init(source: StockfishNNUETransformerAndStacks) {
        self.ftDim = source.ftDim
        self.vecCount = source.ftDim / 8
        self.psqtBuckets = source.psqtBuckets
        self.ftBiasVecs = KingBucketNNUECore.packSIMD8(source.ftBiases)
        self.ftWeightVecs = KingBucketNNUECore.packSIMD8(source.ftWeights)
        self.ftPsqtWeights = source.ftPsqtWeights
        self.stacks = source.stacks.map(PackedStockfishStack.init)
    }
}

public struct StockfishNNUENetwork: Sendable, Equatable, NativeChessLeafEvaluator {
    public static let planesPerKingBucket = 11
    public static let kingBuckets: [Int] = (0 ..< 64).map { sq in
        let rank = sq >> 3
        let file = sq & 7
        let halfFile = file >= 4 ? (7 - file) : file
        return rank * 4 + halfFile
    }

    public let weights: StockfishNNUEWeights
    let packedPrimary: PackedStockfishTransformer
    let packedSmall: PackedStockfishTransformer?

    public var family: NativeChessModelFamily { .stockfishNNUE }

    public init(weights: StockfishNNUEWeights) {
        self.weights = weights
        self.packedPrimary = PackedStockfishTransformer(source: weights.primary)
        self.packedSmall = weights.smallNet.map(PackedStockfishTransformer.init)
    }

    public static func == (lhs: StockfishNNUENetwork, rhs: StockfishNNUENetwork) -> Bool {
        lhs.weights == rhs.weights
    }

    public static func load(
        from url: URL,
        architecture: StockfishNNUEArchitecture? = nil
    ) throws(NativeChessModelError) -> StockfishNNUENetwork {
        StockfishNNUENetwork(weights: try StockfishNNUEReader.load(from: url, architecture: architecture))
    }

    public static func featureIndex(
        piece: UInt8,
        square: Int,
        kingSquare: Int,
        whitePerspective: Bool
    ) -> Int? {
        guard (0 ..< 64).contains(square), (0 ..< 64).contains(kingSquare) else { return nil }
        let viewPiece = whitePerspective ? piece : KingBucketNNUECore.recolored(piece)
        guard viewPiece >= 1, viewPiece <= 12, viewPiece != ChessPiece.king else { return nil }
        let plane = Int(viewPiece <= ChessPiece.queen ? viewPiece - 1 : viewPiece - 2)
        let orientedKing = whitePerspective ? kingSquare : (kingSquare ^ 56)
        let mirrorX = (orientedKing & 7) >= 4
        let bucket = kingBuckets[orientedKing]
        let viewSquare = whitePerspective ? square : (square ^ 56)
        let orientedSquare = mirrorX ? (viewSquare ^ 7) : viewSquare
        return (bucket * planesPerKingBucket + plane) * 64 + orientedSquare
    }

    public func evaluateCentipawns(position: Chess) -> Int32 {
        evaluateWithRouting(position: position).centipawns
    }

    public func evaluateWithRouting(position: Chess) -> (centipawns: Int32, usedSmallNet: Bool) {
        let info = scanPosition(position: position)
        let bucket = bucketIndex(pieceCount: info.pieceCount)
        if let small = packedSmall, let threshold = weights.architecture.smallNetThreshold {
            let smallState = accumulateSIMD(position: position, info: info, net: small)
            let smallPsqt = psqtScore(stm: smallState.stmPsqt, nstm: smallState.nstmPsqt, bucket: bucket, net: small)
            if abs(smallPsqt) > threshold {
                let cp = evaluateSIMDState(smallState, bucket: bucket, net: small)
                return (cp, true)
            }
        }
        let primaryState = accumulateSIMD(position: position, info: info, net: packedPrimary)
        let cp = evaluateSIMDState(primaryState, bucket: bucket, net: packedPrimary)
        return (cp, false)
    }

    public func evaluateScalarReference(position: Chess) -> Int32 {
        let info = scanPosition(position: position)
        let bucket = bucketIndex(pieceCount: info.pieceCount)
        if let small = weights.smallNet, let threshold = weights.architecture.smallNetThreshold {
            let smallState = accumulateScalar(position: position, info: info, net: small)
            let psqt = (smallState.stmPsqt[bucket] - smallState.nstmPsqt[bucket]) / 2
            if abs(psqt) > threshold {
                return evaluateScalarState(smallState, bucket: bucket, net: small)
            }
        }
        let primaryState = accumulateScalar(position: position, info: info, net: weights.primary)
        return evaluateScalarState(primaryState, bucket: bucket, net: weights.primary)
    }
}

public struct StockfishNNUEAccumulator: Sendable, Equatable {
    var whitePrimary: [SIMD8<Int16>] = []
    var blackPrimary: [SIMD8<Int16>] = []
    var whitePrimaryPsqt: [Int32] = []
    var blackPrimaryPsqt: [Int32] = []
    var whiteSmall: [SIMD8<Int16>] = []
    var blackSmall: [SIMD8<Int16>] = []
    var whiteSmallPsqt: [Int32] = []
    var blackSmallPsqt: [Int32] = []
    var whiteKingSquare: Int = 0
    var blackKingSquare: Int = 0
    var pieceCount: Int = 0

    public init() {}

    public mutating func reset(position: Chess, network: StockfishNNUENetwork) {
        let info = network.scanPosition(position: position)
        whiteKingSquare = info.whiteKing
        blackKingSquare = info.blackKing
        pieceCount = info.pieceCount
        StockfishNNUENetwork.rebuildPerspectiveSIMD(
            position: position, kingSquare: whiteKingSquare, whitePerspective: true,
            net: network.packedPrimary, acc: &whitePrimary, psqt: &whitePrimaryPsqt
        )
        StockfishNNUENetwork.rebuildPerspectiveSIMD(
            position: position, kingSquare: blackKingSquare, whitePerspective: false,
            net: network.packedPrimary, acc: &blackPrimary, psqt: &blackPrimaryPsqt
        )
        if let small = network.packedSmall {
            StockfishNNUENetwork.rebuildPerspectiveSIMD(
                position: position, kingSquare: whiteKingSquare, whitePerspective: true,
                net: small, acc: &whiteSmall, psqt: &whiteSmallPsqt
            )
            StockfishNNUENetwork.rebuildPerspectiveSIMD(
                position: position, kingSquare: blackKingSquare, whitePerspective: false,
                net: small, acc: &blackSmall, psqt: &blackSmallPsqt
            )
        } else {
            whiteSmall = []
            blackSmall = []
            whiteSmallPsqt = []
            blackSmallPsqt = []
        }
    }

    public mutating func applyDelta(before: Chess, move: ChessMove, network: StockfishNNUENetwork) {
        let delta = before.fastDelta(for: move)
        pieceCount = pieceCount - delta.removalCount + delta.additionCount
        var whiteKingMoved = false
        var blackKingMoved = false
        for i in 0 ..< delta.additionCount {
            let add = delta.additions[i]
            if add.piece == ChessPiece.king {
                whiteKingSquare = add.square
                whiteKingMoved = true
            } else if add.piece == ChessPiece.king + ChessPiece.opponent {
                blackKingSquare = add.square
                blackKingMoved = true
            }
        }
        let after = (whiteKingMoved || blackKingMoved) ? before.applyingSearchMove(move) : nil
        let wTarget = PerspectiveTarget(
            whitePerspective: true, kingMoved: whiteKingMoved, kingSquare: whiteKingSquare, net: network.packedPrimary
        )
        let bTarget = PerspectiveTarget(
            whitePerspective: false, kingMoved: blackKingMoved, kingSquare: blackKingSquare, net: network.packedPrimary
        )
        updatePerspective(delta: delta, after: after, target: wTarget, acc: &whitePrimary, psqt: &whitePrimaryPsqt)
        updatePerspective(delta: delta, after: after, target: bTarget, acc: &blackPrimary, psqt: &blackPrimaryPsqt)
        if let small = network.packedSmall {
            let wsTarget = PerspectiveTarget(
                whitePerspective: true, kingMoved: whiteKingMoved, kingSquare: whiteKingSquare, net: small
            )
            let bsTarget = PerspectiveTarget(
                whitePerspective: false, kingMoved: blackKingMoved, kingSquare: blackKingSquare, net: small
            )
            updatePerspective(delta: delta, after: after, target: wsTarget, acc: &whiteSmall, psqt: &whiteSmallPsqt)
            updatePerspective(delta: delta, after: after, target: bsTarget, acc: &blackSmall, psqt: &blackSmallPsqt)
        }
    }

    public func evaluateCentipawns(position: Chess, network: StockfishNNUENetwork) -> Int32 {
        let bucket = network.bucketIndex(pieceCount: pieceCount)
        let wMove = position.whiteToMove
        if let small = network.packedSmall, let threshold = network.weights.architecture.smallNetThreshold {
            let stm = wMove ? whiteSmall : blackSmall
            let nstm = wMove ? blackSmall : whiteSmall
            let stmPsqt = wMove ? whiteSmallPsqt : blackSmallPsqt
            let nstmPsqt = wMove ? blackSmallPsqt : whiteSmallPsqt
            let smallPsqt = network.psqtScore(stm: stmPsqt, nstm: nstmPsqt, bucket: bucket, net: small)
            if abs(smallPsqt) > threshold {
                let state = StockfishSIMDState(stm: stm, nstm: nstm, stmPsqt: stmPsqt, nstmPsqt: nstmPsqt)
                return network.evaluateSIMDState(state, bucket: bucket, net: small)
            }
        }
        let stm = wMove ? whitePrimary : blackPrimary
        let nstm = wMove ? blackPrimary : whitePrimary
        let stmPsqt = wMove ? whitePrimaryPsqt : blackPrimaryPsqt
        let nstmPsqt = wMove ? blackPrimaryPsqt : whitePrimaryPsqt
        let state = StockfishSIMDState(stm: stm, nstm: nstm, stmPsqt: stmPsqt, nstmPsqt: nstmPsqt)
        return network.evaluateSIMDState(state, bucket: bucket, net: network.packedPrimary)
    }

    private struct PerspectiveTarget {
        let whitePerspective: Bool
        let kingMoved: Bool
        let kingSquare: Int
        let net: PackedStockfishTransformer
    }

    private func updatePerspective(
        delta: ChessFastDelta,
        after: Chess?,
        target: PerspectiveTarget,
        acc: inout [SIMD8<Int16>],
        psqt: inout [Int32]
    ) {
        if target.kingMoved, let after {
            StockfishNNUENetwork.rebuildPerspectiveSIMD(
                position: after, kingSquare: target.kingSquare, whitePerspective: target.whitePerspective,
                net: target.net, acc: &acc, psqt: &psqt
            )
        } else {
            StockfishNNUENetwork.applyDeltaSIMD(
                delta: delta, kingSquare: target.kingSquare, whitePerspective: target.whitePerspective,
                net: target.net, acc: &acc, psqt: &psqt
            )
        }
    }
}
