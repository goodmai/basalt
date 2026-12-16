import Foundation

public struct VariantBoardPosition: Sendable, Equatable {
    public let geometry: BoardGeometry
    public var squares: [VariantBoardPiece?]
    public var pockets: [[Int]]
    public var sideToMove: VariantSide
    public var kingSquares: [Int]

    public init(
        geometry: BoardGeometry,
        squares: [VariantBoardPiece?]? = nil,
        pockets: [[Int]]? = nil,
        sideToMove: VariantSide = .first,
        kingSquares: [Int]? = nil
    ) {
        self.geometry = geometry
        let sqCount = geometry.squareCount
        self.squares = (squares?.count == sqCount ? squares : nil) ?? [VariantBoardPiece?](repeating: nil, count: sqCount)
        let pw = geometry.pocketPieceTypes
        if let pockets, pockets.count == 2, pockets[0].count == pw, pockets[1].count == pw {
            self.pockets = pockets
        } else {
            self.pockets = [[Int](repeating: 0, count: pw), [Int](repeating: 0, count: pw)]
        }
        self.sideToMove = sideToMove
        self.kingSquares = (kingSquares?.count == 2 ? kingSquares : nil) ?? [0, max(0, sqCount - 1)]
    }

    public mutating func apply(_ delta: VariantMoveDelta) -> VariantPositionUndo {
        let undo = VariantPositionUndo(delta: delta, previousSideToMove: sideToMove, previousKingSquares: kingSquares)
        for c in delta.boardChanges where (0 ..< squares.count).contains(c.square) { squares[c.square] = c.after }
        for p in delta.pocketChanges where (0 ..< geometry.pocketPieceTypes).contains(p.pieceType) {
            pockets[p.side.rawValue][p.pieceType] = max(0, p.afterCount)
        }
        sideToMove = delta.nextSideToMove
        if let nextKings = delta.nextKingSquares, nextKings.count == 2 { kingSquares = nextKings }
        return undo
    }

    public mutating func revert(_ undo: VariantPositionUndo) {
        for c in undo.delta.boardChanges where (0 ..< squares.count).contains(c.square) { squares[c.square] = c.before }
        for p in undo.delta.pocketChanges where (0 ..< geometry.pocketPieceTypes).contains(p.pieceType) {
            pockets[p.side.rawValue][p.pieceType] = max(0, p.beforeCount)
        }
        sideToMove = undo.previousSideToMove
        kingSquares = undo.previousKingSquares
    }
}

public struct VariantNNUELayerStack: Sendable, Equatable {
    public let fc0Weights: [Int8]
    public let fc0Biases: [Int32]
    public let fc1Weights: [Int8]
    public let fc1Biases: [Int32]
    public let fc2Weights: [Int8]
    public let fc2Bias: Int32

    public init(
        fc0Weights: [Int8], fc0Biases: [Int32],
        fc1Weights: [Int8], fc1Biases: [Int32],
        fc2Weights: [Int8], fc2Bias: Int32
    ) {
        self.fc0Weights = fc0Weights
        self.fc0Biases = fc0Biases
        self.fc1Weights = fc1Weights
        self.fc1Biases = fc1Biases
        self.fc2Weights = fc2Weights
        self.fc2Bias = fc2Bias
    }
}

public struct FairyStockfishVariantNNUEWeights: Sendable, Equatable {
    public let spec: VariantNNUESpec
    public let ftBiases: [Int16]
    public let ftWeights: [Int16]
    public let ftPsqtWeights: [Int32]
    public let stack: VariantNNUELayerStack

    public init(
        spec: VariantNNUESpec, ftBiases: [Int16], ftWeights: [Int16],
        ftPsqtWeights: [Int32], stack: VariantNNUELayerStack
    ) {
        self.spec = spec
        self.ftBiases = ftBiases
        self.ftWeights = ftWeights
        self.ftPsqtWeights = ftPsqtWeights
        self.stack = stack
    }

    public static func synthetic(
        spec: VariantNNUESpec, seed: UInt64 = 1
    ) throws(MultiGameModelError) -> FairyStockfishVariantNNUEWeights {
        try FairyStockfishVariantNNUENetwork.validate(spec: spec)
        var state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
        func nextInt(_ bound: Int) -> Int32 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let signed = Int32(bitPattern: UInt32(truncatingIfNeeded: state >> 32))
            let span = Int32(max(1, bound))
            return (signed % (2 * span + 1)) - span
        }
        let ftCount = spec.totalFeatureCount
        let stack = VariantNNUELayerStack(
            fc0Weights: (0 ..< (spec.l2Dim * spec.l1Dim)).map { _ in Int8(nextInt(16)) },
            fc0Biases: (0 ..< spec.l2Dim).map { _ in nextInt(64) },
            fc1Weights: (0 ..< (spec.l3Dim * spec.l2Dim)).map { _ in Int8(nextInt(16)) },
            fc1Biases: (0 ..< spec.l3Dim).map { _ in nextInt(64) },
            fc2Weights: (0 ..< spec.l3Dim).map { _ in Int8(nextInt(16)) },
            fc2Bias: nextInt(64)
        )
        return FairyStockfishVariantNNUEWeights(
            spec: spec,
            ftBiases: (0 ..< spec.halfKADim).map { _ in Int16(nextInt(24)) },
            ftWeights: (0 ..< (ftCount * spec.halfKADim)).map { _ in Int16(nextInt(32)) },
            ftPsqtWeights: (0 ..< ftCount).map { _ in nextInt(48) },
            stack: stack
        )
    }
}

struct PerspectiveAccState: Sendable, Equatable {
    var acc: [SIMD8<Int16>] = []
    var psqt: Int32 = 0
}

public struct FairyStockfishVariantNNUENetwork: Sendable, Equatable {
    public let weights: FairyStockfishVariantNNUEWeights
    let vecCount: Int
    let ftBiasVecs: [SIMD8<Int16>]
    let ftWeightVecs: [SIMD8<Int16>]

    public var spec: VariantNNUESpec { weights.spec }

    public init(weights: FairyStockfishVariantNNUEWeights) throws(MultiGameModelError) {
        try Self.validate(weights: weights)
        self.weights = weights
        self.vecCount = weights.spec.halfKADim / 8
        self.ftBiasVecs = Self.packSIMD8(weights.ftBiases)
        self.ftWeightVecs = Self.packSIMD8(weights.ftWeights)
    }

    public func evaluateCentipawns(position: VariantBoardPosition) -> Int32 {
        var acc = FairyStockfishVariantAccumulator()
        acc.reset(position: position, network: self)
        return acc.evaluateCentipawns(sideToMove: position.sideToMove, network: self)
    }

    public func evaluate(position: VariantBoardPosition) -> MultiGameEvaluation {
        let cp = evaluateCentipawns(position: position)
        let normVal = Float(Foundation.tanh(Double(cp) / 400.0))
        return MultiGameEvaluation(policyLogits: [], value: normVal, ecosystem: .fairyStockfish)
    }

    public func evaluateScalarReference(position: VariantBoardPosition) -> Int32 {
        let first = rebuildScalarPerspective(position: position, perspective: .first)
        let second = rebuildScalarPerspective(position: position, perspective: .second)
        let (stm, nstm, stmPsqt, nstmPsqt) = position.sideToMove == .first
            ? (first.acc, second.acc, first.psqt, second.psqt)
            : (second.acc, first.acc, second.psqt, first.psqt)
        return evaluateScalarL1ToOutput(stm: stm, nstm: nstm, psqtDelta: (stmPsqt - nstmPsqt) / 2)
    }
}

extension FairyStockfishVariantNNUENetwork {
    static func validate(spec: VariantNNUESpec) throws(MultiGameModelError) {
        guard spec.halfKADim >= 8, spec.halfKADim % 8 == 0 else {
            throw .invalidSpecification("halfKADim must be a positive multiple of 8")
        }
        guard spec.l1Dim == spec.halfKADim * 2 || spec.l1Dim == spec.halfKADim else {
            throw .invalidSpecification("l1Dim must equal halfKADim or 2 * halfKADim")
        }
        if spec.l1Dim == spec.halfKADim, spec.halfKADim % 16 != 0 {
            throw .invalidSpecification("Pairwise SCReLU requires halfKADim to be a multiple of 16")
        }
        guard spec.l2Dim >= 8, spec.l3Dim >= 8 else {
            throw .invalidSpecification("l2Dim and l3Dim must be >= 8")
        }
        guard spec.pieceTypeCount >= 1, spec.maxPocketCount >= 1, spec.pocketPieceTypes >= 0 else {
            throw .invalidSpecification("pieceTypeCount, maxPocketCount must be >= 1 and pocketPieceTypes >= 0")
        }
        guard spec.kingBucketCount >= 1, spec.boardWidth >= 1, spec.boardHeight >= 1 else {
            throw .invalidSpecification("Board dimensions and kingBucketCount must be positive")
        }
    }

    static func validate(weights: FairyStockfishVariantNNUEWeights) throws(MultiGameModelError) {
        let s = weights.spec
        try validate(spec: s)
        let ftCount = s.totalFeatureCount
        let st = weights.stack
        guard weights.ftBiases.count == s.halfKADim,
              weights.ftWeights.count == ftCount * s.halfKADim,
              weights.ftPsqtWeights.count == ftCount,
              st.fc0Weights.count == s.l2Dim * s.l1Dim,
              st.fc0Biases.count == s.l2Dim,
              st.fc1Weights.count == s.l3Dim * s.l2Dim,
              st.fc1Biases.count == s.l3Dim,
              st.fc2Weights.count == s.l3Dim else {
            throw .invalidTensorShape("Variant NNUE weight lengths do not match spec")
        }
    }

    static func packSIMD8(_ values: [Int16]) -> [SIMD8<Int16>] {
        (0 ..< (values.count / 8)).map { i in
            let b = i * 8
            return SIMD8<Int16>(
                values[b], values[b + 1], values[b + 2], values[b + 3],
                values[b + 4], values[b + 5], values[b + 6], values[b + 7]
            )
        }
    }

    func orientedSquare(_ sq: Int, perspective: VariantSide, mirrorX: Bool) -> Int {
        let w = spec.boardWidth
        let h = spec.boardHeight
        let pRank = perspective == .first ? (sq / w) : (h - 1 - sq / w)
        let pFile = perspective == .first ? (sq % w) : (spec.mirrorHorizontal ? (sq % w) : (w - 1 - sq % w))
        return pRank * w + (mirrorX ? (w - 1 - pFile) : pFile)
    }

    func kingBucket(kingSquare: Int, perspective: VariantSide) -> (bucket: Int, mirrorX: Bool) {
        let clamped = max(0, min(spec.geometry.squareCount - 1, kingSquare))
        let w = spec.boardWidth
        let rawOriented = orientedSquare(clamped, perspective: perspective, mirrorX: false)
        let file = rawOriented % w
        let mirrorX = spec.mirrorHorizontal && file >= ((w + 1) / 2)
        let halfFile = mirrorX ? (w - 1 - file) : file
        let halfWidth = spec.mirrorHorizontal ? ((w + 1) / 2) : w
        let linearHalf = (rawOriented / w) * halfWidth + halfFile
        let maxHalf = max(1, spec.boardHeight * halfWidth)
        return (min(spec.kingBucketCount - 1, (linearHalf * spec.kingBucketCount) / maxHalf), mirrorX)
    }

    func boardFeatureIndex(piece: VariantBoardPiece, square: Int, kingSquare: Int, perspective: VariantSide) -> Int? {
        let sqCount = spec.geometry.squareCount
        guard (0 ..< sqCount).contains(square), (0 ..< spec.pieceTypeCount).contains(piece.kind) else { return nil }
        let (bucket, mirrorX) = kingBucket(kingSquare: kingSquare, perspective: perspective)
        let oSq = orientedSquare(square, perspective: perspective, mirrorX: mirrorX)
        let plane = ((piece.side == perspective) ? 0 : spec.pieceTypeCount) + piece.kind
        return bucket * spec.featuresPerBucket + plane * sqCount + oSq
    }

    func pocketFeatureIndex(side: VariantSide, pieceType: Int, slot: Int, kingSquare: Int, perspective: VariantSide) -> Int? {
        guard (0 ..< spec.pocketPieceTypes).contains(pieceType), (0 ..< spec.maxPocketCount).contains(slot) else {
            return nil
        }
        let (bucket, _) = kingBucket(kingSquare: kingSquare, perspective: perspective)
        let relOffset = (side == perspective) ? 0 : spec.pocketPieceTypes
        let boardSpan = spec.boardPlanesPerBucket * spec.geometry.squareCount
        return bucket * spec.featuresPerBucket + boardSpan + (relOffset + pieceType) * spec.maxPocketCount + slot
    }

    func activeFeatures(for position: VariantBoardPosition, perspective: VariantSide) -> [Int] {
        var features: [Int] = []
        let kingSq = position.kingSquares[perspective.rawValue]
        let sqCount = min(position.squares.count, spec.geometry.squareCount)
        features.reserveCapacity(sqCount + spec.pocketPieceTypes * 4)
        for sq in 0 ..< sqCount {
            if let piece = position.squares[sq],
               let feat = boardFeatureIndex(piece: piece, square: sq, kingSquare: kingSq, perspective: perspective) {
                features.append(feat)
            }
        }
        for sIdx in 0 ..< 2 {
            let side = sIdx == 0 ? VariantSide.first : .second
            for pType in 0 ..< min(spec.pocketPieceTypes, position.pockets[sIdx].count) {
                let capped = min(spec.maxPocketCount, max(0, position.pockets[sIdx][pType]))
                for slot in 0 ..< capped {
                    if let feat = pocketFeatureIndex(
                        side: side, pieceType: pType, slot: slot, kingSquare: kingSq, perspective: perspective
                    ) {
                        features.append(feat)
                    }
                }
            }
        }
        return features
    }
}

extension FairyStockfishVariantNNUENetwork {
    func rebuildPerspectiveSIMD(
        position: VariantBoardPosition, perspective: VariantSide, state: inout PerspectiveAccState
    ) {
        state.acc = ftBiasVecs
        state.psqt = 0
        let features = activeFeatures(for: position, perspective: perspective)
        ftWeightVecs.withUnsafeBufferPointer { wBuf in
            for feat in features { updateFeatureSIMD(feat: feat, add: true, wBuf: wBuf, state: &state) }
        }
    }

    func applyDeltaSIMD(
        delta: VariantMoveDelta, kingSquare: Int, perspective: VariantSide,
        reverse: Bool, state: inout PerspectiveAccState
    ) {
        ftWeightVecs.withUnsafeBufferPointer { wBuf in
            for change in delta.boardChanges {
                let rem = reverse ? change.after : change.before
                let add = reverse ? change.before : change.after
                if let rem, let feat = boardFeatureIndex(
                    piece: rem, square: change.square, kingSquare: kingSquare, perspective: perspective
                ) {
                    updateFeatureSIMD(feat: feat, add: false, wBuf: wBuf, state: &state)
                }
                if let add, let feat = boardFeatureIndex(
                    piece: add, square: change.square, kingSquare: kingSquare, perspective: perspective
                ) {
                    updateFeatureSIMD(feat: feat, add: true, wBuf: wBuf, state: &state)
                }
            }
            for pChange in delta.pocketChanges {
                applyPocketChangeSIMD(
                    pChange, kingSquare: kingSquare, perspective: perspective,
                    reverse: reverse, wBuf: wBuf, state: &state
                )
            }
        }
    }

    private func applyPocketChangeSIMD(
        _ pChange: VariantPocketChange, kingSquare: Int, perspective: VariantSide,
        reverse: Bool, wBuf: UnsafeBufferPointer<SIMD8<Int16>>, state: inout PerspectiveAccState
    ) {
        let fromCount = min(spec.maxPocketCount, max(0, reverse ? pChange.afterCount : pChange.beforeCount))
        let toCount = min(spec.maxPocketCount, max(0, reverse ? pChange.beforeCount : pChange.afterCount))
        for slot in min(fromCount, toCount) ..< max(fromCount, toCount) {
            guard let feat = pocketFeatureIndex(
                side: pChange.side, pieceType: pChange.pieceType, slot: slot,
                kingSquare: kingSquare, perspective: perspective
            ) else { continue }
            updateFeatureSIMD(feat: feat, add: toCount > fromCount, wBuf: wBuf, state: &state)
        }
    }

    private func updateFeatureSIMD(
        feat: Int, add: Bool, wBuf: UnsafeBufferPointer<SIMD8<Int16>>, state: inout PerspectiveAccState
    ) {
        let base = feat * vecCount
        if add {
            for v in 0 ..< vecCount { state.acc[v] &+= wBuf[base + v] }
            state.psqt &+= weights.ftPsqtWeights[feat]
        } else {
            for v in 0 ..< vecCount { state.acc[v] &-= wBuf[base + v] }
            state.psqt &-= weights.ftPsqtWeights[feat]
        }
    }
}

extension FairyStockfishVariantNNUENetwork {
    func evaluateSIMDAccumulators(stm: [SIMD8<Int16>], nstm: [SIMD8<Int16>], psqtDelta: Int32) -> Int32 {
        let st = weights.stack
        let l1Input = screluInputSIMD(stm: stm, nstm: nstm)
        let l2Out = (0 ..< spec.l2Dim).map { j in
            let dot = dotMixedSIMD16(input: l1Input, weights: st.fc0Weights, offset: j * spec.l1Dim, length: spec.l1Dim)
            return Int8(max(0, min(127, (st.fc0Biases[j] &+ dot) >> 6)))
        }
        let l3Out = (0 ..< spec.l3Dim).map { j in
            let dot = dotMixedSIMD16(input: l2Out, weights: st.fc1Weights, offset: j * spec.l2Dim, length: spec.l2Dim)
            return Int8(max(0, min(127, (st.fc1Biases[j] &+ dot) >> 6)))
        }
        let fc2Dot = dotMixedSIMD16(input: l3Out, weights: st.fc2Weights, offset: 0, length: spec.l3Dim)
        let cp = (Int64(psqtDelta + (st.fc2Bias &+ fc2Dot) / 16) * 100) / 361
        return Int32(max(-15_000, min(15_000, cp)))
    }

    private func screluInputSIMD(stm: [SIMD8<Int16>], nstm: [SIMD8<Int16>]) -> [Int8] {
        var out = [Int8](repeating: 0, count: spec.l1Dim)
        let zero = SIMD8<Int16>.zero
        let max127 = SIMD8<Int16>(repeating: 127)
        if spec.l1Dim == spec.halfKADim {
            let halfVecs = vecCount / 2
            let halfDim = spec.halfKADim / 2
            for v in 0 ..< halfVecs {
                let sProd = (pointwiseMin(max127, pointwiseMax(zero, stm[v]))
                    &* pointwiseMin(max127, pointwiseMax(zero, stm[v + halfVecs]))) &>> 7
                let nProd = (pointwiseMin(max127, pointwiseMax(zero, nstm[v]))
                    &* pointwiseMin(max127, pointwiseMax(zero, nstm[v + halfVecs]))) &>> 7
                for lane in 0 ..< 8 {
                    out[v * 8 + lane] = Int8(truncatingIfNeeded: sProd[lane])
                    out[halfDim + v * 8 + lane] = Int8(truncatingIfNeeded: nProd[lane])
                }
            }
            return out
        }
        for v in 0 ..< vecCount {
            let s = pointwiseMin(max127, pointwiseMax(zero, stm[v]))
            let sSq = (s &* s) &>> 7
            let n = pointwiseMin(max127, pointwiseMax(zero, nstm[v]))
            let nSq = (n &* n) &>> 7
            for lane in 0 ..< 8 {
                out[v * 8 + lane] = Int8(truncatingIfNeeded: sSq[lane])
                out[spec.halfKADim + v * 8 + lane] = Int8(truncatingIfNeeded: nSq[lane])
            }
        }
        return out
    }

    private func dotMixedSIMD16(input: [Int8], weights: [Int8], offset: Int, length: Int) -> Int32 {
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
            let acc32 = SIMD8<Int32>(truncatingIfNeeded: prod.lowHalf) &+ SIMD8<Int32>(truncatingIfNeeded: prod.highHalf)
            sum &+= acc32.wrappedSum()
        }
        for i in (chunks * 16) ..< length { sum &+= Int32(input[i]) &* Int32(weights[offset + i]) }
        return sum
    }
}

extension FairyStockfishVariantNNUENetwork {
    private func rebuildScalarPerspective(
        position: VariantBoardPosition, perspective: VariantSide
    ) -> (acc: [Int16], psqt: Int32) {
        var acc = weights.ftBiases
        var psqt: Int32 = 0
        for feat in activeFeatures(for: position, perspective: perspective) {
            for i in 0 ..< spec.halfKADim { acc[i] &+= weights.ftWeights[feat * spec.halfKADim + i] }
            psqt &+= weights.ftPsqtWeights[feat]
        }
        return (acc, psqt)
    }

    private func evaluateScalarL1ToOutput(stm: [Int16], nstm: [Int16], psqtDelta: Int32) -> Int32 {
        let st = weights.stack
        var l1Out = [Int8](repeating: 0, count: spec.l1Dim)
        if spec.l1Dim == spec.halfKADim {
            let half = spec.halfKADim / 2
            for i in 0 ..< half {
                l1Out[i] = Int8((max(0, min(127, Int32(stm[i]))) * max(0, min(127, Int32(stm[i + half])))) >> 7)
                l1Out[half + i] = Int8((max(0, min(127, Int32(nstm[i]))) * max(0, min(127, Int32(nstm[i + half])))) >> 7)
            }
        } else {
            for i in 0 ..< spec.halfKADim {
                let s = max(Int32(0), min(127, Int32(stm[i])))
                let n = max(Int32(0), min(127, Int32(nstm[i])))
                l1Out[i] = Int8((s * s) >> 7)
                l1Out[spec.halfKADim + i] = Int8((n * n) >> 7)
            }
        }
        let l2Out = (0 ..< spec.l2Dim).map { j -> Int8 in
            var sum = st.fc0Biases[j]
            for i in 0 ..< spec.l1Dim { sum &+= Int32(l1Out[i]) &* Int32(st.fc0Weights[j * spec.l1Dim + i]) }
            return Int8(max(0, min(127, sum >> 6)))
        }
        let l3Out = (0 ..< spec.l3Dim).map { j -> Int8 in
            var sum = st.fc1Biases[j]
            for i in 0 ..< spec.l2Dim { sum &+= Int32(l2Out[i]) &* Int32(st.fc1Weights[j * spec.l2Dim + i]) }
            return Int8(max(0, min(127, sum >> 6)))
        }
        var fc2Sum = st.fc2Bias
        for i in 0 ..< spec.l3Dim { fc2Sum &+= Int32(l3Out[i]) &* Int32(st.fc2Weights[i]) }
        let cp = (Int64(psqtDelta + fc2Sum / 16) * 100) / 361
        return Int32(max(-15_000, min(15_000, cp)))
    }
}

public struct FairyStockfishVariantAccumulator: Sendable, Equatable {
    struct UndoEntry: Sendable, Equatable {
        let delta: VariantMoveDelta
        let previousKingSquares: [Int]
        let savedFirst: PerspectiveAccState?
        let savedSecond: PerspectiveAccState?
    }

    var firstState = PerspectiveAccState()
    var secondState = PerspectiveAccState()
    public var firstAcc: [SIMD8<Int16>] { firstState.acc }
    public var secondAcc: [SIMD8<Int16>] { secondState.acc }
    public var firstPsqt: Int32 { firstState.psqt }
    public var secondPsqt: Int32 { secondState.psqt }
    public private(set) var kingSquares: [Int] = [0, 0]
    private var undoStack: [UndoEntry] = []

    public init() {}

    public mutating func reset(position: VariantBoardPosition, network: FairyStockfishVariantNNUENetwork) {
        kingSquares = position.kingSquares
        network.rebuildPerspectiveSIMD(position: position, perspective: .first, state: &firstState)
        network.rebuildPerspectiveSIMD(position: position, perspective: .second, state: &secondState)
        undoStack.removeAll(keepingCapacity: true)
    }

    public mutating func makeMove(
        delta: VariantMoveDelta, positionAfter: VariantBoardPosition, network: FairyStockfishVariantNNUENetwork
    ) {
        let prevKings = kingSquares
        let nextKings = positionAfter.kingSquares
        let firstChanged = nextKings[0] != prevKings[0]
        let secondChanged = nextKings[1] != prevKings[1]
        undoStack.append(UndoEntry(
            delta: delta, previousKingSquares: prevKings,
            savedFirst: firstChanged ? firstState : nil, savedSecond: secondChanged ? secondState : nil
        ))
        kingSquares = nextKings
        if firstChanged {
            network.rebuildPerspectiveSIMD(position: positionAfter, perspective: .first, state: &firstState)
        } else {
            network.applyDeltaSIMD(
                delta: delta, kingSquare: nextKings[0], perspective: .first, reverse: false, state: &firstState
            )
        }
        if secondChanged {
            network.rebuildPerspectiveSIMD(position: positionAfter, perspective: .second, state: &secondState)
        } else {
            network.applyDeltaSIMD(
                delta: delta, kingSquare: nextKings[1], perspective: .second, reverse: false, state: &secondState
            )
        }
    }

    public mutating func unmakeMove(network: FairyStockfishVariantNNUENetwork) {
        guard let entry = undoStack.popLast() else { return }
        if let saved = entry.savedFirst {
            firstState = saved
        } else {
            network.applyDeltaSIMD(
                delta: entry.delta, kingSquare: entry.previousKingSquares[0],
                perspective: .first, reverse: true, state: &firstState
            )
        }
        if let saved = entry.savedSecond {
            secondState = saved
        } else {
            network.applyDeltaSIMD(
                delta: entry.delta, kingSquare: entry.previousKingSquares[1],
                perspective: .second, reverse: true, state: &secondState
            )
        }
        kingSquares = entry.previousKingSquares
    }

    public func evaluateCentipawns(sideToMove: VariantSide, network: FairyStockfishVariantNNUENetwork) -> Int32 {
        if sideToMove == .first {
            return network.evaluateSIMDAccumulators(
                stm: firstState.acc, nstm: secondState.acc, psqtDelta: (firstState.psqt - secondState.psqt) / 2
            )
        }
        return network.evaluateSIMDAccumulators(
            stm: secondState.acc, nstm: firstState.acc, psqtDelta: (secondState.psqt - firstState.psqt) / 2
        )
    }
}
