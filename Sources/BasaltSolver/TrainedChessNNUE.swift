import BasaltEnvs
import Foundation

public enum TrainedChessNNUEError: Error, Sendable, Equatable {
    case invalidSafetensors(String)
    case missingTensor(String)
    case unexpectedShape(name: String, expected: [Int], actual: [Int])
    case unexpectedDType(name: String, expected: String, actual: String)
}

public struct TrainedHalfKAWeights: Sendable, Equatable {
    public let featureWeights: [SIMD8<Int16>]
    public let featureBias: [SIMD8<Int16>]
    public let outputWeights: [SIMD8<Int16>]
    public let outputBias: [Int32]

    public init(
        featureWeights: [SIMD8<Int16>],
        featureBias: [SIMD8<Int16>],
        outputWeights: [SIMD8<Int16>],
        outputBias: [Int32]
    ) throws(TrainedChessNNUEError) {
        guard featureWeights.count == TrainedChessNNUE.halfKAFeatureCount * TrainedChessNNUE.halfKAVecs,
              featureBias.count == TrainedChessNNUE.halfKAVecs,
              outputWeights.count == TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.halfKAVecs * 2,
              outputBias.count == TrainedChessNNUE.phaseBucketCount else {
            throw .invalidSafetensors("Invalid HalfKAv2 tensor lengths")
        }
        self.featureWeights = featureWeights
        self.featureBias = featureBias
        self.outputWeights = outputWeights
        self.outputBias = outputBias
    }
}

public struct TrainedThreatsWeights: Sendable, Equatable {
    public let featureWeights: [SIMD8<Int16>]
    public let featureBias: [SIMD8<Int16>]
    public let outputWeights: [SIMD8<Int16>]
    public let outputBias: [Int32]

    public init(
        featureWeights: [SIMD8<Int16>],
        featureBias: [SIMD8<Int16>],
        outputWeights: [SIMD8<Int16>],
        outputBias: [Int32]
    ) throws(TrainedChessNNUEError) {
        guard featureWeights.count == TrainedChessNNUE.threatsFeatureCount * TrainedChessNNUE.threatsVecs,
              featureBias.count == TrainedChessNNUE.threatsVecs,
              outputWeights.count == TrainedChessNNUE.phaseBucketCount * TrainedChessNNUE.threatsVecs * 2,
              outputBias.count == TrainedChessNNUE.phaseBucketCount else {
            throw .invalidSafetensors("Invalid FullThreats tensor lengths")
        }
        self.featureWeights = featureWeights
        self.featureBias = featureBias
        self.outputWeights = outputWeights
        self.outputBias = outputBias
    }
}

public struct TrainedChessNNUE: Sendable, Equatable {
    public static let halfKAFeatureCount = 22_528
    public static let threatsFeatureCount = 576
    public static let halfKADims = 256
    public static let threatsDims = 32
    public static let halfKAVecs = 32
    public static let threatsVecs = 4
    public static let phaseBucketCount = 8

    public let qa: Int32
    public let qb: Int32
    public let scale: Int32
    let halfKA: TrainedHalfKAWeights
    let threats: TrainedThreatsWeights

    public init(
        qa: Int32 = 255,
        qb: Int32 = 128,
        scale: Int32 = 400,
        halfKA: TrainedHalfKAWeights,
        threats: TrainedThreatsWeights
    ) throws(TrainedChessNNUEError) {
        guard qa > 0, qb > 0 else {
            throw .invalidSafetensors("qa and qb must be positive")
        }
        self.qa = qa
        self.qb = qb
        self.scale = scale
        self.halfKA = halfKA
        self.threats = threats
    }

    public static func load(from url: URL) throws -> TrainedChessNNUE {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        return try load(fromSafetensorsData: data)
    }

    public static func load(fromSafetensorsData data: Data) throws(TrainedChessNNUEError) -> TrainedChessNNUE {
        let parsed = try parseSafetensorsHeader(data)
        let meta = parsed.metadata
        let qa = Int32(meta["qa"] ?? "") ?? 255
        let qb = Int32(meta["qb"] ?? "") ?? 128
        let scale = Int32(meta["scale"] ?? "") ?? 400
        let halfKA = try TrainedHalfKAWeights(
            featureWeights: try readInt16Vecs(
                name: "halfka.ft.weight", shape: [halfKAFeatureCount, halfKADims], from: parsed),
            featureBias: try readInt16Vecs(
                name: "halfka.ft.bias", shape: [halfKADims], from: parsed),
            outputWeights: try readInt16Vecs(
                name: "halfka.out.weight", shape: [phaseBucketCount, halfKADims * 2], from: parsed),
            outputBias: try readInt32Array(
                name: "halfka.out.bias", shape: [phaseBucketCount], from: parsed)
        )
        let threats = try TrainedThreatsWeights(
            featureWeights: try readInt16Vecs(
                name: "threats.ft.weight", shape: [threatsFeatureCount, threatsDims], from: parsed),
            featureBias: try readInt16Vecs(
                name: "threats.ft.bias", shape: [threatsDims], from: parsed),
            outputWeights: try readInt16Vecs(
                name: "threats.out.weight", shape: [phaseBucketCount, threatsDims * 2], from: parsed),
            outputBias: try readInt32Array(
                name: "threats.out.bias", shape: [phaseBucketCount], from: parsed)
        )
        return try TrainedChessNNUE(qa: qa, qb: qb, scale: scale, halfKA: halfKA, threats: threats)
    }
}

private struct ParsedTensorInfo {
    let dtype: String
    let shape: [Int]
    let startOffset: Int
    let endOffset: Int
}

private struct ParsedSafetensorsBlob {
    let data: Data
    let bodyStart: Int
    let metadata: [String: String]
    let tensors: [String: ParsedTensorInfo]
}

extension TrainedChessNNUE {
    private static func parseSafetensorsHeader(_ data: Data) throws(TrainedChessNNUEError) -> ParsedSafetensorsBlob {
        guard data.count >= 8 else { throw .invalidSafetensors("File smaller than 8 bytes") }
        let headerLen = data.withUnsafeBytes { raw -> UInt64 in
            raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self).littleEndian
        }
        let bodyStart64 = UInt64(8) &+ headerLen
        guard headerLen <= 16 * 1024 * 1024, bodyStart64 <= UInt64(data.count) else {
            throw .invalidSafetensors("Invalid safetensors header length \(headerLen)")
        }
        let bodyStart = Int(bodyStart64)
        let headerData = data.subdata(in: 8 ..< bodyStart)
        guard let root = (try? JSONSerialization.jsonObject(with: headerData)) as? [String: Any] else {
            throw .invalidSafetensors("Malformed JSON header")
        }
        let metadata = (root["__metadata__"] as? [String: String]) ?? [:]
        var tensors: [String: ParsedTensorInfo] = [:]
        tensors.reserveCapacity(root.count)
        for (name, value) in root where name != "__metadata__" {
            guard let dict = value as? [String: Any],
                  let dtype = dict["dtype"] as? String,
                  let shape = dict["shape"] as? [Int],
                  let offsets = dict["data_offsets"] as? [Int],
                  offsets.count == 2,
                  offsets[0] >= 0,
                  offsets[1] >= offsets[0] else {
                throw .invalidSafetensors("Malformed tensor descriptor for \(name)")
            }
            _ = try checkedElementCount(shape: shape, name: name)
            let startSum = bodyStart.addingReportingOverflow(offsets[0])
            let endSum = bodyStart.addingReportingOverflow(offsets[1])
            guard !startSum.overflow, !endSum.overflow, endSum.partialValue <= data.count else {
                throw .invalidSafetensors("Malformed tensor descriptor for \(name)")
            }
            tensors[name] = ParsedTensorInfo(
                dtype: dtype, shape: shape,
                startOffset: startSum.partialValue, endOffset: endSum.partialValue
            )
        }
        return ParsedSafetensorsBlob(data: data, bodyStart: bodyStart, metadata: metadata, tensors: tensors)
    }

    private static func checkedElementCount(shape: [Int], name: String) throws(TrainedChessNNUEError) -> Int {
        var count = 1
        for dim in shape {
            guard dim >= 0 else {
                throw .invalidSafetensors("Negative tensor dimension for \(name)")
            }
            let prod = count.multipliedReportingOverflow(by: dim)
            guard !prod.overflow else {
                throw .invalidSafetensors("Tensor shape overflow for \(name)")
            }
            count = prod.partialValue
        }
        return count
    }

    private static func requireTensor(
        name: String, expectedDType: String, expectedShape: [Int], in blob: ParsedSafetensorsBlob
    ) throws(TrainedChessNNUEError) -> ParsedTensorInfo {
        guard let info = blob.tensors[name] else { throw .missingTensor(name) }
        guard info.dtype == expectedDType else {
            throw .unexpectedDType(name: name, expected: expectedDType, actual: info.dtype)
        }
        guard info.shape == expectedShape else {
            throw .unexpectedShape(name: name, expected: expectedShape, actual: info.shape)
        }
        return info
    }

    private static func readInt16Vecs(
        name: String, shape: [Int], from blob: ParsedSafetensorsBlob
    ) throws(TrainedChessNNUEError) -> [SIMD8<Int16>] {
        let info = try requireTensor(name: name, expectedDType: "I16", expectedShape: shape, in: blob)
        let elementCount = try checkedElementCount(shape: shape, name: name)
        let byteLen = elementCount.multipliedReportingOverflow(by: 2)
        guard !byteLen.overflow,
              info.endOffset - info.startOffset == byteLen.partialValue,
              elementCount % 8 == 0 else {
            throw .invalidSafetensors("Byte length mismatch for \(name)")
        }
        let vecCount = elementCount / 8
        return blob.data.withUnsafeBytes { raw in
            var out = [SIMD8<Int16>](repeating: .zero, count: vecCount)
            for idx in 0 ..< vecCount {
                let base = info.startOffset + idx * 16
                out[idx] = SIMD8<Int16>(
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 0, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 2, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 4, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 6, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 8, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 10, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 12, as: Int16.self)),
                    Int16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 14, as: Int16.self))
                )
            }
            return out
        }
    }

    private static func readInt32Array(
        name: String, shape: [Int], from blob: ParsedSafetensorsBlob
    ) throws(TrainedChessNNUEError) -> [Int32] {
        let info = try requireTensor(name: name, expectedDType: "I32", expectedShape: shape, in: blob)
        let elementCount = try checkedElementCount(shape: shape, name: name)
        let byteLen = elementCount.multipliedReportingOverflow(by: 4)
        guard !byteLen.overflow,
              info.endOffset - info.startOffset == byteLen.partialValue else {
            throw .invalidSafetensors("Byte length mismatch for \(name)")
        }
        return blob.data.withUnsafeBytes { raw in
            var out = [Int32](repeating: 0, count: elementCount)
            for idx in 0 ..< elementCount {
                let base = info.startOffset + idx * 4
                out[idx] = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: base, as: Int32.self))
            }
            return out
        }
    }
}

extension TrainedChessNNUE {
    public func evaluateCentipawns(position: Chess) -> Int32 {
        var stmKing = 0
        var nstmKing = 0
        var pieceCount = 0
        for sq in 0 ..< 64 {
            let pc = position.board[sq]
            guard pc != 0 else { continue }
            pieceCount += 1
            if pc == ChessPiece.king { stmKing = sq }
            else if pc == ChessPiece.king + ChessPiece.opponent { nstmKing = sq }
        }
        let phaseBucket = PhaseBucket.index(pieceCount: max(1, pieceCount))
        let halfKAAcc = accumulateHalfKA(board: position.board, stmKing: stmKing, nstmKing: nstmKing)
        let threatAcc = accumulateThreats(board: position.board, whiteToMove: position.whiteToMove)
        let halfKASum = scoreHalfKAAccumulators(stm: halfKAAcc.stm, nstm: halfKAAcc.nstm, bucket: phaseBucket)
        let threatsSum = scoreThreatsAccumulators(stm: threatAcc.stm, nstm: threatAcc.nstm, bucket: phaseBucket)
        return finalizeCentipawns(halfKASum: halfKASum, threatsSum: threatsSum)
    }

    @inline(__always)
    func finalizeCentipawns(halfKASum: Int64, threatsSum: Int64) -> Int32 {
        let denom = Int128(qa) * Int128(qb)
        let total = Int128(halfKASum) + Int128(threatsSum)
        let cp = (total * Int128(scale)) / denom
        return Int32(max(Int128(-15_000), min(Int128(15_000), cp)))
    }

    private func accumulateHalfKA(
        board: InlineArray<64, UInt8>,
        stmKing: Int,
        nstmKing: Int
    ) -> (stm: InlineArray<32, SIMD8<Int16>>, nstm: InlineArray<32, SIMD8<Int16>>) {
        var stmAcc = InlineArray<32, SIMD8<Int16>>(repeating: .zero)
        var nstmAcc = InlineArray<32, SIMD8<Int16>>(repeating: .zero)
        for v in 0 ..< 32 {
            let b = halfKA.featureBias[v]
            stmAcc[v] = b
            nstmAcc[v] = b
        }
        let stmBucket = ChessHalfKAv2Accumulator.kingBucketIndex(kingSquare: stmKing, whitePerspective: true)
        let nstmBucket = ChessHalfKAv2Accumulator.kingBucketIndex(kingSquare: nstmKing ^ 56, whitePerspective: true)
        halfKA.featureWeights.withUnsafeBufferPointer { weights in
            for sq in 0 ..< 64 {
                let pc = board[sq]
                guard pc != 0 else { continue }
                if pc != ChessPiece.king {
                    let plane = Int(pc <= ChessPiece.queen ? pc - 1 : pc - 2)
                    let osq = stmBucket.mirrorX ? (sq ^ 7) : sq
                    let base = ((stmBucket.bucket * 11 + plane) * 64 + osq) * 32
                    for v in 0 ..< 32 { stmAcc[v] &+= weights[base + v] }
                }
                let flippedPc = pc > ChessPiece.opponent ? pc - ChessPiece.opponent : pc + ChessPiece.opponent
                if flippedPc != ChessPiece.king {
                    let plane = Int(flippedPc <= ChessPiece.queen ? flippedPc - 1 : flippedPc - 2)
                    let flippedSq = sq ^ 56
                    let osq = nstmBucket.mirrorX ? (flippedSq ^ 7) : flippedSq
                    let base = ((nstmBucket.bucket * 11 + plane) * 64 + osq) * 32
                    for v in 0 ..< 32 { nstmAcc[v] &+= weights[base + v] }
                }
            }
        }
        return (stmAcc, nstmAcc)
    }

    private func scoreHalfKAAccumulators(
        stm: borrowing InlineArray<32, SIMD8<Int16>>,
        nstm: borrowing InlineArray<32, SIMD8<Int16>>,
        bucket: Int
    ) -> Int64 {
        let stmRowBase = bucket * 64
        let nstmRowBase = stmRowBase + 32
        let weights = halfKA.outputWeights
        let acc: Int64
        if qa <= 255 {
            let zero16 = SIMD8<Int16>(repeating: 0)
            let max16 = SIMD8<Int16>(repeating: Int16(qa))
            var accLow = SIMD4<Int64>(repeating: 0)
            var accHigh = SIMD4<Int64>(repeating: 0)
            for v in 0 ..< 32 {
                let s32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, stm[v])))
                let sProd = (s32 &* s32) &* SIMD8<Int32>(truncatingIfNeeded: weights[stmRowBase + v])
                accLow &+= SIMD4<Int64>(truncatingIfNeeded: sProd.lowHalf)
                accHigh &+= SIMD4<Int64>(truncatingIfNeeded: sProd.highHalf)

                let n32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, nstm[v])))
                let nProd = (n32 &* n32) &* SIMD8<Int32>(truncatingIfNeeded: weights[nstmRowBase + v])
                accLow &+= SIMD4<Int64>(truncatingIfNeeded: nProd.lowHalf)
                accHigh &+= SIMD4<Int64>(truncatingIfNeeded: nProd.highHalf)
            }
            acc = (accLow &+ accHigh).wrappedSum()
        } else {
            let zero = SIMD8<Int32>(repeating: 0)
            let maxVal = SIMD8<Int32>(repeating: qa)
            var sum = Int64(0)
            for v in 0 ..< 32 {
                let s = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[v]))))
                sum &+= (s &* s &* SIMD8<Int64>(truncatingIfNeeded: weights[stmRowBase + v])).wrappedSum()
                let n = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[v]))))
                sum &+= (n &* n &* SIMD8<Int64>(truncatingIfNeeded: weights[nstmRowBase + v])).wrappedSum()
            }
            acc = sum
        }
        return (acc / Int64(qa)) + Int64(halfKA.outputBias[bucket])
    }
}

private struct ThreatAccumState {
    var stm = InlineArray<4, SIMD8<Int16>>(repeating: .zero)
    var nstm = InlineArray<4, SIMD8<Int16>>(repeating: .zero)
    var count: Int = 0
}

private struct ThreatPair {
    let attPiece: UInt8
    let vicPiece: UInt8
    let attSq: Int
    let vicSq: Int
}

extension TrainedChessNNUE {
    private static let knightOffsets: [(df: Int, dr: Int)] = [
        (-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1),
    ]
    private static let diagOffsets: [(df: Int, dr: Int)] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    private static let orthoOffsets: [(df: Int, dr: Int)] = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    private static let allOffsets: [(df: Int, dr: Int)] = diagOffsets + orthoOffsets

    private func accumulateThreats(
        board: InlineArray<64, UInt8>,
        whiteToMove: Bool
    ) -> ThreatAccumState {
        var state = ThreatAccumState()
        for v in 0 ..< 4 {
            let b = threats.featureBias[v]
            state.stm[v] = b
            state.nstm[v] = b
        }
        threats.featureWeights.withUnsafeBufferPointer { weights in
            let rankMask = whiteToMove ? 0 : 56
            for absSq in 0 ..< 64 {
                let sq = absSq ^ rankMask
                let pc = board[sq]
                guard pc != 0 else { continue }
                emitThreatsForPiece(board: board, sq: sq, piece: pc, weights: weights, state: &state)
                if state.count >= 64 { break }
            }
        }
        return state
    }

    private func emitThreatsForPiece(
        board: InlineArray<64, UInt8>,
        sq: Int,
        piece: UInt8,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        state: inout ThreatAccumState
    ) {
        let isOwn = piece <= ChessPiece.king
        let kind = isOwn ? piece : piece - ChessPiece.opponent
        let f0 = sq & 7
        let r0 = sq >> 3
        if kind == ChessPiece.pawn {
            emitPawnThreats(board: board, sq: sq, piece: piece, weights: weights, state: &state)
            return
        }
        let spec: (offsets: [(df: Int, dr: Int)], maxSteps: Int) = switch kind {
        case ChessPiece.knight: (Self.knightOffsets, 1)
        case ChessPiece.bishop: (Self.diagOffsets, 7)
        case ChessPiece.rook: (Self.orthoOffsets, 7)
        case ChessPiece.queen: (Self.allOffsets, 7)
        default: (Self.allOffsets, 1)
        }
        for step in spec.offsets {
            for dist in 1 ... spec.maxSteps {
                let nf = f0 + step.df * dist
                let nr = r0 + step.dr * dist
                guard (0 ..< 8).contains(nf), (0 ..< 8).contains(nr) else { break }
                let tsq = nr * 8 + nf
                let target = board[tsq]
                if target != 0 {
                    let pair = ThreatPair(attPiece: piece, vicPiece: target, attSq: sq, vicSq: tsq)
                    addThreatPair(pair, weights: weights, state: &state)
                    break
                }
            }
            if state.count >= 64 { break }
        }
    }

    private func emitPawnThreats(
        board: InlineArray<64, UInt8>,
        sq: Int,
        piece: UInt8,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        state: inout ThreatAccumState
    ) {
        let isOwn = piece <= ChessPiece.king
        let f0 = sq & 7
        let r0 = sq >> 3
        let nr = r0 + (isOwn ? 1 : -1)
        guard (0 ..< 8).contains(nr) else { return }
        if f0 > 0, board[nr * 8 + f0 - 1] != 0 {
            let tsq = nr * 8 + f0 - 1
            let pair = ThreatPair(attPiece: piece, vicPiece: board[tsq], attSq: sq, vicSq: tsq)
            addThreatPair(pair, weights: weights, state: &state)
        }
        if f0 < 7, board[nr * 8 + f0 + 1] != 0 {
            let tsq = nr * 8 + f0 + 1
            let pair = ThreatPair(attPiece: piece, vicPiece: board[tsq], attSq: sq, vicSq: tsq)
            addThreatPair(pair, weights: weights, state: &state)
        }
    }
}

extension TrainedChessNNUE {
    private func addThreatPair(
        _ pair: ThreatPair,
        weights: UnsafeBufferPointer<SIMD8<Int16>>,
        state: inout ThreatAccumState
    ) {
        guard state.count < 64 else { return }
        state.count += 1
        let dr = (pair.vicSq >> 3) - (pair.attSq >> 3)
        let df = abs((pair.vicSq & 7) - (pair.attSq & 7))
        let cheb = max(abs(dr), df) > 2 ? 1 : 0
        let stmFeat = ((Int(pair.attPiece - 1) * 12 + Int(pair.vicPiece - 1)) * 4) + ((dr > 0 ? 2 : 0) + cheb)
        let stmBase = stmFeat * 4
        for v in 0 ..< 4 { state.stm[v] &+= weights[stmBase + v] }

        let oppAtt = pair.attPiece > ChessPiece.opponent ? pair.attPiece - ChessPiece.opponent : pair.attPiece + ChessPiece.opponent
        let oppVic = pair.vicPiece > ChessPiece.opponent ? pair.vicPiece - ChessPiece.opponent : pair.vicPiece + ChessPiece.opponent
        let nstmFeat = ((Int(oppAtt - 1) * 12 + Int(oppVic - 1)) * 4) + ((-dr > 0 ? 2 : 0) + cheb)
        let nstmBase = nstmFeat * 4
        for v in 0 ..< 4 { state.nstm[v] &+= weights[nstmBase + v] }
    }

    private func scoreThreatsAccumulators(
        stm: borrowing InlineArray<4, SIMD8<Int16>>,
        nstm: borrowing InlineArray<4, SIMD8<Int16>>,
        bucket: Int
    ) -> Int64 {
        let stmRowBase = bucket * 8
        let nstmRowBase = stmRowBase + 4
        let weights = threats.outputWeights
        let acc: Int64
        if qa <= 255 {
            let zero16 = SIMD8<Int16>(repeating: 0)
            let max16 = SIMD8<Int16>(repeating: Int16(qa))
            var accLow = SIMD4<Int64>(repeating: 0)
            var accHigh = SIMD4<Int64>(repeating: 0)
            for v in 0 ..< 4 {
                let s32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, stm[v])))
                let sProd = (s32 &* s32) &* SIMD8<Int32>(truncatingIfNeeded: weights[stmRowBase + v])
                accLow &+= SIMD4<Int64>(truncatingIfNeeded: sProd.lowHalf)
                accHigh &+= SIMD4<Int64>(truncatingIfNeeded: sProd.highHalf)

                let n32 = SIMD8<Int32>(truncatingIfNeeded: pointwiseMin(max16, pointwiseMax(zero16, nstm[v])))
                let nProd = (n32 &* n32) &* SIMD8<Int32>(truncatingIfNeeded: weights[nstmRowBase + v])
                accLow &+= SIMD4<Int64>(truncatingIfNeeded: nProd.lowHalf)
                accHigh &+= SIMD4<Int64>(truncatingIfNeeded: nProd.highHalf)
            }
            acc = (accLow &+ accHigh).wrappedSum()
        } else {
            let zero = SIMD8<Int32>(repeating: 0)
            let maxVal = SIMD8<Int32>(repeating: qa)
            var sum = Int64(0)
            for v in 0 ..< 4 {
                let s = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[v]))))
                sum &+= (s &* s &* SIMD8<Int64>(truncatingIfNeeded: weights[stmRowBase + v])).wrappedSum()
                let n = SIMD8<Int64>(truncatingIfNeeded: pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[v]))))
                sum &+= (n &* n &* SIMD8<Int64>(truncatingIfNeeded: weights[nstmRowBase + v])).wrappedSum()
            }
            acc = sum
        }
        return (acc / Int64(qa)) + Int64(threats.outputBias[bucket])
    }
}
