import BasaltEnvs
import Foundation

struct NativeChessBinaryWriter: Sendable {
    var data = Data()

    mutating func writeASCII(_ text: String) {
        data.append(contentsOf: text.utf8)
    }

    mutating func writeUInt8(_ value: UInt8) {
        data.append(value)
    }

    mutating func writeUInt32(_ value: UInt32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    mutating func writeInt16(_ value: Int16) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    mutating func writeInt32(_ value: Int32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    mutating func writeInt8Array(_ values: [Int8]) {
        for v in values { data.append(UInt8(bitPattern: v)) }
    }

    mutating func writeInt16Array(_ values: [Int16]) {
        data.reserveCapacity(data.count + values.count * 2)
        for v in values { writeInt16(v) }
    }

    mutating func writeInt32Array(_ values: [Int32]) {
        data.reserveCapacity(data.count + values.count * 4)
        for v in values { writeInt32(v) }
    }

    mutating func writeSignedLEB128(_ value: Int64) {
        var v = value
        var more = true
        while more {
            var byte = UInt8(truncatingIfNeeded: v & 0x7F)
            v >>= 7
            let signBit = (byte & 0x40) != 0
            if (v == 0 && !signBit) || (v == -1 && signBit) {
                more = false
            } else {
                byte |= 0x80
            }
            data.append(byte)
        }
    }
}

public enum KingBucketActivation: Sendable, Equatable {
    case clippedReLU
    case screlu
}

public struct KingBucketNNUEQuantization: Sendable, Equatable {
    public let qa: Int32
    public let qb: Int32
    public let scale: Int32

    public init(qa: Int32 = 255, qb: Int32 = 64, scale: Int32 = 400) {
        self.qa = qa
        self.qb = qb
        self.scale = scale
    }
}

public struct KingBucketNNUEWeights: Sendable, Equatable {
    public let ftBiases: [Int16]
    public let ftWeights: [Int16]
    public let outputWeights: [Int16]
    public let outputBiases: [Int32]

    public init(
        ftBiases: [Int16],
        ftWeights: [Int16],
        outputWeights: [Int16],
        outputBiases: [Int32]
    ) {
        self.ftBiases = ftBiases
        self.ftWeights = ftWeights
        self.outputWeights = outputWeights
        self.outputBiases = outputBiases
    }
}

struct KingBucketNNUEConfig: Sendable, Equatable {
    let magic: String
    let version: UInt32
    let hiddenSize: Int
    let kingBuckets: Int
    let outputBuckets: Int
    let activation: KingBucketActivation

    var featureCount: Int { kingBuckets * 768 }
    var vecCount: Int { hiddenSize / 8 }
}

struct KingBucketNNUECore: Sendable, Equatable {
    let config: KingBucketNNUEConfig
    let quantization: KingBucketNNUEQuantization
    let weights: KingBucketNNUEWeights
    private let biasVecs: [SIMD8<Int16>]
    private let weightVecs: [SIMD8<Int16>]
    private let outputWeightVecs: [SIMD8<Int16>]

    init(
        config: KingBucketNNUEConfig,
        quantization: KingBucketNNUEQuantization,
        weights: KingBucketNNUEWeights
    ) throws(NativeChessModelError) {
        try Self.validate(config: config, quantization: quantization, weights: weights)
        self.config = config
        self.quantization = quantization
        self.weights = weights
        self.biasVecs = Self.packSIMD8(weights.ftBiases)
        self.weightVecs = Self.packSIMD8(weights.ftWeights)
        self.outputWeightVecs = Self.packSIMD8(weights.outputWeights)
    }

    static func == (lhs: KingBucketNNUECore, rhs: KingBucketNNUECore) -> Bool {
        lhs.config == rhs.config && lhs.quantization == rhs.quantization && lhs.weights == rhs.weights
    }

    private static func validate(
        config: KingBucketNNUEConfig,
        quantization: KingBucketNNUEQuantization,
        weights: KingBucketNNUEWeights
    ) throws(NativeChessModelError) {
        guard config.magic.utf8.count == 4 else {
            throw .invalidHeader("Magic must be 4 ASCII bytes")
        }
        guard config.hiddenSize >= 8, config.hiddenSize <= 4096, config.hiddenSize % 8 == 0 else {
            throw .invalidTensor("Invalid hiddenSize \(config.hiddenSize)")
        }
        guard config.kingBuckets >= 1, config.kingBuckets <= 64 else {
            throw .invalidTensor("Invalid kingBuckets \(config.kingBuckets)")
        }
        guard config.outputBuckets >= 1, config.outputBuckets <= 32 else {
            throw .invalidTensor("Invalid outputBuckets \(config.outputBuckets)")
        }
        guard quantization.qa > 0, quantization.qb > 0 else {
            throw .invalidTensor("qa and qb must be positive")
        }
        guard weights.ftBiases.count == config.hiddenSize,
              weights.ftWeights.count == config.featureCount * config.hiddenSize,
              weights.outputWeights.count == config.outputBuckets * config.hiddenSize * 2,
              weights.outputBiases.count == config.outputBuckets else {
            throw .invalidTensor("King-bucket NNUE tensor length mismatch")
        }
    }

    static func packSIMD8(_ values: [Int16]) -> [SIMD8<Int16>] {
        let count = values.count / 8
        var out = [SIMD8<Int16>](repeating: .zero, count: count)
        for i in 0 ..< count {
            let b = i * 8
            out[i] = SIMD8<Int16>(
                values[b], values[b + 1], values[b + 2], values[b + 3],
                values[b + 4], values[b + 5], values[b + 6], values[b + 7]
            )
        }
        return out
    }
}

extension KingBucketNNUECore {
    static func recolored(_ piece: UInt8) -> UInt8 {
        piece > ChessPiece.opponent ? piece - ChessPiece.opponent : piece + ChessPiece.opponent
    }

    static func kingBucket(kingSquare: Int, whitePerspective: Bool, bucketCount: Int) -> (bucket: Int, mirrorX: Bool) {
        let clamped = min(63, max(0, kingSquare))
        let oriented = whitePerspective ? clamped : (clamped ^ 56)
        let rank = oriented >> 3
        let file = oriented & 7
        let mirrorX = file >= 4
        let halfFile = mirrorX ? (7 - file) : file
        let rankBuckets = max(1, bucketCount / 4)
        let rankIdx = (rank * rankBuckets) / 8
        let bucket = min(bucketCount - 1, rankIdx * 4 + halfFile)
        return (bucket, mirrorX)
    }

    static func featureIndex(
        piece: UInt8,
        square: Int,
        kingSquare: Int,
        whitePerspective: Bool,
        bucketCount: Int
    ) -> Int? {
        guard (0 ..< 64).contains(square), piece >= 1, piece <= 12 else { return nil }
        let viewPiece = whitePerspective ? piece : recolored(piece)
        let plane = Int(viewPiece - 1)
        let (bucket, mirrorX) = kingBucket(kingSquare: kingSquare, whitePerspective: whitePerspective, bucketCount: bucketCount)
        let viewSquare = whitePerspective ? square : (square ^ 56)
        let osq = mirrorX ? (viewSquare ^ 7) : viewSquare
        return (bucket * 12 + plane) * 64 + osq
    }

    func outputBucket(pieceCount: Int) -> Int {
        if config.outputBuckets == 8 {
            return PhaseBucket.index(pieceCount: max(1, pieceCount))
        }
        let clamped = max(1, min(32, pieceCount))
        return min(config.outputBuckets - 1, ((clamped - 1) * config.outputBuckets) / 32)
    }

    func scanKingsAndCount(position: Chess) -> (whiteKing: Int, blackKing: Int, pieceCount: Int) {
        var whiteKing = 0
        var blackKing = 0
        var pieceCount = 0
        let isWhite = position.whiteToMove
        for sq in 0 ..< 64 {
            let pc = position.board[sq]
            guard pc != 0 else { continue }
            pieceCount += 1
            let absSq = isWhite ? sq : (sq ^ 56)
            let absPc = isWhite ? pc : Self.recolored(pc)
            if absPc == ChessPiece.king { whiteKing = absSq }
            else if absPc == ChessPiece.king + ChessPiece.opponent { blackKing = absSq }
        }
        return (whiteKing, blackKing, pieceCount)
    }

    func rebuildPerspective(
        position: Chess,
        kingSquare: Int,
        whitePerspective: Bool,
        into acc: inout [SIMD8<Int16>]
    ) {
        acc = biasVecs
        let vecs = config.vecCount
        let isWhite = position.whiteToMove
        let bucketCount = config.kingBuckets
        weightVecs.withUnsafeBufferPointer { buf in
            for sq in 0 ..< 64 {
                let raw = position.board[sq]
                guard raw != 0 else { continue }
                let absSq = isWhite ? sq : (sq ^ 56)
                let absPc = isWhite ? raw : Self.recolored(raw)
                guard let feat = Self.featureIndex(
                    piece: absPc, square: absSq, kingSquare: kingSquare,
                    whitePerspective: whitePerspective, bucketCount: bucketCount
                ) else { continue }
                let base = feat * vecs
                for v in 0 ..< vecs { acc[v] &+= buf[base + v] }
            }
        }
    }

    func applyDeltaToPerspective(
        _ delta: ChessFastDelta,
        kingSquare: Int,
        whitePerspective: Bool,
        acc: inout [SIMD8<Int16>]
    ) {
        let vecs = config.vecCount
        let bucketCount = config.kingBuckets
        weightVecs.withUnsafeBufferPointer { buf in
            for i in 0 ..< delta.removalCount {
                let rem = delta.removals[i]
                if let feat = Self.featureIndex(
                    piece: rem.piece, square: rem.square, kingSquare: kingSquare,
                    whitePerspective: whitePerspective, bucketCount: bucketCount
                ) {
                    let base = feat * vecs
                    for v in 0 ..< vecs { acc[v] &-= buf[base + v] }
                }
            }
            for i in 0 ..< delta.additionCount {
                let add = delta.additions[i]
                if let feat = Self.featureIndex(
                    piece: add.piece, square: add.square, kingSquare: kingSquare,
                    whitePerspective: whitePerspective, bucketCount: bucketCount
                ) {
                    let base = feat * vecs
                    for v in 0 ..< vecs { acc[v] &+= buf[base + v] }
                }
            }
        }
    }
}

extension KingBucketNNUECore {
    func evaluateCentipawns(position: Chess) -> Int32 {
        let info = scanKingsAndCount(position: position)
        var whiteAcc: [SIMD8<Int16>] = []
        var blackAcc: [SIMD8<Int16>] = []
        rebuildPerspective(position: position, kingSquare: info.whiteKing, whitePerspective: true, into: &whiteAcc)
        rebuildPerspective(position: position, kingSquare: info.blackKing, whitePerspective: false, into: &blackAcc)
        let bucket = outputBucket(pieceCount: info.pieceCount)
        return position.whiteToMove
            ? scoreAccumulators(stm: whiteAcc, nstm: blackAcc, bucket: bucket)
            : scoreAccumulators(stm: blackAcc, nstm: whiteAcc, bucket: bucket)
    }

    func scoreAccumulators(stm: [SIMD8<Int16>], nstm: [SIMD8<Int16>], bucket: Int) -> Int32 {
        let vecs = config.vecCount
        let zero = SIMD8<Int32>(repeating: 0)
        let maxVal = SIMD8<Int32>(repeating: quantization.qa)
        let stmBase = bucket * vecs * 2
        let nstmBase = stmBase + vecs
        var acc = Int64(0)
        for v in 0 ..< vecs {
            let s = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: stm[v])))
            let sAct = config.activation == .screlu ? (s &* s) : s
            let sProd = SIMD8<Int64>(truncatingIfNeeded: sAct)
                &* SIMD8<Int64>(truncatingIfNeeded: outputWeightVecs[stmBase + v])
            acc += sProd.wrappedSum()

            let n = pointwiseMin(maxVal, pointwiseMax(zero, SIMD8<Int32>(truncatingIfNeeded: nstm[v])))
            let nAct = config.activation == .screlu ? (n &* n) : n
            let nProd = SIMD8<Int64>(truncatingIfNeeded: nAct)
                &* SIMD8<Int64>(truncatingIfNeeded: outputWeightVecs[nstmBase + v])
            acc += nProd.wrappedSum()
        }
        let scaledAcc = config.activation == .screlu ? (acc / Int64(quantization.qa)) : acc
        let total = scaledAcc + Int64(weights.outputBiases[bucket])
        let cp = (total * Int64(quantization.scale)) / Int64(quantization.qa * quantization.qb)
        return Int32(max(-15_000, min(15_000, cp)))
    }

    func evaluateScalarReference(position: Chess) -> Int32 {
        let info = scanKingsAndCount(position: position)
        let hidden = config.hiddenSize
        var white = weights.ftBiases
        var black = weights.ftBiases
        let isWhite = position.whiteToMove
        for sq in 0 ..< 64 {
            let raw = position.board[sq]
            guard raw != 0 else { continue }
            let absSq = isWhite ? sq : (sq ^ 56)
            let absPc = isWhite ? raw : Self.recolored(raw)
            if let wf = Self.featureIndex(
                piece: absPc, square: absSq, kingSquare: info.whiteKing,
                whitePerspective: true, bucketCount: config.kingBuckets
            ) {
                for i in 0 ..< hidden { white[i] &+= weights.ftWeights[wf * hidden + i] }
            }
            if let bf = Self.featureIndex(
                piece: absPc, square: absSq, kingSquare: info.blackKing,
                whitePerspective: false, bucketCount: config.kingBuckets
            ) {
                for i in 0 ..< hidden { black[i] &+= weights.ftWeights[bf * hidden + i] }
            }
        }
        let stm = isWhite ? white : black
        let nstm = isWhite ? black : white
        let bucket = outputBucket(pieceCount: info.pieceCount)
        return scoreScalar(stm: stm, nstm: nstm, bucket: bucket)
    }

    private func scoreScalar(stm: [Int16], nstm: [Int16], bucket: Int) -> Int32 {
        let hidden = config.hiddenSize
        let stmBase = bucket * hidden * 2
        let nstmBase = stmBase + hidden
        var acc = Int64(0)
        for i in 0 ..< hidden {
            let s = max(Int32(0), min(quantization.qa, Int32(stm[i])))
            let sAct = config.activation == .screlu ? Int64(s) * Int64(s) : Int64(s)
            acc += sAct * Int64(weights.outputWeights[stmBase + i])
            let n = max(Int32(0), min(quantization.qa, Int32(nstm[i])))
            let nAct = config.activation == .screlu ? Int64(n) * Int64(n) : Int64(n)
            acc += nAct * Int64(weights.outputWeights[nstmBase + i])
        }
        let scaledAcc = config.activation == .screlu ? (acc / Int64(quantization.qa)) : acc
        let total = scaledAcc + Int64(weights.outputBiases[bucket])
        let cp = (total * Int64(quantization.scale)) / Int64(quantization.qa * quantization.qb)
        return Int32(max(-15_000, min(15_000, cp)))
    }
}

extension KingBucketNNUECore {
    func encodeBinary(includeKingBuckets: Bool) -> Data {
        var writer = NativeChessBinaryWriter()
        writer.writeASCII(config.magic)
        writer.writeUInt32(config.version)
        writer.writeUInt32(UInt32(config.hiddenSize))
        if includeKingBuckets {
            writer.writeUInt32(UInt32(config.kingBuckets))
        }
        writer.writeUInt32(UInt32(config.outputBuckets))
        writer.writeInt32(quantization.qa)
        writer.writeInt32(quantization.qb)
        writer.writeInt32(quantization.scale)
        writer.writeInt16Array(weights.ftBiases)
        writer.writeInt16Array(weights.ftWeights)
        writer.writeInt16Array(weights.outputWeights)
        writer.writeInt32Array(weights.outputBiases)
        return writer.data
    }

    static func load(
        fromData data: Data,
        expectedMagic: String,
        defaultKingBuckets: Int,
        includeKingBuckets: Bool,
        activation: KingBucketActivation
    ) throws(NativeChessModelError) -> KingBucketNNUECore {
        var reader = NativeChessBinaryReader(data: data)
        let magic = try reader.readASCII(count: 4)
        guard magic == expectedMagic else {
            throw .invalidHeader("Expected magic \(expectedMagic), got \(magic)")
        }
        let version = try reader.readUInt32()
        guard version >= 1, version <= 16 else {
            throw .unsupportedVersion("Unsupported \(expectedMagic) version \(version)")
        }
        let hiddenSize = Int(try reader.readUInt32())
        let kingBuckets = includeKingBuckets ? Int(try reader.readUInt32()) : defaultKingBuckets
        let outputBuckets = Int(try reader.readUInt32())
        let qa = try reader.readInt32()
        let qb = try reader.readInt32()
        let scale = try reader.readInt32()
        let config = KingBucketNNUEConfig(
            magic: expectedMagic, version: version, hiddenSize: hiddenSize,
            kingBuckets: kingBuckets, outputBuckets: outputBuckets, activation: activation
        )
        let quant = KingBucketNNUEQuantization(qa: qa, qb: qb, scale: scale)
        return try readPayload(reader: &reader, config: config, quant: quant)
    }

    private static func readPayload(
        reader: inout NativeChessBinaryReader,
        config: KingBucketNNUEConfig,
        quant: KingBucketNNUEQuantization
    ) throws(NativeChessModelError) -> KingBucketNNUECore {
        guard config.hiddenSize >= 8, config.hiddenSize <= 4096, config.hiddenSize % 8 == 0,
              config.kingBuckets >= 1, config.kingBuckets <= 64,
              config.outputBuckets >= 1, config.outputBuckets <= 32,
              quant.qa > 0, quant.qb > 0 else {
            throw .invalidHeader("Invalid header dimensions in \(config.magic)")
        }
        let ftCount = config.featureCount * config.hiddenSize
        let outCount = config.outputBuckets * config.hiddenSize * 2
        let expectedBytes = (config.hiddenSize + ftCount + outCount) * 2 + config.outputBuckets * 4
        guard reader.remainingCount >= expectedBytes else {
            throw .truncatedPayload("Expected \(expectedBytes) payload bytes, remaining \(reader.remainingCount)")
        }
        let ftBiases = try readInt16Slice(reader: &reader, count: config.hiddenSize)
        let ftWeights = try readInt16Slice(reader: &reader, count: ftCount)
        let outputWeights = try readInt16Slice(reader: &reader, count: outCount)
        let outputBiases = try readInt32Slice(reader: &reader, count: config.outputBuckets)
        let weights = KingBucketNNUEWeights(
            ftBiases: ftBiases, ftWeights: ftWeights,
            outputWeights: outputWeights, outputBiases: outputBiases
        )
        return try KingBucketNNUECore(config: config, quantization: quant, weights: weights)
    }

    private static func readInt16Slice(
        reader: inout NativeChessBinaryReader,
        count: Int
    ) throws(NativeChessModelError) -> [Int16] {
        var out: [Int16] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count { out.append(try reader.readInt16()) }
        return out
    }

    private static func readInt32Slice(
        reader: inout NativeChessBinaryReader,
        count: Int
    ) throws(NativeChessModelError) -> [Int32] {
        var out: [Int32] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count { out.append(try reader.readInt32()) }
        return out
    }
}

struct KingBucketNNUEAccumulatorCore: Sendable, Equatable {
    var whiteAcc: [SIMD8<Int16>] = []
    var blackAcc: [SIMD8<Int16>] = []
    var whiteKingSquare: Int = 0
    var blackKingSquare: Int = 0
    var pieceCount: Int = 0

    mutating func reset(position: Chess, core: KingBucketNNUECore) {
        let info = core.scanKingsAndCount(position: position)
        whiteKingSquare = info.whiteKing
        blackKingSquare = info.blackKing
        pieceCount = info.pieceCount
        core.rebuildPerspective(position: position, kingSquare: whiteKingSquare, whitePerspective: true, into: &whiteAcc)
        core.rebuildPerspective(position: position, kingSquare: blackKingSquare, whitePerspective: false, into: &blackAcc)
    }

    mutating func applyDelta(before: Chess, move: ChessMove, core: KingBucketNNUECore) {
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
        if whiteKingMoved, let after {
            core.rebuildPerspective(position: after, kingSquare: whiteKingSquare, whitePerspective: true, into: &whiteAcc)
        } else {
            core.applyDeltaToPerspective(delta, kingSquare: whiteKingSquare, whitePerspective: true, acc: &whiteAcc)
        }
        if blackKingMoved, let after {
            core.rebuildPerspective(position: after, kingSquare: blackKingSquare, whitePerspective: false, into: &blackAcc)
        } else {
            core.applyDeltaToPerspective(delta, kingSquare: blackKingSquare, whitePerspective: false, acc: &blackAcc)
        }
    }

    func evaluateCentipawns(position: Chess, core: KingBucketNNUECore) -> Int32 {
        let bucket = core.outputBucket(pieceCount: pieceCount)
        return position.whiteToMove
            ? core.scoreAccumulators(stm: whiteAcc, nstm: blackAcc, bucket: bucket)
            : core.scoreAccumulators(stm: blackAcc, nstm: whiteAcc, bucket: bucket)
    }
}
