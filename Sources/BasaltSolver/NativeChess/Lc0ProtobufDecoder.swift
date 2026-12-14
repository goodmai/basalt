import BasaltEnvs
import Foundation
#if canImport(zlib)
import zlib
#endif

public enum Lc0WeightsEncoding: Int, Sendable, Equatable {
    case unknown = 0, linear16 = 1, float16 = 2, bfloat16 = 3
}

public enum Lc0Activation: Int, Sendable, Equatable {
    case defaultActivation = 0, mish = 1, relu = 2, none = 3, tanh = 4, sigmoid = 5, selu = 6, swish = 7, reluSquared = 8
}

public struct Lc0NetworkFormat: Sendable, Equatable {
    public let inputFormat: Int, outputFormat: Int, networkStructure: Int
    public let policyFormat: Int, valueFormat: Int, movesLeftFormat: Int
    public let defaultActivation: Lc0Activation, ffnActivation: Lc0Activation

    public init(networkStructure: Int = 2, policyFormat: Int = 2, valueFormat: Int = 2, defaultActivation: Lc0Activation = .relu, ffnActivation: Lc0Activation = .relu) {
        let vals = [1, 2, networkStructure, policyFormat, valueFormat, 0, defaultActivation.rawValue, 0, ffnActivation.rawValue]
        self.init(values: vals)
    }

    init(values: [Int]) {
        (inputFormat, outputFormat, networkStructure) = (values[0], values[1], values[2])
        (policyFormat, valueFormat, movesLeftFormat) = (values[3], values[4], values[5])
        defaultActivation = Lc0Activation(rawValue: values[6]) ?? .relu
        ffnActivation = Lc0Activation(rawValue: values[8]) ?? .relu
    }
}

public struct Lc0ConvBlockWeights: Sendable, Equatable {
    public let weights: [Float], biases: [Float], bnMeans: [Float], bnVariances: [Float], bnGammas: [Float], bnBetas: [Float]

    public init(
        weights: [Float] = [], biases: [Float] = [], bnMeans: [Float] = [],
        bnVariances: [Float] = [], bnGammas: [Float] = [], bnBetas: [Float] = []
    ) {
        self.weights = weights; self.biases = biases; self.bnMeans = bnMeans
        self.bnVariances = bnVariances; self.bnGammas = bnGammas; self.bnBetas = bnBetas
    }

    public func foldedConv2d(inChannels: Int, kernelSize: Int) throws(NativeChessModelError) -> (
        weightsNCHW: [Float], biases: [Float], outChannels: Int
    ) {
        let denom = max(1, inChannels * kernelSize * kernelSize)
        guard !weights.isEmpty, weights.count % denom == 0 else {
            throw .invalidTensor("Conv weights count \(weights.count) not divisible by \(denom)")
        }
        let outChannels = weights.count / denom
        var outWeights = weights
        var outBias = [Float](repeating: 0, count: outChannels)
        if !bnVariances.isEmpty {
            guard bnVariances.count == outChannels else { throw .invalidTensor("BN variance count \(bnVariances.count) != \(outChannels)") }
            for oc in 0 ..< outChannels {
                let gamma = oc < bnGammas.count ? bnGammas[oc] : 1.0
                let beta = oc < bnBetas.count ? bnBetas[oc] : (oc < biases.count ? biases[oc] : 0.0)
                let mean = oc < bnMeans.count ? bnMeans[oc] : 0.0
                let rawBias = (oc < biases.count && !bnBetas.isEmpty) ? biases[oc] : 0.0
                let invStd = gamma / Foundation.sqrt(max(0.0, bnVariances[oc]) + 1e-5)
                let base = oc * denom
                for idx in 0 ..< denom { outWeights[base + idx] *= invStd }
                outBias[oc] = beta - (mean - rawBias) * invStd
            }
        } else {
            for oc in 0 ..< outChannels where oc < biases.count { outBias[oc] = biases[oc] }
        }
        return (outWeights, outBias, outChannels)
    }
}

public struct Lc0SEUnitWeights: Sendable, Equatable {
    public let w1: [Float], b1: [Float], w2: [Float], b2: [Float]
}

public struct Lc0ResidualBlockWeights: Sendable, Equatable {
    public let conv1: Lc0ConvBlockWeights, conv2: Lc0ConvBlockWeights, se: Lc0SEUnitWeights?
}

public struct Lc0AttentionEncoderLayer: Sendable, Equatable {
    public let qW: [Float], qB: [Float], kW: [Float], kB: [Float]
    public let vW: [Float], vB: [Float], denseW: [Float], denseB: [Float]
    public let ln1Gamma: [Float], ln1Beta: [Float]
    public let ffn1W: [Float], ffn1B: [Float], ffn2W: [Float], ffn2B: [Float]
    public let ln2Gamma: [Float], ln2Beta: [Float]
    public let headCount: Int

    public init(mha: [[Float]], ffn: [[Float]], ln1: [[Float]], ln2: [[Float]], headCount: Int) {
        (qW, qB, kW, kB) = (mha[0], mha[1], mha[2], mha[3])
        (vW, vB, denseW, denseB) = (mha[4], mha[5], mha[6], mha[7])
        (ln1Gamma, ln1Beta, ln2Gamma, ln2Beta) = (ln1[0], ln1[1], ln2[0], ln2[1])
        (ffn1W, ffn1B, ffn2W, ffn2B, self.headCount) = (ffn[0], ffn[1], ffn[2], ffn[3], headCount)
    }

    func withHeadCount(_ count: Int) -> Lc0AttentionEncoderLayer {
        Lc0AttentionEncoderLayer(
            mha: [qW, qB, kW, kB, vW, vB, denseW, denseB], ffn: [ffn1W, ffn1B, ffn2W, ffn2B],
            ln1: [ln1Gamma, ln1Beta], ln2: [ln2Gamma, ln2Beta], headCount: count
        )
    }
}

public struct Lc0DecodedWeights: Sendable, Equatable {
    public let magic: UInt32, encoding: Lc0WeightsEncoding, format: Lc0NetworkFormat
    public let inputChannels: Int, residualChannels: Int, policyChannels: Int, valueChannels: Int
    public let ip1Hidden: Int, valueOut: Int
    public let input: Lc0ConvBlockWeights?, residual: [Lc0ResidualBlockWeights]
    public let policy1: Lc0ConvBlockWeights?, policy: Lc0ConvBlockWeights?
    public let ipPolW: [Float], ipPolB: [Float]
    public let ipPolQW: [Float], ipPolQB: [Float], ipPolKW: [Float], ipPolKB: [Float], ipPolPromW: [Float]
    public let value: Lc0ConvBlockWeights?, ipValW: [Float], ipValB: [Float]
    public let ip1ValW: [Float], ip1ValB: [Float], ip2ValW: [Float], ip2ValB: [Float]
    public let ipEmbW: [Float], ipEmbB: [Float]
    public let encoder: [Lc0AttentionEncoderLayer], polEncoder: [Lc0AttentionEncoderLayer]

    public var isAttentionNet: Bool { !encoder.isEmpty || !ipEmbW.isEmpty }
    public var isWDL: Bool { valueOut == 3 }
}

public enum Lc0ProtobufDecoder {
    public static let expectedMagic: UInt32 = 0x1c0
    public static let maxDecompressedBytes = 512 * 1024 * 1024

    public static func decode(from url: URL) throws(NativeChessModelError) -> Lc0DecodedWeights {
        guard FileManager.default.fileExists(atPath: url.path) else { throw .fileNotFound(url.path) }
        let raw: Data
        do { raw = try Data(contentsOf: url, options: .mappedIfSafe) }
        catch { throw .fileNotFound("\(url.path): \(error.localizedDescription)") }
        return try decode(data: raw)
    }

    public static func decode(data: Data) throws(NativeChessModelError) -> Lc0DecodedWeights {
        try parseNet(from: try gunzipIfNeeded(data))
    }

    public static func gunzipIfNeeded(_ data: Data) throws(NativeChessModelError) -> Data {
        guard data.count >= 2, data[data.startIndex] == 0x1f, data[data.index(after: data.startIndex)] == 0x8b else { return data }
        guard data.count >= 10, data[data.index(data.startIndex, offsetBy: 2)] == 0x08 else { throw .decompressionFailed("Invalid gzip header") }
        #if canImport(zlib)
        guard data.count <= Int(UInt32.max) else { throw .decompressionFailed("Input gzip stream exceeds 4 GiB") }
        return try inflateGzip(data)
        #else
        throw .decompressionFailed("zlib unavailable on this platform")
        #endif
    }
}

extension Lc0ProtobufDecoder {
    #if canImport(zlib)
    private static func inflateGzip(_ data: Data) throws(NativeChessModelError) -> Data {
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws(NativeChessModelError) -> Data in
            guard let base = raw.baseAddress else { throw .decompressionFailed("Empty gzip buffer") }
            var stream = z_stream()
            stream.next_in = UnsafeMutablePointer<Bytef>(mutating: base.assumingMemoryBound(to: Bytef.self))
            stream.avail_in = UInt32(data.count)
            let initCode = inflateInit2_(&stream, 16 + MAX_WBITS, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size))
            guard initCode == Z_OK else { throw .decompressionFailed("inflateInit2_ failed with code \(initCode)") }
            defer { inflateEnd(&stream) }
            var output = Data(), chunk = [UInt8](repeating: 0, count: 256 * 1024)
            while true {
                let status = chunk.withUnsafeMutableBytes { outRaw -> Int32 in
                    stream.next_out = outRaw.baseAddress!.assumingMemoryBound(to: Bytef.self)
                    stream.avail_out = UInt32(outRaw.count)
                    return inflate(&stream, Z_NO_FLUSH)
                }
                let produced = chunk.count - Int(stream.avail_out)
                if produced > 0 {
                    guard output.count + produced <= maxDecompressedBytes else {
                        throw .decompressionFailed("Decompressed payload exceeds \(maxDecompressedBytes) bytes")
                    }
                    output.append(contentsOf: chunk[0 ..< produced])
                }
                if status == Z_STREAM_END {
                    if stream.avail_in == 0 { break }
                    guard inflateReset(&stream) == Z_OK else { throw .decompressionFailed("inflateReset failed") }
                } else if status != Z_OK {
                    throw .decompressionFailed("zlib inflate failed with status \(status)")
                }
            }
            return output
        }
    }
    #endif
}

private struct ProtoCursor {
    let bytes: [UInt8]
    var offset = 0

    init(_ data: Data) { self.bytes = Array(data) }
    init(_ bytes: [UInt8]) { self.bytes = bytes }

    mutating func readVarint() throws(NativeChessModelError) -> UInt64 {
        var result: UInt64 = 0, shift: UInt64 = 0
        while offset < bytes.count {
            let byte = bytes[offset]; offset += 1
            result |= UInt64(byte & 0x7f) << shift
            if (byte & 0x80) == 0 { return result }
            shift += 7
            if shift >= 64 { throw .invalidHeader("Protobuf varint overflow") }
        }
        throw .truncatedPayload("Unexpected EOF while reading varint")
    }

    mutating func readTag() throws(NativeChessModelError) -> (field: Int, wireType: Int)? {
        guard offset < bytes.count else { return nil }
        let tag = try readVarint()
        let field = Int(tag >> 3)
        guard field > 0 else { throw .invalidHeader("Invalid protobuf field 0") }
        return (field, Int(tag & 0x07))
    }

    mutating func readFixed32() throws(NativeChessModelError) -> UInt32 {
        guard offset + 4 <= bytes.count else { throw .truncatedPayload("Unexpected EOF reading fixed32") }
        let val = UInt32(bytes[offset]) | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16) | (UInt32(bytes[offset + 3]) << 24)
        offset += 4; return val
    }

    mutating func readLengthSlice() throws(NativeChessModelError) -> [UInt8] {
        let len64 = try readVarint()
        guard len64 <= UInt64(bytes.count - offset) else { throw .truncatedPayload("Length-delimited field exceeds remaining bytes") }
        let len = Int(len64), slice = Array(bytes[offset ..< (offset + len)])
        offset += len; return slice
    }

    mutating func skipField(wireType: Int) throws(NativeChessModelError) {
        switch wireType {
        case 0: _ = try readVarint()
        case 1: guard offset + 8 <= bytes.count else { throw .truncatedPayload("Truncated fixed64") }; offset += 8
        case 2: _ = try readLengthSlice()
        case 5: _ = try readFixed32()
        default: throw .invalidHeader("Unsupported protobuf wire type \(wireType)")
        }
    }
}

private struct DecodedWeightsAccumulator {
    var input: Lc0ConvBlockWeights?, residual: [Lc0ResidualBlockWeights] = []
    var policy1: Lc0ConvBlockWeights?, policy: Lc0ConvBlockWeights?
    var ipPolW: [Float] = [], ipPolB: [Float] = []
    var ipPolQW: [Float] = [], ipPolQB: [Float] = [], ipPolKW: [Float] = [], ipPolKB: [Float] = [], ipPolPromW: [Float] = []
    var value: Lc0ConvBlockWeights?, ipValW: [Float] = [], ipValB: [Float] = []
    var ip1ValW: [Float] = [], ip1ValB: [Float] = [], ip2ValW: [Float] = [], ip2ValB: [Float] = []
    var ipEmbW: [Float] = [], ipEmbB: [Float] = []
    var encoder: [Lc0AttentionEncoderLayer] = [], polEncoder: [Lc0AttentionEncoderLayer] = [], headCount = 0
}

extension Lc0ProtobufDecoder {
    private static func parseNet(from data: Data) throws(NativeChessModelError) -> Lc0DecodedWeights {
        var cursor = ProtoCursor(data), magic: UInt32 = 0, encoding = Lc0WeightsEncoding.linear16
        var format = Lc0NetworkFormat(), weightsSlice: [UInt8]?
        while let (field, wireType) = try cursor.readTag() {
            if field == 1 && (wireType == 5 || wireType == 0) {
                magic = wireType == 5 ? try cursor.readFixed32() : UInt32(truncatingIfNeeded: try cursor.readVarint())
            } else if field == 4 && wireType == 2 {
                (encoding, format) = try parseFormat(cursor.readLengthSlice())
            } else if field == 10 && wireType == 2 { weightsSlice = try cursor.readLengthSlice() }
            else { try cursor.skipField(wireType: wireType) }
        }
        guard magic == expectedMagic else { throw .invalidHeader("Invalid Lc0 magic 0x\(String(magic, radix: 16))") }
        guard let weightsBytes = weightsSlice else { throw .truncatedPayload("Missing weights field in Lc0 protobuf") }
        return try buildDecodedWeights(magic: magic, encoding: encoding, format: format, acc: try parseWeights(weightsBytes, encoding: encoding))
    }

    private static func parseFormat(_ bytes: [UInt8]) throws(NativeChessModelError) -> (Lc0WeightsEncoding, Lc0NetworkFormat) {
        var cursor = ProtoCursor(bytes), encoding = Lc0WeightsEncoding.linear16, netFormat = Lc0NetworkFormat()
        while let (field, wireType) = try cursor.readTag() {
            if field == 1 && wireType == 0 {
                let raw = Int(try cursor.readVarint())
                encoding = raw == 0 ? .linear16 : (Lc0WeightsEncoding(rawValue: raw) ?? .linear16)
            } else if field == 2 && wireType == 2 { netFormat = try parseNetworkFormat(cursor.readLengthSlice()) }
            else { try cursor.skipField(wireType: wireType) }
        }
        return (encoding, netFormat)
    }

    private static func parseNetworkFormat(_ bytes: [UInt8]) throws(NativeChessModelError) -> Lc0NetworkFormat {
        var cursor = ProtoCursor(bytes)
        var vals = [1, 2, 2, 2, 2, 0, Lc0Activation.relu.rawValue, 0, Lc0Activation.relu.rawValue]
        while let (field, wireType) = try cursor.readTag() {
            if wireType == 0, (1 ... 9).contains(field) { vals[field - 1] = Int(try cursor.readVarint()) }
            else { try cursor.skipField(wireType: wireType) }
        }
        return Lc0NetworkFormat(values: vals)
    }
}

extension Lc0ProtobufDecoder {
    private static func parseWeights(_ bytes: [UInt8], encoding: Lc0WeightsEncoding) throws(NativeChessModelError) -> DecodedWeightsAccumulator {
        var cursor = ProtoCursor(bytes), acc = DecodedWeightsAccumulator()
        while let (field, wireType) = try cursor.readTag() {
            if wireType == 0 {
                let val = Int(try cursor.readVarint())
                if field == 34 { acc.headCount = val }
            } else if wireType == 2 {
                let slice = try cursor.readLengthSlice()
                if field <= 11 { try assignCoreField(field: field, slice: slice, encoding: encoding, acc: &acc) }
                else { try assignAttentionField(field: field, slice: slice, encoding: encoding, acc: &acc) }
            } else {
                try cursor.skipField(wireType: wireType)
            }
        }
        if acc.headCount > 0 { acc.encoder = acc.encoder.map { $0.withHeadCount(acc.headCount) } }
        return acc
    }

    private static func assignCoreField(
        field: Int, slice: [UInt8], encoding: Lc0WeightsEncoding, acc: inout DecodedWeightsAccumulator
    ) throws(NativeChessModelError) {
        let layerMap: [Int: WritableKeyPath<DecodedWeightsAccumulator, [Float]>] = [
            4: \.ipPolW, 5: \.ipPolB, 7: \.ip1ValW, 8: \.ip1ValB, 9: \.ip2ValW, 10: \.ip2ValB,
        ]
        if let kp = layerMap[field] { acc[keyPath: kp] = try parseLayer(slice, encoding: encoding) }
        else if field == 1 { acc.input = try parseConvBlock(slice, encoding: encoding) }
        else if field == 2 { acc.residual.append(try parseResidual(slice, encoding: encoding)) }
        else if field == 3 { acc.policy = try parseConvBlock(slice, encoding: encoding) }
        else if field == 6 { acc.value = try parseConvBlock(slice, encoding: encoding) }
        else if field == 11 { acc.policy1 = try parseConvBlock(slice, encoding: encoding) }
    }

    private static func assignAttentionField(
        field: Int, slice: [UInt8], encoding: Lc0WeightsEncoding, acc: inout DecodedWeightsAccumulator
    ) throws(NativeChessModelError) {
        let layerMap: [Int: WritableKeyPath<DecodedWeightsAccumulator, [Float]>] = [
            14: \.ipEmbW, 15: \.ipEmbB, 20: \.ipPolQW, 21: \.ipPolQB, 22: \.ipPolKW,
            23: \.ipPolKB, 24: \.ipPolPromW, 25: \.ipEmbW, 26: \.ipEmbB, 38: \.ipValW, 39: \.ipValB,
        ]
        if let kp = layerMap[field] {
            acc[keyPath: kp] = try parseLayer(slice, encoding: encoding)
        } else if field == 27 || ((field == 13 || field == 16) && looksLikeEncoderLayer(slice)) {
            acc.encoder.append(try parseEncoderLayer(slice, encoding: encoding, defaultHeadCount: acc.headCount))
        } else if field == 19 {
            acc.polEncoder.append(try parseEncoderLayer(slice, encoding: encoding, defaultHeadCount: acc.headCount))
        } else if field == 17, acc.ipPolQW.isEmpty { acc.ipPolQW = try parseLayer(slice, encoding: encoding) }
        else if field == 18, acc.ipPolKW.isEmpty { acc.ipPolKW = try parseLayer(slice, encoding: encoding) }
    }

    private static func looksLikeEncoderLayer(_ bytes: [UInt8]) -> Bool {
        var outer = ProtoCursor(bytes)
        guard let (f1, w1) = try? outer.readTag(), f1 == 1, w1 == 2, let inner = try? outer.readLengthSlice() else { return false }
        var innerCursor = ProtoCursor(inner)
        guard let (f2, w2) = try? innerCursor.readTag() else { return false }
        return !((f2 == 1 || f2 == 2) && w2 == 5)
    }
}

extension Lc0ProtobufDecoder {
    private static func parseLayer(_ bytes: [UInt8], encoding: Lc0WeightsEncoding) throws(NativeChessModelError) -> [Float] {
        var cursor = ProtoCursor(bytes), minVal: Float = 0, maxVal: Float = 0, params: [UInt8] = []
        while let (field, wireType) = try cursor.readTag() {
            if field == 1 && wireType == 5 { minVal = Float(bitPattern: try cursor.readFixed32()) }
            else if field == 2 && wireType == 5 { maxVal = Float(bitPattern: try cursor.readFixed32()) }
            else if field == 3 && wireType == 2 { params = try cursor.readLengthSlice() }
            else { try cursor.skipField(wireType: wireType) }
        }
        guard params.count % 2 == 0 else { throw .invalidTensor("Layer params byte count \(params.count) is odd") }
        let count = params.count / 2, scale = (Double(maxVal) - Double(minVal)) / 65535.0
        var out = [Float](repeating: 0, count: count)
        for idx in 0 ..< count {
            let u16 = UInt16(params[idx * 2]) | (UInt16(params[idx * 2 + 1]) << 8)
            switch encoding {
            case .unknown, .linear16: out[idx] = Float(Double(minVal) + scale * Double(u16))
            case .float16: out[idx] = Float(Float16(bitPattern: u16))
            case .bfloat16: out[idx] = Float(bitPattern: UInt32(u16) << 16)
            }
        }
        return out
    }

    private static func parseConvBlock(_ bytes: [UInt8], encoding: Lc0WeightsEncoding) throws(NativeChessModelError) -> Lc0ConvBlockWeights {
        let l = try parseLayerList(bytes, count: 6, encoding: encoding)
        return Lc0ConvBlockWeights(weights: l[0], biases: l[1], bnMeans: l[2], bnVariances: l[3], bnGammas: l[4], bnBetas: l[5])
    }

    private static func parseResidual(_ bytes: [UInt8], encoding: Lc0WeightsEncoding) throws(NativeChessModelError) -> Lc0ResidualBlockWeights {
        var cursor = ProtoCursor(bytes), conv1 = Lc0ConvBlockWeights(), conv2 = Lc0ConvBlockWeights(), se: Lc0SEUnitWeights?
        while let (field, wireType) = try cursor.readTag() {
            guard wireType == 2 else { try cursor.skipField(wireType: wireType); continue }
            let slice = try cursor.readLengthSlice()
            if field == 1 { conv1 = try parseConvBlock(slice, encoding: encoding) }
            else if field == 2 { conv2 = try parseConvBlock(slice, encoding: encoding) }
            else if field == 3 {
                let s = try parseLayerList(slice, count: 4, encoding: encoding)
                se = Lc0SEUnitWeights(w1: s[0], b1: s[1], w2: s[2], b2: s[3])
            }
        }
        return Lc0ResidualBlockWeights(conv1: conv1, conv2: conv2, se: se)
    }

    private static func parseEncoderLayer(
        _ bytes: [UInt8], encoding: Lc0WeightsEncoding, defaultHeadCount: Int
    ) throws(NativeChessModelError) -> Lc0AttentionEncoderLayer {
        var cursor = ProtoCursor(bytes), mha = Array(repeating: [Float](), count: 8), ffn = Array(repeating: [Float](), count: 4)
        var ln1G: [Float] = [], ln1B: [Float] = [], ln2G: [Float] = [], ln2B: [Float] = [], heads = defaultHeadCount
        while let (field, wireType) = try cursor.readTag() {
            if field == 7 && wireType == 0 { heads = Int(try cursor.readVarint()); continue }
            guard wireType == 2 else { try cursor.skipField(wireType: wireType); continue }
            let slice = try cursor.readLengthSlice()
            switch field {
            case 1: mha = try parseLayerList(slice, count: 8, encoding: encoding)
            case 2: ln1G = try parseLayer(slice, encoding: encoding)
            case 3: ln1B = try parseLayer(slice, encoding: encoding)
            case 4: ffn = try parseLayerList(slice, count: 4, encoding: encoding)
            case 5: ln2G = try parseLayer(slice, encoding: encoding)
            case 6: ln2B = try parseLayer(slice, encoding: encoding)
            default: break
            }
        }
        let dModel = ln1G.isEmpty ? Int(Foundation.sqrt(Double(max(1, mha[0].count)))) : ln1G.count
        let resolved = heads > 0 ? heads : (dModel % 32 == 0 ? max(1, dModel / 32) : 1)
        return Lc0AttentionEncoderLayer(mha: mha, ffn: ffn, ln1: [ln1G, ln1B], ln2: [ln2G, ln2B], headCount: resolved)
    }

    private static func parseLayerList(_ bytes: [UInt8], count: Int, encoding: Lc0WeightsEncoding) throws(NativeChessModelError) -> [[Float]] {
        var cursor = ProtoCursor(bytes), out = Array(repeating: [Float](), count: count)
        while let (field, wireType) = try cursor.readTag() {
            guard wireType == 2, (1 ... count).contains(field) else { try cursor.skipField(wireType: wireType); continue }
            out[field - 1] = try parseLayer(cursor.readLengthSlice(), encoding: encoding)
        }
        return out
    }
}

extension Lc0ProtobufDecoder {
    private static func buildDecodedWeights(
        magic: UInt32, encoding: Lc0WeightsEncoding, format: Lc0NetworkFormat, acc: DecodedWeightsAccumulator
    ) throws(NativeChessModelError) -> Lc0DecodedWeights {
        let inputChannels = 112
        let resChannels = try inferResidualChannels(acc: acc, inputChannels: inputChannels)
        let polChannels = inferPolicyChannels(acc: acc, resChannels: resChannels)
        let valChannels = acc.value.map { $0.weights.count / resChannels } ?? acc.ipValB.count
        let ip1Hidden = !acc.ip1ValB.isEmpty ? acc.ip1ValB.count : (!acc.ip2ValB.isEmpty ? acc.ip2ValW.count / acc.ip2ValB.count : 0)
        let valueOut = !acc.ip2ValB.isEmpty ? acc.ip2ValB.count : (ip1Hidden > 0 ? acc.ip2ValW.count / ip1Hidden : 0)
        return Lc0DecodedWeights(
            magic: magic, encoding: encoding, format: format, inputChannels: inputChannels, residualChannels: resChannels,
            policyChannels: polChannels, valueChannels: valChannels, ip1Hidden: ip1Hidden, valueOut: valueOut,
            input: acc.input, residual: acc.residual, policy1: acc.policy1, policy: acc.policy,
            ipPolW: acc.ipPolW, ipPolB: acc.ipPolB, ipPolQW: acc.ipPolQW, ipPolQB: acc.ipPolQB,
            ipPolKW: acc.ipPolKW, ipPolKB: acc.ipPolKB, ipPolPromW: acc.ipPolPromW, value: acc.value,
            ipValW: acc.ipValW, ipValB: acc.ipValB, ip1ValW: acc.ip1ValW, ip1ValB: acc.ip1ValB,
            ip2ValW: acc.ip2ValW, ip2ValB: acc.ip2ValB, ipEmbW: acc.ipEmbW, ipEmbB: acc.ipEmbB,
            encoder: acc.encoder, polEncoder: acc.polEncoder
        )
    }

    private static func inferResidualChannels(acc: DecodedWeightsAccumulator, inputChannels: Int) throws(NativeChessModelError) -> Int {
        if let inp = acc.input, !inp.weights.isEmpty, inp.weights.count % (inputChannels * 9) == 0 { return inp.weights.count / (inputChannels * 9) }
        if !acc.ipEmbW.isEmpty, acc.ipEmbW.count % inputChannels == 0 { return acc.ipEmbW.count / inputChannels }
        if let firstLn = acc.encoder.first?.ln1Gamma, !firstLn.isEmpty { return firstLn.count }
        throw .invalidTensor("Cannot infer residual/embedding channels from decoded Lc0 weights")
    }

    private static func inferPolicyChannels(acc: DecodedWeightsAccumulator, resChannels: Int) -> Int {
        guard let pol = acc.policy, !pol.weights.isEmpty else { return acc.ipPolQB.count }
        let isConv3x3 = acc.policy1 != nil || (acc.ipPolW.isEmpty && pol.weights.count % (resChannels * 9) == 0)
        return pol.weights.count / (isConv3x3 ? resChannels * 9 : resChannels)
    }

    public static func encodeSyntheticResidualTestNet(
        channels: Int = 4, blocks: Int = 1, policyChannels: Int = 80,
        valueChannels: Int = 4, valueOut: Int = 3, seed: UInt64 = 42
    ) -> Data {
        var rng = SplitMix64(seed: seed), w = Data()
        let ip1Hidden = max(4, valueChannels * 2)
        appendField(1, bytes: encodeConvBlock(count: channels * 112 * 9, outC: channels, rng: &rng), to: &w)
        for _ in 0 ..< blocks {
            var res = Data()
            appendField(1, bytes: encodeConvBlock(count: channels * channels * 9, outC: channels, rng: &rng), to: &res)
            appendField(2, bytes: encodeConvBlock(count: channels * channels * 9, outC: channels, rng: &rng), to: &res)
            appendField(3, bytes: encodeSE(channels: channels, seK: max(2, channels / 2), rng: &rng), to: &res)
            appendField(2, bytes: res, to: &w)
        }
        appendField(11, bytes: encodeConvBlock(count: channels * channels * 9, outC: channels, rng: &rng), to: &w)
        appendField(3, bytes: encodeConvBlock(count: policyChannels * channels * 9, outC: policyChannels, rng: &rng), to: &w)
        appendField(6, bytes: encodeConvBlock(count: valueChannels * channels, outC: valueChannels, rng: &rng), to: &w)
        appendValueHeadLayers(valueChannels: valueChannels, ip1Hidden: ip1Hidden, valueOut: valueOut, rng: &rng, to: &w)
        return wrapNet(weights: w, networkStructure: 2)
    }

    public static func encodeSyntheticAttentionTestNet(
        dModel: Int = 8, heads: Int = 2, layers: Int = 1,
        valueChannels: Int = 4, valueOut: Int = 3, seed: UInt64 = 99
    ) -> Data {
        var rng = SplitMix64(seed: seed), w = Data()
        let ip1Hidden = max(4, valueChannels * 2)
        for _ in 0 ..< layers { appendField(27, bytes: encodeEncoderLayer(dModel: dModel, ffnDim: dModel * 2, rng: &rng), to: &w) }
        appendVarintField(34, value: UInt64(heads), to: &w)
        let specs: [(Int, Int)] = [
            (25, dModel * 112), (26, dModel), (20, dModel * dModel), (21, dModel),
            (22, dModel * dModel), (23, dModel), (24, 4 * dModel), (38, valueChannels * dModel), (39, valueChannels),
        ]
        for (f, n) in specs { appendField(f, bytes: encodeLayer(rng.floats(count: n)), to: &w) }
        appendValueHeadLayers(valueChannels: valueChannels, ip1Hidden: ip1Hidden, valueOut: valueOut, rng: &rng, to: &w)
        return wrapNet(weights: w, networkStructure: 5)
    }
}

extension Lc0ProtobufDecoder {
    private static func appendValueHeadLayers(
        valueChannels: Int, ip1Hidden: Int, valueOut: Int, rng: inout SplitMix64, to w: inout Data
    ) {
        for (f, n) in [(7, ip1Hidden * valueChannels * 64), (8, ip1Hidden), (9, valueOut * ip1Hidden), (10, valueOut)] {
            appendField(f, bytes: encodeLayer(rng.floats(count: n)), to: &w)
        }
    }

    private static func wrapNet(weights: Data, networkStructure: UInt64) -> Data {
        var netFormat = Data(), format = Data(), root = Data()
        for (f, v) in [(1, UInt64(1)), (2, 2), (3, networkStructure), (4, 2), (5, 2), (7, 2)] {
            appendVarintField(f, value: v, to: &netFormat)
        }
        appendVarintField(1, value: 1, to: &format); appendField(2, bytes: netFormat, to: &format)
        appendFixed32Field(1, value: expectedMagic, to: &root); appendField(4, bytes: format, to: &root)
        appendField(10, bytes: weights, to: &root)
        return root
    }

    private static func encodeConvBlock(count: Int, outC: Int, rng: inout SplitMix64) -> Data {
        var out = Data()
        let ones = [Float](repeating: 1.0, count: outC)
        for (f, arr) in [(1, rng.floats(count: count)), (3, rng.floats(count: outC)), (4, ones), (5, ones), (6, rng.floats(count: outC))] {
            appendField(f, bytes: encodeLayer(arr), to: &out)
        }
        return out
    }

    private static func encodeSE(channels: Int, seK: Int, rng: inout SplitMix64) -> Data {
        var out = Data()
        for (f, n) in [(1, seK * channels), (2, seK), (3, 2 * channels * seK), (4, 2 * channels)] {
            appendField(f, bytes: encodeLayer(rng.floats(count: n)), to: &out)
        }
        return out
    }

    private static func encodeEncoderLayer(dModel: Int, ffnDim: Int, rng: inout SplitMix64) -> Data {
        var mha = Data(), ffn = Data(), enc = Data()
        for idx in [1, 3, 5, 7] {
            appendField(idx, bytes: encodeLayer(rng.floats(count: dModel * dModel)), to: &mha)
            appendField(idx + 1, bytes: encodeLayer(rng.floats(count: dModel)), to: &mha)
        }
        for (f, n) in [(1, ffnDim * dModel), (2, ffnDim), (3, dModel * ffnDim), (4, dModel)] {
            appendField(f, bytes: encodeLayer(rng.floats(count: n)), to: &ffn)
        }
        let ones = encodeLayer([Float](repeating: 1.0, count: dModel))
        for (f, b) in [(1, mha), (2, ones), (3, encodeLayer(rng.floats(count: dModel))), (4, ffn), (5, ones), (6, encodeLayer(rng.floats(count: dModel)))] {
            appendField(f, bytes: b, to: &enc)
        }
        return enc
    }

    private static func encodeLayer(_ values: [Float]) -> Data {
        let minVal = values.min() ?? 0, maxVal = values.max() ?? 0, span = Double(maxVal) - Double(minVal)
        var raw = Data(capacity: values.count * 2), out = Data()
        for v in values {
            let norm = span > 0 ? (Double(v) - Double(minVal)) / span : 0.0
            let q = UInt16(max(0, min(65535, Int((norm * 65535.0).rounded()))))
            raw.append(UInt8(q & 0xff)); raw.append(UInt8(q >> 8))
        }
        appendFixed32Field(1, value: minVal.bitPattern, to: &out)
        appendFixed32Field(2, value: maxVal.bitPattern, to: &out)
        appendField(3, bytes: raw, to: &out)
        return out
    }

    private static func appendVarint(_ value: UInt64, to data: inout Data) {
        var v = value
        while v >= 0x80 { data.append(UInt8((v & 0x7f) | 0x80)); v >>= 7 }
        data.append(UInt8(v))
    }

    private static func appendVarintField(_ field: Int, value: UInt64, to data: inout Data) {
        appendVarint(UInt64(field << 3), to: &data); appendVarint(value, to: &data)
    }

    private static func appendFixed32Field(_ field: Int, value: UInt32, to data: inout Data) {
        appendVarint(UInt64((field << 3) | 5), to: &data)
        var le = value.littleEndian; withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendField(_ field: Int, bytes: Data, to data: inout Data) {
        appendVarint(UInt64((field << 3) | 2), to: &data); appendVarint(UInt64(bytes.count), to: &data); data.append(bytes)
    }
}

private struct SplitMix64 {
    private var state: UInt64
    init(seed: UInt64) { self.state = seed }

    mutating func floats(count: Int) -> [Float] {
        (0 ..< count).map { _ in
            state &+= 0x9e3779b97f4a7c15
            var z = (state ^ (state >> 30)) &* 0xbf58476d1ce4e5b9
            z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
            return Float(Int32(bitPattern: UInt32(truncatingIfNeeded: (z ^ (z >> 31)) >> 40)) % 1000) * 0.0005
        }
    }
}
