import Foundation

public enum StockfishNNUEReader: Sendable {
    public static let compressedLEB128Magic = "COMPRESSED_LEB128"
    static let basaltArchTag = "BSFA"

    public static func load(
        from url: URL,
        architecture: StockfishNNUEArchitecture? = nil
    ) throws(NativeChessModelError) -> StockfishNNUEWeights {
        let data = try NativeChessFormatDetector.readFileData(at: url)
        return try load(fromData: data, architecture: architecture)
    }

    public static func load(
        fromData data: Data,
        architecture: StockfishNNUEArchitecture? = nil
    ) throws(NativeChessModelError) -> StockfishNNUEWeights {
        var reader = NativeChessBinaryReader(data: data)
        let rawVersion = try reader.readUInt32()
        guard let version = StockfishNNUEVersion(rawValue: rawVersion) else {
            if (rawVersion & 0xFFFF_FF00) == 0x7AF3_2F00 {
                throw .unsupportedVersion("Unsupported Stockfish NNUE version 0x\(String(rawVersion, radix: 16))")
            }
            throw .invalidHeader("Invalid Stockfish NNUE magic 0x\(String(rawVersion, radix: 16))")
        }
        let actualHash = try reader.readUInt32()
        let descCount = Int(try reader.readUInt32())
        guard descCount >= 0, descCount <= 65_536 else {
            throw .invalidHeader("Invalid Stockfish description length \(descCount)")
        }
        let description = try reader.readASCII(count: descCount)
        let header = try parseArchitectureBlock(
            reader: &reader, version: version, actualHash: actualHash,
            description: description, override: architecture
        )
        let primary = try readTransformerAndStacks(
            reader: &reader, dimensions: header.arch.dimensions, isBasaltTagged: header.isBasaltTagged
        )
        let smallNet: StockfishNNUETransformerAndStacks?
        if let smallDims = header.smallDims {
            smallNet = try readTransformerAndStacks(
                reader: &reader, dimensions: smallDims, isBasaltTagged: header.isBasaltTagged
            )
        } else {
            smallNet = nil
        }
        return try StockfishNNUEWeights(architecture: header.arch, primary: primary, smallNet: smallNet)
    }
}

private struct ParsedSFHeader {
    let arch: StockfishNNUEArchitecture
    let smallDims: StockfishNNUEDimensions?
    let isBasaltTagged: Bool
}

extension StockfishNNUEReader {
    private static func parseArchitectureBlock(
        reader: inout NativeChessBinaryReader,
        version: StockfishNNUEVersion,
        actualHash: UInt32,
        description: String,
        override: StockfishNNUEArchitecture?
    ) throws(NativeChessModelError) -> ParsedSFHeader {
        if reader.remainingCount >= 4 {
            let start = reader.data.startIndex + reader.offset
            let tag = String(decoding: reader.data[start ..< (start + 4)], as: UTF8.self)
            if tag == basaltArchTag {
                return try parseBasaltArchBlock(
                    reader: &reader, version: version, actualHash: actualHash, description: description
                )
            }
        }
        guard let arch = override else {
            throw .invalidArchitectureHash(expected: 0, actual: actualHash)
        }
        guard actualHash == arch.architectureHash else {
            throw .invalidArchitectureHash(expected: arch.architectureHash, actual: actualHash)
        }
        return ParsedSFHeader(arch: arch, smallDims: nil, isBasaltTagged: false)
    }

    private static func parseBasaltArchBlock(
        reader: inout NativeChessBinaryReader,
        version: StockfishNNUEVersion,
        actualHash: UInt32,
        description: String
    ) throws(NativeChessModelError) -> ParsedSFHeader {
        _ = try reader.readASCII(count: 4)
        let dims = try readDimensions(reader: &reader)
        let hasThreshold = try reader.readUInt8() != 0
        let threshold = hasThreshold ? try reader.readInt32() : nil
        let hasSmall = try reader.readUInt8() != 0
        let smallDims = hasSmall ? try readDimensions(reader: &reader) : nil
        let expectedHash = StockfishNNUEArchitecture.computeHash(
            version: version, dimensions: dims, smallNetThreshold: threshold
        )
        guard actualHash == expectedHash else {
            throw .invalidArchitectureHash(expected: expectedHash, actual: actualHash)
        }
        let arch = StockfishNNUEArchitecture(
            version: version, description: description, dimensions: dims,
            smallNetThreshold: threshold, architectureHash: actualHash
        )
        return ParsedSFHeader(arch: arch, smallDims: smallDims, isBasaltTagged: true)
    }

    private static func readDimensions(
        reader: inout NativeChessBinaryReader
    ) throws(NativeChessModelError) -> StockfishNNUEDimensions {
        let ftDim = Int(try reader.readUInt32())
        let l2Dim = Int(try reader.readUInt32())
        let l3Dim = Int(try reader.readUInt32())
        let psqtBuckets = Int(try reader.readUInt32())
        let layerStacks = Int(try reader.readUInt32())
        guard ftDim >= 16, ftDim <= 8192, ftDim % 16 == 0,
              l2Dim >= 1, l2Dim <= 512,
              l3Dim >= 1, l3Dim <= 512,
              psqtBuckets >= 1, psqtBuckets <= 16,
              layerStacks >= 1, layerStacks <= 16 else {
            throw .invalidHeader("Out-of-bounds Stockfish architecture dimensions")
        }
        return StockfishNNUEDimensions(
            ftDim: ftDim, l2Dim: l2Dim, l3Dim: l3Dim,
            psqtBuckets: psqtBuckets, layerStacks: layerStacks
        )
    }
}

extension StockfishNNUEReader {
    private static func readTransformerAndStacks(
        reader: inout NativeChessBinaryReader,
        dimensions: StockfishNNUEDimensions,
        isBasaltTagged: Bool
    ) throws(NativeChessModelError) -> StockfishNNUETransformerAndStacks {
        _ = try reader.readUInt32()
        let ftDim = dimensions.ftDim
        let psqtBuckets = dimensions.psqtBuckets
        let featureCount = StockfishNNUEWeights.halfKAFeatureCount
        let ftBiases = try readCompressedInt16(reader: &reader, count: ftDim)
        let ftWeights = try readCompressedInt16(reader: &reader, count: featureCount * ftDim)
        let ftPsqtWeights = try readCompressedInt32(reader: &reader, count: featureCount * psqtBuckets)
        var stacks: [StockfishNNUELayerStack] = []
        stacks.reserveCapacity(dimensions.layerStacks)
        for _ in 0 ..< dimensions.layerStacks {
            stacks.append(try readLayerStack(reader: &reader, dimensions: dimensions, isBasaltTagged: isBasaltTagged))
        }
        return try StockfishNNUETransformerAndStacks(
            ftDim: ftDim, psqtBuckets: psqtBuckets, ftBiases: ftBiases,
            ftWeights: ftWeights, ftPsqtWeights: ftPsqtWeights, stacks: stacks
        )
    }

    private static func readLayerStack(
        reader: inout NativeChessBinaryReader,
        dimensions: StockfishNNUEDimensions,
        isBasaltTagged: Bool
    ) throws(NativeChessModelError) -> StockfishNNUELayerStack {
        _ = try reader.readUInt32()
        let fc0Out: Int
        let fc1Stride: Int
        if isBasaltTagged {
            let hasSkip = try reader.readUInt8() != 0
            fc0Out = hasSkip ? (dimensions.l2Dim + 1) : dimensions.l2Dim
            fc1Stride = Int(try reader.readUInt16())
            guard fc1Stride >= dimensions.l2Dim, fc1Stride <= 512 else {
                throw .invalidTensor("Invalid fc1Stride \(fc1Stride)")
            }
        } else {
            fc0Out = dimensions.l2Dim + 1
            fc1Stride = ((dimensions.l2Dim + 15) / 16) * 16
        }
        let fc0Biases = try readRawInt32(reader: &reader, count: fc0Out)
        let fc0Weights = try readRawInt8(reader: &reader, count: fc0Out * dimensions.ftDim)
        let fc1Biases = try readRawInt32(reader: &reader, count: dimensions.l3Dim)
        let fc1Weights = try readRawInt8(reader: &reader, count: dimensions.l3Dim * fc1Stride)
        let fc2Bias = try reader.readInt32()
        let fc2Weights = try readRawInt8(reader: &reader, count: dimensions.l3Dim)
        let stackDims = StockfishNNUELayerDimensions(
            l1Dim: dimensions.ftDim, l2Dim: dimensions.l2Dim, l3Dim: dimensions.l3Dim
        )
        return try StockfishNNUELayerStack(
            dimensions: stackDims, fc0Weights: fc0Weights, fc0Biases: fc0Biases,
            fc1Weights: fc1Weights, fc1Biases: fc1Biases,
            fc2: StockfishNNUEFinalLayer(weights: fc2Weights, bias: fc2Bias)
        )
    }

    private static func readCompressedInt16(
        reader: inout NativeChessBinaryReader,
        count: Int
    ) throws(NativeChessModelError) -> [Int16] {
        let sub = try readCompressedBlock(reader: &reader)
        var subReader = NativeChessBinaryReader(data: sub)
        let values = try subReader.readSignedLEB128Int16Array(count: count)
        guard subReader.isAtEnd else {
            throw .decompressionFailed("Trailing bytes in COMPRESSED_LEB128 Int16 block")
        }
        return values
    }

    private static func readCompressedInt32(
        reader: inout NativeChessBinaryReader,
        count: Int
    ) throws(NativeChessModelError) -> [Int32] {
        let sub = try readCompressedBlock(reader: &reader)
        var subReader = NativeChessBinaryReader(data: sub)
        let values = try subReader.readSignedLEB128Int32Array(count: count)
        guard subReader.isAtEnd else {
            throw .decompressionFailed("Trailing bytes in COMPRESSED_LEB128 Int32 block")
        }
        return values
    }

    private static func readCompressedBlock(
        reader: inout NativeChessBinaryReader
    ) throws(NativeChessModelError) -> Data {
        let magic = try reader.readASCII(count: compressedLEB128Magic.count)
        guard magic == compressedLEB128Magic else {
            throw .decompressionFailed("Expected \(compressedLEB128Magic), got \(magic)")
        }
        let byteCount = Int(try reader.readUInt32())
        return try reader.readBytes(count: byteCount)
    }

    private static func readRawInt32(
        reader: inout NativeChessBinaryReader,
        count: Int
    ) throws(NativeChessModelError) -> [Int32] {
        guard count >= 0, reader.remainingCount >= count * 4 else {
            throw .truncatedPayload("Truncated Int32 array of count \(count)")
        }
        var out: [Int32] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count { out.append(try reader.readInt32()) }
        return out
    }

    private static func readRawInt8(
        reader: inout NativeChessBinaryReader,
        count: Int
    ) throws(NativeChessModelError) -> [Int8] {
        let bytes = try reader.readBytes(count: count)
        return bytes.map { Int8(bitPattern: $0) }
    }
}

extension StockfishNNUEWeights {
    public static func load(
        from url: URL,
        architecture: StockfishNNUEArchitecture? = nil
    ) throws(NativeChessModelError) -> StockfishNNUEWeights {
        try StockfishNNUEReader.load(from: url, architecture: architecture)
    }

    public static func load(
        fromData data: Data,
        architecture: StockfishNNUEArchitecture? = nil
    ) throws(NativeChessModelError) -> StockfishNNUEWeights {
        try StockfishNNUEReader.load(fromData: data, architecture: architecture)
    }

    public func encodeBinary() -> Data {
        var writer = NativeChessBinaryWriter()
        writer.writeUInt32(architecture.version.rawValue)
        writer.writeUInt32(architecture.architectureHash)
        let descBytes = Array(architecture.description.utf8)
        writer.writeUInt32(UInt32(descBytes.count))
        writer.data.append(contentsOf: descBytes)
        writer.writeASCII(StockfishNNUEReader.basaltArchTag)
        Self.writeDimensions(architecture.dimensions, to: &writer)
        if let threshold = architecture.smallNetThreshold {
            writer.writeUInt8(1)
            writer.writeInt32(threshold)
        } else {
            writer.writeUInt8(0)
        }
        if let small = smallNet, let firstStack = small.stacks.first {
            writer.writeUInt8(1)
            let smallDims = StockfishNNUEDimensions(
                ftDim: small.ftDim, l2Dim: firstStack.l2Dim, l3Dim: firstStack.l3Dim,
                psqtBuckets: small.psqtBuckets, layerStacks: small.stacks.count
            )
            Self.writeDimensions(smallDims, to: &writer)
        } else {
            writer.writeUInt8(0)
        }
        Self.writeTransformerAndStacks(primary, to: &writer)
        if let small = smallNet {
            Self.writeTransformerAndStacks(small, to: &writer)
        }
        return writer.data
    }

    private static func writeDimensions(_ dims: StockfishNNUEDimensions, to writer: inout NativeChessBinaryWriter) {
        writer.writeUInt32(UInt32(dims.ftDim))
        writer.writeUInt32(UInt32(dims.l2Dim))
        writer.writeUInt32(UInt32(dims.l3Dim))
        writer.writeUInt32(UInt32(dims.psqtBuckets))
        writer.writeUInt32(UInt32(dims.layerStacks))
    }

    private static func writeTransformerAndStacks(
        _ part: StockfishNNUETransformerAndStacks,
        to writer: inout NativeChessBinaryWriter
    ) {
        writer.writeUInt32(UInt32(part.ftDim) ^ (UInt32(part.psqtBuckets) << 16))
        writeCompressedInt16(part.ftBiases, to: &writer)
        writeCompressedInt16(part.ftWeights, to: &writer)
        writeCompressedInt32(part.ftPsqtWeights, to: &writer)
        for stack in part.stacks {
            writer.writeUInt32(UInt32(stack.l1Dim ^ (stack.l2Dim << 8) ^ (stack.l3Dim << 16)))
            writer.writeUInt8(stack.fc0OutputCount == stack.l2Dim + 1 ? 1 : 0)
            var strideLE = UInt16(stack.fc1Stride).littleEndian
            withUnsafeBytes(of: &strideLE) { writer.data.append(contentsOf: $0) }
            writer.writeInt32Array(stack.fc0Biases)
            writer.writeInt8Array(stack.fc0Weights)
            writer.writeInt32Array(stack.fc1Biases)
            writer.writeInt8Array(stack.fc1Weights)
            writer.writeInt32(stack.fc2Bias)
            writer.writeInt8Array(stack.fc2Weights)
        }
    }

    private static func writeCompressedInt16(_ values: [Int16], to writer: inout NativeChessBinaryWriter) {
        var payload = NativeChessBinaryWriter()
        for v in values { payload.writeSignedLEB128(Int64(v)) }
        writer.writeASCII(StockfishNNUEReader.compressedLEB128Magic)
        writer.writeUInt32(UInt32(payload.data.count))
        writer.data.append(payload.data)
    }

    private static func writeCompressedInt32(_ values: [Int32], to writer: inout NativeChessBinaryWriter) {
        var payload = NativeChessBinaryWriter()
        for v in values { payload.writeSignedLEB128(Int64(v)) }
        writer.writeASCII(StockfishNNUEReader.compressedLEB128Magic)
        writer.writeUInt32(UInt32(payload.data.count))
        writer.data.append(payload.data)
    }
}
