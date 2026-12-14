import BasaltEnvs
import Foundation

public enum NativeChessModelFamily: String, Sendable, Codable, CaseIterable {
    case stockfishNNUE = "stockfish"
    case lc0Protobuf = "lc0"
    case maia = "maia"
    case maia2 = "maia2"
    case berserkNN = "berserk"
    case koivistoNet = "koivisto"
    case cloverNNUE = "clover"
    case searchlessChess = "searchless"
}

public enum NativeChessModelError: Error, Sendable, Equatable {
    case fileNotFound(String)
    case invalidHeader(String)
    case unsupportedVersion(String)
    case truncatedPayload(String)
    case invalidArchitectureHash(expected: UInt32, actual: UInt32)
    case invalidTensor(String)
    case decompressionFailed(String)
    case noLegalMoves
}

public struct NativeChessWDL: Sendable, Codable, Equatable {
    public let win: Float
    public let draw: Float
    public let loss: Float

    public init(win: Float, draw: Float, loss: Float) {
        self.win = win
        self.draw = draw
        self.loss = loss
    }

    public var expectedScore: Float { win + 0.5 * draw }
    public var winMinusLoss: Float { win - loss }

    public var centipawns: Int32 {
        guard winMinusLoss.isFinite else { return 0 }
        let clamped = Double(max(-0.999, min(0.999, winMinusLoss)))
        let raw = Int32((111.714640912 * Foundation.tan(1.5620688421 * clamped)).rounded())
        return max(-10_000, min(10_000, raw))
    }
}

public struct NativeChessEvaluation: Sendable, Equatable {
    public let family: NativeChessModelFamily
    public let scoreCentipawns: Int32
    public let wdl: NativeChessWDL?
    public let policyByAction: [Int: Float]
    public let bestUCI: String?
    public let evaluatedNodes: Int

    public init(
        family: NativeChessModelFamily,
        scoreCentipawns: Int32,
        wdl: NativeChessWDL? = nil,
        policyByAction: [Int: Float] = [:],
        bestUCI: String? = nil,
        evaluatedNodes: Int = 1
    ) {
        self.family = family
        self.scoreCentipawns = scoreCentipawns
        self.wdl = wdl
        self.policyByAction = policyByAction
        self.bestUCI = bestUCI
        self.evaluatedNodes = evaluatedNodes
    }
}

public protocol NativeChessLeafEvaluator: Sendable {
    var family: NativeChessModelFamily { get }
    func evaluateCentipawns(position: Chess) -> Int32
}

public enum NativeChessNNUEEvaluator: Sendable, Equatable, NativeChessLeafEvaluator {
    case stockfish(StockfishNNUENetwork)
    case berserk(BerserkNNUENetwork)
    case koivisto(KoivistoNNUENetwork)
    case clover(CloverNNUENetwork)

    public var family: NativeChessModelFamily {
        switch self {
        case .stockfish: .stockfishNNUE
        case .berserk: .berserkNN
        case .koivisto: .koivistoNet
        case .clover: .cloverNNUE
        }
    }

    public func evaluateCentipawns(position: Chess) -> Int32 {
        switch self {
        case .stockfish(let network): network.evaluateCentipawns(position: position)
        case .berserk(let network): network.evaluateCentipawns(position: position)
        case .koivisto(let network): network.evaluateCentipawns(position: position)
        case .clover(let network): network.evaluateCentipawns(position: position)
        }
    }

    public static func load(
        from url: URL,
        family: NativeChessModelFamily? = nil
    ) throws(NativeChessModelError) -> NativeChessNNUEEvaluator {
        let resolved: NativeChessModelFamily
        if let family {
            resolved = family
        } else {
            resolved = try NativeChessFormatDetector.detect(at: url)
        }
        let data = try NativeChessFormatDetector.readFileData(at: url)
        switch resolved {
        case .stockfishNNUE:
            let weights = try StockfishNNUEReader.load(fromData: data)
            return .stockfish(StockfishNNUENetwork(weights: weights))
        case .berserkNN:
            return .berserk(try BerserkNNUENetwork.load(fromData: data))
        case .koivistoNet:
            return .koivisto(try KoivistoNNUENetwork.load(fromData: data))
        case .cloverNNUE:
            return .clover(try CloverNNUENetwork.load(fromData: data))
        case .lc0Protobuf, .maia, .maia2, .searchlessChess:
            throw .unsupportedVersion("Model family \(resolved.rawValue) is not a CPU NNUE evaluator")
        }
    }
}

public enum NativeChessFormatDetector: Sendable {
    public static func detect(at url: URL) throws(NativeChessModelError) -> NativeChessModelFamily {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw .fileNotFound(url.path)
        }
        let lowerName = url.lastPathComponent.lowercased()
        if lowerName.hasSuffix(".pb.gz") || lowerName.hasSuffix(".pb") {
            return lowerName.contains("maia") ? .maia : .lc0Protobuf
        }
        if lowerName.hasSuffix(".nnue") {
            let prefix = try readPrefix(at: url, count: 4)
            var reader = NativeChessBinaryReader(data: prefix)
            let magic = try reader.readUInt32()
            if magic == StockfishNNUEVersion.sfnnv9.rawValue || magic == StockfishNNUEVersion.sfnnv10.rawValue {
                return .stockfishNNUE
            }
            return .cloverNNUE
        }
        if lowerName.hasSuffix(".nn") { return .berserkNN }
        if lowerName.hasSuffix(".net") { return .koivistoNet }
        if lowerName.hasSuffix(".safetensors") {
            return try detectSafetensorsFamily(at: url)
        }
        throw .invalidHeader("Unrecognized chess model extension: \(url.lastPathComponent)")
    }

    static func readFileData(at url: URL) throws(NativeChessModelError) -> Data {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw .fileNotFound(url.path)
        }
        do {
            return try Data(contentsOf: url, options: .mappedIfSafe)
        } catch {
            throw .fileNotFound(url.path)
        }
    }

    private static func readPrefix(at url: URL, count: Int) throws(NativeChessModelError) -> Data {
        let handle: FileHandle
        do {
            handle = try FileHandle(forReadingFrom: url)
        } catch {
            throw .fileNotFound(url.path)
        }
        defer { try? handle.close() }
        let data: Data?
        do {
            data = try handle.read(upToCount: count)
        } catch {
            throw .truncatedPayload("Unable to read header bytes from \(url.lastPathComponent)")
        }
        guard let bytes = data, bytes.count == count else {
            throw .truncatedPayload("File shorter than \(count) bytes: \(url.lastPathComponent)")
        }
        return bytes
    }

    private static func detectSafetensorsFamily(at url: URL) throws(NativeChessModelError) -> NativeChessModelFamily {
        let handle: FileHandle
        do {
            handle = try FileHandle(forReadingFrom: url)
        } catch {
            throw .fileNotFound(url.path)
        }
        defer { try? handle.close() }
        guard let lenData = try? handle.read(upToCount: 8), lenData.count == 8 else {
            throw .truncatedPayload("Truncated safetensors header in \(url.lastPathComponent)")
        }
        var lenReader = NativeChessBinaryReader(data: lenData)
        let headerLen = try lenReader.readUInt64()
        guard headerLen >= 2, headerLen <= 16 * 1024 * 1024 else {
            throw .invalidHeader("Invalid safetensors header length \(headerLen)")
        }
        guard let jsonData = try? handle.read(upToCount: Int(headerLen)), jsonData.count == Int(headerLen) else {
            throw .truncatedPayload("Truncated safetensors JSON header in \(url.lastPathComponent)")
        }
        guard let obj = try? JSONSerialization.jsonObject(with: jsonData),
              !(obj is NSNull),
              let dict = obj as? [String: Any] else {
            throw .invalidHeader("Malformed safetensors JSON header in \(url.lastPathComponent)")
        }
        return try classifySafetensorsKeys(dict.keys)
    }

    private static func classifySafetensorsKeys<K: Collection>(
        _ keys: K
    ) throws(NativeChessModelError) -> NativeChessModelFamily where K.Element == String {
        if keys.contains("board_embed.weight") || keys.contains("elo_self_embed.weight") {
            return .maia2
        }
        let isSearchless = keys.contains { key in
            key == "return_buckets" || key == "action_value" || key == "token_emb"
                || key == "token_embed" || key == "action_embed"
                || key.hasPrefix("return_buckets.") || key.hasPrefix("action_value.")
                || key.hasPrefix("token_emb.") || key.hasPrefix("token_embed.") || key.hasPrefix("action_embed.")
        }
        if isSearchless { return .searchlessChess }
        throw .invalidHeader("Safetensors header does not match Maia2 or Searchless Chess")
    }
}

public struct NativeChessBinaryReader: Sendable {
    public let data: Data
    public private(set) var offset: Int

    public init(data: Data) {
        self.data = data
        self.offset = 0
    }

    public var remainingCount: Int { data.count - offset }
    public var isAtEnd: Bool { offset >= data.count }

    public mutating func readUInt8() throws(NativeChessModelError) -> UInt8 {
        try ensureAvailable(1)
        let byte = data[data.startIndex + offset]
        offset += 1
        return byte
    }

    public mutating func readUInt16() throws(NativeChessModelError) -> UInt16 {
        try ensureAvailable(2)
        let pos = offset
        offset += 2
        return data.withUnsafeBytes { raw in
            UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: pos, as: UInt16.self))
        }
    }

    public mutating func readUInt32() throws(NativeChessModelError) -> UInt32 {
        try ensureAvailable(4)
        let pos = offset
        offset += 4
        return data.withUnsafeBytes { raw in
            UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: pos, as: UInt32.self))
        }
    }

    public mutating func readUInt64() throws(NativeChessModelError) -> UInt64 {
        try ensureAvailable(8)
        let pos = offset
        offset += 8
        return data.withUnsafeBytes { raw in
            UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: pos, as: UInt64.self))
        }
    }

    public mutating func readInt16() throws(NativeChessModelError) -> Int16 {
        Int16(bitPattern: try readUInt16())
    }

    public mutating func readInt32() throws(NativeChessModelError) -> Int32 {
        Int32(bitPattern: try readUInt32())
    }

    public mutating func readFloat32() throws(NativeChessModelError) -> Float {
        Float(bitPattern: try readUInt32())
    }

    public mutating func readBytes(count: Int) throws(NativeChessModelError) -> Data {
        try ensureAvailable(count)
        let start = data.startIndex + offset
        offset += count
        return Data(data[start ..< (start + count)])
    }

    public mutating func readASCII(count: Int) throws(NativeChessModelError) -> String {
        let bytes = try readBytes(count: count)
        guard let text = String(data: bytes, encoding: .utf8) else {
            throw .invalidHeader("Invalid UTF-8 string of length \(count)")
        }
        return text
    }

    private func ensureAvailable(_ count: Int) throws(NativeChessModelError) {
        guard count >= 0, offset <= data.count - count else {
            throw .truncatedPayload("Need \(count) bytes at offset \(offset), remaining \(remainingCount)")
        }
    }
}

extension NativeChessBinaryReader {
    public mutating func readSignedLEB128Int16Array(count: Int) throws(NativeChessModelError) -> [Int16] {
        guard count >= 0, remainingCount >= count else {
            throw .truncatedPayload("Cannot decode \(count) LEB128 Int16 values from \(remainingCount) bytes")
        }
        var out: [Int16] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count {
            let raw = try readSignedLEB128Int64()
            guard let value = Int16(exactly: raw) else {
                throw .decompressionFailed("LEB128 value \(raw) overflows Int16")
            }
            out.append(value)
        }
        return out
    }

    public mutating func readSignedLEB128Int32Array(count: Int) throws(NativeChessModelError) -> [Int32] {
        guard count >= 0, remainingCount >= count else {
            throw .truncatedPayload("Cannot decode \(count) LEB128 Int32 values from \(remainingCount) bytes")
        }
        var out: [Int32] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count {
            let raw = try readSignedLEB128Int64()
            guard let value = Int32(exactly: raw) else {
                throw .decompressionFailed("LEB128 value \(raw) overflows Int32")
            }
            out.append(value)
        }
        return out
    }

    private mutating func readSignedLEB128Int64() throws(NativeChessModelError) -> Int64 {
        var result: Int64 = 0
        var shift = 0
        while true {
            let byte = try readUInt8()
            result |= Int64(byte & 0x7F) << shift
            shift += 7
            if (byte & 0x80) == 0 {
                if shift < 64 && (byte & 0x40) != 0 {
                    result |= (~Int64(0)) << shift
                }
                return result
            }
            if shift >= 64 {
                throw .decompressionFailed("LEB128 integer exceeded 64 bits")
            }
        }
    }
}
