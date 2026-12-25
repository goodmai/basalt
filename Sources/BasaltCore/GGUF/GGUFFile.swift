import Foundation

public enum GGMLType: UInt32, Sendable, Equatable, CaseIterable {
    case f32 = 0, f16 = 1, q4_0 = 2, q8_0 = 8, q2K = 10, q3K = 11, q4K = 12, q5K = 13, q6K = 14
    case iq2XXS = 16, iq2XS = 17, iq3XXS = 18, iq1S = 19, iq4NL = 20, iq3S = 21, iq2S = 22, iq4XS = 23, iq1M = 29, bf16 = 30
    case q2_0 = 42, mxfp4 = 39

    public var block: (elements: Int, bytes: Int) {
        switch self {
        case .f32: (1, 4)
        case .f16, .bf16: (1, 2)
        case .q4_0: (32, 18)
        case .q8_0: (32, 34)
        case .q2_0: (64, 18)
        case .mxfp4: (32, 17)
        case .iq4NL: (32, 18)
        case .q2K: (256, 84)
        case .q3K: (256, 110)
        case .q4K: (256, 144)
        case .q5K: (256, 176)
        case .q6K: (256, 210)
        case .iq1S: (256, 50)
        case .iq2XXS: (256, 66)
        case .iq2XS: (256, 74)
        case .iq2S: (256, 82)
        case .iq3XXS: (256, 98)
        case .iq3S: (256, 110)
        case .iq4XS: (256, 136)
        case .iq1M: (256, 56)
        }
    }

    public var bitsPerWeight: Double { Double(block.bytes * 8) / Double(block.elements) }

    public var name: String { String(describing: self) }

    public init?(name: String) {
        guard let match = Self.allCases.first(where: { $0.name == name }) else { return nil }
        self = match
    }
}

public enum GGUFGyroTrellisType: UInt32, Sendable, Equatable, CaseIterable {
    case tq2T = 144
    case tqk6 = 145
    case tqk7 = 146
    case tqp5 = 147
    case tqp6 = 148
    case tqp7 = 149

    public var block: (elements: Int, bytes: Int) {
        switch self {
        case .tq2T: (128, 34)
        case .tqk6: (128, 26)
        case .tqk7: (128, 30)
        case .tqp5: (128, 42)
        case .tqp6: (128, 50)
        case .tqp7: (128, 58)
        }
    }

    public var kBits: Int {
        switch self {
        case .tq2T: 8
        case .tqk6: 6
        case .tqk7: 7
        case .tqp5: 5
        case .tqp6: 6
        case .tqp7: 7
        }
    }

    public var isPairTrellis: Bool {
        switch self {
        case .tqp5, .tqp6, .tqp7: true
        case .tq2T, .tqk6, .tqk7: false
        }
    }

    public var bitsPerWeight: Double { Double(block.bytes * 8) / Double(block.elements) }

    public var name: String {
        switch self {
        case .tq2T: "TQ2_T"
        case .tqk6: "TQK6"
        case .tqk7: "TQK7"
        case .tqp5: "TQP5"
        case .tqp6: "TQP6"
        case .tqp7: "TQP7"
        }
    }

    public init?(name: String) {
        let upper = name.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard let match = Self.allCases.first(where: { $0.name == upper || String(describing: $0).uppercased() == upper }) else {
            return nil
        }
        self = match
    }
}

public struct GGUFGyroTrellisTensor: Sendable, Equatable {
    public let name: String
    public let type: GGUFGyroTrellisType
    public let dims: [Int]
    public let offset: Int

    public var count: Int { dims.reduce(1, *) }
    public var rowLength: Int { dims.first ?? 0 }
    public var byteCount: Int { count / type.block.elements * type.block.bytes }

    func validatedEnd(in fileBytes: Int) -> Int? {
        GGUFTensor.validatedEnd(dims: dims, offset: offset, block: type.block, in: fileBytes)
    }
}

public struct GGUFTensor: Sendable, Equatable {
    public let name: String
    public let type: GGMLType
    public let dims: [Int]
    public let offset: Int

    public init(name: String, type: GGMLType, dims: [Int], offset: Int) {
        self.name = name
        self.type = type
        self.dims = dims
        self.offset = offset
    }

    public var count: Int { dims.reduce(1, *) }
    public var rowLength: Int { dims.first ?? 0 }
    public var byteCount: Int { count / type.block.elements * type.block.bytes }

    func validatedEnd(in fileBytes: Int) -> Int? {
        Self.validatedEnd(dims: dims, offset: offset, block: type.block, in: fileBytes)
    }

    static func validatedEnd(
        dims: [Int],
        offset: Int,
        block: (elements: Int, bytes: Int),
        trailingBytes: Int = 0,
        in fileBytes: Int
    ) -> Int? {
        guard !dims.isEmpty, offset >= 0, trailingBytes >= 0 else { return nil }
        var total = 1
        for dim in dims {
            guard dim > 0 else { return nil }
            let (prod, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else { return nil }
            total = prod
        }
        guard total % block.elements == 0 else { return nil }
        let blocks = total / block.elements
        let (packedBytes, bytesOverflow) = blocks.multipliedReportingOverflow(by: block.bytes)
        guard !bytesOverflow else { return nil }
        let (bytes, trailOverflow) = packedBytes.addingReportingOverflow(trailingBytes)
        guard !trailOverflow else { return nil }
        let (end, endOverflow) = offset.addingReportingOverflow(bytes)
        guard !endOverflow, end <= fileBytes else { return nil }
        return end
    }
}

public enum GGUFValue: Sendable, Equatable {
    case int(Int64)
    case uint(UInt64)
    case float(Double)
    case bool(Bool)
    case string(String)
    case array([GGUFValue])
}

public struct GGUFFile: Sendable {
    public static let magic: UInt32 = 0x4655_4747

    public let url: URL
    public let version: UInt32
    public let metadata: [String: GGUFValue]
    public let tensors: [GGUFTensor]
    public let gyroTrellisTensors: [GGUFGyroTrellisTensor]
    public let ikLlamaTensors: [GGUFIKLlamaTensor]
    let data: Data

    public init(url: URL) throws(BasaltError) {
        let data: Data
        do {
            data = try Data(contentsOf: url, options: .alwaysMapped)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "cannot map the GGUF file: \(error.localizedDescription)")
        }
        var reader = GGUFReader(data: data, path: url.path)
        guard try reader.u32() == Self.magic else { throw .modelConfigurationInvalid(path: url.path, reason: "not a GGUF file (no GGUF magic)") }
        let version = try reader.u32()
        guard version == 2 || version == 3 else { throw .modelConfigurationInvalid(path: url.path, reason: "GGUF version \(version) is not supported (2 or 3)") }
        let (tensorCount, keyCount) = (try reader.count(), try reader.count())
        var metadata: [String: GGUFValue] = [:]
        for _ in 0 ..< keyCount { metadata[try reader.string()] = try reader.value(type: try reader.u32()) }
        var infos: [GGUFReader.ParsedTensorInfo] = []
        for _ in 0 ..< tensorCount { infos.append(try reader.parsedTensorInfo()) }
        let alignment = try Self.validatedAlignment(metadata["general.alignment"], path: url.path)
        let (padded, padOverflow) = reader.position.addingReportingOverflow(alignment - 1)
        guard !padOverflow else {
            throw .modelConfigurationInvalid(path: url.path, reason: "GGUF header alignment overflows file bounds")
        }
        let start = (padded / alignment) * alignment
        let (tensors, gyroTensors, ikLlamaTensors) = try Self.resolveTensors(infos: infos, start: start, fileBytes: data.count, path: url.path)
        (self.url, self.version, self.metadata, self.tensors, self.gyroTrellisTensors, self.ikLlamaTensors, self.data) =
            (url, version, metadata, tensors, gyroTensors, ikLlamaTensors, data)
    }

    private static func resolveTensors(
        infos: [GGUFReader.ParsedTensorInfo],
        start: Int,
        fileBytes: Int,
        path: String
    ) throws(BasaltError) -> ([GGUFTensor], [GGUFGyroTrellisTensor], [GGUFIKLlamaTensor]) {
        var tensors: [GGUFTensor] = []
        var gyroTensors: [GGUFGyroTrellisTensor] = []
        var ikLlamaTensors: [GGUFIKLlamaTensor] = []
        tensors.reserveCapacity(infos.count)
        for info in infos {
            let (absOffset, offOverflow) = start.addingReportingOverflow(info.offset)
            guard !offOverflow else {
                throw .modelConfigurationInvalid(path: path, reason: "tensor \(info.name) offset overflows file bounds")
            }
            switch info.kind {
            case .standard(let type):
                let tensor = GGUFTensor(name: info.name, type: type, dims: info.dims, offset: absOffset)
                guard tensor.validatedEnd(in: fileBytes) != nil else {
                    throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) does not fit the file or its blocks")
                }
                tensors.append(tensor)
            case .gyroTrellis(let gyroType):
                let tensor = GGUFGyroTrellisTensor(name: info.name, type: gyroType, dims: info.dims, offset: absOffset)
                guard tensor.validatedEnd(in: fileBytes) != nil else {
                    throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) does not fit the file or its blocks")
                }
                gyroTensors.append(tensor)
            case .ikLlama(let ikType):
                let tensor = GGUFIKLlamaTensor(name: info.name, type: ikType, dims: info.dims, offset: absOffset)
                guard tensor.validatedEnd(in: fileBytes) != nil else {
                    throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) does not fit the file or its blocks")
                }
                ikLlamaTensors.append(tensor)
            }
        }
        return (tensors, gyroTensors, ikLlamaTensors)
    }

    private static func validatedAlignment(_ raw: GGUFValue?, path: String) throws(BasaltError) -> Int {
        guard let raw else { return 32 }
        guard case .uint(let value) = raw, let align = Int(exactly: value),
              align > 0, align <= (1 << 20), (align & (align - 1)) == 0
        else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid GGUF general.alignment")
        }
        return align
    }

    public func tensor(_ name: String) -> GGUFTensor? { tensors.first { $0.name == name } }

    public func gyroTrellisTensor(_ name: String) -> GGUFGyroTrellisTensor? {
        gyroTrellisTensors.first { $0.name == name }
    }

    public func payload(_ tensor: GGUFTensor) -> Data { data.subdata(in: tensor.offset ..< tensor.offset + tensor.byteCount) }

    public func gyroPayload(_ tensor: GGUFGyroTrellisTensor) -> Data {
        data.subdata(in: tensor.offset ..< tensor.offset + tensor.byteCount)
    }

    public func floats(_ tensor: GGUFTensor) -> [Float] {
        GGUFDequant.floats(data.bytes.extracting(tensor.offset ..< tensor.offset + tensor.byteCount), type: tensor.type, count: tensor.count)
    }

    public func gyroFloats(_ tensor: GGUFGyroTrellisTensor) -> [Float] {
        GGUFDequant.floats(data.bytes.extracting(tensor.offset ..< tensor.offset + tensor.byteCount), gyroTrellis: tensor.type, count: tensor.count)
    }
}

public struct GGUFRawTensorInfo: Sendable, Equatable {
    public let name: String
    public let rawType: UInt32
    public let dims: [Int]
    public let relativeOffset: Int64
    public let byteOffset: Int64

    public var ggmlType: GGMLType? { GGMLType(rawValue: rawType) }
    public var gyroTrellisType: GGUFGyroTrellisType? { GGUFGyroTrellisType(rawValue: rawType) }
    public var ikLlamaType: GGUFIKLlamaType? { GGUFIKLlamaType(rawValue: rawType) }
}

public struct GGUFHeaderInfo: Sendable, Equatable {
    public let version: UInt32
    public let metadata: [String: GGUFValue]
    public let alignment: Int
    public let dataStartOffset: Int64
    public let tensors: [GGUFRawTensorInfo]

    public func tensor(_ name: String) -> GGUFRawTensorInfo? {
        tensors.first { $0.name == name }
    }

    public static func parse(from data: Data, fileSize: Int64? = nil, path: String = "<gguf>") throws(BasaltError) -> GGUFHeaderInfo {
        var reader = GGUFReader(data: data, path: path)
        guard try reader.u32() == GGUFFile.magic else {
            throw .modelConfigurationInvalid(path: path, reason: "not a GGUF file (no GGUF magic)")
        }
        let version = try reader.u32()
        guard version == 2 || version == 3 else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF version \(version) is not supported (2 or 3)")
        }
        let (tensorCount, keyCount) = (try reader.count(), try reader.count())
        var metadata: [String: GGUFValue] = [:]
        for _ in 0 ..< keyCount { metadata[try reader.string()] = try reader.value(type: try reader.u32()) }
        var rawInfos: [(name: String, rawType: UInt32, dims: [Int], offset: Int64)] = []
        rawInfos.reserveCapacity(min(tensorCount, 4096))
        for _ in 0 ..< tensorCount { rawInfos.append(try reader.rawTensorInfo()) }
        let alignment = try GGUFFile.resolveAlignment(metadata["general.alignment"], path: path)
        let (padded, padOverflow) = reader.position.addingReportingOverflow(alignment - 1)
        guard !padOverflow else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF header alignment overflows file bounds")
        }
        let dataStart = Int64((padded / alignment) * alignment)
        var tensors: [GGUFRawTensorInfo] = []
        tensors.reserveCapacity(rawInfos.count)
        for info in rawInfos {
            let (absOffset, ov) = dataStart.addingReportingOverflow(info.offset)
            guard !ov, absOffset >= 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "tensor \(info.name) offset overflows bounds")
            }
            if let fileSize, absOffset > fileSize {
                throw .modelConfigurationInvalid(path: path, reason: "tensor \(info.name) offset \(absOffset) exceeds file size \(fileSize)")
            }
            tensors.append(GGUFRawTensorInfo(
                name: info.name,
                rawType: info.rawType,
                dims: info.dims,
                relativeOffset: info.offset,
                byteOffset: absOffset
            ))
        }
        return GGUFHeaderInfo(
            version: version,
            metadata: metadata,
            alignment: alignment,
            dataStartOffset: dataStart,
            tensors: tensors
        )
    }

    public static func read(from url: URL, initialBytes: Int = 65_536) throws(BasaltError) -> (header: GGUFHeaderInfo, fileSize: Int64) {
        let resolved = url.resolvingSymlinksInPath()
        let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? -1
        guard size >= 24 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "GGUF file is missing or too small")
        }
        let handle: FileHandle
        do {
            handle = try FileHandle(forReadingFrom: resolved)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "cannot open GGUF file: \(error.localizedDescription)")
        }
        defer { try? handle.close() }
        var limit = min(Int(min(size, Int64(16_777_216))), max(4096, initialBytes))
        while true {
            try? handle.seek(toOffset: 0)
            let prefix = (try? handle.read(upToCount: limit)) ?? Data()
            do {
                let header = try parse(from: prefix, fileSize: size, path: url.path)
                return (header, size)
            } catch {
                if case .modelConfigurationInvalid(_, let reason) = error,
                   reason.contains("truncated"),
                   Int64(limit) < min(size, Int64(16_777_216)) {
                    limit = min(Int(min(size, Int64(16_777_216))), limit * 4)
                    continue
                }
                throw error
            }
        }
    }
}

extension GGUFFile {
    static func resolveAlignment(_ raw: GGUFValue?, path: String) throws(BasaltError) -> Int {
        try validatedAlignment(raw, path: path)
    }
}

struct GGUFReader {
    let data: Data
    let path: String
    var position = 0

    static func integer<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int, path: String) throws(BasaltError) -> T {
        guard offset >= 0, offset + MemoryLayout<T>.size <= raw.byteCount else {
            throw .modelConfigurationInvalid(path: path, reason: "the GGUF header is truncated")
        }
        return T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    mutating func bytes(_ count: Int) throws(BasaltError) -> Data {
        guard count >= 0, position + count <= data.count else { throw .modelConfigurationInvalid(path: path, reason: "the GGUF header is truncated") }
        defer { position += count }
        return data[position ..< position + count]
    }

    mutating func integer<T: FixedWidthInteger & BitwiseCopyable>(_: T.Type) throws(BasaltError) -> T {
        let value: T = try Self.integer(data.bytes, at: position, path: path)
        position += MemoryLayout<T>.size
        return value
    }

    mutating func u32() throws(BasaltError) -> UInt32 { try integer(UInt32.self) }

    mutating func count() throws(BasaltError) -> Int {
        let value = try integer(UInt64.self)
        guard value < 1 << 32 else { throw .modelConfigurationInvalid(path: path, reason: "a GGUF count of \(value) is not plausible") }
        return Int(value)
    }

    mutating func string() throws(BasaltError) -> String {
        String(decoding: try bytes(try count()), as: UTF8.self)
    }

    mutating func value(type: UInt32, depth: Int = 0) throws(BasaltError) -> GGUFValue {
        switch type {
        case 0: .uint(UInt64(try integer(UInt8.self)))
        case 1: .int(Int64(try integer(Int8.self)))
        case 2: .uint(UInt64(try integer(UInt16.self)))
        case 3: .int(Int64(try integer(Int16.self)))
        case 4: .uint(UInt64(try integer(UInt32.self)))
        case 5: .int(Int64(try integer(Int32.self)))
        case 6: .float(Double(Float(bitPattern: try integer(UInt32.self))))
        case 7: .bool(try integer(UInt8.self) != 0)
        case 8: .string(try string())
        case 9: try array(depth: depth + 1)
        case 10: .uint(try integer(UInt64.self))
        case 11: .int(try integer(Int64.self))
        case 12: .float(Double(bitPattern: try integer(UInt64.self)))
        default: throw .modelConfigurationInvalid(path: path, reason: "unknown GGUF value type \(type)")
        }
    }

    mutating func array(depth: Int) throws(BasaltError) -> GGUFValue {
        guard depth <= 4 else { throw .modelConfigurationInvalid(path: path, reason: "nested GGUF metadata array exceeds depth 4") }
        let (type, count) = (try u32(), try count())
        guard count <= data.count - position else {
            throw .modelConfigurationInvalid(path: path, reason: "the GGUF header is truncated")
        }
        var values: [GGUFValue] = []
        values.reserveCapacity(min(count, 4096))
        for _ in 0 ..< count { values.append(try value(type: type, depth: depth)) }
        return .array(values)
    }

    mutating func rawTensorInfo() throws(BasaltError) -> (name: String, rawType: UInt32, dims: [Int], offset: Int64) {
        let name = try string()
        let rank = Int(try u32())
        guard (1 ... 4).contains(rank) else { throw .modelConfigurationInvalid(path: path, reason: "tensor \(name) has \(rank) dimensions") }
        var dims: [Int] = []
        for _ in 0 ..< rank { dims.append(try count()) }
        let raw = try u32()
        guard let offset = Int64(exactly: try integer(UInt64.self)), offset >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "tensor \(name) has an invalid byte offset")
        }
        return (name, raw, dims, offset)
    }

    enum ParsedTensorKind {
        case standard(GGMLType)
        case gyroTrellis(GGUFGyroTrellisType)
        case ikLlama(GGUFIKLlamaType)
    }

    struct ParsedTensorInfo {
        let name: String
        let kind: ParsedTensorKind
        let dims: [Int]
        let offset: Int
    }

    mutating func parsedTensorInfo() throws(BasaltError) -> ParsedTensorInfo {
        let raw = try rawTensorInfo()
        guard let offset = Int(exactly: raw.offset) else {
            throw .modelConfigurationInvalid(path: path, reason: "tensor \(raw.name) has an invalid byte offset")
        }
        if let type = GGMLType(rawValue: raw.rawType) {
            return ParsedTensorInfo(name: raw.name, kind: .standard(type), dims: raw.dims, offset: offset)
        }
        if let gyroType = GGUFGyroTrellisType(rawValue: raw.rawType) {
            return ParsedTensorInfo(name: raw.name, kind: .gyroTrellis(gyroType), dims: raw.dims, offset: offset)
        }
        if let ikType = GGUFIKLlamaType(rawValue: raw.rawType) {
            return ParsedTensorInfo(name: raw.name, kind: .ikLlama(ikType), dims: raw.dims, offset: offset)
        }
        throw .modelConfigurationInvalid(path: path, reason: "tensor \(raw.name) has GGML type \(raw.rawType), which basalt does not dequantize")
    }
}
