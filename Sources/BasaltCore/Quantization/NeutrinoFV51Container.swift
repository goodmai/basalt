import Darwin
import Foundation

public enum NeutrinoFV51Constants {
    public static let magicString = "FV51MAC1"
    public static let magicBytes: [UInt8] = [0x46, 0x56, 0x35, 0x31, 0x4D, 0x41, 0x43, 0x31]
    public static let magicWordLE: UInt64 = 0x3143_414D_3135_5646
    public static let formatIdentifier = "fermion_v51_mac_v1"
    public static let supportedVersion = 1
    public static let prefixBytes: UInt64 = 16
    public static let defaultAlignment: UInt64 = 64
    public static let maxAlignment: UInt64 = 65_536
    public static let maxHeaderBytes: UInt64 = 16 * 1024 * 1024
    public static let trellisLUTEntries = 1024
    public static let trellisVectorDim = 4
    public static let trellisCB128KEntries = 16_384
    public static let trellisStateBits = 16
    public static let trellisMixMul1: UInt32 = 0x88B5
    public static let trellisMixMul2: UInt32 = 0xDB2D
    public static let supportedTrellisStepBits: ClosedRange<Int> = 4 ... 8
    public static let supportedNFBits: ClosedRange<Int> = 3 ... 5
    public static let validAverageBPWRange: ClosedRange<Double> = 0.5 ... 8.0
    public static let sub2BitNominalRange: ClosedRange<Double> = 1.0 ... 2.0

    public static func isValidAlignment(_ alignment: UInt64) -> Bool {
        alignment >= 1 && alignment <= maxAlignment && (alignment & (alignment - 1)) == 0
    }

    public static func alignUp(_ value: UInt64, alignment: UInt64) -> UInt64? {
        guard isValidAlignment(alignment) else { return nil }
        let (added, overflow) = value.addingReportingOverflow(alignment - 1)
        return overflow ? nil : (added & ~(alignment - 1))
    }
}

public enum NeutrinoFV51Error: Error, Sendable, Equatable, CustomStringConvertible {
    case truncated(expected: UInt64, actual: UInt64)
    case invalidMagic(String)
    case headerTooLarge(length: UInt64, limit: UInt64)
    case malformedHeader(String)
    case unsupportedFormat(String)
    case unsupportedVersion(Int)
    case invalidAlignment(UInt64)
    case misalignedTensor(name: String, offset: UInt64, alignment: UInt64)
    case duplicateTensor(name: String)
    case invalidDimensions(name: String, shape: [Int])
    case byteSizeMismatch(name: String, expected: UInt64, actual: UInt64)
    case offsetOverflow(name: String)
    case tensorOutOfBounds(name: String, offset: UInt64, end: UInt64, limit: UInt64)
    case overlappingTensors(first: String, second: String)
    case invalidMetadata(String)
    case invalidCodebook(String)
    case missingTensor(String)
    case ioFailure(String)

    public var description: String { headerDescription ?? tensorDescription ?? "FV51MAC1 error" }

    private var headerDescription: String? {
        switch self {
        case .truncated(let e, let a): "FV51MAC1 truncated: expected >= \(e) bytes, got \(a)"
        case .invalidMagic(let found): "FV51MAC1 invalid magic '\(found)'"
        case .headerTooLarge(let l, let lim): "FV51MAC1 header length \(l) exceeds limit \(lim)"
        case .malformedHeader(let reason): "FV51MAC1 malformed header: \(reason)"
        case .unsupportedFormat(let fmt): "FV51MAC1 unsupported format '\(fmt)'"
        case .unsupportedVersion(let ver): "FV51MAC1 unsupported version \(ver)"
        case .invalidAlignment(let align): "FV51MAC1 invalid alignment \(align)"
        case .invalidMetadata(let reason): "FV51MAC1 invalid metadata: \(reason)"
        case .invalidCodebook(let reason): "FV51MAC1 invalid codebook: \(reason)"
        default: nil
        }
    }

    private var tensorDescription: String? {
        switch self {
        case .misalignedTensor(let n, let o, let a): "FV51MAC1 tensor '\(n)' offset \(o) not aligned to \(a)"
        case .duplicateTensor(let n): "FV51MAC1 duplicate tensor '\(n)'"
        case .invalidDimensions(let n, let s): "FV51MAC1 tensor '\(n)' has invalid shape \(s)"
        case .byteSizeMismatch(let n, let e, let a): "FV51MAC1 tensor '\(n)' nbytes \(a) != expected \(e)"
        case .offsetOverflow(let n): "FV51MAC1 tensor '\(n)' offset + nbytes overflows UInt64"
        case .tensorOutOfBounds(let n, let o, let e, let l): "FV51MAC1 tensor '\(n)' \(o)..<\(e) out of bounds \(l)"
        case .overlappingTensors(let a, let b): "FV51MAC1 overlapping tensor ranges: '\(a)' and '\(b)'"
        case .missingTensor(let n): "FV51MAC1 missing tensor '\(n)'"
        case .ioFailure(let reason): "FV51MAC1 I/O failure: \(reason)"
        default: nil
        }
    }
}

public enum NeutrinoFV51DType: String, Sendable, Codable, Equatable, CaseIterable {
    case u8, i8, u16, i16, u32, i32, u64, i64, f16, bf16, f32

    private static let wireMap: [String: NeutrinoFV51DType] = [
        "u8": .u8, "uint8": .u8, "i8": .i8, "int8": .i8,
        "u16": .u16, "uint16": .u16, "i16": .i16, "int16": .i16,
        "u32": .u32, "uint32": .u32, "i32": .i32, "int32": .i32,
        "u64": .u64, "uint64": .u64, "i64": .i64, "int64": .i64,
        "f16": .f16, "fp16": .f16, "float16": .f16,
        "bf16": .bf16, "bfloat16": .bf16,
        "f32": .f32, "fp32": .f32, "float32": .f32,
    ]

    public var byteWidth: Int {
        switch self {
        case .u8, .i8: 1
        case .u16, .i16, .f16, .bf16: 2
        case .u32, .i32, .f32: 4
        case .u64, .i64: 8
        }
    }

    public init?(wireName: String) {
        guard let matched = Self.wireMap[wireName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()] else { return nil }
        self = matched
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.singleValueContainer()
        let raw = try c.decode(String.self)
        guard let parsed = Self(wireName: raw) else {
            throw DecodingError.dataCorruptedError(in: c, debugDescription: "Unsupported FV51MAC1 dtype '\(raw)'")
        }
        self = parsed
    }
}

public struct NeutrinoFV51CodebookMetadata: Sendable, Codable, Equatable {
    public let lutEntries: Int
    public let vectorDim: Int
    public let cb128kEntries: Int
    public let stateBits: Int
    public let groupSize: Int

    enum CodingKeys: String, CodingKey {
        case lutEntries = "lut_entries", vectorDim = "vector_dim", cb128kEntries = "cb128k_entries"
        case stateBits = "state_bits", groupSize = "group_size"
    }

    public init(
        lutEntries: Int = NeutrinoFV51Constants.trellisLUTEntries, vectorDim: Int = NeutrinoFV51Constants.trellisVectorDim,
        cb128kEntries: Int = NeutrinoFV51Constants.trellisCB128KEntries, stateBits: Int = NeutrinoFV51Constants.trellisStateBits,
        groupSize: Int = 128
    ) {
        (self.lutEntries, self.vectorDim, self.cb128kEntries, self.stateBits, self.groupSize) =
            (lutEntries, vectorDim, cb128kEntries, stateBits, groupSize)
    }

    public func validate() throws(NeutrinoFV51Error) {
        guard lutEntries > 0, (lutEntries & (lutEntries - 1)) == 0, lutEntries <= 65_536 else {
            throw .invalidCodebook("lut_entries \(lutEntries) must be power of two in 1...65536")
        }
        guard vectorDim == NeutrinoFV51Constants.trellisVectorDim else { throw .invalidCodebook("vector_dim \(vectorDim) != 4") }
        guard cb128kEntries == 0 || (cb128kEntries > 0 && (cb128kEntries & (cb128kEntries - 1)) == 0 && cb128kEntries <= 131_072) else {
            throw .invalidCodebook("cb128k_entries \(cb128kEntries) must be 0 or power of two <= 131072")
        }
        guard stateBits == NeutrinoFV51Constants.trellisStateBits else { throw .invalidCodebook("state_bits \(stateBits) != 16") }
        guard groupSize > 0, groupSize.isMultiple(of: 4), groupSize <= 4096 else {
            throw .invalidCodebook("group_size \(groupSize) must be multiple of 4 in 4...4096")
        }
    }
}

public struct NeutrinoFV51BitRateMetadata: Sendable, Codable, Equatable {
    public let averageBPW: Double?
    public let moeTierBPW: [Double]
    public let attnBits: [Int]
    public let codebook: NeutrinoFV51CodebookMetadata?

    enum CodingKeys: String, CodingKey {
        case averageBPW = "average_bpw", moeTierBPW = "moe_tier_bpw", attnBits = "attn_bits", codebook
    }

    public init(
        averageBPW: Double? = nil, moeTierBPW: [Double] = [], attnBits: [Int] = [], codebook: NeutrinoFV51CodebookMetadata? = nil
    ) {
        (self.averageBPW, self.moeTierBPW, self.attnBits, self.codebook) = (averageBPW, moeTierBPW, attnBits, codebook)
    }

    public var isSub2Bit: Bool { averageBPW.map { NeutrinoFV51Constants.sub2BitNominalRange.contains($0) } ?? false }

    public func validate() throws(NeutrinoFV51Error) {
        if let averageBPW, (!averageBPW.isFinite || !NeutrinoFV51Constants.validAverageBPWRange.contains(averageBPW)) {
            throw .invalidMetadata("average_bpw \(averageBPW) outside \(NeutrinoFV51Constants.validAverageBPWRange)")
        }
        for tier in moeTierBPW where !tier.isFinite || !(0.5 ... 2.0).contains(tier) {
            throw .invalidMetadata("moe_tier_bpw \(tier) outside sub-2-bit range 0.5...2.0")
        }
        for bits in attnBits where !(2 ... 8).contains(bits) {
            throw .invalidMetadata("attn_bits entry \(bits) outside 2...8")
        }
        if let codebook { try codebook.validate() }
    }
}

public struct NeutrinoFV51TierCounts: Sendable, Codable, Equatable {
    public let n0: Int
    public let n4: Int
    public let n3: Int
    public let nt: Int

    public init(n0: Int, n4: Int, n3: Int, nt: Int) { (self.n0, self.n4, self.n3, self.nt) = (n0, n4, n3, nt) }

    public func validate(label: String) throws(NeutrinoFV51Error) {
        guard n0 >= 0, n4 >= 0, n3 >= 0, nt >= 0 else { throw .invalidMetadata("\(label) tier counts must be non-negative") }
    }
}

public struct NeutrinoFV51TensorEntry: Sendable, Codable, Equatable {
    public let name: String
    public let offset: UInt64
    public let nbytes: UInt64
    public let dtype: NeutrinoFV51DType
    public let shape: [Int]

    public init(name: String, offset: UInt64, nbytes: UInt64, dtype: NeutrinoFV51DType, shape: [Int]) {
        (self.name, self.offset, self.nbytes, self.dtype, self.shape) = (name, offset, nbytes, dtype, shape)
    }

    public var endOffset: UInt64 { offset &+ nbytes }

    public func checkedEndOffset() throws(NeutrinoFV51Error) -> UInt64 {
        let (end, overflow) = offset.addingReportingOverflow(nbytes)
        guard !overflow else { throw .offsetOverflow(name: name) }
        return end
    }

    public func expectedByteCount() throws(NeutrinoFV51Error) -> UInt64 {
        guard !shape.isEmpty else { throw .invalidDimensions(name: name, shape: shape) }
        var elements: UInt64 = 1
        for dim in shape {
            guard dim > 0, dim <= Int32.max else { throw .invalidDimensions(name: name, shape: shape) }
            let (next, overflow) = elements.multipliedReportingOverflow(by: UInt64(dim))
            guard !overflow else { throw .invalidDimensions(name: name, shape: shape) }
            elements = next
        }
        let (bytes, overflow) = elements.multipliedReportingOverflow(by: UInt64(dtype.byteWidth))
        guard !overflow, bytes <= Int.max else { throw .invalidDimensions(name: name, shape: shape) }
        return bytes
    }
}

public struct NeutrinoFV51SideMetadata: Sendable, Codable, Equatable {
    public let sideTensorCount: Int?, headMeta: NeutrinoFV51TierCounts?, embedMeta: NeutrinoFV51TierCounts?

    public init(sideTensorCount: Int? = nil, headMeta: NeutrinoFV51TierCounts? = nil, embedMeta: NeutrinoFV51TierCounts? = nil) {
        (self.sideTensorCount, self.headMeta, self.embedMeta) = (sideTensorCount, headMeta, embedMeta)
    }

    public func validate() throws(NeutrinoFV51Error) {
        if let sideTensorCount, sideTensorCount < 0 { throw .invalidMetadata("n_side must be non-negative, got \(sideTensorCount)") }
        if let headMeta { try headMeta.validate(label: "head_meta") }
        if let embedMeta { try embedMeta.validate(label: "embed_meta") }
    }
}

public struct NeutrinoFV51Metadata: Sendable, Codable, Equatable {
    public let format: String, version: Int, alignment: UInt64
    public let bitRate: NeutrinoFV51BitRateMetadata?, side: NeutrinoFV51SideMetadata?

    public var sideTensorCount: Int? { side?.sideTensorCount }
    public var headMeta: NeutrinoFV51TierCounts? { side?.headMeta }
    public var embedMeta: NeutrinoFV51TierCounts? { side?.embedMeta }

    public init(
        format: String = NeutrinoFV51Constants.formatIdentifier,
        version: Int = NeutrinoFV51Constants.supportedVersion,
        alignment: UInt64 = NeutrinoFV51Constants.defaultAlignment,
        bitRate: NeutrinoFV51BitRateMetadata? = nil,
        side: NeutrinoFV51SideMetadata? = nil
    ) {
        (self.format, self.version, self.alignment, self.bitRate, self.side) = (format, version, alignment, bitRate, side)
    }

    public func validate() throws(NeutrinoFV51Error) {
        guard format == NeutrinoFV51Constants.formatIdentifier else { throw .unsupportedFormat(format) }
        guard version == NeutrinoFV51Constants.supportedVersion else { throw .unsupportedVersion(version) }
        guard NeutrinoFV51Constants.isValidAlignment(alignment) else { throw .invalidAlignment(alignment) }
        if let bitRate { try bitRate.validate() }
        if let side { try side.validate() }
    }
}

public struct NeutrinoFV51Prefix: Sendable, Equatable {
    public let headerLength: UInt64, headerEndOffset: UInt64
    public init(headerLength: UInt64, headerEndOffset: UInt64) {
        (self.headerLength, self.headerEndOffset) = (headerLength, headerEndOffset)
    }
}

public struct NeutrinoFV51TensorPayload: Sendable, Equatable {
    public let name: String, dtype: NeutrinoFV51DType, shape: [Int], payload: Data
    public init(name: String, dtype: NeutrinoFV51DType, shape: [Int], payload: Data) {
        (self.name, self.dtype, self.shape, self.payload) = (name, dtype, shape, payload)
    }
}

public struct NeutrinoFV51Container: Sendable, Equatable {
    public let metadata: NeutrinoFV51Metadata, headerLength: UInt64, headerEndOffset: UInt64, fileSize: UInt64
    public let tensorsByName: [String: NeutrinoFV51TensorEntry], orderedTensors: [NeutrinoFV51TensorEntry]

    public func tensorEntry(named name: String) throws(NeutrinoFV51Error) -> NeutrinoFV51TensorEntry {
        guard let entry = tensorsByName[name] else { throw .missingTensor(name) }
        return entry
    }

    public func tensorBytes(named name: String, in data: Data) throws(NeutrinoFV51Error) -> Data {
        let entry = try tensorEntry(named: name)
        let end = try entry.checkedEndOffset()
        let limit = UInt64(data.count)
        guard end <= limit, let startInt = Int(exactly: entry.offset), let endInt = Int(exactly: end) else {
            throw .tensorOutOfBounds(name: name, offset: entry.offset, end: end, limit: limit)
        }
        return Data(data[(data.startIndex + startInt) ..< (data.startIndex + endInt)])
    }
}

extension NeutrinoFV51Container {
    public static func parsePrefix(
        from raw: RawSpan, fileSize: UInt64, maxHeaderBytes: UInt64 = NeutrinoFV51Constants.maxHeaderBytes
    ) throws(NeutrinoFV51Error) -> NeutrinoFV51Prefix {
        let prefixLen = NeutrinoFV51Constants.prefixBytes
        let available = min(UInt64(raw.byteCount), fileSize)
        guard available >= prefixLen else { throw .truncated(expected: prefixLen, actual: available) }
        let magic: UInt64 = loadLE(raw, at: 0)
        guard magic == NeutrinoFV51Constants.magicWordLE else { throw .invalidMagic(formatMagic(raw)) }
        let headerLength: UInt64 = loadLE(raw, at: 8)
        guard headerLength > 0 else { throw .malformedHeader("JSON header length must be positive") }
        guard headerLength <= maxHeaderBytes else { throw .headerTooLarge(length: headerLength, limit: maxHeaderBytes) }
        let (headerEnd, overflow) = prefixLen.addingReportingOverflow(headerLength)
        guard !overflow else { throw .headerTooLarge(length: headerLength, limit: maxHeaderBytes) }
        guard headerEnd <= available else { throw .truncated(expected: headerEnd, actual: available) }
        return NeutrinoFV51Prefix(headerLength: headerLength, headerEndOffset: headerEnd)
    }

    public static func parse(
        data: Data, requiredAlignment: UInt64? = nil, maxHeaderBytes: UInt64 = NeutrinoFV51Constants.maxHeaderBytes
    ) throws(NeutrinoFV51Error) -> NeutrinoFV51Container {
        let fileSize = UInt64(data.count)
        let prefix = try parsePrefix(from: data.bytes, fileSize: fileSize, maxHeaderBytes: maxHeaderBytes)
        let startIdx = data.startIndex + Int(NeutrinoFV51Constants.prefixBytes)
        let endIdx = data.startIndex + Int(prefix.headerEndOffset)
        let wire = try decodeWireHeader(Data(data[startIdx ..< endIdx]))
        let metadata = wire.toMetadata()
        try metadata.validate()
        let effectiveAlignment = requiredAlignment ?? metadata.alignment
        guard NeutrinoFV51Constants.isValidAlignment(effectiveAlignment) else { throw .invalidAlignment(effectiveAlignment) }
        let (byName, ordered) = try validateTensors(
            wire.tensors, alignment: effectiveAlignment, headerEnd: prefix.headerEndOffset,
            fileSize: fileSize, codebook: metadata.bitRate?.codebook
        )
        return NeutrinoFV51Container(
            metadata: metadata, headerLength: prefix.headerLength, headerEndOffset: prefix.headerEndOffset,
            fileSize: fileSize, tensorsByName: byName, orderedTensors: ordered
        )
    }

    private static func validateTensors(
        _ entries: [NeutrinoFV51TensorEntry], alignment: UInt64, headerEnd: UInt64,
        fileSize: UInt64, codebook: NeutrinoFV51CodebookMetadata?
    ) throws(NeutrinoFV51Error) -> ([String: NeutrinoFV51TensorEntry], [NeutrinoFV51TensorEntry]) {
        guard !entries.isEmpty else { throw .malformedHeader("empty tensor table") }
        var byName: [String: NeutrinoFV51TensorEntry] = [:]
        byName.reserveCapacity(entries.count)
        for entry in entries {
            try validateTensorName(entry.name)
            guard byName[entry.name] == nil else { throw .duplicateTensor(name: entry.name) }
            let expected = try entry.expectedByteCount()
            guard entry.nbytes == expected else { throw .byteSizeMismatch(name: entry.name, expected: expected, actual: entry.nbytes) }
            guard entry.offset.isMultiple(of: alignment) else { throw .misalignedTensor(name: entry.name, offset: entry.offset, alignment: alignment) }
            let end = try entry.checkedEndOffset()
            guard entry.offset >= headerEnd, end <= fileSize else {
                throw .tensorOutOfBounds(name: entry.name, offset: entry.offset, end: end, limit: fileSize)
            }
            byName[entry.name] = entry
        }
        let ordered = entries.sorted { $0.offset == $1.offset ? $0.name < $1.name : $0.offset < $1.offset }
        for idx in 1 ..< ordered.count where ordered[idx - 1].endOffset > ordered[idx].offset {
            throw .overlappingTensors(first: ordered[idx - 1].name, second: ordered[idx].name)
        }
        try validateCodebookTensors(byName, codebook: codebook)
        return (byName, ordered)
    }

    private static func validateCodebookTensors(
        _ byName: [String: NeutrinoFV51TensorEntry], codebook: NeutrinoFV51CodebookMetadata?
    ) throws(NeutrinoFV51Error) {
        guard let codebook else { return }
        for lutName in ["exp_lut_i8", "vocab_lut_i8"] {
            if let entry = byName[lutName], entry.dtype != .i8 || entry.shape != [codebook.lutEntries, codebook.vectorDim] {
                throw .invalidCodebook("\(lutName) expected i8 \([codebook.lutEntries, codebook.vectorDim])")
            }
        }
    }

    private static func validateTensorName(_ name: String) throws(NeutrinoFV51Error) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == name, !name.contains("\0"), !name.contains("..") else {
            throw .malformedHeader("invalid tensor name '\(name)'")
        }
    }

    private static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    private static func formatMagic(_ raw: RawSpan) -> String {
        let bytes = (0 ..< 8).map { raw.unsafeLoadUnaligned(fromByteOffset: $0, as: UInt8.self) }
        if bytes.allSatisfy({ (0x20 ... 0x7E).contains($0) }), let text = String(bytes: bytes, encoding: .ascii) { return text }
        return bytes.map { String(format: "%02x", $0) }.joined()
    }
}

extension NeutrinoFV51Container {
    public static func parse(
        fileURL: URL, under directory: URL, requiredAlignment: UInt64? = nil
    ) throws(NeutrinoFV51Error) -> (container: NeutrinoFV51Container, data: Data) {
        guard HubPathContainment.isContainedOrHubBlob(fileURL, under: directory),
              let path = HubPathContainment.canonicalPath(fileURL.path) else {
            throw .ioFailure("path '\(fileURL.path)' escapes model directory")
        }
        let data: Data
        do {
            let descriptor = try PosixIO.openRegularReadOnly(path: path)
            let info = try descriptor.stat()
            guard let count = Int(exactly: info.st_size), count >= Int(NeutrinoFV51Constants.prefixBytes) else {
                throw NeutrinoFV51Error.truncated(
                    expected: NeutrinoFV51Constants.prefixBytes, actual: UInt64(max(0, info.st_size))
                )
            }
            let mapping = Darwin.mmap(nil, count, PROT_READ, MAP_PRIVATE, descriptor.rawValue, 0)
            guard let mapping, mapping != MAP_FAILED else {
                throw NeutrinoFV51Error.ioFailure("mmap failed for \(fileURL.path)")
            }
            data = Data(bytesNoCopy: mapping, count: count, deallocator: .unmap)
        } catch let error as NeutrinoFV51Error {
            throw error
        } catch {
            throw NeutrinoFV51Error.ioFailure(error.localizedDescription)
        }
        return (try parse(data: data, requiredAlignment: requiredAlignment), data)
    }

    public static func encode(
        metadata: NeutrinoFV51Metadata, tensors: [NeutrinoFV51TensorPayload]
    ) throws(NeutrinoFV51Error) -> Data {
        try metadata.validate()
        try validateEncodeInputs(tensors)
        let alignment = metadata.alignment
        var payloadStart = NeutrinoFV51Constants.alignUp(NeutrinoFV51Constants.prefixBytes + 256, alignment: alignment) ?? alignment
        var jsonData = Data()
        var entries: [NeutrinoFV51TensorEntry] = []
        for _ in 0 ..< 6 {
            entries = try layoutEntries(tensors: tensors, startOffset: payloadStart, alignment: alignment)
            jsonData = try encodeWireHeader(metadata: metadata, entries: entries)
            let jsonLen = UInt64(jsonData.count)
            guard jsonLen <= NeutrinoFV51Constants.maxHeaderBytes,
                  let alignedNeeded = NeutrinoFV51Constants.alignUp(NeutrinoFV51Constants.prefixBytes + jsonLen, alignment: alignment) else {
                throw .headerTooLarge(length: jsonLen, limit: NeutrinoFV51Constants.maxHeaderBytes)
            }
            if alignedNeeded <= payloadStart { break }
            payloadStart = alignedNeeded
        }
        guard NeutrinoFV51Constants.prefixBytes + UInt64(jsonData.count) <= payloadStart else {
            throw .headerTooLarge(length: UInt64(jsonData.count), limit: NeutrinoFV51Constants.maxHeaderBytes)
        }
        var out = Data(NeutrinoFV51Constants.magicBytes)
        var headerLenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &headerLenLE) { out.append(contentsOf: $0) }
        out.append(jsonData)
        for (entry, item) in zip(entries, tensors) {
            if out.count < Int(entry.offset) { out.append(Data(count: Int(entry.offset) - out.count)) }
            out.append(item.payload)
        }
        return out
    }

    private static func validateEncodeInputs(_ tensors: [NeutrinoFV51TensorPayload]) throws(NeutrinoFV51Error) {
        guard !tensors.isEmpty else { throw .malformedHeader("empty tensor table") }
        var seen: Set<String> = []
        for item in tensors {
            try validateTensorName(item.name)
            guard seen.insert(item.name).inserted else { throw .duplicateTensor(name: item.name) }
            let probe = NeutrinoFV51TensorEntry(name: item.name, offset: 0, nbytes: UInt64(item.payload.count), dtype: item.dtype, shape: item.shape)
            let expected = try probe.expectedByteCount()
            guard UInt64(item.payload.count) == expected else {
                throw .byteSizeMismatch(name: item.name, expected: expected, actual: UInt64(item.payload.count))
            }
        }
    }

    private static func layoutEntries(
        tensors: [NeutrinoFV51TensorPayload], startOffset: UInt64, alignment: UInt64
    ) throws(NeutrinoFV51Error) -> [NeutrinoFV51TensorEntry] {
        var cursor = startOffset
        var entries: [NeutrinoFV51TensorEntry] = []
        entries.reserveCapacity(tensors.count)
        for item in tensors {
            guard let aligned = NeutrinoFV51Constants.alignUp(cursor, alignment: alignment) else { throw .offsetOverflow(name: item.name) }
            let entry = NeutrinoFV51TensorEntry(name: item.name, offset: aligned, nbytes: UInt64(item.payload.count), dtype: item.dtype, shape: item.shape)
            cursor = try entry.checkedEndOffset()
            entries.append(entry)
        }
        return entries
    }

    private static func decodeWireHeader(_ jsonData: Data) throws(NeutrinoFV51Error) -> NeutrinoFV51WireHeader {
        do { return try JSONDecoder().decode(NeutrinoFV51WireHeader.self, from: jsonData) }
        catch { throw NeutrinoFV51Error.malformedHeader(error.localizedDescription) }
    }

    private static func encodeWireHeader(metadata: NeutrinoFV51Metadata, entries: [NeutrinoFV51TensorEntry]) throws(NeutrinoFV51Error) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do { return try encoder.encode(NeutrinoFV51WireHeader(metadata: metadata, tensors: entries)) }
        catch { throw NeutrinoFV51Error.malformedHeader(error.localizedDescription) }
    }
}

private struct RawUnnamedTensor: Codable {
    let offset: UInt64
    let nbytes: UInt64
    let dtype: NeutrinoFV51DType
    let shape: [Int]
}

private struct NeutrinoFV51WireHeader: Codable {
    let format: String
    let version: Int?
    let alignment: UInt64?
    let avgBPW: Double?
    let bitsPerWeight: Double?
    let moeTierBPW: [Double]?
    let attnBits: [Int]?
    let codebook: NeutrinoFV51CodebookMetadata?
    let sideTensorCount: Int?
    let headMeta: NeutrinoFV51TierCounts?
    let embedMeta: NeutrinoFV51TierCounts?
    let tensors: [NeutrinoFV51TensorEntry]

    enum CodingKeys: String, CodingKey {
        case format, version, alignment, codebook, tensors
        case avgBPW = "avg_bpw", bitsPerWeight = "bits_per_weight", moeTierBPW = "moe_tier_bpw"
        case attnBits = "attn_bits", sideTensorCount = "n_side", headMeta = "head_meta", embedMeta = "embed_meta"
    }

    init(metadata: NeutrinoFV51Metadata, tensors: [NeutrinoFV51TensorEntry]) {
        (format, version, alignment) = (metadata.format, metadata.version, metadata.alignment)
        (avgBPW, bitsPerWeight, codebook) = (metadata.bitRate?.averageBPW, nil, metadata.bitRate?.codebook)
        moeTierBPW = metadata.bitRate.flatMap { $0.moeTierBPW.isEmpty ? nil : $0.moeTierBPW }
        attnBits = metadata.bitRate.flatMap { $0.attnBits.isEmpty ? nil : $0.attnBits }
        (sideTensorCount, headMeta, embedMeta, self.tensors) = (metadata.sideTensorCount, metadata.headMeta, metadata.embedMeta, tensors)
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        format = try c.decode(String.self, forKey: .format)
        (version, alignment) = (try c.decodeIfPresent(Int.self, forKey: .version), try c.decodeIfPresent(UInt64.self, forKey: .alignment))
        (avgBPW, bitsPerWeight) = (try c.decodeIfPresent(Double.self, forKey: .avgBPW), try c.decodeIfPresent(Double.self, forKey: .bitsPerWeight))
        (moeTierBPW, attnBits) = (try c.decodeIfPresent([Double].self, forKey: .moeTierBPW), try c.decodeIfPresent([Int].self, forKey: .attnBits))
        (codebook, sideTensorCount) = (try c.decodeIfPresent(NeutrinoFV51CodebookMetadata.self, forKey: .codebook), try c.decodeIfPresent(Int.self, forKey: .sideTensorCount))
        (headMeta, embedMeta) = (try c.decodeIfPresent(NeutrinoFV51TierCounts.self, forKey: .headMeta), try c.decodeIfPresent(NeutrinoFV51TierCounts.self, forKey: .embedMeta))
        if let list = try? c.decode([NeutrinoFV51TensorEntry].self, forKey: .tensors) {
            tensors = list
        } else {
            let map = try c.decode([String: RawUnnamedTensor].self, forKey: .tensors)
            tensors = map.keys.sorted().compactMap { k in map[k].map { NeutrinoFV51TensorEntry(name: k, offset: $0.offset, nbytes: $0.nbytes, dtype: $0.dtype, shape: $0.shape) } }
        }
    }

    func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(format, forKey: .format)
        try c.encodeIfPresent(version, forKey: .version); try c.encodeIfPresent(alignment, forKey: .alignment)
        try c.encodeIfPresent(avgBPW, forKey: .avgBPW); try c.encodeIfPresent(moeTierBPW, forKey: .moeTierBPW)
        try c.encodeIfPresent(attnBits, forKey: .attnBits); try c.encodeIfPresent(codebook, forKey: .codebook)
        try c.encodeIfPresent(sideTensorCount, forKey: .sideTensorCount)
        try c.encodeIfPresent(headMeta, forKey: .headMeta); try c.encodeIfPresent(embedMeta, forKey: .embedMeta)
        let map = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, RawUnnamedTensor(offset: $0.offset, nbytes: $0.nbytes, dtype: $0.dtype, shape: $0.shape)) })
        try c.encode(map, forKey: .tensors)
    }

    func toMetadata() -> NeutrinoFV51Metadata {
        let bpw = avgBPW ?? bitsPerWeight
        let bitRate = (bpw != nil || moeTierBPW != nil || attnBits != nil || codebook != nil)
            ? NeutrinoFV51BitRateMetadata(averageBPW: bpw, moeTierBPW: moeTierBPW ?? [], attnBits: attnBits ?? [], codebook: codebook) : nil
        let side = (sideTensorCount != nil || headMeta != nil || embedMeta != nil)
            ? NeutrinoFV51SideMetadata(sideTensorCount: sideTensorCount, headMeta: headMeta, embedMeta: embedMeta) : nil
        return NeutrinoFV51Metadata(
            format: format, version: version ?? NeutrinoFV51Constants.supportedVersion,
            alignment: alignment ?? NeutrinoFV51Constants.defaultAlignment, bitRate: bitRate, side: side
        )
    }
}
