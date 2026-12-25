import Foundation

public struct GGUFWriterTensor: Sendable, Equatable {
    public let name: String
    public let type: GGMLType
    public let dims: [Int]
    public let payload: Data

    public init(name: String, type: GGMLType, dims: [Int], payload: Data) {
        self.name = name
        self.type = type
        self.dims = dims
        self.payload = payload
    }
}

public struct GGUFWriterCore: Sendable {
    public static let version: UInt32 = 3
    public static let defaultAlignment = 32
    public static let maxAlignment = 1 << 20

    public let alignment: Int
    private var metadataEntries: [(key: String, value: GGUFValue)] = []
    private var metadataKeys: Set<String> = []
    private var tensorEntries: [GGUFWriterTensor] = []
    private var tensorNames: Set<String> = []

    public init(alignment: Int = defaultAlignment) throws(BasaltError) {
        guard alignment > 0, alignment <= Self.maxAlignment, (alignment & (alignment - 1)) == 0 else {
            throw .invalidRequestStructure(details: "GGUF alignment must be a power of 2 in 1...\(Self.maxAlignment), got \(alignment)")
        }
        self.alignment = alignment
    }

    public mutating func setMetadata(_ key: String, _ value: GGUFValue) throws(BasaltError) {
        guard !key.isEmpty else {
            throw .invalidRequestStructure(details: "GGUF metadata key cannot be empty")
        }
        if key == "general.alignment" {
            guard case .uint(let raw) = value, raw == UInt64(alignment) else {
                throw .invalidRequestStructure(details: "GGUF general.alignment must match writer alignment \(alignment)")
            }
        }
        if case .array(let items) = value, items.isEmpty {
            throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' cannot be empty")
        }
        if metadataKeys.contains(key) {
            if let index = metadataEntries.firstIndex(where: { $0.key == key }) {
                metadataEntries[index] = (key, value)
            }
        } else {
            metadataKeys.insert(key)
            metadataEntries.append((key, value))
        }
    }

    public mutating func appendTensor(_ tensor: GGUFWriterTensor) throws(BasaltError) {
        guard !tensor.name.isEmpty else {
            throw .invalidRequestStructure(details: "GGUF tensor name cannot be empty")
        }
        guard !tensorNames.contains(tensor.name) else {
            throw .invalidRequestStructure(details: "Duplicate GGUF tensor name '\(tensor.name)'")
        }
        let expectedBytes = try Self.expectedByteCount(dims: tensor.dims, type: tensor.type, name: tensor.name)
        guard tensor.payload.count == expectedBytes else {
            throw .invalidRequestStructure(details: "GGUF tensor '\(tensor.name)' payload size \(tensor.payload.count) != expected \(expectedBytes)")
        }
        tensorNames.insert(tensor.name)
        tensorEntries.append(tensor)
    }

    public func finalize() throws(BasaltError) -> Data {
        var entries = metadataEntries
        if !metadataKeys.contains("general.alignment") {
            entries.insert(("general.alignment", .uint(UInt64(alignment))), at: 0)
        }
        var out = Data()
        Self.put(GGUFFile.magic, into: &out)
        Self.put(Self.version, into: &out)
        Self.put(UInt64(tensorEntries.count), into: &out)
        Self.put(UInt64(entries.count), into: &out)
        for entry in entries {
            Self.putString(entry.key, into: &out)
            try Self.putValue(entry.value, key: entry.key, depth: 0, into: &out)
        }
        var relativeOffset = 0
        for tensor in tensorEntries {
            Self.putString(tensor.name, into: &out)
            Self.put(UInt32(tensor.dims.count), into: &out)
            for dim in tensor.dims { Self.put(UInt64(dim), into: &out) }
            Self.put(tensor.type.rawValue, into: &out)
            Self.put(UInt64(relativeOffset), into: &out)
            relativeOffset = try Self.alignedSize(relativeOffset, adding: tensor.payload.count, alignment: alignment)
        }
        let headerPad = Self.paddingBytes(for: out.count, alignment: alignment)
        if headerPad > 0 { out.append(contentsOf: [UInt8](repeating: 0, count: headerPad)) }
        for tensor in tensorEntries {
            out.append(tensor.payload)
            let tensorPad = Self.paddingBytes(for: tensor.payload.count, alignment: alignment)
            if tensorPad > 0 { out.append(contentsOf: [UInt8](repeating: 0, count: tensorPad)) }
        }
        return out
    }

    public static func encode(
        metadata: [(key: String, value: GGUFValue)] = [],
        tensors: [GGUFWriterTensor],
        alignment: Int = defaultAlignment
    ) throws(BasaltError) -> Data {
        var writer = try GGUFWriterCore(alignment: alignment)
        for entry in metadata { try writer.setMetadata(entry.key, entry.value) }
        for tensor in tensors { try writer.appendTensor(tensor) }
        return try writer.finalize()
    }
}

extension GGUFWriterCore {
    static func validateTensorPayload(dims: [Int], type: GGMLType, payloadCount: Int, name: String) throws(BasaltError) -> Int {
        let expected = try expectedByteCount(dims: dims, type: type, name: name)
        guard payloadCount == expected else {
            throw .invalidRequestStructure(details: "GGUF tensor '\(name)' payload size \(payloadCount) != expected \(expected)")
        }
        return expected
    }

    static func paddingCount(for size: Int, alignment: Int) -> Int { paddingBytes(for: size, alignment: alignment) }
    static func appendValue(_ value: GGUFValue, key: String, depth: Int, into out: inout Data) throws(BasaltError) { try putValue(value, key: key, depth: depth, into: &out) }
    static func appendString(_ text: String, into out: inout Data) { putString(text, into: &out) }
    static func appendInt<T: FixedWidthInteger>(_ value: T, into out: inout Data) { put(value, into: &out) }

    private static func expectedByteCount(dims: [Int], type: GGMLType, name: String) throws(BasaltError) -> Int {
        guard (1 ... 4).contains(dims.count) else {
            throw .invalidRequestStructure(details: "GGUF tensor '\(name)' rank must be in 1...4, got \(dims.count)")
        }
        var total = 1
        for dim in dims {
            guard dim > 0 else {
                throw .invalidRequestStructure(details: "GGUF tensor '\(name)' dimensions must be positive")
            }
            let (prod, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .invalidRequestStructure(details: "GGUF tensor '\(name)' element count overflows")
            }
            total = prod
        }
        let (elements, bytes) = type.block
        guard total % elements == 0 else {
            throw .invalidRequestStructure(details: "GGUF tensor '\(name)' count \(total) is not a multiple of \(elements)")
        }
        let (expected, overflow) = (total / elements).multipliedReportingOverflow(by: bytes)
        guard !overflow else {
            throw .invalidRequestStructure(details: "GGUF tensor '\(name)' byte size overflows")
        }
        return expected
    }

    private static func alignedSize(_ base: Int, adding length: Int, alignment: Int) throws(BasaltError) -> Int {
        let (end, endOverflow) = base.addingReportingOverflow(length)
        guard !endOverflow else {
            throw .invalidRequestStructure(details: "GGUF tensor data offset overflows")
        }
        let pad = paddingBytes(for: end, alignment: alignment)
        let (aligned, padOverflow) = end.addingReportingOverflow(pad)
        guard !padOverflow else {
            throw .invalidRequestStructure(details: "GGUF aligned tensor data offset overflows")
        }
        return aligned
    }

    private static func paddingBytes(for size: Int, alignment: Int) -> Int {
        let remainder = size % alignment
        return remainder == 0 ? 0 : alignment - remainder
    }

    private static let uint32KeySuffixes = [
        ".block_count", ".embedding_length", ".feed_forward_length",
        ".context_length", ".head_count", ".head_count_kv",
        ".key_length", ".value_length",
    ]
    private static let uint32ExactKeys: Set<String> = [
        "general.alignment", "general.file_type",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
    ]
    private static let float32KeySuffixes = [
        ".layer_norm_rms_epsilon", ".rope.freq_base",
    ]
    private static let int32KeyNames: Set<String> = [
        "tokenizer.ggml.token_type",
    ]

    private static func isUInt32Key(_ key: String) -> Bool {
        uint32ExactKeys.contains(key) || uint32KeySuffixes.contains(where: { key.hasSuffix($0) })
    }

    private static func isInt32Key(_ key: String) -> Bool {
        int32KeyNames.contains(key)
    }

    private static func isFloat32Key(_ key: String) -> Bool {
        float32KeySuffixes.contains(where: { key.hasSuffix($0) })
    }

    private static func valueTypeCode(_ value: GGUFValue, key: String) -> UInt32 {
        switch value {
        case .int: isInt32Key(key) ? 5 : 11
        case .uint: isUInt32Key(key) ? 4 : 10
        case .float: isFloat32Key(key) ? 6 : 12
        case .bool: 7
        case .string: 8
        case .array: 9
        }
    }

    private static func putValue(_ value: GGUFValue, key: String, depth: Int, into out: inout Data) throws(BasaltError) {
        let typeCode = valueTypeCode(value, key: key)
        put(typeCode, into: &out)
        try putValuePayload(value, key: key, depth: depth, into: &out)
    }

    private static func putValuePayload(_ value: GGUFValue, key: String, depth: Int, into out: inout Data) throws(BasaltError) {
        switch value {
        case .int(let v): try putIntValue(v, key: key, into: &out)
        case .uint(let v): try putUIntValue(v, key: key, into: &out)
        case .float(let v): try putFloatValue(v, key: key, into: &out)
        case .bool(let v): put(v ? UInt8(1) : UInt8(0), into: &out)
        case .string(let v): putString(v, into: &out)
        case .array(let items): try putArrayValue(items, key: key, depth: depth, into: &out)
        }
    }

    private static func putIntValue(_ v: Int64, key: String, into out: inout Data) throws(BasaltError) {
        guard isInt32Key(key) else { put(v, into: &out); return }
        guard let narrow = Int32(exactly: v) else {
            throw .invalidRequestStructure(details: "GGUF metadata '\(key)' value \(v) exceeds Int32 range")
        }
        put(narrow, into: &out)
    }

    private static func putUIntValue(_ v: UInt64, key: String, into out: inout Data) throws(BasaltError) {
        guard isUInt32Key(key) else { put(v, into: &out); return }
        guard let narrow = UInt32(exactly: v) else {
            throw .invalidRequestStructure(details: "GGUF metadata '\(key)' value \(v) exceeds UInt32.max")
        }
        put(narrow, into: &out)
    }

    private static func putFloatValue(_ v: Double, key: String, into out: inout Data) throws(BasaltError) {
        guard isFloat32Key(key) else { put(v.bitPattern, into: &out); return }
        let f32 = Float(v)
        guard f32.isFinite else {
            throw .invalidRequestStructure(details: "GGUF metadata '\(key)' value \(v) is not finite Float32")
        }
        put(f32.bitPattern, into: &out)
    }

    private static func putArrayValue(_ items: [GGUFValue], key: String, depth: Int, into out: inout Data) throws(BasaltError) {
        guard depth < 4 else {
            throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' exceeds max depth 4")
        }
        guard let first = items.first else {
            throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' cannot be empty")
        }
        let elementKey = isInt32Key(key) ? key : ""
        let elementCode = valueTypeCode(first, key: elementKey)
        for item in items where valueTypeCode(item, key: elementKey) != elementCode {
            throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' has mixed value types")
        }
        put(elementCode, into: &out)
        put(UInt64(items.count), into: &out)
        for item in items { try putValuePayload(item, key: elementKey, depth: depth + 1, into: &out) }
    }

    private static func putString(_ text: String, into out: inout Data) {
        let utf8 = Array(text.utf8)
        put(UInt64(utf8.count), into: &out)
        out.append(contentsOf: utf8)
    }

    private static func put<T: FixedWidthInteger>(_ value: T, into out: inout Data) {
        withUnsafeBytes(of: value.littleEndian) { out.append(contentsOf: $0) }
    }
}
