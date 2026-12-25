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

    private static func valueTypeCode(_ value: GGUFValue, key: String) -> UInt32 {
        switch value {
        case .int: 11
        case .uint: key == "general.alignment" ? 4 : 10
        case .float: 12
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
        case .int(let v): put(v, into: &out)
        case .uint(let v):
            if key == "general.alignment" { put(UInt32(v), into: &out) } else { put(v, into: &out) }
        case .float(let v): put(v.bitPattern, into: &out)
        case .bool(let v): put(v ? UInt8(1) : UInt8(0), into: &out)
        case .string(let v): putString(v, into: &out)
        case .array(let items):
            guard depth < 4 else {
                throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' exceeds max depth 4")
            }
            guard let first = items.first else {
                throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' cannot be empty")
            }
            let elementCode = valueTypeCode(first, key: "")
            for item in items where valueTypeCode(item, key: "") != elementCode {
                throw .invalidRequestStructure(details: "GGUF metadata array '\(key)' has mixed value types")
            }
            put(elementCode, into: &out)
            put(UInt64(items.count), into: &out)
            for item in items { try putValuePayload(item, key: "", depth: depth + 1, into: &out) }
        }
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
