import Foundation

public struct StrxLayerEntry: Sendable, Equatable {
    public let fileOffset: UInt64
    public let gateBytes: UInt64
    public let upBytes: UInt64
    public let downBytes: UInt64

    public init(fileOffset: UInt64, gateBytes: UInt64, upBytes: UInt64, downBytes: UInt64) {
        self.fileOffset = fileOffset
        self.gateBytes = gateBytes
        self.upBytes = upBytes
        self.downBytes = downBytes
    }

    public var expertBytes: UInt64 {
        let (sum1, ov1) = gateBytes.addingReportingOverflow(upBytes)
        let (sum2, ov2) = sum1.addingReportingOverflow(downBytes)
        return (ov1 || ov2) ? UInt64.max : sum2
    }
}

public struct StrxPackHeader: Sendable, Equatable {
    public static let magicWord: UInt32 = 0x5852_5453
    public static let v1Version: UInt32 = 1
    public static let currentVersion: UInt32 = 2
    public static let fixedPrefixBytes = 64
    public static let layerEntryBytes = 32
    public static let alignmentBytes = 16_384

    public let version: UInt32
    public let layerCount: Int
    public let expertsPerLayer: Int
    public let sourceTotalBytes: UInt64
    public let layers: [StrxLayerEntry]

    public init(
        version: UInt32 = currentVersion,
        expertsPerLayer: Int,
        sourceTotalBytes: UInt64,
        layers: [StrxLayerEntry]
    ) {
        self.version = version
        self.layerCount = layers.count
        self.expertsPerLayer = expertsPerLayer
        self.sourceTotalBytes = sourceTotalBytes
        self.layers = layers
    }

    public var headerBytes: Int {
        Self.alignedHeaderBytes(layerCount: layerCount) ?? Self.alignmentBytes
    }

    public var expectedFileBytes: Int64? {
        guard !layers.isEmpty, expertsPerLayer > 0 else { return nil }
        var maxEnd: UInt64 = UInt64(headerBytes)
        for entry in layers {
            guard entry.expertBytes > 0, entry.expertBytes < UInt64.max else { return nil }
            let (layerPayload, ov1) = entry.expertBytes.multipliedReportingOverflow(by: UInt64(expertsPerLayer))
            let (end, ov2) = entry.fileOffset.addingReportingOverflow(layerPayload)
            guard !ov1, !ov2, let aligned = Self.alignUp64(end) else { return nil }
            if aligned > maxEnd { maxEnd = aligned }
        }
        return Int64(exactly: maxEnd)
    }

    public func expertRange(layer: Int, expert: Int) -> Range<Int64>? {
        guard layer >= 0, layer < layers.count, expert >= 0, expert < expertsPerLayer else { return nil }
        let entry = layers[layer]
        let stride = entry.expertBytes
        guard stride > 0, stride < UInt64.max else { return nil }
        let (delta, ov1) = stride.multipliedReportingOverflow(by: UInt64(expert))
        let (start, ov2) = entry.fileOffset.addingReportingOverflow(delta)
        let (end, ov3) = start.addingReportingOverflow(stride)
        guard !ov1, !ov2, !ov3, let s64 = Int64(exactly: start), let e64 = Int64(exactly: end) else {
            return nil
        }
        return s64 ..< e64
    }

    public static func alignedHeaderBytes(layerCount: Int) -> Int? {
        guard layerCount > 0 else { return nil }
        let (entriesBytes, ov1) = layerCount.multipliedReportingOverflow(by: layerEntryBytes)
        guard !ov1 else { return nil }
        let (raw, ov2) = fixedPrefixBytes.addingReportingOverflow(entriesBytes)
        guard !ov2 else { return nil }
        let (added, ov3) = raw.addingReportingOverflow(alignmentBytes - 1)
        guard !ov3 else { return nil }
        return (added / alignmentBytes) * alignmentBytes
    }

    public static func alignUp64(_ value: UInt64) -> UInt64? {
        let align = UInt64(alignmentBytes)
        let (added, ov) = value.addingReportingOverflow(align - 1)
        guard !ov else { return nil }
        return (added / align) * align
    }
}

extension StrxPackHeader {
    public func encode() -> Data {
        let totalHeader = headerBytes
        var data = Data()
        data.reserveCapacity(totalHeader)
        appendLE(Self.magicWord, to: &data)
        appendLE(version, to: &data)
        appendLE(UInt32(clamping: layerCount), to: &data)
        appendLE(UInt32(clamping: expertsPerLayer), to: &data)
        appendLE(sourceTotalBytes, to: &data)
        data.append(Data(count: Self.fixedPrefixBytes - data.count))
        for entry in layers {
            appendLE(entry.fileOffset, to: &data)
            appendLE(entry.gateBytes, to: &data)
            appendLE(entry.upBytes, to: &data)
            appendLE(entry.downBytes, to: &data)
        }
        if data.count < totalHeader {
            data.append(Data(count: totalHeader - data.count))
        }
        return data
    }

    public static func decode(from data: Data, fileSize: Int64) throws(FixedRecordPackError) -> StrxPackHeader {
        try decode(from: data.bytes, fileSize: fileSize)
    }

    public static func decode(from raw: RawSpan, fileSize: Int64) throws(FixedRecordPackError) -> StrxPackHeader {
        guard raw.byteCount >= fixedPrefixBytes else {
            throw .truncatedHeader(expected: fixedPrefixBytes, actual: raw.byteCount)
        }
        let magic: UInt32 = loadLE(raw, at: 0)
        guard magic == magicWord else { throw .badMagic }
        let version: UInt32 = loadLE(raw, at: 4)
        guard version == v1Version || version == currentVersion else {
            throw .unsupportedVersion(version)
        }
        let layerCount = Int(loadLE(raw, at: 8) as UInt32)
        let expertsPerLayer = Int(loadLE(raw, at: 12) as UInt32)
        let sourceTotalBytes: UInt64 = loadLE(raw, at: 16)
        guard layerCount > 0, expertsPerLayer > 0 else {
            throw .invalidDimensions(layerCount: layerCount, expertsPerLayer: expertsPerLayer)
        }
        guard let minBytes = alignedHeaderBytes(layerCount: layerCount) else { throw .integerOverflow }
        let requiredRaw = fixedPrefixBytes + layerCount * layerEntryBytes
        guard raw.byteCount >= requiredRaw else {
            throw .truncatedHeader(expected: requiredRaw, actual: raw.byteCount)
        }
        var layers: [StrxLayerEntry] = []
        layers.reserveCapacity(layerCount)
        for index in 0 ..< layerCount {
            let base = fixedPrefixBytes + index * layerEntryBytes
            let entry = StrxLayerEntry(
                fileOffset: loadLE(raw, at: base),
                gateBytes: loadLE(raw, at: base + 8),
                upBytes: loadLE(raw, at: base + 16),
                downBytes: loadLE(raw, at: base + 24)
            )
            guard entry.expertBytes > 0, entry.expertBytes < UInt64.max, entry.fileOffset >= UInt64(minBytes) else {
                throw .invalidFieldLayout("invalid STRX layer \(index)")
            }
            layers.append(entry)
        }
        let header = StrxPackHeader(
            version: version,
            expertsPerLayer: expertsPerLayer,
            sourceTotalBytes: sourceTotalBytes,
            layers: layers
        )
        guard let expected = header.expectedFileBytes else { throw .integerOverflow }
        if fileSize < expected {
            throw .truncatedFile(expected: expected, actual: fileSize)
        }
        return header
    }

    private static func loadLE<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, at offset: Int) -> T {
        T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: offset, as: T.self))
    }

    private func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
