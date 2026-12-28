import Foundation

public struct ExpertPrefetchByteRange: Sendable, Equatable, Hashable, Codable {
    public static let pageAlignment: UInt64 = 16_384

    public let key: ExpertKey
    public let offset: UInt64
    public let length: UInt64
    public let alignedOffset: UInt64
    public let alignedLength: UInt64

    public var isPageAligned: Bool {
        alignedLength > 0 && alignedOffset % Self.pageAlignment == 0 && alignedLength % Self.pageAlignment == 0
    }

    public var alignedEnd: UInt64 { alignedOffset + alignedLength }

    public static func aligned(
        key: ExpertKey,
        offset: UInt64,
        length: UInt64,
        alignment: UInt64 = pageAlignment
    ) -> ExpertPrefetchByteRange? {
        guard length > 0, alignment > 0 else { return nil }
        let alignedStart = (offset / alignment) * alignment
        let (rawEnd, ov1) = offset.addingReportingOverflow(length)
        guard !ov1 else { return nil }
        let (rounded, ov2) = rawEnd.addingReportingOverflow(alignment - 1)
        guard !ov2 else { return nil }
        let alignedFinish = (rounded / alignment) * alignment
        guard alignedFinish <= UInt64(Int64.max), alignedFinish > alignedStart else { return nil }
        return ExpertPrefetchByteRange(
            key: key, offset: offset, length: length,
            alignedOffset: alignedStart, alignedLength: alignedFinish - alignedStart
        )
    }

    public static func fromFixedRecord(header: FixedRecordExpertPackHeader, layer: Int, expert: Int) -> ExpertPrefetchByteRange? {
        fromSignedSpan(key: ExpertKey(layer: layer, expert: expert), span: header.recordRange(layer: layer, expert: expert))
    }

    public static func fromStrx(header: StrxPackHeader, layer: Int, expert: Int) -> ExpertPrefetchByteRange? {
        fromSignedSpan(key: ExpertKey(layer: layer, expert: expert), span: header.expertRange(layer: layer, expert: expert))
    }

    private static func fromSignedSpan(key: ExpertKey, span: Range<Int64>?) -> ExpertPrefetchByteRange? {
        guard let span, span.lowerBound >= 0, span.upperBound > span.lowerBound else { return nil }
        return aligned(key: key, offset: UInt64(span.lowerBound), length: UInt64(span.upperBound - span.lowerBound))
    }
}

public struct ExpertPrefetchBudget: Sendable, Equatable, Codable {
    public let maxSlots: Int
    public let maxBytes: ByteCount
    public let cacheSlotCapacity: Int
    public let protectCurrentLayerSlots: Bool

    public init(maxSlots: Int, maxBytes: ByteCount, cacheSlotCapacity: Int = Int.max, protectCurrentLayerSlots: Bool = true) {
        self.maxSlots = max(0, maxSlots)
        self.maxBytes = max(.zero, maxBytes)
        self.cacheSlotCapacity = max(0, cacheSlotCapacity)
        self.protectCurrentLayerSlots = protectCurrentLayerSlots
    }
}

public struct ExpertPrefetchConfig: Sendable, Equatable, Codable {
    public static let maxSupportedLayers = 512

    public let layerCount: Int
    public let expertsPerLayer: Int
    public let defaultTopK: Int
    public let defaultExpertBytes: ByteCount
    public let budget: ExpertPrefetchBudget

    public init(
        layerCount: Int,
        expertsPerLayer: Int,
        defaultTopK: Int = 4,
        defaultExpertBytes: ByteCount = ByteCount(Int64(ExpertPrefetchByteRange.pageAlignment)),
        budget: ExpertPrefetchBudget
    ) {
        self.layerCount = max(0, min(layerCount, Self.maxSupportedLayers))
        self.expertsPerLayer = max(0, expertsPerLayer)
        self.defaultTopK = max(0, defaultTopK)
        self.defaultExpertBytes = max(.zero, defaultExpertBytes)
        self.budget = budget
    }
}

extension ExpertPrefetchByteRange {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let offset = try c.decode(UInt64.self, forKey: .offset)
        let length = try c.decode(UInt64.self, forKey: .length)
        let start = try c.decode(UInt64.self, forKey: .alignedOffset)
        let bytes = try c.decode(UInt64.self, forKey: .alignedLength)
        let (end, overflow) = start.addingReportingOverflow(bytes)
        guard !overflow, end <= UInt64(Int64.max), start <= offset, offset < end,
              length > 0, length <= end - offset else {
            throw DecodingError.dataCorruptedError(
                forKey: .alignedLength, in: c, debugDescription: "Expert payload exceeds its aligned file range")
        }
        try self.init(
            key: c.decode(ExpertKey.self, forKey: .key),
            offset: offset, length: length, alignedOffset: start, alignedLength: bytes)
    }
}

extension ExpertPrefetchBudget {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let slots = try c.decode(Int.self, forKey: .maxSlots)
        let bytes = try c.decode(ByteCount.self, forKey: .maxBytes)
        let capacity = try c.decode(Int.self, forKey: .cacheSlotCapacity)
        guard slots >= 0, bytes >= .zero, capacity >= 0 else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Negative expert prefetch budget"))
        }
        try self.init(
            maxSlots: slots, maxBytes: bytes, cacheSlotCapacity: capacity,
            protectCurrentLayerSlots: c.decode(Bool.self, forKey: .protectCurrentLayerSlots))
    }
}

extension ExpertPrefetchConfig {
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let layers = try c.decode(Int.self, forKey: .layerCount)
        let experts = try c.decode(Int.self, forKey: .expertsPerLayer)
        let topK = try c.decode(Int.self, forKey: .defaultTopK)
        let bytes = try c.decode(ByteCount.self, forKey: .defaultExpertBytes)
        guard (0 ... Self.maxSupportedLayers).contains(layers), experts >= 0, topK >= 0, bytes >= .zero else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Invalid expert prefetch dimensions"))
        }
        try self.init(
            layerCount: layers, expertsPerLayer: experts, defaultTopK: topK,
            defaultExpertBytes: bytes, budget: c.decode(ExpertPrefetchBudget.self, forKey: .budget))
    }
}
