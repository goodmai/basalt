import Foundation

public struct STRMRouterMask: Sendable, Equatable {
    public static let magicBytes: [UInt8] = Array("STRM".utf8)
    public static let expectedVersion: UInt32 = 1

    public let numLayers: Int
    public let numExperts: Int
    public let mask: [UInt8]

    public init(numLayers: Int, numExperts: Int, mask: [UInt8]) throws(BasaltError) {
        guard numLayers > 0, numExperts > 0, mask.count == numLayers * numExperts else {
            throw .invalidRequestStructure(
                details: "STRM mask size mismatch: expected \(numLayers * numExperts), got \(mask.count)"
            )
        }
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.mask = mask
    }

    public static func parse(url: URL) throws(BasaltError) -> STRMRouterMask {
        let data: Data
        do {
            data = try Data(contentsOf: url, options: [.mappedIfSafe])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
        return try parse(data: data)
    }

    public static func parse(data: Data) throws(BasaltError) -> STRMRouterMask {
        guard data.count >= 16, Array(data.prefix(4)) == magicBytes else {
            throw .invalidRequestStructure(details: "Not a valid .strm REAP router mask binary")
        }
        let version = readLE32(data, at: 4)
        guard version == expectedVersion else {
            throw .invalidRequestStructure(details: "Unsupported .strm version \(version)")
        }
        let layers = Int(readLE32(data, at: 8))
        let experts = Int(readLE32(data, at: 12))
        guard layers > 0, experts > 0, data.count == 16 + layers * experts else {
            throw .invalidRequestStructure(details: "Corrupt .strm dimensions \(layers)x\(experts) for \(data.count) bytes")
        }
        return try STRMRouterMask(numLayers: layers, numExperts: experts, mask: Array(data.dropFirst(16)))
    }

    public func encode() -> Data {
        var data = Data(count: 16 + mask.count)
        data.replaceSubrange(0 ..< 4, with: Self.magicBytes)
        Self.writeLE32(Self.expectedVersion, to: &data, at: 4)
        Self.writeLE32(UInt32(numLayers), to: &data, at: 8)
        Self.writeLE32(UInt32(numExperts), to: &data, at: 12)
        data.replaceSubrange(16 ..< (16 + mask.count), with: mask)
        return data
    }

    public func isExpertAllowed(layer: Int, expert: Int) -> Bool {
        guard (0 ..< numLayers).contains(layer), (0 ..< numExperts).contains(expert) else {
            return true
        }
        return mask[layer * numExperts + expert] != 0
    }

    public func applyBias(logits: inout [Float], layer: Int, prunedPenalty: Float = -1e9) {
        let count = min(logits.count, numExperts)
        guard (0 ..< numLayers).contains(layer) else { return }
        let base = layer * numExperts
        for e in 0 ..< count where mask[base + e] == 0 {
            logits[e] = prunedPenalty
        }
    }

    public func keptFraction(layer: Int) -> Double {
        guard (0 ..< numLayers).contains(layer), numExperts > 0 else { return 1.0 }
        let base = layer * numExperts
        let kept = (0 ..< numExperts).reduce(0) { $0 + (mask[base + $1] != 0 ? 1 : 0) }
        return Double(kept) / Double(numExperts)
    }

    private static func readLE32(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    private static func writeLE32(_ value: UInt32, to data: inout Data, at offset: Int) {
        data[offset] = UInt8(value & 0xFF)
        data[offset + 1] = UInt8((value >> 8) & 0xFF)
        data[offset + 2] = UInt8((value >> 16) & 0xFF)
        data[offset + 3] = UInt8((value >> 24) & 0xFF)
    }
}

public struct DraftVocabRemap: Sendable, Equatable {
    public let keptTokenIDs: [Int]
    public let oldToNewID: [Int: Int]
    public let removedCount: Int

    public init(keptTokenIDs: [Int], oldToNewID: [Int: Int], removedCount: Int) {
        self.keptTokenIDs = keptTokenIDs
        self.oldToNewID = oldToNewID
        self.removedCount = removedCount
    }
}

public enum ZeroCJKDraftVocabBuilder {
    public static func isCJKScalar(_ scalar: UnicodeScalar) -> Bool {
        switch scalar.value {
        case 0x3400 ... 0x4DBF,
             0x4E00 ... 0x9FFF,
             0xF900 ... 0xFAFF,
             0x20000 ... 0x2A6DF,
             0x2A700 ... 0x2CEAF,
             0x2F800 ... 0x2FA1F:
            return true
        default:
            return false
        }
    }

    public static func containsCJK(_ text: String) -> Bool {
        text.unicodeScalars.contains(where: isCJKScalar)
    }

    public static func buildRemapTable(tokens: [String], alwaysKeepIDs: Set<Int> = []) -> DraftVocabRemap {
        var kept: [Int] = []
        var mapping: [Int: Int] = [:]
        var removed = 0
        for (oldID, piece) in tokens.enumerated() {
            if alwaysKeepIDs.contains(oldID) || !containsCJK(piece) {
                mapping[oldID] = kept.count
                kept.append(oldID)
            } else {
                removed += 1
            }
        }
        return DraftVocabRemap(keptTokenIDs: kept, oldToNewID: mapping, removedCount: removed)
    }
}

public struct LoopRequestControls: Sendable, Codable, Equatable {
    public var repeatMin: Int?
    public var repeatMax: Int?
    public var loopKey: String?

    enum CodingKeys: String, CodingKey {
        case repeatMin = "repeat_min"
        case repeatMax = "repeat_max"
        case loopKey = "loop_key"
    }

    public init(repeatMin: Int? = nil, repeatMax: Int? = nil, loopKey: String? = nil) {
        self.repeatMin = repeatMin
        self.repeatMax = repeatMax
        self.loopKey = loopKey
    }

    public func validate() throws(BasaltError) {
        if let lo = repeatMin, !(1 ... 16).contains(lo) {
            throw .invalidRequestStructure(details: "repeat_min must be in 1...16, got \(lo)")
        }
        if let hi = repeatMax, !(1 ... 16).contains(hi) {
            throw .invalidRequestStructure(details: "repeat_max must be in 1...16, got \(hi)")
        }
        if let lo = repeatMin, let hi = repeatMax, lo > hi {
            throw .invalidRequestStructure(details: "repeat_min (\(lo)) must not exceed repeat_max (\(hi))")
        }
        if let key = loopKey, key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .invalidRequestStructure(details: "loop_key must not be whitespace-only")
        }
    }

    public func environmentDictionary() -> [String: String] {
        var env: [String: String] = [:]
        if let lo = repeatMin { env["STRATA_LOOP_REPEAT_MIN"] = String(lo) }
        if let hi = repeatMax { env["STRATA_LOOP_REPEAT_MAX"] = String(hi) }
        if let key = loopKey, !key.isEmpty { env["STRATA_LOOP_KEY"] = key }
        return env
    }
}
