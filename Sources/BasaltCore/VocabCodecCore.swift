import Foundation

public struct VocabScriptRange: Hashable, Sendable, Codable {
    public let lowerBound: UInt32
    public let upperBound: UInt32

    public init(_ range: ClosedRange<UInt32>) {
        self.lowerBound = range.lowerBound
        self.upperBound = range.upperBound
    }

    public func contains(_ scalar: UnicodeScalar) -> Bool {
        scalar.value >= lowerBound && scalar.value <= upperBound
    }
}

public struct VocabScriptProfile: Hashable, Sendable, Codable {
    public let allowsAll: Bool
    public let ranges: Set<VocabScriptRange>

    public init(allowsAll: Bool = false, ranges: Set<VocabScriptRange> = []) {
        self.allowsAll = allowsAll
        self.ranges = ranges
    }

    public static let latinCoreRanges: Set<VocabScriptRange> = [
        VocabScriptRange(0x0000 ... 0x036F),
        VocabScriptRange(0x2000 ... 0x2BFF),
    ]

    public static let cyrillicRanges: Set<VocabScriptRange> = [
        VocabScriptRange(0x0400 ... 0x052F),
        VocabScriptRange(0x1C80 ... 0x1C8F),
        VocabScriptRange(0x2DE0 ... 0x2DFF),
        VocabScriptRange(0xA640 ... 0xA69F),
    ]

    public static let cjkRanges: Set<VocabScriptRange> = [
        VocabScriptRange(0x3000 ... 0x30FF),
        VocabScriptRange(0x3400 ... 0x4DBF),
        VocabScriptRange(0x4E00 ... 0x9FFF),
        VocabScriptRange(0xF900 ... 0xFAFF),
        VocabScriptRange(0x20000 ... 0x2FA1F),
    ]

    public static let arabicRanges: Set<VocabScriptRange> = [
        VocabScriptRange(0x0600 ... 0x06FF),
        VocabScriptRange(0x0750 ... 0x077F),
        VocabScriptRange(0x08A0 ... 0x08FF),
        VocabScriptRange(0xFB50 ... 0xFDFF),
        VocabScriptRange(0xFE70 ... 0xFEFF),
    ]

    public static let devanagariRanges: Set<VocabScriptRange> = [
        VocabScriptRange(0x0900 ... 0x097F),
        VocabScriptRange(0xA8E0 ... 0xA8FF),
    ]

    public static let full = VocabScriptProfile(allowsAll: true)
    public static let latin = VocabScriptProfile(ranges: latinCoreRanges)
    public static let latinCyrillic = VocabScriptProfile(ranges: latinCoreRanges.union(cyrillicRanges))

    public func union(_ other: VocabScriptProfile) -> VocabScriptProfile {
        if allowsAll || other.allowsAll { return .full }
        return VocabScriptProfile(ranges: ranges.union(other.ranges))
    }

    public func contains(_ scalar: UnicodeScalar) -> Bool {
        if allowsAll { return true }
        return ranges.contains { $0.contains(scalar) }
    }

    public func allowsPiece(_ piece: String) -> Bool {
        if allowsAll || piece.isEmpty { return true }
        return piece.unicodeScalars.allSatisfy(contains)
    }
}

public enum VocabCodec: String, CaseIterable, Codable, Sendable, Equatable, Hashable {
    case full = "full"
    case latin = "latin"
    case latinCyrillic = "latin-cyrillic"

    public static let defaultCodec: VocabCodec = .full

    public var scriptProfile: VocabScriptProfile {
        switch self {
        case .full: .full
        case .latin: .latin
        case .latinCyrillic: .latinCyrillic
        }
    }

    public static func canonical(_ raw: String) -> VocabCodec? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "full":
            return .full
        case "latin":
            return .latin
        case "latin-cyrillic", "latin_cyrillic", "latincyrillic":
            return .latinCyrillic
        default:
            return nil
        }
    }

    public static func parse(_ raw: String?) throws(BasaltError) -> VocabCodec {
        guard let raw else { return .full }
        guard let parsed = canonical(raw) else {
            let expected = allCases.map(\.rawValue).joined(separator: ", ")
            throw .invalidRequestStructure(details: "unknown vocab codec '\(raw)'; expected one of: \(expected)")
        }
        return parsed
    }
}

public struct VocabCodecPlan: Sendable, Equatable {
    public let codec: VocabCodec
    public let profile: VocabScriptProfile
    public let vocabSize: Int
    public let keptTokenIDs: [Int]
    public let keptMask: [Bool]
    public let canonicalToCompact: [Int]

    public var compactVocabSize: Int { keptTokenIDs.count }
    public var droppedCount: Int { vocabSize - keptTokenIDs.count }
    public var isIdentity: Bool { keptTokenIDs.count == vocabSize }
    public var retainedFraction: Double { vocabSize > 0 ? Double(keptTokenIDs.count) / Double(vocabSize) : 1.0 }

    public func compactID(forCanonical canonicalID: Int) -> Int? {
        guard canonicalID >= 0, canonicalID < canonicalToCompact.count else { return nil }
        let mapped = canonicalToCompact[canonicalID]
        return mapped >= 0 ? mapped : nil
    }

    public func canonicalID(forCompact compactID: Int) -> Int? {
        guard compactID >= 0, compactID < keptTokenIDs.count else { return nil }
        return keptTokenIDs[compactID]
    }

    public func remapCompactIDs(_ compactIDs: [Int]) throws(BasaltError) -> [Int] {
        var remapped: [Int] = []
        remapped.reserveCapacity(compactIDs.count)
        for compactID in compactIDs {
            guard let canonical = canonicalID(forCompact: compactID) else {
                throw .invalidRequestStructure(
                    details: "compact token ID \(compactID) is outside 0..<\(compactVocabSize)")
            }
            remapped.append(canonical)
        }
        return remapped
    }

    public func remapCanonicalIDs(_ canonicalIDs: [Int]) -> [Int] {
        canonicalIDs.compactMap(compactID(forCanonical:))
    }
}

public enum VocabCodecCore {
    public static func isAllowedLatinScalar(_ scalar: UnicodeScalar) -> Bool {
        VocabScriptProfile.latin.contains(scalar)
    }

    public static func isAllowedLatinPiece(_ piece: String) -> Bool {
        VocabScriptProfile.latin.allowsPiece(piece)
    }

    public static func buildPlan(
        codec: VocabCodec,
        vocabSize: Int,
        specialTokenIDs: Set<Int> = [],
        isSpecialToken: ((Int) -> Bool)? = nil,
        decodeToken: (Int) -> String?
    ) -> VocabCodecPlan {
        buildPlan(
            profile: codec.scriptProfile,
            codec: codec,
            vocabSize: vocabSize,
            specialTokenIDs: specialTokenIDs,
            isSpecialToken: isSpecialToken,
            decodeToken: decodeToken
        )
    }

    public static func buildPlan(
        profile: VocabScriptProfile,
        codec: VocabCodec = .latin,
        vocabSize: Int,
        specialTokenIDs: Set<Int> = [],
        isSpecialToken: ((Int) -> Bool)? = nil,
        decodeToken: (Int) -> String?
    ) -> VocabCodecPlan {
        let count = max(0, vocabSize)
        if profile.allowsAll {
            let ids = Array(0 ..< count)
            return VocabCodecPlan(
                codec: codec,
                profile: profile,
                vocabSize: count,
                keptTokenIDs: ids,
                keptMask: Array(repeating: true, count: count),
                canonicalToCompact: ids
            )
        }
        var keptMask = Array(repeating: false, count: count)
        var canonicalToCompact = Array(repeating: -1, count: count)
        var keptTokenIDs: [Int] = []
        keptTokenIDs.reserveCapacity(count)
        for id in 0 ..< count {
            guard shouldKeepToken(
                id: id,
                profile: profile,
                specialTokenIDs: specialTokenIDs,
                isSpecialToken: isSpecialToken,
                decodeToken: decodeToken
            ) else {
                continue
            }
            keptMask[id] = true
            canonicalToCompact[id] = keptTokenIDs.count
            keptTokenIDs.append(id)
        }
        return VocabCodecPlan(
            codec: codec,
            profile: profile,
            vocabSize: count,
            keptTokenIDs: keptTokenIDs,
            keptMask: keptMask,
            canonicalToCompact: canonicalToCompact
        )
    }

    private static func shouldKeepToken(
        id: Int,
        profile: VocabScriptProfile,
        specialTokenIDs: Set<Int>,
        isSpecialToken: ((Int) -> Bool)?,
        decodeToken: (Int) -> String?
    ) -> Bool {
        if specialTokenIDs.contains(id) { return true }
        guard let piece = decodeToken(id), !piece.isEmpty else { return true }
        if profile.allowsPiece(piece) { return true }
        return isSpecialToken?(id) == true
    }
}
