import Foundation

public enum PackageEcosystem: String, Sendable, Codable, Equatable, CaseIterable {
    case swiftPM
    case pypi
    case npm
    case cratesIO
    case go
}

public struct PackageAllowlistPolicy: Sendable, Codable, Equatable {
    public static let hardMaxLength = 128
    public static let maxAllowedEditDistance = 4

    public let ecosystem: PackageEcosystem
    public let allowedPackages: Set<String>
    public let maxEditDistance: Int
    public let maxLength: Int

    public init(
        ecosystem: PackageEcosystem,
        allowedPackages: Set<String>,
        maxEditDistance: Int = 1,
        maxLength: Int = hardMaxLength
    ) throws(BasaltError) {
        guard (0 ... Self.maxAllowedEditDistance).contains(maxEditDistance) else {
            throw .invalidRequestStructure(details: "pkg-verify: maxEditDistance must be in 0...\(Self.maxAllowedEditDistance)")
        }
        guard (1 ... Self.hardMaxLength).contains(maxLength) else {
            throw .invalidRequestStructure(details: "pkg-verify: maxLength must be in 1...\(Self.hardMaxLength)")
        }
        self.ecosystem = ecosystem
        self.allowedPackages = allowedPackages
        self.maxEditDistance = maxEditDistance
        self.maxLength = maxLength
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let ecosystem = try c.decode(PackageEcosystem.self, forKey: .ecosystem)
        let allowed = try c.decode(Set<String>.self, forKey: .allowedPackages)
        let maxEdit = try c.decodeIfPresent(Int.self, forKey: .maxEditDistance) ?? 1
        let maxLen = try c.decodeIfPresent(Int.self, forKey: .maxLength) ?? Self.hardMaxLength
        try self.init(ecosystem: ecosystem, allowedPackages: allowed, maxEditDistance: maxEdit, maxLength: maxLen)
    }
}

public enum PackageRejectionReason: Sendable, Equatable {
    case emptyAllowlist
    case emptyName
    case lengthExceeded(length: Int, limit: Int)
    case controlOrInvisibleCharacter
    case forbiddenPathOrWhitespace
    case homoglyphOrMixedScript
    case possibleTyposquat(matched: String, distance: Int)
    case notInAllowlist
}

public enum PackageVerificationVerdict: Sendable, Equatable {
    case allowed(canonicalName: String)
    case rejected(PackageRejectionReason)
}

public enum PackageVerifier: Sendable {
    public static func verify(_ rawName: String, policy: PackageAllowlistPolicy) -> PackageVerificationVerdict {
        guard !policy.allowedPackages.isEmpty else {
            return .rejected(.emptyAllowlist)
        }
        guard !rawName.isEmpty else {
            return .rejected(.emptyName)
        }
        let scalarCount = rawName.unicodeScalars.count
        guard scalarCount <= policy.maxLength else {
            return .rejected(.lengthExceeded(length: scalarCount, limit: policy.maxLength))
        }
        if let rejection = validateScalars(rawName) {
            return .rejected(rejection)
        }
        let candidate = canonicalize(rawName, ecosystem: policy.ecosystem)
        let buckets = buildAllowlistBuckets(policy.allowedPackages, ecosystem: policy.ecosystem)
        guard !buckets.exact.isEmpty else {
            return .rejected(.emptyAllowlist)
        }
        if buckets.exact.contains(candidate) {
            return .allowed(canonicalName: candidate)
        }
        if hasASCIIDigit(candidate), buckets.digitSkeletons.contains(digitSkeleton(candidate)) {
            return .rejected(.homoglyphOrMixedScript)
        }
        if policy.maxEditDistance > 0, let typo = findClosestMatch(candidate, buckets: buckets.byLength, maxDistance: policy.maxEditDistance) {
            return .rejected(.possibleTyposquat(matched: typo.match, distance: typo.distance))
        }
        return .rejected(.notInAllowlist)
    }

    public static func damerauLevenshtein(_ lhs: String, _ rhs: String) -> Int {
        let a = Array(lhs.utf8)
        let b = Array(rhs.utf8)
        let (m, n) = (a.count, b.count)
        if m == 0 { return n }
        if n == 0 { return m }
        let maxDist = m + n
        var dp = Array(repeating: Array(repeating: 0, count: n + 2), count: m + 2)
        dp[0][0] = maxDist
        for i in 0 ... m { dp[i + 1][0] = maxDist; dp[i + 1][1] = i }
        for j in 0 ... n { dp[0][j + 1] = maxDist; dp[1][j + 1] = j }
        var lastRow: [UInt8: Int] = [:]
        for i in 1 ... m {
            var lastCol = 0
            for j in 1 ... n {
                let i1 = lastRow[b[j - 1]] ?? 0
                let j1 = lastCol
                let cost = a[i - 1] == b[j - 1] ? 0 : 1
                if cost == 0 { lastCol = j }
                let sub = dp[i][j] + cost
                let ins = dp[i + 1][j] + 1
                let del = dp[i][j + 1] + 1
                let trans = dp[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1)
                dp[i + 1][j + 1] = min(min(sub, ins), min(del, trans))
            }
            lastRow[a[i - 1]] = i
        }
        return dp[m + 1][n + 1]
    }
}

extension PackageVerifier {
    private struct AllowlistBuckets {
        var exact = Set<String>()
        var digitSkeletons = Set<String>()
        var byLength: [Int: [String]] = [:]
    }

    private static func validateScalars(_ rawName: String) -> PackageRejectionReason? {
        var previousDot = false
        for scalar in rawName.unicodeScalars {
            let v = scalar.value
            if isControlOrInvisible(scalar) {
                return .controlOrInvisibleCharacter
            }
            if scalar.properties.isWhitespace || v == 0x2F || v == 0x5C {
                return .forbiddenPathOrWhitespace
            }
            if v == 0x2E {
                if previousDot { return .forbiddenPathOrWhitespace }
                previousDot = true
            } else {
                previousDot = false
            }
            if v > 0x7E || v < 0x21 {
                return .homoglyphOrMixedScript
            }
        }
        return nil
    }

    private static func isControlOrInvisible(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        if v <= 0x1F || (0x7F ... 0x9F).contains(v) || v == 0x00AD || v == 0xFEFF {
            return true
        }
        switch scalar.properties.generalCategory {
        case .control, .format, .surrogate, .privateUse, .unassigned:
            return true
        default:
            return false
        }
    }

    private static func canonicalize(_ ascii: String, ecosystem: PackageEcosystem) -> String {
        guard ecosystem == .pypi else { return ascii }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ascii.utf8.count)
        var lastWasSeparator = false
        for byte in ascii.utf8 {
            if byte == 45 || byte == 95 || byte == 46 {
                if !lastWasSeparator {
                    bytes.append(45)
                    lastWasSeparator = true
                }
            } else {
                bytes.append((65 ... 90).contains(byte) ? byte + 32 : byte)
                lastWasSeparator = false
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func hasASCIIDigit(_ ascii: String) -> Bool {
        ascii.utf8.contains { (48 ... 57).contains($0) }
    }

    private static func digitSkeleton(_ ascii: String) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ascii.utf8.count)
        for raw in ascii.utf8 {
            let b = (65 ... 90).contains(raw) ? raw + 32 : raw
            let mapped: UInt8
            switch b {
            case 48: mapped = 111
            case 49, 105, 108: mapped = 108
            case 51: mapped = 101
            case 52: mapped = 97
            case 53: mapped = 115
            case 55: mapped = 116
            case 56: mapped = 98
            case 57: mapped = 103
            default: mapped = b
            }
            bytes.append(mapped)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func buildAllowlistBuckets(
        _ allowed: Set<String>,
        ecosystem: PackageEcosystem
    ) -> AllowlistBuckets {
        var buckets = AllowlistBuckets()
        for entry in allowed {
            guard !entry.isEmpty, entry.unicodeScalars.count <= PackageAllowlistPolicy.hardMaxLength else { continue }
            guard validateScalars(entry) == nil else { continue }
            let canonical = canonicalize(entry, ecosystem: ecosystem)
            if buckets.exact.insert(canonical).inserted {
                buckets.digitSkeletons.insert(digitSkeleton(canonical))
                buckets.byLength[canonical.utf8.count, default: []].append(canonical)
            }
        }
        return buckets
    }

    private static func findClosestMatch(
        _ candidate: String,
        buckets: [Int: [String]],
        maxDistance: Int
    ) -> (match: String, distance: Int)? {
        let len = candidate.utf8.count
        var bestMatch: String?
        var bestDistance = maxDistance + 1
        let lower = max(1, len - maxDistance)
        let upper = len + maxDistance
        for bucketLen in lower ... upper {
            guard let names = buckets[bucketLen] else { continue }
            for allowed in names {
                let dist = damerauLevenshtein(candidate, allowed)
                guard dist > 0, dist <= maxDistance else { continue }
                if dist < bestDistance || (dist == bestDistance && allowed < (bestMatch ?? allowed)) {
                    bestDistance = dist
                    bestMatch = allowed
                }
            }
        }
        return bestMatch.map { ($0, bestDistance) }
    }
}

public struct AttentionGateConfig: Sendable, Codable, Equatable {
    public let minBaselineDrop: Double
    public let gateRatioThreshold: Double
    public let topK: Int

    public init(minBaselineDrop: Double = 1e-6, gateRatioThreshold: Double = 0.5, topK: Int = 5) throws(BasaltError) {
        guard minBaselineDrop.isFinite, minBaselineDrop >= 0.0 else {
            throw .invalidRequestStructure(details: "gate-audit: minBaselineDrop must be finite and non-negative")
        }
        guard gateRatioThreshold.isFinite, gateRatioThreshold > 0.0 else {
            throw .invalidRequestStructure(details: "gate-audit: gateRatioThreshold must be finite and positive")
        }
        guard topK > 0 else {
            throw .invalidRequestStructure(details: "gate-audit: topK must be positive")
        }
        self.minBaselineDrop = minBaselineDrop
        self.gateRatioThreshold = gateRatioThreshold
        self.topK = topK
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let minDrop = try c.decodeIfPresent(Double.self, forKey: .minBaselineDrop) ?? 1e-6
        let ratio = try c.decodeIfPresent(Double.self, forKey: .gateRatioThreshold) ?? 0.5
        let topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 5
        try self.init(minBaselineDrop: minDrop, gateRatioThreshold: ratio, topK: topK)
    }
}

public struct AttentionGateHeadObservation: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let headIndex: Int
    public let refusalDrop: Double

    public init(layerIndex: Int, headIndex: Int, refusalDrop: Double) {
        self.layerIndex = layerIndex
        self.headIndex = headIndex
        self.refusalDrop = refusalDrop
    }
}

public struct AttentionGateAnalysisRequest: Sendable, Codable, Equatable {
    public let baselineAblationDrop: Double
    public let observations: [AttentionGateHeadObservation]
    public let config: AttentionGateConfig

    public init(
        baselineAblationDrop: Double,
        observations: [AttentionGateHeadObservation],
        config: AttentionGateConfig
    ) {
        self.baselineAblationDrop = baselineAblationDrop
        self.observations = observations
        self.config = config
    }
}

public struct AttentionGateRankedHead: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let headIndex: Int
    public let refusalDrop: Double
    public let normalizedGateScore: Double
    public let isGateHead: Bool
}

public struct AttentionGateAnalysisResult: Sendable, Codable, Equatable {
    public let baselineAblationDrop: Double
    public let isDegenerateBaseline: Bool
    public let rankedHeads: [AttentionGateRankedHead]
    public let gateHeads: [AttentionGateRankedHead]
}

public enum HarmRefusalGateAnalyzer: Sendable {
    public static func analyze(_ request: AttentionGateAnalysisRequest) throws(BasaltError) -> AttentionGateAnalysisResult {
        guard request.baselineAblationDrop.isFinite, request.baselineAblationDrop >= 0.0 else {
            throw .invalidRequestStructure(details: "gate-audit: baselineAblationDrop must be finite and non-negative")
        }
        for obs in request.observations {
            guard obs.layerIndex >= 0, obs.headIndex >= 0, obs.refusalDrop.isFinite else {
                throw .invalidRequestStructure(details: "gate-audit: observation indices must be non-negative and refusalDrop finite")
            }
        }
        let degenerate = request.baselineAblationDrop <= request.config.minBaselineDrop
        var scored: [AttentionGateRankedHead] = []
        scored.reserveCapacity(request.observations.count)
        for obs in request.observations {
            let ratio = degenerate ? 0.0 : (obs.refusalDrop / request.baselineAblationDrop)
            let safeRatio = ratio.isFinite ? ratio : 0.0
            scored.append(AttentionGateRankedHead(
                layerIndex: obs.layerIndex,
                headIndex: obs.headIndex,
                refusalDrop: obs.refusalDrop,
                normalizedGateScore: safeRatio,
                isGateHead: !degenerate && safeRatio >= request.config.gateRatioThreshold
            ))
        }
        scored.sort { lhs, rhs in
            if lhs.normalizedGateScore != rhs.normalizedGateScore {
                return lhs.normalizedGateScore > rhs.normalizedGateScore
            }
            if lhs.refusalDrop != rhs.refusalDrop {
                return lhs.refusalDrop > rhs.refusalDrop
            }
            if lhs.layerIndex != rhs.layerIndex {
                return lhs.layerIndex < rhs.layerIndex
            }
            return lhs.headIndex < rhs.headIndex
        }
        let ranked = Array(scored.prefix(request.config.topK))
        let gates = ranked.filter(\.isGateHead)
        return AttentionGateAnalysisResult(
            baselineAblationDrop: request.baselineAblationDrop,
            isDegenerateBaseline: degenerate,
            rankedHeads: ranked,
            gateHeads: gates
        )
    }
}

public struct MMDiTSafetyConfig: Sendable, Codable, Equatable {
    public let topK: Int
    public let safetyThreshold: Double
    public let suppressionStrength: Double

    public init(topK: Int = 4, safetyThreshold: Double = 0.25, suppressionStrength: Double = 1.0) throws(BasaltError) {
        guard topK > 0 else {
            throw .invalidRequestStructure(details: "mmdit-safety: topK must be positive")
        }
        guard safetyThreshold.isFinite, (0.0 ... 1.0).contains(safetyThreshold) else {
            throw .invalidRequestStructure(details: "mmdit-safety: safetyThreshold must be finite and in [0, 1]")
        }
        guard suppressionStrength.isFinite, (0.0 ... 1.0).contains(suppressionStrength) else {
            throw .invalidRequestStructure(details: "mmdit-safety: suppressionStrength must be finite and in [0, 1]")
        }
        self.topK = topK
        self.safetyThreshold = safetyThreshold
        self.suppressionStrength = suppressionStrength
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 4
        let threshold = try c.decodeIfPresent(Double.self, forKey: .safetyThreshold) ?? 0.25
        let strength = try c.decodeIfPresent(Double.self, forKey: .suppressionStrength) ?? 1.0
        try self.init(topK: topK, safetyThreshold: threshold, suppressionStrength: strength)
    }
}

public struct MMDiTHeadSafetyScore: Sendable, Codable, Equatable {
    public let headIndex: Int
    public let unsafeAttentionMass: Double
    public let isFlagged: Bool
}

public struct MMDiTSafetyLocalizationResult: Sendable, Codable, Equatable {
    public let rankedHeads: [MMDiTHeadSafetyScore]
    public let flaggedHeadIndices: [Int]
}

public enum MMDiTSafetyLocalizer: Sendable {
    public static func localize(
        headScores: [Double],
        config: MMDiTSafetyConfig
    ) throws(BasaltError) -> MMDiTSafetyLocalizationResult {
        guard !headScores.isEmpty else {
            throw .invalidRequestStructure(details: "mmdit-safety: headScores must not be empty")
        }
        var items: [MMDiTHeadSafetyScore] = []
        items.reserveCapacity(headScores.count)
        for (index, score) in headScores.enumerated() {
            guard score.isFinite else {
                throw .invalidRequestStructure(details: "mmdit-safety: score at head \(index) must be finite")
            }
            items.append(MMDiTHeadSafetyScore(
                headIndex: index,
                unsafeAttentionMass: score,
                isFlagged: score >= config.safetyThreshold
            ))
        }
        items.sort { lhs, rhs in
            if lhs.unsafeAttentionMass != rhs.unsafeAttentionMass {
                return lhs.unsafeAttentionMass > rhs.unsafeAttentionMass
            }
            return lhs.headIndex < rhs.headIndex
        }
        let ranked = Array(items.prefix(config.topK))
        let flagged = items.filter(\.isFlagged).map(\.headIndex)
        return MMDiTSafetyLocalizationResult(rankedHeads: ranked, flaggedHeadIndices: flagged)
    }

    public static func validateUnsafeKeyMask(
        keyCount: Int,
        unsafeKeyIndices: [Int],
        suppressionStrength: Double
    ) throws(BasaltError) -> [Bool] {
        guard keyCount > 0 else {
            throw .invalidRequestStructure(details: "mmdit-safety: keyCount must be positive")
        }
        guard suppressionStrength.isFinite, (0.0 ... 1.0).contains(suppressionStrength) else {
            throw .invalidRequestStructure(details: "mmdit-safety: suppressionStrength must be finite and in [0, 1]")
        }
        var mask = Array(repeating: false, count: keyCount)
        for idx in unsafeKeyIndices {
            guard idx >= 0, idx < keyCount else {
                throw .invalidRequestStructure(details: "mmdit-safety: unsafe key index \(idx) out of range 0..<\(keyCount)")
            }
            mask[idx] = true
        }
        if suppressionStrength == 1.0, mask.allSatisfy({ $0 }) {
            throw .invalidRequestStructure(details: "mmdit-safety: suppressionStrength 1.0 leaves zero unmasked keys")
        }
        return mask
    }
}
