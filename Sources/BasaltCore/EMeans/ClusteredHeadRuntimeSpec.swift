import Foundation

public struct ClusteredHeadRuntimeSpec: Codable, Sendable, Equatable, Hashable {
    public static let defaultClusters = 2048
    public static let defaultProbes = 32
    public static let defaultReduction = "raw"
    public static let defaultVocabThreshold = 32_768
    public static let supportedReductions = ["raw", "normalized", "ipa"]
    public static let disabled = ClusteredHeadRuntimeSpec()

    public var enabled: Bool
    public var clusters: Int
    public var probes: Int
    public var reduction: String
    public var vocabThreshold: Int

    public init(
        enabled: Bool = false,
        clusters: Int = defaultClusters,
        probes: Int = defaultProbes,
        reduction: String = defaultReduction,
        vocabThreshold: Int = defaultVocabThreshold
    ) {
        self.enabled = enabled
        self.clusters = clusters
        self.probes = probes
        self.reduction = reduction
        self.vocabThreshold = vocabThreshold
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try container.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        clusters = try container.decodeIfPresent(Int.self, forKey: .clusters) ?? Self.defaultClusters
        probes = try container.decodeIfPresent(Int.self, forKey: .probes) ?? Self.defaultProbes
        reduction = try container.decodeIfPresent(String.self, forKey: .reduction) ?? Self.defaultReduction
        vocabThreshold = try container.decodeIfPresent(Int.self, forKey: .vocabThreshold) ?? Self.defaultVocabThreshold
    }

    public static func canonicalReduction(_ raw: String) -> String? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "raw", "rawrows", "raw_rows":
            "raw"
        case "normalized", "normalizedrows", "normalized_rows":
            "normalized"
        case "ipa", "innerproductaugmented", "inner_product_augmented":
            "ipa"
        default:
            nil
        }
    }

    public func validated() throws(BasaltError) -> ClusteredHeadRuntimeSpec {
        guard clusters >= 1 else {
            throw .invalidRequestStructure(details: "clustered head clusters must be greater than 0, got \(clusters)")
        }
        guard probes >= 1, probes <= clusters else {
            throw .invalidRequestStructure(details: "clustered head probes must be between 1 and clusters (\(clusters)), got \(probes)")
        }
        guard vocabThreshold >= 0 else {
            throw .invalidRequestStructure(details: "clustered head vocabThreshold must be >= 0, got \(vocabThreshold)")
        }
        guard let canonical = Self.canonicalReduction(reduction) else {
            throw .invalidRequestStructure(
                details: "clustered head reduction must be one of raw, normalized, ipa; got '\(reduction)'")
        }
        return ClusteredHeadRuntimeSpec(
            enabled: enabled,
            clusters: clusters,
            probes: probes,
            reduction: canonical,
            vocabThreshold: vocabThreshold
        )
    }

    public func normalized() -> ClusteredHeadRuntimeSpec {
        let clampedClusters = max(1, clusters)
        let clampedProbes = min(max(1, probes), clampedClusters)
        let canonical = Self.canonicalReduction(reduction) ?? Self.defaultReduction
        return ClusteredHeadRuntimeSpec(
            enabled: enabled,
            clusters: clampedClusters,
            probes: clampedProbes,
            reduction: canonical,
            vocabThreshold: max(0, vocabThreshold)
        )
    }

    public var summaryDescription: String {
        guard enabled else { return "disabled" }
        return "clusters=\(clusters), probes=\(probes), reduction=\(reduction), vocabThreshold=\(vocabThreshold)"
    }
}
