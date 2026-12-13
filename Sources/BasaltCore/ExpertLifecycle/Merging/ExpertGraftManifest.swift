import Foundation

public struct RouterScaleSnapshot: Sendable, Codable, Equatable {
    public let rowNormBefore: Double
    public let rowNormAfter: Double
    public let graftedSuppressionBias: Double

    public init(rowNormBefore: Double, rowNormAfter: Double, graftedSuppressionBias: Double) {
        self.rowNormBefore = rowNormBefore
        self.rowNormAfter = rowNormAfter
        self.graftedSuppressionBias = graftedSuppressionBias
    }
}

public struct ExpertGraftLayerManifest: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let routerPath: String
    public let switchPrefix: String
    public let routerQuantization: String
    public let switchQuantization: String
    public let routerScale: RouterScaleSnapshot

    public var routerRowNormBefore: Double { routerScale.rowNormBefore }
    public var routerRowNormAfter: Double { routerScale.rowNormAfter }
    public var graftedSuppressionBias: Double { routerScale.graftedSuppressionBias }

    public init(
        layerIndex: Int,
        routerPath: String,
        switchPrefix: String,
        routerQuantization: String,
        switchQuantization: String,
        routerScale: RouterScaleSnapshot
    ) {
        self.layerIndex = layerIndex
        self.routerPath = routerPath
        self.switchPrefix = switchPrefix
        self.routerQuantization = routerQuantization
        self.switchQuantization = switchQuantization
        self.routerScale = routerScale
    }
}

public struct ExpertGraftScope: Sendable, Codable, Equatable {
    public let baseExpertCount: Int
    public let graftedExpertCount: Int
    public let baseBucketNames: [String]
    public let graftedBucketNames: [String]

    public init(
        baseExpertCount: Int,
        graftedExpertCount: Int,
        baseBucketNames: [String],
        graftedBucketNames: [String]
    ) throws(ExpertMergingError) {
        guard baseExpertCount > 0, graftedExpertCount > 0 else {
            throw .invalidParameter("baseExpertCount and graftedExpertCount must be positive")
        }
        self.baseExpertCount = baseExpertCount
        self.graftedExpertCount = graftedExpertCount
        self.baseBucketNames = baseBucketNames
        self.graftedBucketNames = graftedBucketNames
    }
}

public struct ExpertGraftManifest: Sendable, Codable, Equatable {
    public let schemaVersion: Int
    public let baseExpertCount: Int
    public let graftedExpertCount: Int
    public let totalExpertCount: Int
    public let baseBucketNames: [String]
    public let graftedBucketNames: [String]
    public let trainedScaleRule: TrainedScaleRule
    public let layers: [ExpertGraftLayerManifest]
    public let reversible: Bool

    public init(
        schemaVersion: Int = 1,
        scope: ExpertGraftScope,
        trainedScaleRule: TrainedScaleRule,
        layers: [ExpertGraftLayerManifest],
        reversible: Bool = true
    ) throws(ExpertMergingError) {
        guard schemaVersion > 0 else {
            throw .invalidParameter("schemaVersion must be positive")
        }
        self.schemaVersion = schemaVersion
        self.baseExpertCount = scope.baseExpertCount
        self.graftedExpertCount = scope.graftedExpertCount
        self.totalExpertCount = scope.baseExpertCount + scope.graftedExpertCount
        self.baseBucketNames = scope.baseBucketNames
        self.graftedBucketNames = scope.graftedBucketNames
        self.trainedScaleRule = trainedScaleRule
        self.layers = layers
        self.reversible = reversible
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decode(Int.self, forKey: .schemaVersion)
        let baseCount = try container.decode(Int.self, forKey: .baseExpertCount)
        let graftedCount = try container.decode(Int.self, forKey: .graftedExpertCount)
        let totalCount = try container.decode(Int.self, forKey: .totalExpertCount)
        guard version > 0, baseCount > 0, graftedCount > 0, totalCount == baseCount + graftedCount else {
            throw DecodingError.dataCorruptedError(
                forKey: .totalExpertCount, in: container, debugDescription: "invalid expert counts in manifest")
        }
        self.schemaVersion = version
        self.baseExpertCount = baseCount
        self.graftedExpertCount = graftedCount
        self.totalExpertCount = totalCount
        self.baseBucketNames = try container.decode([String].self, forKey: .baseBucketNames)
        self.graftedBucketNames = try container.decode([String].self, forKey: .graftedBucketNames)
        self.trainedScaleRule = try container.decode(TrainedScaleRule.self, forKey: .trainedScaleRule)
        self.layers = try container.decode([ExpertGraftLayerManifest].self, forKey: .layers)
        self.reversible = try container.decode(Bool.self, forKey: .reversible)
    }
}

public struct TSLAJEPABucketExpansion: Sendable, Codable, Equatable {
    public static let canonicalBaseBuckets: [String] = [
        "rubik_2x2",
        "rubik_3x3",
        "rubik_4x4",
        "rubik_5x5",
        "rubik_6x6",
        "rubik_7x7",
        "draughts100",
        "chess",
        "chess960",
    ]

    public static let canonicalNardeBuckets: [String] = [
        "narde_short",
        "narde_long",
    ]

    public let baseBuckets: [String]
    public let graftedBuckets: [String]
    public let allBuckets: [String]
    public let slotByBucket: [String: Int]

    public init(
        baseBuckets: [String] = TSLAJEPABucketExpansion.canonicalBaseBuckets,
        graftedBuckets: [String] = TSLAJEPABucketExpansion.canonicalNardeBuckets
    ) throws(ExpertMergingError) {
        guard !baseBuckets.isEmpty else {
            throw .emptyInput("baseBuckets must not be empty")
        }
        guard !graftedBuckets.isEmpty else {
            throw .emptyInput("graftedBuckets must not be empty")
        }
        var seen: Set<String> = []
        var mapping: [String: Int] = [:]
        let combined = baseBuckets + graftedBuckets
        for (index, name) in combined.enumerated() {
            guard !name.isEmpty else {
                throw .invalidParameter("bucket name at slot \(index) must not be empty")
            }
            guard seen.insert(name).inserted else {
                throw .duplicateBucket(name)
            }
            mapping[name] = index
        }
        self.baseBuckets = baseBuckets
        self.graftedBuckets = graftedBuckets
        self.allBuckets = combined
        self.slotByBucket = mapping
    }

    public static func standard9To11() throws(ExpertMergingError) -> TSLAJEPABucketExpansion {
        try TSLAJEPABucketExpansion(
            baseBuckets: canonicalBaseBuckets,
            graftedBuckets: canonicalNardeBuckets
        )
    }

    public var baseCount: Int { baseBuckets.count }
    public var graftedCount: Int { graftedBuckets.count }
    public var totalCount: Int { allBuckets.count }

    public func domainGateMask(
        activeDomain: String,
        suppressionBias: Double = -1e4
    ) throws(ExpertMergingError) -> [Double] {
        guard suppressionBias.isFinite, suppressionBias <= 0 else {
            throw .invalidParameter("suppressionBias must be finite and non-positive")
        }
        guard let targetSlot = slotByBucket[activeDomain] else {
            throw .missingRequiredBucket(activeDomain)
        }
        let isBaseDomain = targetSlot < baseCount
        return (0 ..< totalCount).map { slot in
            if isBaseDomain {
                return slot < baseCount ? 0.0 : suppressionBias
            }
            return slot == targetSlot ? 0.0 : suppressionBias
        }
    }

    public func buildManifest(
        trainedScaleRule: TrainedScaleRule,
        layers: [ExpertGraftLayerManifest]
    ) throws(ExpertMergingError) -> ExpertGraftManifest {
        let scope = try ExpertGraftScope(
            baseExpertCount: baseCount,
            graftedExpertCount: graftedCount,
            baseBucketNames: baseBuckets,
            graftedBucketNames: graftedBuckets
        )
        return try ExpertGraftManifest(
            scope: scope,
            trainedScaleRule: trainedScaleRule,
            layers: layers,
            reversible: true
        )
    }
}
