import Foundation

public struct T5RelativePositionConfiguration: Sendable, Codable, Equatable {
    public var numHeads: Int
    public var numBuckets: Int
    public var maxDistance: Int
    public var bidirectional: Bool

    enum CodingKeys: String, CodingKey {
        case numHeads = "num_heads"
        case numBuckets = "num_buckets"
        case maxDistance = "max_distance"
        case bidirectional
    }

    public init(
        numHeads: Int,
        numBuckets: Int = 32,
        maxDistance: Int = 128,
        bidirectional: Bool = true
    ) {
        self.numHeads = numHeads
        self.numBuckets = numBuckets
        self.maxDistance = maxDistance
        self.bidirectional = bidirectional
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.numHeads = try container.decode(Int.self, forKey: .numHeads)
        self.numBuckets = try container.decodeIfPresent(Int.self, forKey: .numBuckets) ?? 32
        self.maxDistance = try container.decodeIfPresent(Int.self, forKey: .maxDistance) ?? 128
        self.bidirectional = try container.decodeIfPresent(Bool.self, forKey: .bidirectional) ?? true
    }

    public func validated() throws(BasaltError) -> Self {
        guard numHeads > 0 else {
            throw .modelConfigurationInvalid(
                path: "t5_relative_position",
                reason: "num_heads must be positive, got \(numHeads)"
            )
        }
        if bidirectional {
            guard numBuckets >= 4, numBuckets.isMultiple(of: 2) else {
                throw .modelConfigurationInvalid(
                    path: "t5_relative_position",
                    reason: "bidirectional num_buckets must be an even integer >= 4, got \(numBuckets)"
                )
            }
        } else {
            guard numBuckets >= 2 else {
                throw .modelConfigurationInvalid(
                    path: "t5_relative_position",
                    reason: "unidirectional num_buckets must be >= 2, got \(numBuckets)"
                )
            }
        }
        let maxExact = (bidirectional ? numBuckets / 2 : numBuckets) / 2
        guard maxDistance > maxExact else {
            throw .modelConfigurationInvalid(
                path: "t5_relative_position",
                reason: "max_distance (\(maxDistance)) must exceed max_exact (\(maxExact))"
            )
        }
        return self
    }
}

public enum T5RelativePositionCore: Sendable {
    public static func bucketIndex(
        relativePosition: Int,
        bidirectional: Bool = true,
        numBuckets: Int = 32,
        maxDistance: Int = 128
    ) -> Int {
        guard numBuckets > 0 else { return 0 }
        let resolved = relativeDistance(
            relativePosition: relativePosition,
            bidirectional: bidirectional,
            numBuckets: numBuckets
        )
        let maxExact = resolved.effectiveBuckets / 2
        if resolved.distance < maxExact {
            return min(numBuckets - 1, resolved.bucketOffset + resolved.distance)
        }
        if maxExact == 0 || maxDistance <= maxExact || resolved.distance >= maxDistance {
            return min(numBuckets - 1, resolved.bucketOffset + resolved.effectiveBuckets - 1)
        }
        let logRatio = Foundation.log(Double(resolved.distance) / Double(maxExact))
            / Foundation.log(Double(maxDistance) / Double(maxExact))
        let scaled = maxExact + Int(logRatio * Double(resolved.effectiveBuckets - maxExact))
        let clamped = min(resolved.effectiveBuckets - 1, max(maxExact, scaled))
        return min(numBuckets - 1, resolved.bucketOffset + clamped)
    }

    public static func bucketGrid(
        queryLength: Int,
        keyLength: Int,
        queryOffset: Int = 0,
        configuration: T5RelativePositionConfiguration
    ) -> [Int32] {
        bucketGrid(
            queryLength: queryLength,
            keyLength: keyLength,
            queryOffset: queryOffset,
            bidirectional: configuration.bidirectional,
            numBuckets: configuration.numBuckets,
            maxDistance: configuration.maxDistance
        )
    }

    public static func bucketGrid(
        queryLength: Int,
        keyLength: Int,
        queryOffset: Int = 0,
        bidirectional: Bool = true,
        numBuckets: Int = 32,
        maxDistance: Int = 128
    ) -> [Int32] {
        guard queryLength > 0, keyLength > 0 else { return [] }
        let minRelative = -(queryOffset + queryLength - 1)
        let distinctCount = queryLength + keyLength - 1
        var lookup = [Int32](repeating: 0, count: distinctCount)
        for idx in 0 ..< distinctCount {
            lookup[idx] = Int32(
                bucketIndex(
                    relativePosition: minRelative + idx,
                    bidirectional: bidirectional,
                    numBuckets: numBuckets,
                    maxDistance: maxDistance
                )
            )
        }
        var grid = [Int32](repeating: 0, count: queryLength * keyLength)
        for queryIdx in 0 ..< queryLength {
            let rowStart = queryIdx * keyLength
            let baseOffset = queryLength - 1 - queryIdx
            for keyIdx in 0 ..< keyLength {
                grid[rowStart + keyIdx] = lookup[baseOffset + keyIdx]
            }
        }
        return grid
    }

    private static func relativeDistance(
        relativePosition: Int,
        bidirectional: Bool,
        numBuckets: Int
    ) -> (bucketOffset: Int, effectiveBuckets: Int, distance: Int) {
        let magnitude = relativePosition == Int.min ? Int.max : Swift.abs(relativePosition)
        if bidirectional {
            let half = max(1, numBuckets / 2)
            let offset = relativePosition > 0 ? half : 0
            return (offset, half, magnitude)
        }
        let distance = relativePosition < 0 ? magnitude : 0
        return (0, numBuckets, distance)
    }
}
