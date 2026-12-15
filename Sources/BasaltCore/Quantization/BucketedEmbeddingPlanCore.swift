import Foundation

public enum BucketedEmbeddingOrderMode: String, Sendable, Codable, Equatable, CaseIterable {
    case frequency = "freq"
    case softmaxFisher = "sfisher"
    case softmaxFisherMix = "sfisher-mix"
}

public enum BucketedEmbeddingWidth: Int, Sendable, Codable, Equatable, Hashable, CaseIterable, Comparable {
    case bits2 = 2
    case bits3 = 3
    case bits4 = 4
    case bits5 = 5
    case bits6 = 6
    case bits8 = 8
    case fp16 = 16

    public static func < (lhs: BucketedEmbeddingWidth, rhs: BucketedEmbeddingWidth) -> Bool {
        lhs.rawValue < rhs.rawValue
    }

    public var isDense: Bool { self == .fp16 }

    public var knapsackOption: KLKnapsackCodeOption {
        switch self {
        case .bits2: .tr2
        case .bits3: .tr3
        case .bits4: .tr4
        case .bits5: .lm5
        case .bits6: .lm6
        case .bits8: .lm8
        case .fp16: .fp16
        }
    }

    public init?(knapsackOption: KLKnapsackCodeOption) {
        switch knapsackOption {
        case .tr1, .tr2: self = .bits2
        case .tr3: self = .bits3
        case .tr4, .lm4: self = .bits4
        case .lm5: self = .bits5
        case .lm6: self = .bits6
        case .lm8: self = .bits8
        case .fp16: self = .fp16
        case .kv2, .kv3, .kv4, .kv5, .kv6, .kv8, .kv16: return nil
        }
    }

    public func estimatedBytes(rows: Int, hiddenSize: Int, groupSize: Int) -> Int64 {
        guard rows > 0, hiddenSize > 0 else { return 0 }
        if isDense {
            return Int64(rows) * Int64(hiddenSize) * 2
        }
        let groups = max(1, (hiddenSize + max(1, groupSize) - 1) / max(1, groupSize))
        let weightBits = Int64(rows) * Int64(hiddenSize) * Int64(rawValue)
        let weightBytes = (weightBits + 7) / 8
        let metaBytes = Int64(rows) * Int64(groups) * 4
        return weightBytes + metaBytes
    }
}

public struct BucketedEmbeddingPlanConfig: Sendable, Codable, Equatable {
    public var groupSize: Int
    public var orderMode: BucketedEmbeddingOrderMode
    public var firstBucketSize: Int
    public var useHiddenRHT: Bool
    public var rhtSeedBase: UInt64
    public var specialTokenIDs: Set<Int>
    public var kind: KLKnapsackItemKind

    public init(
        groupSize: Int = 64,
        orderMode: BucketedEmbeddingOrderMode = .softmaxFisherMix,
        firstBucketSize: Int = 256,
        useHiddenRHT: Bool = true,
        rhtSeedBase: UInt64 = 7000
    ) {
        self.groupSize = groupSize
        self.orderMode = orderMode
        self.firstBucketSize = firstBucketSize
        self.useHiddenRHT = useHiddenRHT
        self.rhtSeedBase = rhtSeedBase
        self.specialTokenIDs = []
        self.kind = .embed
    }

    public func withTargets(specialTokenIDs: Set<Int> = [], kind: KLKnapsackItemKind = .embed) -> BucketedEmbeddingPlanConfig {
        var copy = self
        copy.specialTokenIDs = specialTokenIDs
        copy.kind = kind
        return copy
    }

    public func validate() throws(BasaltError) {
        guard [32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "bucketed embedding: groupSize must be 32, 64, or 128")
        }
        guard firstBucketSize >= 1 else {
            throw .invalidRequestStructure(details: "bucketed embedding: firstBucketSize must be >= 1")
        }
        guard kind == .embed || kind == .head || kind == .ple else {
            throw .invalidRequestStructure(details: "bucketed embedding: kind must be embed, head, or ple")
        }
    }
}

public struct BucketedEmbeddingStats: Sendable, Codable, Equatable {
    public var corpusFrequencies: [Double]
    public var softmaxFisher: [Double]?
    public var measuredBucketKLs: [Int: [KLKnapsackCodeOption: Double]]?

    public init(
        corpusFrequencies: [Double],
        softmaxFisher: [Double]? = nil,
        measuredBucketKLs: [Int: [KLKnapsackCodeOption: Double]]? = nil
    ) {
        self.corpusFrequencies = corpusFrequencies
        self.softmaxFisher = softmaxFisher
        self.measuredBucketKLs = measuredBucketKLs
    }
}

public struct BucketedEmbeddingBucketPlan: Sendable, Codable, Equatable {
    public var bucketIndex: Int
    public var tokenIDs: [Int32]
    public var width: BucketedEmbeddingWidth
    public var importanceMass: Double
    public var frequencyMass: Double
    public var rhtSeed: UInt64

    public var rowCount: Int { tokenIDs.count }
}

public struct BucketedEmbeddingPlan: Sendable, Codable, Equatable {
    public var vocabSize: Int
    public var hiddenSize: Int
    public var groupSize: Int
    public var orderMode: BucketedEmbeddingOrderMode
    public var useHiddenRHT: Bool
    public var buckets: [BucketedEmbeddingBucketPlan]
    public var tokenToBucket: [Int32]
    public var tokenToLocalRow: [Int32]

    public var denseFP16Bytes: Int64 {
        Int64(vocabSize) * Int64(hiddenSize) * 2
    }

    public var totalEstimatedBytes: Int64 {
        buckets.reduce(0) { acc, bucket in
            acc + bucket.width.estimatedBytes(rows: bucket.rowCount, hiddenSize: hiddenSize, groupSize: groupSize)
        }
    }

    public var averageBitsPerWeight: Double {
        let weights = Double(vocabSize) * Double(hiddenSize)
        guard weights > 0 else { return 0 }
        return Double(totalEstimatedBytes) * 8.0 / weights
    }

    public var concatenatedTokenOrder: [Int32] {
        buckets.flatMap(\.tokenIDs)
    }

    public func validate() throws(BasaltError) {
        guard vocabSize > 0, hiddenSize > 0, [32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "bucketed embedding: invalid dimensions")
        }
        guard !buckets.isEmpty else {
            throw .invalidRequestStructure(details: "bucketed embedding: buckets must not be empty")
        }
        guard tokenToBucket.count == vocabSize, tokenToLocalRow.count == vocabSize else {
            throw .invalidRequestStructure(details: "bucketed embedding: lookup tables do not match vocabSize")
        }
        var seen = [Bool](repeating: false, count: vocabSize)
        for (idx, bucket) in buckets.enumerated() {
            guard bucket.bucketIndex == idx, !bucket.tokenIDs.isEmpty else {
                throw .invalidRequestStructure(details: "bucketed embedding: invalid bucket at index \(idx)")
            }
            for (localRow, token) in bucket.tokenIDs.enumerated() {
                let t = Int(token)
                guard t >= 0, t < vocabSize, !seen[t] else {
                    throw .invalidRequestStructure(details: "bucketed embedding: invalid or duplicate token \(t)")
                }
                guard Int(tokenToBucket[t]) == idx, Int(tokenToLocalRow[t]) == localRow else {
                    throw .invalidRequestStructure(details: "bucketed embedding: lookup mismatch for token \(t)")
                }
                seen[t] = true
            }
        }
        guard seen.allSatisfy({ $0 }) else {
            throw .invalidRequestStructure(details: "bucketed embedding: vocabulary partition is incomplete")
        }
    }
}

public enum BucketedEmbeddingPlanner: Sendable {
    public static let defaultTieredWidths: [BucketedEmbeddingWidth] = [
        .fp16, .bits8, .bits6, .bits5, .bits4, .bits3, .bits2
    ]

    public static func bucketSizes(vocabSize: Int, firstBucketSize: Int = 256) throws(BasaltError) -> [Int] {
        guard vocabSize > 0, firstBucketSize >= 1 else {
            throw .invalidRequestStructure(details: "bucketed embedding: vocabSize and firstBucketSize must be >= 1")
        }
        if vocabSize <= firstBucketSize { return [vocabSize] }
        var sizes: [Int] = [firstBucketSize]
        var total = firstBucketSize
        var nextSize = firstBucketSize
        while total + nextSize < vocabSize {
            sizes.append(nextSize)
            total += nextSize
            nextSize *= 2
        }
        let remainder = vocabSize - total
        if remainder > 0 { sizes.append(remainder) }
        return sizes
    }

    public static func tokenImportanceScores(
        corpusFrequencies: [Double],
        softmaxFisher: [Double]?,
        mode: BucketedEmbeddingOrderMode,
        specialTokenIDs: Set<Int> = []
    ) throws(BasaltError) -> [Double] {
        guard !corpusFrequencies.isEmpty else {
            throw .invalidRequestStructure(details: "bucketed embedding: corpusFrequencies must not be empty")
        }
        let freqNorm = try normalizeNonNegative(corpusFrequencies, label: "corpusFrequencies")
        let scores: [Double]
        switch mode {
        case .frequency:
            scores = freqNorm
        case .softmaxFisher:
            if let softmaxFisher {
                scores = try normalizeCheckedFisher(softmaxFisher, expectedCount: freqNorm.count)
            } else {
                scores = freqNorm
            }
        case .softmaxFisherMix:
            if let softmaxFisher {
                let sfNorm = try normalizeCheckedFisher(softmaxFisher, expectedCount: freqNorm.count)
                scores = zip(sfNorm, freqNorm).map { 0.5 * $0 + 0.5 * $1 }
            } else {
                scores = freqNorm
            }
        }
        if specialTokenIDs.isEmpty { return scores }
        var adjusted = scores
        for id in specialTokenIDs where id >= 0 && id < adjusted.count {
            adjusted[id] = Double.infinity
        }
        return adjusted
    }

    public static func rankedTokenOrder(
        corpusFrequencies: [Double],
        softmaxFisher: [Double]?,
        mode: BucketedEmbeddingOrderMode,
        specialTokenIDs: Set<Int> = []
    ) throws(BasaltError) -> (order: [Int32], scores: [Double]) {
        let scores = try tokenImportanceScores(
            corpusFrequencies: corpusFrequencies,
            softmaxFisher: softmaxFisher,
            mode: mode,
            specialTokenIDs: specialTokenIDs
        )
        let order = (0 ..< scores.count).sorted { lhs, rhs in
            if scores[lhs] != scores[rhs] { return scores[lhs] > scores[rhs] }
            return lhs < rhs
        }.map(Int32.init)
        return (order, scores)
    }

    public static func makePlan(
        vocabSize: Int,
        hiddenSize: Int,
        corpusFrequencies: [Double],
        softmaxFisher: [Double]? = nil,
        config: BucketedEmbeddingPlanConfig = .init(),
        bucketWidths: [BucketedEmbeddingWidth]? = nil
    ) throws(BasaltError) -> BucketedEmbeddingPlan {
        try validateGeometry(vocabSize: vocabSize, hiddenSize: hiddenSize, freqCount: corpusFrequencies.count, config: config)
        let sizes = try bucketSizes(vocabSize: vocabSize, firstBucketSize: config.firstBucketSize)
        let widths = resolvedWidths(bucketCount: sizes.count, explicit: bucketWidths)
        let (order, scores) = try rankedTokenOrder(
            corpusFrequencies: corpusFrequencies,
            softmaxFisher: softmaxFisher,
            mode: config.orderMode,
            specialTokenIDs: config.specialTokenIDs
        )
        let freqNorm = try normalizeNonNegative(corpusFrequencies, label: "corpusFrequencies")
        let scoreNorm = finiteNormalizedScores(scores)
        let assembly = BucketAssemblyInputs(sizes: sizes, widths: widths, order: order, freqNorm: freqNorm, scoreNorm: scoreNorm)
        return try assemblePlan(vocabSize: vocabSize, hiddenSize: hiddenSize, config: config, inputs: assembly)
    }

    public static func makePlanWithKnapsack(
        vocabSize: Int,
        hiddenSize: Int,
        stats: BucketedEmbeddingStats,
        config: BucketedEmbeddingPlanConfig = .init(),
        costModel: KLKnapsackCostModel = .preset(.disk),
        budget: KLKnapsackBudget
    ) throws(BasaltError) -> (plan: BucketedEmbeddingPlan, allocation: KLKnapsackAllocationPlan) {
        let basePlan = try makePlan(
            vocabSize: vocabSize, hiddenSize: hiddenSize,
            corpusFrequencies: stats.corpusFrequencies, softmaxFisher: stats.softmaxFisher,
            config: config)
        let candidates = buildKnapsackCandidates(plan: basePlan, hiddenSize: hiddenSize, measuredKLs: stats.measuredBucketKLs, config: config)
        let allocation = try KLKnapsackCompiler.allocate(candidates: candidates, costModel: costModel, budget: budget)
        var widthOverrides: [Int: BucketedEmbeddingWidth] = [:]
        for sel in allocation.selections {
            if let idx = parseBucketIndex(sel.itemID), let w = BucketedEmbeddingWidth(knapsackOption: sel.option) {
                widthOverrides[idx] = w
            }
        }
        let widths = basePlan.buckets.map { widthOverrides[$0.bucketIndex] ?? $0.width }
        let updated = try makePlan(
            vocabSize: vocabSize, hiddenSize: hiddenSize,
            corpusFrequencies: stats.corpusFrequencies, softmaxFisher: stats.softmaxFisher,
            config: config, bucketWidths: widths)
        return (updated, allocation)
    }
}

extension BucketedEmbeddingPlanner {
    private static func validateGeometry(
        vocabSize: Int,
        hiddenSize: Int,
        freqCount: Int,
        config: BucketedEmbeddingPlanConfig
    ) throws(BasaltError) {
        try config.validate()
        guard vocabSize > 0, hiddenSize > 0, freqCount == vocabSize else {
            throw .invalidRequestStructure(details: "bucketed embedding: shape mismatch with corpusFrequencies")
        }
    }

    private static func normalizeNonNegative(_ values: [Double], label: String) throws(BasaltError) -> [Double] {
        var total = 0.0
        for value in values {
            guard value.isFinite, value >= 0 else {
                throw .invalidRequestStructure(details: "bucketed embedding: \(label) must be finite and >= 0")
            }
            total += value
        }
        let denom = max(total, 1e-30)
        return values.map { $0 / denom }
    }

    private static func normalizeCheckedFisher(_ fisher: [Double], expectedCount: Int) throws(BasaltError) -> [Double] {
        guard fisher.count == expectedCount else {
            throw .invalidRequestStructure(details: "bucketed embedding: softmaxFisher length mismatch")
        }
        return try normalizeNonNegative(fisher, label: "softmaxFisher")
    }

    private static func finiteNormalizedScores(_ scores: [Double]) -> [Double] {
        let finiteSum = scores.reduce(0.0) { $0 + ($1.isFinite ? $1 : 0.0) }
        let denom = max(finiteSum, 1e-30)
        return scores.map { $0.isFinite ? ($0 / denom) : 0.0 }
    }

    private static func resolvedWidths(bucketCount: Int, explicit: [BucketedEmbeddingWidth]?) -> [BucketedEmbeddingWidth] {
        if let explicit, !explicit.isEmpty {
            return (0 ..< bucketCount).map { idx in explicit[min(idx, explicit.count - 1)] }
        }
        return (0 ..< bucketCount).map { idx in
            defaultTieredWidths[min(idx, defaultTieredWidths.count - 1)]
        }
    }

    private struct BucketAssemblyInputs {
        let sizes: [Int]
        let widths: [BucketedEmbeddingWidth]
        let order: [Int32]
        let freqNorm: [Double]
        let scoreNorm: [Double]
    }

    private static func assemblePlan(
        vocabSize: Int,
        hiddenSize: Int,
        config: BucketedEmbeddingPlanConfig,
        inputs: BucketAssemblyInputs
    ) throws(BasaltError) -> BucketedEmbeddingPlan {
        var buckets: [BucketedEmbeddingBucketPlan] = []
        var tokenToBucket = [Int32](repeating: 0, count: vocabSize)
        var tokenToLocalRow = [Int32](repeating: 0, count: vocabSize)
        var cursor = 0
        for (idx, size) in inputs.sizes.enumerated() {
            let slice = Array(inputs.order[cursor ..< (cursor + size)])
            cursor += size
            var impMass = 0.0
            var freqMass = 0.0
            for (localRow, token) in slice.enumerated() {
                let t = Int(token)
                tokenToBucket[t] = Int32(idx)
                tokenToLocalRow[t] = Int32(localRow)
                impMass += inputs.scoreNorm[t]
                freqMass += inputs.freqNorm[t]
            }
            buckets.append(BucketedEmbeddingBucketPlan(
                bucketIndex: idx, tokenIDs: slice, width: inputs.widths[idx],
                importanceMass: impMass, frequencyMass: freqMass, rhtSeed: config.rhtSeedBase &+ UInt64(idx)))
        }
        let plan = BucketedEmbeddingPlan(
            vocabSize: vocabSize, hiddenSize: hiddenSize, groupSize: config.groupSize,
            orderMode: config.orderMode, useHiddenRHT: config.useHiddenRHT,
            buckets: buckets, tokenToBucket: tokenToBucket, tokenToLocalRow: tokenToLocalRow)
        try plan.validate()
        return plan
    }

    private static func buildKnapsackCandidates(
        plan: BucketedEmbeddingPlan,
        hiddenSize: Int,
        measuredKLs: [Int: [KLKnapsackCodeOption: Double]]?,
        config: BucketedEmbeddingPlanConfig
    ) -> [KLKnapsackCandidate] {
        let options: [KLKnapsackCodeOption] = [.tr2, .tr3, .tr4, .lm5, .lm6, .lm8, .fp16]
        var out: [KLKnapsackCandidate] = []
        for bucket in plan.buckets {
            let item = KLKnapsackItemSpec(
                itemID: "\(config.kind.rawValue).\(bucket.bucketIndex)",
                kind: config.kind, role: config.kind.rawValue,
                rows: bucket.rowCount, cols: hiddenSize
            ).withGeometry(KLKnapsackItemGeometry(trellisRunLength: 256, execCount: 1, rowRotation: false))
            let mass = max(bucket.importanceMass, 1e-6)
            for opt in options {
                let defaultKL = mass * (KLKnapsackCodeOption.defaultRatiosToTr3[opt] ?? 0.0)
                let kl = measuredKLs?[bucket.bucketIndex]?[opt] ?? defaultKL
                let bits = BucketedEmbeddingWidth(knapsackOption: opt).map {
                    Double($0.estimatedBytes(rows: bucket.rowCount, hiddenSize: hiddenSize, groupSize: config.groupSize) * 8)
                }
                out.append(KLKnapsackCandidate(item: item, option: opt, klDivergence: kl, bits: bits))
            }
        }
        return out
    }

    private static func parseBucketIndex(_ itemID: String) -> Int? {
        guard let dot = itemID.lastIndex(of: ".") else { return nil }
        return Int(itemID[itemID.index(after: dot)...])
    }
}
