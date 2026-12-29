import CryptoKit
import Foundation

public enum CaleAlgebraError: Error, Sendable, Codable, Equatable, LocalizedError {
    case invalidHeader(String), invalidMaskShape(String)
    case neuronIndexOutOfBounds(layer: Int, expert: Int, index: Int, upperBound: Int)
    case invalidPriorityScores(String), incompatibleMasks(String)
    case invalidWeightedLimit(String), invalidAllowedWidths(String)
    case activeCountExceedsMaxBucket(layer: Int, expert: Int, activeCount: Int, maxWidth: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidHeader(let r): "Invalid CALE mask header: \(r)"
        case .invalidMaskShape(let r): "Invalid CALE mask shape: \(r)"
        case .neuronIndexOutOfBounds(let l, let e, let i, let u): "CALE neuron index \(i) out of bounds 0..<\(u) at layer \(l), expert \(e)"
        case .invalidPriorityScores(let r): "Invalid CALE priority scores: \(r)"
        case .incompatibleMasks(let r): "Incompatible CALE masks: \(r)"
        case .invalidWeightedLimit(let r): "Invalid CALE weighted union limit: \(r)"
        case .invalidAllowedWidths(let r): "Invalid CALE allowed bucket widths: \(r)"
        case .activeCountExceedsMaxBucket(let l, let e, let c, let m): "Active neuron count \(c) at layer \(l), expert \(e) exceeds max bucket width \(m)"
        }
    }

    public var asBasaltError: BasaltError { .invalidRequestStructure(details: errorDescription ?? "invalid CALE cartridge algebra input") }
}

public enum CaleAlgebraOperation: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case union = "union", weightedUnion = "weighted_union", intersect = "intersect", difference = "difference"
    public var isCommutative: Bool { self == .union || self == .intersect }
    var includesBoth: Bool { self != .difference }
    var includesLhsOnly: Bool { self != .intersect }
    var includesRhsOnly: Bool { self == .union || self == .weightedUnion }
}

public struct CaleWeightedUnionLimit: Sendable, Codable, Equatable {
    public let maxTotalNeurons, floorPerExpert: Int
    public let maxPerExpert: Int?
    public let lhsWeight, rhsWeight: Double
    enum CodingKeys: String, CodingKey {
        case maxTotalNeurons = "max_total_neurons", floorPerExpert = "floor_per_expert"
        case maxPerExpert = "max_per_expert", lhsWeight = "lhs_weight", rhsWeight = "rhs_weight"
    }
    public init(maxTotalNeurons: Int, floorPerExpert: Int = 0, maxPerExpert: Int? = nil, lhsWeight: Double = 1.0, rhsWeight: Double = 1.0) {
        (self.maxTotalNeurons, self.floorPerExpert, self.maxPerExpert) = (maxTotalNeurons, floorPerExpert, maxPerExpert)
        (self.lhsWeight, self.rhsWeight) = (lhsWeight, rhsWeight)
    }
    private var hasValidWeights: Bool {
        lhsWeight.isFinite && rhsWeight.isFinite && lhsWeight >= 0.0 && rhsWeight >= 0.0 && (lhsWeight + rhsWeight).isFinite && (lhsWeight + rhsWeight) > 0.0
    }
    public func validate() throws(CaleAlgebraError) {
        guard maxTotalNeurons >= 0 else { throw .invalidWeightedLimit("maxTotalNeurons must be >= 0") }
        guard floorPerExpert >= 0 else { throw .invalidWeightedLimit("floorPerExpert must be >= 0") }
        if let maxPerExpert, maxPerExpert < floorPerExpert {
            throw .invalidWeightedLimit("maxPerExpert (\(maxPerExpert)) must be >= floorPerExpert (\(floorPerExpert))")
        }
        guard hasValidWeights else { throw .invalidWeightedLimit("lhsWeight and rhsWeight must be finite, >= 0, and have positive sum") }
    }
}

public struct CaleNeuronMask: Sendable, Codable, Equatable {
    public let parentModelId: String
    public let layerCount, expertCount, donorIntermediateSize: Int
    public let activeNeurons: [[[Int]]]
    public let priorityScores: [[[Double]]]?
    public let maskSHA256: String

    enum CodingKeys: String, CodingKey {
        case parentModelId = "parent_model_id", layerCount = "layer_count", expertCount = "expert_count"
        case donorIntermediateSize = "donor_intermediate_size", activeNeurons = "active_neurons"
        case priorityScores = "priority_scores", maskSHA256 = "mask_sha256"
    }

    public init(parentModelId: String, layerCount: Int, expertCount: Int, donorIntermediateSize: Int, activeNeurons: [[[Int]]], priorityScores: [[[Double]]]? = nil) throws(CaleAlgebraError) {
        try Self.validateHeader(parentModelId: parentModelId, layerCount: layerCount, expertCount: expertCount, donorIntermediateSize: donorIntermediateSize)
        let canonical = try Self.canonicalizeMask(activeNeurons: activeNeurons, priorityScores: priorityScores, layerCount: layerCount, expertCount: expertCount, upperBound: donorIntermediateSize)
        (self.parentModelId, self.layerCount, self.expertCount, self.donorIntermediateSize) = (parentModelId, layerCount, expertCount, donorIntermediateSize)
        (self.activeNeurons, self.priorityScores) = (canonical.neurons, canonical.scores)
        self.maskSHA256 = Self.computeMaskSHA256(parentModelId: parentModelId, layerCount: layerCount, expertCount: expertCount, donorIntermediateSize: donorIntermediateSize, activeNeurons: canonical.neurons)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let (parentModelId, layerCount) = (try c.decode(String.self, forKey: .parentModelId), try c.decode(Int.self, forKey: .layerCount))
        let (expertCount, donorIntermediateSize) = (try c.decode(Int.self, forKey: .expertCount), try c.decode(Int.self, forKey: .donorIntermediateSize))
        let activeNeurons = try c.decode([[[Int]]].self, forKey: .activeNeurons)
        let priorityScores = try c.decodeIfPresent([[[Double]]].self, forKey: .priorityScores)
        let decodedSHA256 = try c.decodeIfPresent(String.self, forKey: .maskSHA256)
        try self.init(parentModelId: parentModelId, layerCount: layerCount, expertCount: expertCount, donorIntermediateSize: donorIntermediateSize, activeNeurons: activeNeurons, priorityScores: priorityScores)
        if let decodedSHA256, decodedSHA256 != maskSHA256 {
            throw CaleAlgebraError.invalidMaskShape("maskSHA256 mismatch: expected \(maskSHA256), got \(decodedSHA256)")
        }
    }

    public var totalDonorNeurons: Int { layerCount * expertCount * donorIntermediateSize }
    public var totalActiveNeurons: Int { activeNeurons.reduce(0) { $0 + $1.reduce(0) { $0 + $1.count } } }
    public var emptyExpertCount: Int { activeNeurons.reduce(0) { $0 + $1.count(where: \.isEmpty) } }
    public var activeExpertCount: Int { layerCount * expertCount - emptyExpertCount }
    public var retainedPct: Double { Double(totalActiveNeurons) / Double(totalDonorNeurons) * 100.0 }
    public var deletedPct: Double { Double(totalDonorNeurons - totalActiveNeurons) / Double(totalDonorNeurons) * 100.0 }
    public func activeCount(layer: Int, expert: Int) -> Int {
        guard activeNeurons.indices.contains(layer), activeNeurons[layer].indices.contains(expert) else { return 0 }
        return activeNeurons[layer][expert].count
    }

    public static func computeMaskSHA256(parentModelId: String, layerCount: Int, expertCount: Int, donorIntermediateSize: Int, activeNeurons: [[[Int]]]) -> String {
        var hasher = SHA256()
        feedString("CALE_MASK_V1", into: &hasher)
        feedString(parentModelId, into: &hasher)
        feedInt(layerCount, into: &hasher); feedInt(expertCount, into: &hasher); feedInt(donorIntermediateSize, into: &hasher)
        for layer in activeNeurons {
            for expert in layer {
                feedInt(expert.count, into: &hasher)
                for neuron in expert { feedInt(neuron, into: &hasher) }
            }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

private extension CaleNeuronMask {
    static func validateHeader(parentModelId: String, layerCount: Int, expertCount: Int, donorIntermediateSize: Int) throws(CaleAlgebraError) {
        let trimmed = parentModelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == parentModelId, !parentModelId.contains("\0") else {
            throw .invalidHeader("parentModelId must be non-empty without surrounding whitespace or NUL bytes")
        }
        guard layerCount >= 1, expertCount >= 1, donorIntermediateSize >= 1 else {
            throw .invalidHeader("layerCount, expertCount, and donorIntermediateSize must be >= 1")
        }
        let (expertsTotal, overflow1) = layerCount.multipliedReportingOverflow(by: expertCount)
        let (_, overflow2) = expertsTotal.multipliedReportingOverflow(by: donorIntermediateSize)
        guard !overflow1, !overflow2 else { throw .invalidHeader("mask dimensions overflow Int capacity") }
    }

    static func canonicalizeMask(activeNeurons: [[[Int]]], priorityScores: [[[Double]]]?, layerCount: Int, expertCount: Int, upperBound: Int) throws(CaleAlgebraError) -> (neurons: [[[Int]]], scores: [[[Double]]]?) {
        guard activeNeurons.count == layerCount else { throw .invalidMaskShape("expected \(layerCount) layers, got \(activeNeurons.count)") }
        if let priorityScores, priorityScores.count != layerCount { throw .invalidPriorityScores("expected \(layerCount) score layers, got \(priorityScores.count)") }
        var (outNeurons, outScores) = ([[[Int]]](), [[[Double]]]())
        for layer in 0 ..< layerCount {
            let row = try canonicalizeLayer(layer: layer, layerNeurons: activeNeurons[layer], layerScores: priorityScores?[layer], expertCount: expertCount, upperBound: upperBound)
            outNeurons.append(row.neurons)
            if let scores = row.scores { outScores.append(scores) }
        }
        return (outNeurons, priorityScores != nil ? outScores : nil)
    }

    static func canonicalizeLayer(layer: Int, layerNeurons: [[Int]], layerScores: [[Double]]?, expertCount: Int, upperBound: Int) throws(CaleAlgebraError) -> (neurons: [[Int]], scores: [[Double]]?) {
        guard layerNeurons.count == expertCount else { throw .invalidMaskShape("layer \(layer) expected \(expertCount) experts, got \(layerNeurons.count)") }
        if let layerScores, layerScores.count != expertCount { throw .invalidPriorityScores("layer \(layer) expected \(expertCount) score experts, got \(layerScores.count)") }
        var (outNeurons, outScores) = ([[Int]](), [[Double]]())
        for expert in 0 ..< expertCount {
            if let layerScores {
                let scored = try canonicalizeScoredExpert(layer: layer, expert: expert, indices: layerNeurons[expert], scores: layerScores[expert], upperBound: upperBound)
                outNeurons.append(scored.neurons); outScores.append(scored.scores)
            } else {
                outNeurons.append(try canonicalizeExpertIndices(layer: layer, expert: expert, indices: layerNeurons[expert], upperBound: upperBound))
            }
        }
        return (outNeurons, layerScores != nil ? outScores : nil)
    }

    static func canonicalizeExpertIndices(layer: Int, expert: Int, indices: [Int], upperBound: Int) throws(CaleAlgebraError) -> [Int] {
        let validRange = 0 ..< upperBound
        var unique: Set<Int> = []
        for neuron in indices {
            guard validRange.contains(neuron) else { throw .neuronIndexOutOfBounds(layer: layer, expert: expert, index: neuron, upperBound: upperBound) }
            unique.insert(neuron)
        }
        return unique.sorted()
    }

    static func canonicalizeScoredExpert(layer: Int, expert: Int, indices: [Int], scores: [Double], upperBound: Int) throws(CaleAlgebraError) -> (neurons: [Int], scores: [Double]) {
        guard scores.count == indices.count else { throw .invalidPriorityScores("score count \(scores.count) does not match neuron count \(indices.count) at layer \(layer), expert \(expert)") }
        let validRange = 0 ..< upperBound
        var bestByIndex: [Int: Double] = [:]
        for pos in 0 ..< indices.count {
            let neuron = indices[pos]
            guard validRange.contains(neuron) else { throw .neuronIndexOutOfBounds(layer: layer, expert: expert, index: neuron, upperBound: upperBound) }
            let raw = scores[pos]
            guard raw.isFinite, raw >= 0.0 else { throw .invalidPriorityScores("non-finite or negative score at layer \(layer), expert \(expert), neuron \(neuron)") }
            let normalized = raw == 0.0 ? 0.0 : raw
            bestByIndex[neuron] = max(bestByIndex[neuron] ?? normalized, normalized)
        }
        let sortedPairs = bestByIndex.sorted { $0.key < $1.key }
        return (sortedPairs.map(\.key), sortedPairs.map(\.value))
    }

    static func feedInt(_ value: Int, into hasher: inout SHA256) {
        var little = UInt64(bitPattern: Int64(value)).littleEndian
        withUnsafeBytes(of: &little) { hasher.update(bufferPointer: $0) }
    }

    static func feedString(_ text: String, into hasher: inout SHA256) {
        let bytes = Array(text.utf8)
        feedInt(bytes.count, into: &hasher)
        bytes.withUnsafeBytes { hasher.update(bufferPointer: $0) }
    }
}

public struct CaleRebucketMetrics: Sendable, Codable, Equatable {
    public let totalDonorNeurons, totalActiveNeurons, totalAllocatedNeurons, emptyExpertCount, activeExpertCount: Int
    public let deletedPct, paddingOverheadPct: Double
    enum CodingKeys: String, CodingKey {
        case totalDonorNeurons = "total_donor_neurons", totalActiveNeurons = "total_active_neurons"
        case totalAllocatedNeurons = "total_allocated_neurons", emptyExpertCount = "empty_expert_count"
        case activeExpertCount = "active_expert_count", deletedPct = "deleted_pct", paddingOverheadPct = "padding_overhead_pct"
    }
    public init(totalDonorNeurons: Int, totalActiveNeurons: Int, totalAllocatedNeurons: Int, emptyExpertCount: Int, activeExpertCount: Int) {
        (self.totalDonorNeurons, self.totalActiveNeurons, self.totalAllocatedNeurons) = (totalDonorNeurons, totalActiveNeurons, totalAllocatedNeurons)
        (self.emptyExpertCount, self.activeExpertCount) = (emptyExpertCount, activeExpertCount)
        self.deletedPct = totalDonorNeurons == 0 ? 0.0 : Double(Int128(totalDonorNeurons) - Int128(totalActiveNeurons)) / Double(totalDonorNeurons) * 100.0
        self.paddingOverheadPct = totalActiveNeurons == 0 ? 0.0 : Double(Int128(totalAllocatedNeurons) - Int128(totalActiveNeurons)) / Double(totalActiveNeurons) * 100.0
    }
    public var totalPaddingNeurons: Int { Int(clamping: Int128(totalAllocatedNeurons) - Int128(totalActiveNeurons)) }
}

public struct CaleRebucketPlan: Sendable, Codable, Equatable {
    public let maskSHA256: String
    public let allowedWidths: [Int]
    public let expertRemap, assignedWidths, bucketIndices: [[Int]]
    public let metrics: CaleRebucketMetrics
    enum CodingKeys: String, CodingKey {
        case maskSHA256 = "mask_sha256", allowedWidths = "allowed_widths", expertRemap = "expert_remap"
        case assignedWidths = "assigned_widths", bucketIndices = "bucket_indices", metrics
    }
    public init(maskSHA256: String, allowedWidths: [Int], expertRemap: [[Int]], assignedWidths: [[Int]], bucketIndices: [[Int]], metrics: CaleRebucketMetrics) {
        (self.maskSHA256, self.allowedWidths, self.expertRemap) = (maskSHA256, allowedWidths, expertRemap)
        (self.assignedWidths, self.bucketIndices, self.metrics) = (assignedWidths, bucketIndices, metrics)
    }
    public var totalDonorNeurons: Int { metrics.totalDonorNeurons }
    public var totalActiveNeurons: Int { metrics.totalActiveNeurons }
    public var totalAllocatedNeurons: Int { metrics.totalAllocatedNeurons }
    public var totalPaddingNeurons: Int { metrics.totalPaddingNeurons }
    public var emptyExpertCount: Int { metrics.emptyExpertCount }
    public var activeExpertCount: Int { metrics.activeExpertCount }
    public var deletedPct: Double { metrics.deletedPct }
    public var paddingOverheadPct: Double { metrics.paddingOverheadPct }
    public var bucketCounts: [Int: Int] {
        var counts = Dictionary(allowedWidths.map { ($0, 0) }, uniquingKeysWith: { first, _ in first })
        for layer in assignedWidths { for width in layer where width > 0 { counts[width, default: 0] += 1 } }
        return counts
    }
    public func experts(inLayer layer: Int, bucketWidth: Int) -> [Int] {
        guard assignedWidths.indices.contains(layer) else { return [] }
        return assignedWidths[layer].enumerated().compactMap { $0.element == bucketWidth ? $0.offset : nil }
    }
}

public struct CaleCompositionStats: Sendable, Codable, Equatable {
    public let lhsMaskSHA256, rhsMaskSHA256: String
    public let lhsActiveNeurons, rhsActiveNeurons, overlapNeurons, resultActiveNeurons: Int
    public let jaccardSimilarity: Double
    enum CodingKeys: String, CodingKey {
        case lhsMaskSHA256 = "lhs_mask_sha256", rhsMaskSHA256 = "rhs_mask_sha256"
        case lhsActiveNeurons = "lhs_active_neurons", rhsActiveNeurons = "rhs_active_neurons"
        case overlapNeurons = "overlap_neurons", resultActiveNeurons = "result_active_neurons", jaccardSimilarity = "jaccard_similarity"
    }
    public init(lhsMaskSHA256: String, rhsMaskSHA256: String, lhsActiveNeurons: Int, rhsActiveNeurons: Int, overlapNeurons: Int, resultActiveNeurons: Int) {
        (self.lhsMaskSHA256, self.rhsMaskSHA256) = (lhsMaskSHA256, rhsMaskSHA256)
        (self.lhsActiveNeurons, self.rhsActiveNeurons, self.overlapNeurons, self.resultActiveNeurons) = (lhsActiveNeurons, rhsActiveNeurons, overlapNeurons, resultActiveNeurons)
        let unionCount = Int128(lhsActiveNeurons) + Int128(rhsActiveNeurons) - Int128(overlapNeurons)
        self.jaccardSimilarity = unionCount == 0 ? 0.0 : Double(overlapNeurons) / Double(unionCount)
    }
}

public struct CaleCompositeCartridgeResult: Sendable, Codable, Equatable {
    public let operation: CaleAlgebraOperation
    public let mask: CaleNeuronMask
    public let stats: CaleCompositionStats
    public let weightedLimit: CaleWeightedUnionLimit?
    public let rebucketPlan: CaleRebucketPlan?
    enum CodingKeys: String, CodingKey {
        case operation, mask, stats, weightedLimit = "weighted_limit", rebucketPlan = "rebucket_plan"
    }
    public init(operation: CaleAlgebraOperation, mask: CaleNeuronMask, stats: CaleCompositionStats, weightedLimit: CaleWeightedUnionLimit? = nil, rebucketPlan: CaleRebucketPlan? = nil) {
        (self.operation, self.mask, self.stats, self.weightedLimit, self.rebucketPlan) = (operation, mask, stats, weightedLimit, rebucketPlan)
    }
    public var maskSHA256: String { mask.maskSHA256 }
    public var lhsMaskSHA256: String { stats.lhsMaskSHA256 }
    public var rhsMaskSHA256: String { stats.rhsMaskSHA256 }
    public var overlapNeurons: Int { stats.overlapNeurons }
    public var jaccardSimilarity: Double { stats.jaccardSimilarity }
    public var deletedPct: Double { mask.deletedPct }
}

private struct CaleScoredNeuron: Sendable { let index: Int; let score: Double }
private struct CaleOverflowCandidate: Sendable { let layer, expert, index: Int; let score: Double }
private struct CaleMergeContext: Sendable { let lhs, rhs: CaleNeuronMask; let operation: CaleAlgebraOperation; let lhsWeight, rhsWeight: Double }

public struct CaleCartridgeAlgebraCore: Sendable, Codable, Equatable {
    public init() {}

    public static func validateCompatible(lhs: CaleNeuronMask, rhs: CaleNeuronMask) throws(CaleAlgebraError) {
        guard lhs.parentModelId == rhs.parentModelId else { throw .incompatibleMasks("parentModelId mismatch: '\(lhs.parentModelId)' vs '\(rhs.parentModelId)'") }
        guard lhs.layerCount == rhs.layerCount else { throw .incompatibleMasks("layerCount mismatch: \(lhs.layerCount) vs \(rhs.layerCount)") }
        guard lhs.expertCount == rhs.expertCount else { throw .incompatibleMasks("expertCount mismatch: \(lhs.expertCount) vs \(rhs.expertCount)") }
        guard lhs.donorIntermediateSize == rhs.donorIntermediateSize else { throw .incompatibleMasks("donorIntermediateSize mismatch: \(lhs.donorIntermediateSize) vs \(rhs.donorIntermediateSize)") }
    }

    public static func compose(lhs: CaleNeuronMask, rhs: CaleNeuronMask, operation: CaleAlgebraOperation, weightedLimit: CaleWeightedUnionLimit? = nil) throws(CaleAlgebraError) -> CaleCompositeCartridgeResult {
        try validateCompatible(lhs: lhs, rhs: rhs)
        let composed: (neurons: [[[Int]]], scores: [[[Double]]]?, overlap: Int)
        if operation == .weightedUnion {
            guard let limit = weightedLimit else { throw .invalidWeightedLimit("weightedUnion requires a weightedLimit") }
            try limit.validate()
            composed = try composeWeightedUnion(CaleMergeContext(lhs: lhs, rhs: rhs, operation: .weightedUnion, lhsWeight: limit.lhsWeight, rhsWeight: limit.rhsWeight), limit: limit)
        } else {
            guard weightedLimit == nil else { throw .invalidWeightedLimit("weightedLimit is only supported for weightedUnion") }
            composed = composeSetOperation(CaleMergeContext(lhs: lhs, rhs: rhs, operation: operation, lhsWeight: 1.0, rhsWeight: 1.0))
        }
        let mask = try CaleNeuronMask(parentModelId: lhs.parentModelId, layerCount: lhs.layerCount, expertCount: lhs.expertCount, donorIntermediateSize: lhs.donorIntermediateSize, activeNeurons: composed.neurons, priorityScores: composed.scores)
        let stats = CaleCompositionStats(lhsMaskSHA256: lhs.maskSHA256, rhsMaskSHA256: rhs.maskSHA256, lhsActiveNeurons: lhs.totalActiveNeurons, rhsActiveNeurons: rhs.totalActiveNeurons, overlapNeurons: composed.overlap, resultActiveNeurons: mask.totalActiveNeurons)
        return CaleCompositeCartridgeResult(operation: operation, mask: mask, stats: stats, weightedLimit: weightedLimit, rebucketPlan: nil)
    }

    public static func rebucket(mask: CaleNeuronMask, allowedWidths: [Int]) throws(CaleAlgebraError) -> CaleRebucketPlan {
        guard !allowedWidths.isEmpty else { throw .invalidAllowedWidths("allowedWidths must not be empty") }
        for width in allowedWidths where width <= 0 { throw .invalidAllowedWidths("bucket width \(width) must be > 0") }
        let sortedWidths = Array(Set(allowedWidths)).sorted()
        var (remaps, widths, buckets) = ([[Int]](), [[Int]](), [[Int]]())
        var (totalActive, totalAllocated, emptyExperts, activeExperts) = (0, 0, 0, 0)
        for layer in 0 ..< mask.layerCount {
            let row = try rebucketLayer(mask.activeNeurons[layer], layerIndex: layer, sortedWidths: sortedWidths)
            remaps.append(row.remap); widths.append(row.widths); buckets.append(row.buckets)
            totalActive += row.activeNeurons
            totalAllocated = try allocationSum(totalAllocated, row.allocatedNeurons)
            emptyExperts += row.emptyExperts; activeExperts += row.activeExperts
        }
        let metrics = CaleRebucketMetrics(totalDonorNeurons: mask.totalDonorNeurons, totalActiveNeurons: totalActive, totalAllocatedNeurons: totalAllocated, emptyExpertCount: emptyExperts, activeExpertCount: activeExperts)
        return CaleRebucketPlan(maskSHA256: mask.maskSHA256, allowedWidths: sortedWidths, expertRemap: remaps, assignedWidths: widths, bucketIndices: buckets, metrics: metrics)
    }

    public static func composeAndRebucket(lhs: CaleNeuronMask, rhs: CaleNeuronMask, operation: CaleAlgebraOperation, weightedLimit: CaleWeightedUnionLimit? = nil, allowedWidths: [Int]) throws(CaleAlgebraError) -> CaleCompositeCartridgeResult {
        let composed = try compose(lhs: lhs, rhs: rhs, operation: operation, weightedLimit: weightedLimit)
        let plan = try rebucket(mask: composed.mask, allowedWidths: allowedWidths)
        return CaleCompositeCartridgeResult(operation: composed.operation, mask: composed.mask, stats: composed.stats, weightedLimit: composed.weightedLimit, rebucketPlan: plan)
    }
}

private extension CaleCartridgeAlgebraCore {
    static func normalizeZero(_ value: Double) -> Double { value == 0.0 ? 0.0 : value }
    static func scoreAt(_ scores: [Double]?, _ position: Int) -> Double { scores?[position] ?? 1.0 }
    static func appendTail(_ indices: [Int], from start: Int, scores: [Double]?, weight: Double, into out: inout [CaleScoredNeuron]) {
        for pos in start ..< indices.count { out.append(CaleScoredNeuron(index: indices[pos], score: normalizeZero(weight * scoreAt(scores, pos)))) }
    }

    static func mergeExpert(_ ctx: CaleMergeContext, layer: Int, expert: Int) -> (neurons: [CaleScoredNeuron], overlap: Int) {
        let (lhsIndices, rhsIndices) = (ctx.lhs.activeNeurons[layer][expert], ctx.rhs.activeNeurons[layer][expert])
        let (lhsScores, rhsScores) = (ctx.lhs.priorityScores?[layer][expert], ctx.rhs.priorityScores?[layer][expert])
        var (i, j, overlap, merged) = (0, 0, 0, [CaleScoredNeuron]())
        while i < lhsIndices.count && j < rhsIndices.count {
            let (a, b) = (lhsIndices[i], rhsIndices[j])
            if a == b {
                overlap += 1
                if ctx.operation.includesBoth { merged.append(CaleScoredNeuron(index: a, score: normalizeZero(ctx.lhsWeight * scoreAt(lhsScores, i) + ctx.rhsWeight * scoreAt(rhsScores, j)))) }
                i += 1; j += 1
            } else if a < b {
                if ctx.operation.includesLhsOnly { merged.append(CaleScoredNeuron(index: a, score: normalizeZero(ctx.lhsWeight * scoreAt(lhsScores, i)))) }
                i += 1
            } else {
                if ctx.operation.includesRhsOnly { merged.append(CaleScoredNeuron(index: b, score: normalizeZero(ctx.rhsWeight * scoreAt(rhsScores, j)))) }
                j += 1
            }
        }
        if ctx.operation.includesLhsOnly { appendTail(lhsIndices, from: i, scores: lhsScores, weight: ctx.lhsWeight, into: &merged) }
        if ctx.operation.includesRhsOnly { appendTail(rhsIndices, from: j, scores: rhsScores, weight: ctx.rhsWeight, into: &merged) }
        return (merged, overlap)
    }

    static func composeSetOperation(_ ctx: CaleMergeContext) -> (neurons: [[[Int]]], scores: [[[Double]]]?, overlap: Int) {
        let keepScores = ctx.operation == .difference ? (ctx.lhs.priorityScores != nil) : (ctx.lhs.priorityScores != nil || ctx.rhs.priorityScores != nil)
        var (outNeurons, outScores, overlap) = ([[[Int]]](), [[[Double]]](), 0)
        for layer in 0 ..< ctx.lhs.layerCount {
            var (layerNeurons, layerScores) = ([[Int]](), [[Double]]())
            for expert in 0 ..< ctx.lhs.expertCount {
                let merged = mergeExpert(ctx, layer: layer, expert: expert)
                overlap += merged.overlap; layerNeurons.append(merged.neurons.map(\.index))
                if keepScores { layerScores.append(merged.neurons.map(\.score)) }
            }
            outNeurons.append(layerNeurons)
            if keepScores { outScores.append(layerScores) }
        }
        return (outNeurons, keepScores ? outScores : nil, overlap)
    }

    static func composeWeightedUnion(_ ctx: CaleMergeContext, limit: CaleWeightedUnionLimit) throws(CaleAlgebraError) -> (neurons: [[[Int]]], scores: [[[Double]]]?, overlap: Int) {
        var selected = Array(repeating: Array(repeating: [CaleScoredNeuron](), count: ctx.lhs.expertCount), count: ctx.lhs.layerCount)
        var (overflow, reservedCount, overlap) = ([CaleOverflowCandidate](), 0, 0)
        for layer in 0 ..< ctx.lhs.layerCount {
            for expert in 0 ..< ctx.lhs.expertCount {
                let merged = mergeExpert(ctx, layer: layer, expert: expert)
                overlap += merged.overlap
                let ranked = rankedCandidates(merged.neurons, maxPerExpert: limit.maxPerExpert)
                let floorCount = min(limit.floorPerExpert, ranked.count)
                selected[layer][expert] = Array(ranked.prefix(floorCount)); reservedCount += floorCount
                for item in ranked.dropFirst(floorCount) { overflow.append(CaleOverflowCandidate(layer: layer, expert: expert, index: item.index, score: item.score)) }
            }
        }
        guard reservedCount <= limit.maxTotalNeurons else { throw .invalidWeightedLimit("floor reservation (\(reservedCount)) exceeds maxTotalNeurons (\(limit.maxTotalNeurons))") }
        for pick in overflow.sorted(by: overflowRanksBefore).prefix(limit.maxTotalNeurons - reservedCount) {
            selected[pick.layer][pick.expert].append(CaleScoredNeuron(index: pick.index, score: pick.score))
        }
        return finalizeSelected(selected, overlap: overlap)
    }

    static func rankedCandidates(_ candidates: [CaleScoredNeuron], maxPerExpert: Int?) -> [CaleScoredNeuron] {
        let sorted = candidates.sorted { $0.score != $1.score ? $0.score > $1.score : $0.index < $1.index }
        return maxPerExpert.map { Array(sorted.prefix($0)) } ?? sorted
    }

    static func overflowRanksBefore(_ lhs: CaleOverflowCandidate, _ rhs: CaleOverflowCandidate) -> Bool {
        if lhs.score != rhs.score { return lhs.score > rhs.score }
        if lhs.layer != rhs.layer { return lhs.layer < rhs.layer }
        if lhs.expert != rhs.expert { return lhs.expert < rhs.expert }
        return lhs.index < rhs.index
    }

    static func finalizeSelected(_ selected: [[[CaleScoredNeuron]]], overlap: Int) -> (neurons: [[[Int]]], scores: [[[Double]]]?, overlap: Int) {
        var (outNeurons, outScores) = ([[[Int]]](), [[[Double]]]())
        for layer in selected {
            var (layerNeurons, layerScores) = ([[Int]](), [[Double]]())
            for expert in layer {
                let ordered = expert.sorted { $0.index < $1.index }
                layerNeurons.append(ordered.map(\.index)); layerScores.append(ordered.map(\.score))
            }
            outNeurons.append(layerNeurons); outScores.append(layerScores)
        }
        return (outNeurons, outScores, overlap)
    }

    static func allocationSum(_ total: Int, _ extra: Int) throws(CaleAlgebraError) -> Int {
        let (sum, overflow) = total.addingReportingOverflow(extra)
        guard !overflow else { throw .invalidAllowedWidths("total bucket allocation exceeds Int capacity") }
        return sum
    }

    static func rebucketLayer(_ layer: [[Int]], layerIndex: Int, sortedWidths: [Int]) throws(CaleAlgebraError) -> (remap: [Int], widths: [Int], buckets: [Int], activeNeurons: Int, allocatedNeurons: Int, emptyExperts: Int, activeExperts: Int) {
        let maxWidth = sortedWidths[sortedWidths.count - 1]
        var (remap, widths, buckets, activeNeurons, allocatedNeurons, emptyExperts, activeExperts) = ([Int](), [Int](), [Int](), 0, 0, 0, 0)
        var nextSlot = Array(repeating: 0, count: sortedWidths.count)
        for expert in 0 ..< layer.count {
            let count = layer[expert].count
            if count == 0 { remap.append(-1); widths.append(0); buckets.append(-1); emptyExperts += 1; continue }
            guard let bucketIndex = sortedWidths.firstIndex(where: { $0 >= count }) else {
                throw .activeCountExceedsMaxBucket(layer: layerIndex, expert: expert, activeCount: count, maxWidth: maxWidth)
            }
            let chosenWidth = sortedWidths[bucketIndex]
            remap.append(nextSlot[bucketIndex]); widths.append(chosenWidth); buckets.append(bucketIndex)
            nextSlot[bucketIndex] += 1
            activeExperts += 1
            activeNeurons += count
            allocatedNeurons = try allocationSum(allocatedNeurons, chosenWidth)
        }
        return (remap, widths, buckets, activeNeurons, allocatedNeurons, emptyExperts, activeExperts)
    }
}
