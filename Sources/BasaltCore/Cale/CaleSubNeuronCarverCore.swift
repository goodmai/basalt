import CryptoKit
import Foundation

public enum CaleCarveError: Error, Sendable, Equatable, LocalizedError {
    case invalidTargetDeletedFraction(Double), invalidFloorPerExpert(Int), invalidBucketWidths([Int])
    case invalidRecoveryAlpha(Double), invalidGeometry(String), emptyExpertScores
    case raggedScoreTensor(layer: Int, expert: Int?, expected: Int, actual: Int)
    case nonFiniteScore(layer: Int, expert: Int, neuron: Int)
    case floorBudgetInfeasible(required: Int, available: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidTargetDeletedFraction(let v): "targetDeletedFraction must be finite in (0, 1), got \(v)"
        case .invalidFloorPerExpert(let v): "floorPerExpert must lie in \(CaleCarveConfig.validFloorRange), got \(v)"
        case .invalidBucketWidths(let w): "bucketWidths must be non-empty, positive, strictly increasing, got \(w)"
        case .invalidRecoveryAlpha(let v): "recoveryAlpha must be finite and non-negative, got \(v)"
        case .invalidGeometry(let d): "invalid cartridge geometry: \(d)"
        case .emptyExpertScores: "expertScores must contain at least one layer, expert, and neuron"
        case .raggedScoreTensor(let l, let e, let exp, let act):
            e.map { "layer \(l) expert \($0) has \(act) neurons, expected \(exp)" } ?? "layer \(l) has \(act) experts, expected \(exp)"
        case .nonFiniteScore(let l, let e, let n): "non-finite score at layer \(l), expert \(e), neuron \(n)"
        case .floorBudgetInfeasible(let req, let avail): "floor budget requires \(req) neurons, only \(avail) available"
        }
    }
}

public enum CaleCarveMode: Sendable, Codable, Equatable {
    case specialist6B, microJev0p5, microJev0p1
    case custom(targetDeletedFraction: Double)

    private var descriptor: (deleted: Double, id: String, kind: String) {
        switch self {
        case .specialist6B: (0.875, "specialist_6b", "specialist")
        case .microJev0p5: (0.995, "micro_jev_0p5", "micro_jev")
        case .microJev0p1: (0.999, "micro_jev_0p1", "micro_jev")
        case .custom(let fraction): (fraction, "custom", "custom")
        }
    }
    public var targetDeletedFraction: Double { descriptor.deleted }
    public var modeIdentifier: String { descriptor.id }
    public var cartridgeKind: String { descriptor.kind }
    private enum CodingKeys: String, CodingKey { case kind, targetDeletedFraction = "target_deleted_fraction" }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "specialist_6b": self = .specialist6B
        case "micro_jev_0p5": self = .microJev0p5
        case "micro_jev_0p1": self = .microJev0p1
        case "custom": self = .custom(targetDeletedFraction: try c.decode(Double.self, forKey: .targetDeletedFraction))
        default: throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "Unknown mode: \(kind)")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modeIdentifier, forKey: .kind)
        if case .custom(let fraction) = self { try c.encode(fraction, forKey: .targetDeletedFraction) }
    }
}

public struct CaleCartridgeGeometry: Sendable, Codable, Equatable {
    public static let qwen435B = CaleCartridgeGeometry(hiddenDim: 2_048, quantBits: 4, groupSize: 64, backboneBillionParams: 1.9425)
    public var hiddenDim, quantBits, groupSize: Int
    public var backboneBillionParams: Double

    public init(hiddenDim: Int = 2_048, quantBits: Int = 4, groupSize: Int = 64, backboneBillionParams: Double = 1.9425) {
        (self.hiddenDim, self.quantBits, self.groupSize, self.backboneBillionParams) = (hiddenDim, quantBits, groupSize, backboneBillionParams)
    }

    public func validate() throws(CaleCarveError) {
        guard hiddenDim > 0 else { throw .invalidGeometry("hiddenDim must be positive") }
        guard hiddenDim <= CaleCheckpointManifestCore.maxPLERowWidth else { throw .invalidGeometry("hiddenDim exceeds row limit") }
        guard CaleQuantFormat(mode: "affine", bits: quantBits, groupSize: groupSize).isValid else {
            throw .invalidGeometry("unsupported affine bit width or group size")
        }
        guard (backboneBillionParams * 10_000).isFinite, backboneBillionParams >= 0.0 else {
            throw .invalidGeometry("backboneBillionParams must be non-negative and representable at four decimals")
        }
    }
}

public struct CaleCarveConfig: Sendable, Codable, Equatable {
    public static let validFloorRange: ClosedRange<Int> = 0 ... 64
    public static let defaultBucketWidths: [Int] = [64, 192, 512]
    public static let defaultRecoveryAlpha: Double = 5.0
    public var mode: CaleCarveMode
    public var floorPerExpert: Int
    public var accordionFlat: Bool
    public var bucketWidths: [Int]
    public var recoveryAlpha: Double

    public init(
        mode: CaleCarveMode = .specialist6B, floorPerExpert: Int = 2, accordionFlat: Bool = true,
        bucketWidths: [Int] = Self.defaultBucketWidths, recoveryAlpha: Double = Self.defaultRecoveryAlpha
    ) {
        (self.mode, self.floorPerExpert, self.accordionFlat, self.bucketWidths, self.recoveryAlpha) = (mode, floorPerExpert, accordionFlat, bucketWidths, recoveryAlpha)
    }

    public func validate() throws(CaleCarveError) {
        let deleted = mode.targetDeletedFraction
        guard deleted.isFinite, deleted > 0.0, deleted < 1.0 else { throw .invalidTargetDeletedFraction(deleted) }
        guard Self.validFloorRange.contains(floorPerExpert) else { throw .invalidFloorPerExpert(floorPerExpert) }
        guard (1 ... CaleCheckpointManifestCore.maxBucketsPerLayer).contains(bucketWidths.count),
              bucketWidths[0] > 0, bucketWidths[bucketWidths.count - 1] <= CaleCheckpointManifestCore.maxBucketWidth else {
            throw .invalidBucketWidths(bucketWidths)
        }
        for i in 1 ..< bucketWidths.count where bucketWidths[i] <= bucketWidths[i - 1] { throw .invalidBucketWidths(bucketWidths) }
        guard recoveryAlpha.isFinite, recoveryAlpha >= 0.0 else { throw .invalidRecoveryAlpha(recoveryAlpha) }
    }

    public var validationIssues: [String] {
        do { try validate(); return [] } catch { return [error.localizedDescription] }
    }
}

public struct CaleCarveBucketAssignment: Sendable, Codable, Equatable {
    public let bucketIndex, widthBound, paddedWidth: Int
    public let liveExperts, remap: [Int]
    public let activeMask: [[Bool]]
    public var keptCounts: [Int] { activeMask.map { $0.count(where: { $0 }) } }
}

public struct CaleCarveLayerPlan: Sendable, Codable, Equatable {
    public let layerIndex, donorNeurons: Int
    public let remap, expertBucketIndices: [Int]
    public let activeMasks: [[Bool]]
    public let buckets: [CaleCarveBucketAssignment]
    public var keptNeurons: Int { activeMasks.reduce(0) { $0 + $1.count(where: { $0 }) } }
    public var liveExpertCount: Int { remap.count(where: { $0 >= 0 }) }
}

public struct CaleCarveQuantFormat: Sendable, Codable, Equatable {
    public let bits, groupSize: Int
    public let mode: String
    enum CodingKeys: String, CodingKey { case bits, groupSize = "group_size", mode }
}

public struct CaleCarveLayerStats: Sendable, Codable, Equatable {
    public let nBuckets, totalKeep, totalPaddedSlots: Int
    public let bucketWidths, bucketExperts: [Int]
    public let padRatio: Double
    enum CodingKeys: String, CodingKey {
        case nBuckets = "n_buckets", bucketWidths = "bucket_widths", bucketExperts = "bucket_experts"
        case totalKeep = "total_keep", totalPaddedSlots = "total_padded_slots", padRatio = "pad_ratio"
    }
}

public struct CaleCarveLayerMeta: Sendable, Codable, Equatable {
    public let nBuckets: Int
    public let guFmt, dnFmt: CaleCarveQuantFormat
    public let stats: CaleCarveLayerStats
    enum CodingKeys: String, CodingKey { case nBuckets = "n_buckets", guFmt = "gu_fmt", dnFmt = "dn_fmt", stats }
}

public struct CaleCarveCartridgeSpec: Sendable, Codable, Equatable {
    public let tag, schedule, routedMode: String
    public let minChPerExpert, bitsRouted: Int
    public let recoveryAlpha: Double
    enum CodingKeys: String, CodingKey {
        case tag, schedule, routedMode = "routed_mode"
        case minChPerExpert = "min_ch_per_expert", bitsRouted = "bits_routed", recoveryAlpha = "recovery_alpha"
    }
}

public struct CaleCarveCartridgeBudget: Sendable, Codable, Equatable {
    public let name, layerMode, maskSHA256: String
    public let totalB, routedB, keepPct, deletedPct, meanLiveExperts: Double
    public let totalKeepCh, floor, bitsRouted, groupSize: Int
    public let chPerLayer: [Int]
    enum CodingKeys: String, CodingKey {
        case name, floor, totalB = "total_B", routedB = "routed_B", totalKeepCh = "total_keep_ch"
        case keepPct = "keep_pct", deletedPct = "deleted_pct", layerMode = "layer_mode"
        case bitsRouted = "bits_routed", groupSize = "group_size", meanLiveExperts = "mean_live_experts"
        case chPerLayer = "ch_per_layer", maskSHA256 = "mask_sha256"
    }
}

public struct CaleCarveCartridgeMeta: Sendable, Codable, Equatable {
    public static let schemaFormat = "cale_cartridge_mlx_v1"
    public let format, alias, sourceCkpt, kind: String
    public let moeShards: [String]
    public let diskGB: Double
    public let spec: CaleCarveCartridgeSpec
    public let budget: CaleCarveCartridgeBudget
    public let layers: [String: CaleCarveLayerMeta]
    enum CodingKeys: String, CodingKey {
        case format, alias, kind, spec, budget, layers
        case sourceCkpt = "source_ckpt", moeShards = "moe_shards", diskGB = "disk_gb"
    }
}

public struct CaleCarvePlan: Sendable, Codable, Equatable {
    public let config: CaleCarveConfig
    public let layers: [CaleCarveLayerPlan]
    public let totalDonorNeurons: Int
    public let estimatedCartridgeBytes: Int64
    public let cartridgeMeta: CaleCarveCartridgeMeta
    public var totalKeptNeurons: Int { cartridgeMeta.budget.totalKeepCh }
    public var actualDeletedFraction: Double { totalDonorNeurons > 0 ? 1.0 - Double(totalKeptNeurons) / Double(totalDonorNeurons) : 0.0 }
    public var maskSHA256: String { cartridgeMeta.budget.maskSHA256 }
    public var activeMasks: [[[Bool]]] { layers.map(\.activeMasks) }
}

public enum CaleSubNeuronCarverCore: Sendable {
    public static let maxShardBytes: Int64 = 4_200_000_000
    private struct TensorShape: Equatable, Sendable { let layers, experts, neurons: Int }
    private struct RankedNeuron: Sendable { let layer, expert, neuron: Int; let score: Double }

    public static func combineScores(
        vaultScores: [[[Double]]], recoveryScores: [[[Double]]]?, recoveryAlpha: Double
    ) throws(CaleCarveError) -> [[[Double]]] {
        guard recoveryAlpha.isFinite, recoveryAlpha >= 0.0 else { throw .invalidRecoveryAlpha(recoveryAlpha) }
        let shape = try validateScoreTensor(vaultScores)
        guard let recoveryScores else { return vaultScores }
        let recShape = try validateScoreTensor(recoveryScores)
        guard recShape == shape else { throw mismatchError(expected: shape, actual: recShape) }
        var combined = vaultScores
        for l in 0 ..< shape.layers {
            for e in 0 ..< shape.experts {
                for c in 0 ..< shape.neurons {
                    let value = vaultScores[l][e][c] + recoveryAlpha * recoveryScores[l][e][c]
                    guard value.isFinite else { throw .nonFiniteScore(layer: l, expert: e, neuron: c) }
                    combined[l][e][c] = value
                }
            }
        }
        return combined
    }

    public static func carve(
        expertScores: [[[Double]]], recoveryScores: [[[Double]]]? = nil, config: CaleCarveConfig,
        geometry: CaleCartridgeGeometry = .qwen435B, alias: String = "custom_carve"
    ) throws(CaleCarveError) -> CaleCarvePlan {
        try config.validate()
        try geometry.validate()
        let scores = try combineScores(vaultScores: expertScores, recoveryScores: recoveryScores, recoveryAlpha: config.recoveryAlpha)
        let layers = scores.count, experts = scores[0].count, totalDonor = scores.count * scores[0].count * scores[0][0].count
        let targetKept = max(1, min(totalDonor, Int((Double(totalDonor) * (1.0 - config.mode.targetDeletedFraction)).rounded(.toNearestOrAwayFromZero))))
        let masks = try selectNeuronMasks(scores: scores, config: config, targetKept: targetKept)
        var layerPlans: [CaleCarveLayerPlan] = [], estimatedBytes: Int64 = 0
        layerPlans.reserveCapacity(layers)
        for l in 0 ..< layers {
            let plan = buildLayerPlan(layerIndex: l, layerMask: masks[l], bucketWidths: config.bucketWidths, groupSize: geometry.groupSize)
            layerPlans.append(plan)
            guard plan.buckets.count <= CaleCheckpointManifestCore.maxBucketsPerLayer else {
                throw .invalidBucketWidths(config.bucketWidths)
            }
            estimatedBytes += try estimateLayerBytes(layer: plan, totalExperts: experts, geometry: geometry)
        }
        let meta = buildCartridgeMeta(alias: alias, config: config, geometry: geometry, layers: layerPlans, estimatedBytes: estimatedBytes)
        return CaleCarvePlan(config: config, layers: layerPlans, totalDonorNeurons: totalDonor, estimatedCartridgeBytes: estimatedBytes, cartridgeMeta: meta)
    }

    public static func computeMaskSHA256(activeMasks: [[[Bool]]]) -> String {
        var hasher = SHA256(), row: [UInt8] = []
        for layer in activeMasks {
            for expertMask in layer {
                row.removeAll(keepingCapacity: true)
                for isKept in expertMask { row.append(isKept ? 0 : 1) }
                hasher.update(data: row)
            }
        }
        return hasher.finalize().map { $0 < 16 ? "0\(String($0, radix: 16))" : String($0, radix: 16) }.joined()
    }

    public static func estimateBucketBytes(
        liveExpertCount: Int, paddedWidth: Int, totalExperts: Int, geometry: CaleCartridgeGeometry
    ) throws(CaleCarveError) -> Int64 {
        try geometry.validate()
        guard (1 ... CaleCheckpointManifestCore.maxExpertsPerLayer).contains(totalExperts),
              (0 ... totalExperts).contains(liveExpertCount),
              (1 ... CaleCheckpointManifestCore.maxBucketWidth).contains(paddedWidth) else {
            throw .invalidGeometry("invalid packed expert count or width")
        }
        guard liveExpertCount > 0 else { return 0 }
        let eAlloc = Int64(liveExpertCount + 1), d = Int64(geometry.hiddenDim)
        let w = Int64(paddedWidth), bits = Int64(geometry.quantBits), gs = Int64(geometry.groupSize)
        let guRow = ceilDiv(d * bits, 8) + 4 * ceilDiv(d, gs), dnRow = ceilDiv(w * bits, 8) + 4 * ceilDiv(w, gs)
        return eAlloc * (2 * w) * guRow + eAlloc * d * dnRow + Int64(totalExperts) * 4 + eAlloc * w
    }
}

extension CaleSubNeuronCarverCore {
    private static func ceilDiv(_ n: Int64, _ d: Int64) -> Int64 { (n + d - 1) / d }

    private static func mismatchError(expected: TensorShape, actual: TensorShape) -> CaleCarveError {
        if actual.layers != expected.layers { return .raggedScoreTensor(layer: 0, expert: nil, expected: expected.layers, actual: actual.layers) }
        if actual.experts != expected.experts { return .raggedScoreTensor(layer: 0, expert: nil, expected: expected.experts, actual: actual.experts) }
        return .raggedScoreTensor(layer: 0, expert: 0, expected: expected.neurons, actual: actual.neurons)
    }

    private static func validateScoreTensor(_ scores: [[[Double]]]) throws(CaleCarveError) -> TensorShape {
        guard let firstLayer = scores.first, let firstExpert = firstLayer.first, !firstExpert.isEmpty else { throw .emptyExpertScores }
        let experts = firstLayer.count, neurons = firstExpert.count
        guard scores.count <= CaleCheckpointManifestCore.maxLayerCount,
              experts <= CaleCheckpointManifestCore.maxExpertsPerLayer,
              neurons <= CaleCheckpointManifestCore.maxBucketWidth else {
            throw .invalidGeometry("score tensor exceeds cartridge limits")
        }
        for l in 0 ..< scores.count {
            guard scores[l].count == experts else { throw .raggedScoreTensor(layer: l, expert: nil, expected: experts, actual: scores[l].count) }
            for e in 0 ..< experts {
                guard scores[l][e].count == neurons else { throw .raggedScoreTensor(layer: l, expert: e, expected: neurons, actual: scores[l][e].count) }
                for c in 0 ..< neurons where !scores[l][e][c].isFinite { throw .nonFiniteScore(layer: l, expert: e, neuron: c) }
            }
        }
        return TensorShape(layers: scores.count, experts: experts, neurons: neurons)
    }

    private static func isHigherPriority(_ lhs: RankedNeuron, _ rhs: RankedNeuron) -> Bool {
        if lhs.score != rhs.score { return lhs.score > rhs.score }
        if lhs.layer != rhs.layer { return lhs.layer < rhs.layer }
        return lhs.expert != rhs.expert ? lhs.expert < rhs.expert : lhs.neuron < rhs.neuron
    }

    private static func markTop(_ candidates: inout [RankedNeuron], count: Int, into masks: inout [[[Bool]]]) {
        guard count > 0 else { return }
        candidates.sort(by: isHigherPriority)
        for item in candidates.prefix(count) { masks[item.layer][item.expert][item.neuron] = true }
    }

    private static func unmarkedPool(scores: [[[Double]]], masks: [[[Bool]]], layers: Range<Int>) -> [RankedNeuron] {
        var pool: [RankedNeuron] = []
        for l in layers {
            for e in 0 ..< scores[l].count {
                for c in 0 ..< scores[l][e].count where !masks[l][e][c] {
                    pool.append(RankedNeuron(layer: l, expert: e, neuron: c, score: scores[l][e][c]))
                }
            }
        }
        return pool
    }

    private static func selectNeuronMasks(scores: [[[Double]]], config: CaleCarveConfig, targetKept: Int) throws(CaleCarveError) -> [[[Bool]]] {
        let layers = scores.count, experts = scores[0].count, neurons = scores[0][0].count
        guard config.floorPerExpert <= neurons else { throw .floorBudgetInfeasible(required: config.floorPerExpert, available: neurons) }
        let floorTotal = layers * experts * config.floorPerExpert
        guard floorTotal <= targetKept else { throw .floorBudgetInfeasible(required: floorTotal, available: targetKept) }
        var masks = Array(repeating: Array(repeating: Array(repeating: false, count: neurons), count: experts), count: layers)
        if config.floorPerExpert > 0 {
            for l in 0 ..< layers {
                for e in 0 ..< experts {
                    var pool = (0 ..< neurons).map { RankedNeuron(layer: l, expert: e, neuron: $0, score: scores[l][e][$0]) }
                    markTop(&pool, count: config.floorPerExpert, into: &masks)
                }
            }
        }
        let remaining = targetKept - floorTotal
        guard remaining > 0 else { return masks }
        if config.accordionFlat {
            var pool = unmarkedPool(scores: scores, masks: masks, layers: 0 ..< layers)
            markTop(&pool, count: remaining, into: &masks)
        } else {
            let budgets = distributePerLayerBudgets(totalKept: targetKept, layerCount: layers)
            for l in 0 ..< layers {
                var pool = unmarkedPool(scores: scores, masks: masks, layers: l ..< (l + 1))
                markTop(&pool, count: budgets[l] - experts * config.floorPerExpert, into: &masks)
            }
        }
        return masks
    }

    private static func distributePerLayerBudgets(totalKept: Int, layerCount: Int) -> [Int] {
        var budgets = Array(repeating: totalKept / layerCount, count: layerCount)
        let rem = totalKept % layerCount
        guard rem > 0 else { return budgets }
        let center = Double(layerCount - 1) / 2.0
        let order = (0 ..< layerCount).sorted { lhs, rhs in
            let dl = abs(Double(lhs) - center), dr = abs(Double(rhs) - center)
            return dl != dr ? dl < dr : lhs < rhs
        }
        for idx in order.prefix(rem) { budgets[idx] += 1 }
        return budgets
    }
}

extension CaleSubNeuronCarverCore {
    private static func buildLayerPlan(layerIndex: Int, layerMask: [[Bool]], bucketWidths: [Int], groupSize: Int) -> CaleCarveLayerPlan {
        let experts = layerMask.count, neurons = layerMask[0].count
        let counts = layerMask.map { $0.count(where: { $0 }) }
        var bounds = bucketWidths
        if let last = bounds.last, last < neurons { bounds.append(neurons) }
        var layerRemap = Array(repeating: -1, count: experts), expertBucketIndices = Array(repeating: -1, count: experts)
        var buckets: [CaleCarveBucketAssignment] = [], loPrev = 0
        for hi in bounds {
            let live = (0 ..< experts).filter { counts[$0] > loPrev && counts[$0] <= hi }
            loPrev = hi
            guard !live.isEmpty else { continue }
            let maxK = live.map { counts[$0] }.max() ?? 0
            let paddedWidth = hi % groupSize == 0 ? max(groupSize, ((maxK + groupSize - 1) / groupSize) * groupSize) : min(hi, neurons)
            let bucketIdx = buckets.count
            var bucketRemap = Array(repeating: -1, count: experts)
            var activeMask = Array(repeating: Array(repeating: false, count: paddedWidth), count: live.count)
            for (slot, expertIdx) in live.enumerated() {
                (bucketRemap[expertIdx], layerRemap[expertIdx], expertBucketIndices[expertIdx]) = (slot, slot, bucketIdx)
                for k in 0 ..< counts[expertIdx] { activeMask[slot][k] = true }
            }
            buckets.append(CaleCarveBucketAssignment(
                bucketIndex: bucketIdx, widthBound: hi, paddedWidth: paddedWidth,
                liveExperts: live, remap: bucketRemap, activeMask: activeMask
            ))
        }
        return CaleCarveLayerPlan(
            layerIndex: layerIndex, donorNeurons: experts * neurons, remap: layerRemap,
            expertBucketIndices: expertBucketIndices, activeMasks: layerMask, buckets: buckets
        )
    }

    private static func estimateLayerBytes(
        layer: CaleCarveLayerPlan, totalExperts: Int, geometry: CaleCartridgeGeometry
    ) throws(CaleCarveError) -> Int64 {
        var bytes = Int64(totalExperts)
        for bucket in layer.buckets {
            bytes += try estimateBucketBytes(
                liveExpertCount: bucket.liveExperts.count, paddedWidth: bucket.paddedWidth, totalExperts: totalExperts, geometry: geometry
            )
        }
        return bytes
    }

    private static func buildLayerMetas(layers: [CaleCarveLayerPlan], geometry: CaleCartridgeGeometry) -> [String: CaleCarveLayerMeta] {
        let fmt = CaleCarveQuantFormat(bits: geometry.quantBits, groupSize: geometry.groupSize, mode: "affine")
        var result: [String: CaleCarveLayerMeta] = [:]
        for layer in layers {
            let key = layer.layerIndex < 10 ? "L0\(layer.layerIndex)" : "L\(layer.layerIndex)"
            let padded = layer.buckets.reduce(0) { $0 + $1.liveExperts.count * $1.paddedWidth }, keep = layer.keptNeurons
            let stats = CaleCarveLayerStats(
                nBuckets: layer.buckets.count, totalKeep: keep, totalPaddedSlots: padded,
                bucketWidths: layer.buckets.map(\.paddedWidth), bucketExperts: layer.buckets.map { $0.liveExperts.count },
                padRatio: keep > 0 ? roundTo(Double(padded) / Double(keep), decimals: 3) : 0.0
            )
            result[key] = CaleCarveLayerMeta(nBuckets: layer.buckets.count, guFmt: fmt, dnFmt: fmt, stats: stats)
        }
        return result
    }

    private static func buildCartridgeMeta(
        alias: String, config: CaleCarveConfig, geometry: CaleCartridgeGeometry, layers: [CaleCarveLayerPlan], estimatedBytes: Int64
    ) -> CaleCarveCartridgeMeta {
        let totalDonor = layers.reduce(0) { $0 + $1.donorNeurons }, chPerLayer = layers.map(\.keptNeurons)
        let totalKeep = chPerLayer.reduce(0, +), keepFrac = totalDonor > 0 ? Double(totalKeep) / Double(totalDonor) : 0.0
        let routedB = roundTo(Double(totalKeep) * Double(3 * geometry.hiddenDim) / 1e9, decimals: 4)
        let meanLive = layers.isEmpty ? 0.0 : Double(layers.reduce(0) { $0 + $1.liveExpertCount }) / Double(layers.count)
        let budget = CaleCarveCartridgeBudget(
            name: alias, layerMode: config.accordionFlat ? "flat" : "per_layer",
            maskSHA256: computeMaskSHA256(activeMasks: layers.map(\.activeMasks)),
            totalB: roundTo(geometry.backboneBillionParams + routedB, decimals: 4), routedB: routedB,
            keepPct: roundTo(100.0 * keepFrac, decimals: 4), deletedPct: roundTo(100.0 * (1.0 - keepFrac), decimals: 4),
            meanLiveExperts: roundTo(meanLive, decimals: 2), totalKeepCh: totalKeep, floor: config.floorPerExpert,
            bitsRouted: geometry.quantBits, groupSize: geometry.groupSize, chPerLayer: chPerLayer
        )
        let spec = CaleCarveCartridgeSpec(
            tag: alias, schedule: config.accordionFlat ? "accordion_flat" : "accordion_per_layer", routedMode: "nofallback",
            minChPerExpert: config.floorPerExpert, bitsRouted: geometry.quantBits, recoveryAlpha: config.recoveryAlpha
        )
        let shardCount = max(1, Int(ceilDiv(max(1, estimatedBytes), maxShardBytes)))
        let shards = (1 ... shardCount).map { "packed_moe-\(pad5($0))-of-\(pad5(shardCount)).safetensors" }
        return CaleCarveCartridgeMeta(
            format: CaleCarveCartridgeMeta.schemaFormat, alias: alias, sourceCkpt: alias, kind: config.mode.cartridgeKind,
            moeShards: shards, diskGB: roundTo(Double(estimatedBytes) / 1e9, decimals: 3),
            spec: spec, budget: budget, layers: buildLayerMetas(layers: layers, geometry: geometry)
        )
    }

    private static func pad5(_ value: Int) -> String {
        let raw = String(value); return raw.count < 5 ? String(repeating: "0", count: 5 - raw.count) + raw : raw
    }

    private static func roundTo(_ value: Double, decimals: Int) -> Double {
        let factor = Foundation.pow(10.0, Double(decimals)); return (value * factor).rounded() / factor
    }
}
