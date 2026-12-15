import Foundation

public enum KLKnapsackItemKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case linear, experts, embed, head, ple, kv
}

public enum KLKnapsackCodeFamily: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case trellis, lloydMax, fp16, kvBits
}

public enum KLKnapsackCodeOption: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case tr1, tr2, tr3, tr4
    case lm4, lm5, lm6, lm8
    case fp16
    case kv2, kv3, kv4, kv5, kv6, kv8, kv16

    public var family: KLKnapsackCodeFamily {
        switch self {
        case .tr1, .tr2, .tr3, .tr4: .trellis
        case .lm4, .lm5, .lm6, .lm8: .lloydMax
        case .fp16: .fp16
        case .kv2, .kv3, .kv4, .kv5, .kv6, .kv8, .kv16: .kvBits
        }
    }

    public var bitsPerWeight: Int {
        switch self {
        case .tr1: 1
        case .tr2, .kv2: 2
        case .tr3, .kv3: 3
        case .tr4, .lm4, .kv4: 4
        case .lm5, .kv5: 5
        case .lm6, .kv6: 6
        case .lm8, .kv8: 8
        case .fp16, .kv16: 16
        }
    }

    public var decodeOpsPerWeight: Double {
        switch family {
        case .fp16: 1.0
        case .lloydMax, .kvBits: 2.0
        case .trellis: 3.0
        }
    }

    public static let matrixDefaultOptions: [KLKnapsackCodeOption] = [.tr2, .tr3, .tr4, .lm4, .lm5, .lm6, .lm8, .fp16]
    public static let embeddingDefaultOptions: [KLKnapsackCodeOption] = [.tr1, .tr2, .tr3, .tr4, .lm5, .lm6, .lm8, .fp16]
    public static let defaultRatiosToTr3: [KLKnapsackCodeOption: Double] = [
        .tr1: 16.0, .tr2: 4.04, .tr3: 1.0, .tr4: 0.263,
        .lm4: 0.48, .lm5: 0.125, .lm6: 0.032, .lm8: 0.002, .fp16: 0.0
    ]

    public func storedBits(
        rows: Int,
        cols: Int,
        trellisRunLength: Int = 256,
        rowRotation: Bool = true,
        blockWidth: Int? = nil
    ) -> Double {
        guard rows > 0, cols > 0 else { return 0 }
        if self == .fp16 || self == .kv16 {
            return 16.0 * Double(rows) * Double(cols)
        }
        if let blockWidth, blockWidth > 0, cols.isMultiple(of: blockWidth) {
            return Double(cols / blockWidth) * storedBits(
                rows: rows, cols: blockWidth, trellisRunLength: trellisRunLength,
                rowRotation: rowRotation, blockWidth: nil)
        }
        let weights = Double(rows) * Double(cols)
        let baseBits = Double(bitsPerWeight) * weights + 16.0 * Double(rows)
            + Double(cols) + (rowRotation ? Double(rows) : 0.0)
        guard family == .trellis else { return baseBits }
        return baseBits + Double(12 - bitsPerWeight) * weights / Double(max(1, trellisRunLength))
    }
}

public enum KLKnapsackCostTarget: String, Sendable, Codable, Equatable, CaseIterable {
    case disk, laptop, server, npu
}

public struct KLKnapsackCostModel: Sendable, Codable, Equatable {
    public var target: KLKnapsackCostTarget
    public var batchSize: Int
    public var contextLength: Int
    public var decodeOpPrice: Double

    public init(target: KLKnapsackCostTarget, batchSize: Int, contextLength: Int, decodeOpPrice: Double) throws(BasaltError) {
        guard batchSize >= 1, contextLength >= 0, decodeOpPrice.isFinite, decodeOpPrice >= 0 else {
            throw .invalidRequestStructure(details: "kl knapsack: invalid cost model parameters")
        }
        self.target = target
        self.batchSize = batchSize
        self.contextLength = contextLength
        self.decodeOpPrice = decodeOpPrice
    }

    public static func preset(_ target: KLKnapsackCostTarget) -> KLKnapsackCostModel {
        switch target {
        case .disk: KLKnapsackCostModel(unchecked: .disk, batchSize: 1, contextLength: 0, decodeOpPrice: 0.0)
        case .laptop: KLKnapsackCostModel(unchecked: .laptop, batchSize: 1, contextLength: 2048, decodeOpPrice: 0.0)
        case .server: KLKnapsackCostModel(unchecked: .server, batchSize: 32, contextLength: 16_384, decodeOpPrice: 0.0)
        case .npu: KLKnapsackCostModel(unchecked: .npu, batchSize: 1, contextLength: 2048, decodeOpPrice: 2.0)
        }
    }

    private init(unchecked target: KLKnapsackCostTarget, batchSize: Int, contextLength: Int, decodeOpPrice: Double) {
        self.target = target
        self.batchSize = batchSize
        self.contextLength = contextLength
        self.decodeOpPrice = decodeOpPrice
    }

    public func price(for candidate: KLKnapsackCandidate) -> Double {
        if candidate.item.kind == .kv {
            return Double(contextLength) * candidate.kvBitsPerToken
        }
        let multiplier = (contextLength > 0 || decodeOpPrice > 0) ? Double(max(1, candidate.item.execCount)) : 1.0
        let computeTerm = decodeOpPrice * candidate.option.decodeOpsPerWeight * Double(candidate.item.weightCount)
        return multiplier * (candidate.bits + computeTerm) / Double(max(1, batchSize))
    }
}

public struct KLKnapsackItemGeometry: Sendable, Codable, Equatable {
    public var trellisRunLength: Int
    public var execCount: Int
    public var rowRotation: Bool
    public var blockWidth: Int?

    public init(trellisRunLength: Int = 256, execCount: Int = 1, rowRotation: Bool = true, blockWidth: Int? = nil) {
        self.trellisRunLength = max(1, trellisRunLength)
        self.execCount = max(1, execCount)
        self.rowRotation = rowRotation
        self.blockWidth = blockWidth
    }
}

public struct KLKnapsackItemSpec: Sendable, Codable, Equatable {
    public var itemID: String
    public var kind: KLKnapsackItemKind
    public var layerIndex: Int?
    public var role: String
    public var rows: Int
    public var cols: Int
    public var trellisRunLength: Int
    public var execCount: Int
    public var rowRotation: Bool
    public var blockWidth: Int?

    public var weightCount: Int64 { Int64(rows) * Int64(cols) }

    public init(itemID: String, kind: KLKnapsackItemKind, role: String, rows: Int, cols: Int, layerIndex: Int? = nil) {
        self.itemID = itemID
        self.kind = kind
        self.layerIndex = layerIndex
        self.role = role
        self.rows = rows
        self.cols = cols
        self.trellisRunLength = 256
        self.execCount = 1
        self.rowRotation = true
        self.blockWidth = nil
    }

    public func withGeometry(_ geometry: KLKnapsackItemGeometry) -> KLKnapsackItemSpec {
        var copy = self
        copy.trellisRunLength = geometry.trellisRunLength
        copy.execCount = geometry.execCount
        copy.rowRotation = geometry.rowRotation
        copy.blockWidth = geometry.blockWidth
        return copy
    }
}

public struct KLKnapsackCandidate: Sendable, Codable, Equatable {
    public var item: KLKnapsackItemSpec
    public var option: KLKnapsackCodeOption
    public var klDivergence: Double
    public var bits: Double
    public var kvBitsPerToken: Double
    public var isPredicted: Bool

    public init(
        item: KLKnapsackItemSpec,
        option: KLKnapsackCodeOption,
        klDivergence: Double,
        bits: Double? = nil,
        kvBitsPerToken: Double = 0,
        isPredicted: Bool = false
    ) {
        self.item = item
        self.option = option
        self.klDivergence = klDivergence
        self.bits = bits ?? option.storedBits(
            rows: item.rows, cols: item.cols, trellisRunLength: item.trellisRunLength,
            rowRotation: item.rowRotation, blockWidth: item.blockWidth)
        self.kvBitsPerToken = kvBitsPerToken
        self.isPredicted = isPredicted
    }

    public func validate() throws(BasaltError) {
        guard !item.itemID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "kl knapsack: itemID must not be empty")
        }
        guard item.rows >= 0, item.cols >= 0 else {
            throw .invalidRequestStructure(details: "kl knapsack: negative shape on '\(item.itemID)'")
        }
        guard klDivergence.isFinite, klDivergence >= 0, bits.isFinite, bits >= 0, kvBitsPerToken.isFinite, kvBitsPerToken >= 0 else {
            throw .invalidRequestStructure(details: "kl knapsack: non-finite or negative metrics on '\(item.itemID)'")
        }
    }
}

public enum KLKnapsackBudget: Sendable, Codable, Equatable {
    case absolute(Double)
    case bitsPerWeight(Double)
    case matchReference(reference: [KLKnapsackItemKind: KLKnapsackCodeOption], scale: Double)
}

public struct KLKnapsackSelection: Sendable, Codable, Equatable {
    public var itemID: String
    public var kind: KLKnapsackItemKind
    public var layerIndex: Int?
    public var role: String
    public var option: KLKnapsackCodeOption
    public var cost: Double
    public var predictedKL: Double
    public var bits: Double
    public var weightCount: Int64
    public var isPredicted: Bool
}

public struct KLKnapsackRatioTable: Sendable, Codable, Equatable {
    public var anchor: KLKnapsackCodeOption
    public var overall: [KLKnapsackCodeOption: Double]
    public var byRole: [String: [KLKnapsackCodeOption: Double]]
}

public struct KLKnapsackAllocationPlan: Sendable, Codable, Equatable {
    public var target: KLKnapsackCostTarget
    public var costModel: KLKnapsackCostModel
    public var budget: Double
    public var totalCost: Double
    public var totalPredictedKL: Double
    public var totalWeightBits: Double
    public var totalWeights: Int64
    public var selections: [KLKnapsackSelection]
    public var summaryByRole: [String: Double]
    public var summaryByKind: [String: Double]
}

public enum KLKnapsackCompiler: Sendable {
    public static func predictMissingOptions(
        from measurements: [KLKnapsackCandidate],
        targetOptions: [KLKnapsackCodeOption]? = nil,
        floorOption: KLKnapsackCodeOption? = nil
    ) throws(BasaltError) -> (candidates: [KLKnapsackCandidate], ratios: KLKnapsackRatioTable) {
        guard !measurements.isEmpty else {
            throw .invalidRequestStructure(details: "kl knapsack: measurements must not be empty")
        }
        var grouped: [String: [KLKnapsackCodeOption: KLKnapsackCandidate]] = [:]
        for entry in measurements {
            try entry.validate()
            grouped[entry.item.itemID, default: [:]][entry.option] = entry
        }
        if let floorOption { grouped = subtractFloor(grouped: grouped, floorOption: floorOption) }
        let wanted = resolvedWantedOptions(grouped: grouped, targetOptions: targetOptions)
        let roleTable = buildRatioLookup(grouped: grouped)
        let filled = expandPredictions(grouped: grouped, wanted: wanted, ratioLookup: roleTable)
        let sortedOut = filled.keys.sorted().flatMap { id in
            filled[id]!.values.sorted { $0.option.bitsPerWeight < $1.option.bitsPerWeight }
        }
        return (sortedOut, extractRatioTable(from: roleTable))
    }

    public static func allocate(
        candidates: [KLKnapsackCandidate],
        costModel: KLKnapsackCostModel,
        budget: KLKnapsackBudget,
        includedKinds: Set<KLKnapsackItemKind>? = nil,
        allowedOptions: Set<KLKnapsackCodeOption>? = nil,
        cells: Int = 20_000
    ) throws(BasaltError) -> KLKnapsackAllocationPlan {
        guard cells >= 1 else { throw .invalidRequestStructure(details: "kl knapsack: DP cells must be >= 1") }
        let grouped = try groupCandidates(candidates: candidates, includedKinds: includedKinds, allowedOptions: allowedOptions)
        let itemIDs = grouped.keys.sorted()
        guard !itemIDs.isEmpty else { throw .invalidRequestStructure(details: "kl knapsack: no eligible items after filtering") }
        let resolvedBudget = try computeBudget(budget: budget, itemIDs: itemIDs, grouped: grouped, costModel: costModel)
        let optionGroups = itemIDs.map { grouped[$0]!.sorted { $0.option.bitsPerWeight < $1.option.bitsPerWeight } }
        let picked = try solveMultipleChoiceDP(groups: optionGroups, costModel: costModel, budget: resolvedBudget, cells: cells)
        return buildPlan(itemIDs: itemIDs, optionGroups: optionGroups, pickedIndices: picked, costModel: costModel, budget: resolvedBudget)
    }
}

extension KLKnapsackCompiler {
    private static func subtractFloor(
        grouped: [String: [KLKnapsackCodeOption: KLKnapsackCandidate]],
        floorOption: KLKnapsackCodeOption
    ) -> [String: [KLKnapsackCodeOption: KLKnapsackCandidate]] {
        var byLayer: [Int: [Double]] = [:]
        var byKind: [KLKnapsackItemKind: [Double]] = [:]
        for opts in grouped.values {
            guard let sample = opts.values.first, sample.item.kind != .kv,
                  let floorRec = opts[floorOption], !floorRec.isPredicted else { continue }
            if (sample.item.kind == .linear || sample.item.kind == .experts), let layer = sample.item.layerIndex {
                byLayer[layer, default: []].append(floorRec.klDivergence)
            } else {
                byKind[sample.item.kind, default: []].append(floorRec.klDivergence)
            }
        }
        let layerMedians = byLayer.mapValues { median($0) }
        let kindMedians = byKind.mapValues { median($0) }
        var out = grouped
        for (itemID, opts) in grouped {
            guard let sample = opts.values.first, sample.item.kind != .kv else { continue }
            guard let floorValue = floorFor(sample: sample, opts: opts, floorOption: floorOption, layerMedians: layerMedians, kindMedians: kindMedians) else { continue }
            for (opt, var rec) in opts where opt != .fp16 && opt != .kv16 {
                rec.klDivergence = max(0.0, rec.klDivergence - floorValue)
                out[itemID]?[opt] = rec
            }
        }
        return out
    }

    private static func floorFor(
        sample: KLKnapsackCandidate,
        opts: [KLKnapsackCodeOption: KLKnapsackCandidate],
        floorOption: KLKnapsackCodeOption,
        layerMedians: [Int: Double],
        kindMedians: [KLKnapsackItemKind: Double]
    ) -> Double? {
        if let own = opts[floorOption], !own.isPredicted { return own.klDivergence }
        if (sample.item.kind == .linear || sample.item.kind == .experts), let layer = sample.item.layerIndex {
            let nearby = (layer - 2 ... layer + 2).compactMap { layerMedians[$0] }
            return nearby.isEmpty ? nil : median(nearby)
        }
        return kindMedians[sample.item.kind]
    }

    private static func resolvedWantedOptions(
        grouped: [String: [KLKnapsackCodeOption: KLKnapsackCandidate]],
        targetOptions: [KLKnapsackCodeOption]?
    ) -> [KLKnapsackItemKind: [KLKnapsackCodeOption]] {
        if let targetOptions {
            let full = targetOptions.contains(.fp16) ? targetOptions : targetOptions + [.fp16]
            return Dictionary(uniqueKeysWithValues: KLKnapsackItemKind.allCases.filter { $0 != .kv }.map { ($0, full) })
        }
        var seen: [KLKnapsackItemKind: Set<KLKnapsackCodeOption>] = [:]
        for opts in grouped.values {
            for rec in opts.values where !rec.isPredicted && rec.item.kind != .kv {
                seen[rec.item.kind, default: []].insert(rec.option)
            }
        }
        return seen.mapValues { set in
            let defaults = set.contains(.tr1) ? KLKnapsackCodeOption.embeddingDefaultOptions : KLKnapsackCodeOption.matrixDefaultOptions
            return Array(Set(defaults).union(set)).sorted { $0.bitsPerWeight < $1.bitsPerWeight }
        }
    }

    private static func buildRatioLookup(
        grouped: [String: [KLKnapsackCodeOption: KLKnapsackCandidate]]
    ) -> [String: [KLKnapsackCodeOption: Double]] {
        var roleBuckets: [String: [[KLKnapsackCodeOption: KLKnapsackCandidate]]] = [:]
        for opts in grouped.values {
            guard let sample = opts.values.first, sample.item.kind != .kv else { continue }
            roleBuckets[sample.item.role, default: []].append(opts)
            roleBuckets["kind:\(sample.item.kind.rawValue)", default: []].append(opts)
        }
        var lookup: [String: [KLKnapsackCodeOption: Double]] = [:]
        for (bucketKey, recordsList) in roleBuckets {
            var optRatios: [KLKnapsackCodeOption: [Double]] = [:]
            for opts in recordsList {
                guard let tr3 = opts[.tr3], !tr3.isPredicted, tr3.klDivergence > 0 else { continue }
                for (opt, rec) in opts where !rec.isPredicted && opt != .fp16 {
                    optRatios[opt, default: []].append(rec.klDivergence / tr3.klDivergence)
                }
            }
            lookup[bucketKey] = optRatios.mapValues { median($0) }
        }
        return lookup
    }
}

extension KLKnapsackCompiler {
    private static func expandPredictions(
        grouped: [String: [KLKnapsackCodeOption: KLKnapsackCandidate]],
        wanted: [KLKnapsackItemKind: [KLKnapsackCodeOption]],
        ratioLookup: [String: [KLKnapsackCodeOption: Double]]
    ) -> [String: [KLKnapsackCodeOption: KLKnapsackCandidate]] {
        var out = grouped
        for (itemID, opts) in grouped {
            guard let sample = opts.values.first, sample.item.kind != .kv else { continue }
            var updated = opts
            if updated[.fp16] == nil {
                updated[.fp16] = KLKnapsackCandidate(item: sample.item, option: .fp16, klDivergence: 0.0, isPredicted: false)
            }
            let anchorOpt: KLKnapsackCodeOption? = [KLKnapsackCodeOption.tr3, .tr2].first { updated[$0].map { !$0.isPredicted } ?? false }
            if let anchorOpt, let anchorRec = updated[anchorOpt] {
                for opt in (wanted[sample.item.kind] ?? KLKnapsackCodeOption.matrixDefaultOptions) where updated[opt] == nil {
                    if let ratio = resolveRatio(option: opt, anchor: anchorOpt, item: sample.item, ratioLookup: ratioLookup) {
                        updated[opt] = KLKnapsackCandidate(
                            item: anchorRec.item, option: opt,
                            klDivergence: max(0.0, anchorRec.klDivergence * ratio), isPredicted: true)
                    }
                }
            }
            out[itemID] = updated
        }
        return out
    }

    private static func resolveRatio(
        option: KLKnapsackCodeOption,
        anchor: KLKnapsackCodeOption,
        item: KLKnapsackItemSpec,
        ratioLookup: [String: [KLKnapsackCodeOption: Double]]
    ) -> Double? {
        if option == .fp16 { return 0.0 }
        if option == anchor { return 1.0 }
        for key in [item.role, "kind:\(item.kind.rawValue)"] {
            if let map = ratioLookup[key], let optR = map[option], let ancR = map[anchor], ancR > 0 {
                return optR / ancR
            }
        }
        if anchor == .tr3 { return KLKnapsackCodeOption.defaultRatiosToTr3[option] }
        guard let optDef = KLKnapsackCodeOption.defaultRatiosToTr3[option],
              let ancDef = KLKnapsackCodeOption.defaultRatiosToTr3[anchor], ancDef > 0 else { return nil }
        return optDef / ancDef
    }

    private static func extractRatioTable(from lookup: [String: [KLKnapsackCodeOption: Double]]) -> KLKnapsackRatioTable {
        var perOption: [KLKnapsackCodeOption: [Double]] = [:]
        var byRole: [String: [KLKnapsackCodeOption: Double]] = [:]
        for (key, map) in lookup where !key.hasPrefix("kind:") {
            byRole[key] = map
            for (opt, val) in map { perOption[opt, default: []].append(val) }
        }
        var overall = perOption.mapValues { median($0) }
        for (opt, defVal) in KLKnapsackCodeOption.defaultRatiosToTr3 where overall[opt] == nil {
            overall[opt] = defVal
        }
        return KLKnapsackRatioTable(anchor: .tr3, overall: overall, byRole: byRole)
    }

    private static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        guard !sorted.isEmpty else { return 0.0 }
        let mid = sorted.count / 2
        return sorted.count.isMultiple(of: 2) ? 0.5 * (sorted[mid - 1] + sorted[mid]) : sorted[mid]
    }
}

extension KLKnapsackCompiler {
    private static func groupCandidates(
        candidates: [KLKnapsackCandidate],
        includedKinds: Set<KLKnapsackItemKind>?,
        allowedOptions: Set<KLKnapsackCodeOption>?
    ) throws(BasaltError) -> [String: [KLKnapsackCandidate]] {
        var grouped: [String: [KLKnapsackCodeOption: KLKnapsackCandidate]] = [:]
        for candidate in candidates {
            try candidate.validate()
            if let includedKinds, !includedKinds.contains(candidate.item.kind) { continue }
            let alwaysKeep = candidate.option == .fp16 || candidate.option == .kv16
            if let allowedOptions, !alwaysKeep, !allowedOptions.contains(candidate.option) { continue }
            grouped[candidate.item.itemID, default: [:]][candidate.option] = candidate
        }
        return grouped.mapValues { Array($0.values) }
    }

    private static func computeBudget(
        budget: KLKnapsackBudget,
        itemIDs: [String],
        grouped: [String: [KLKnapsackCandidate]],
        costModel: KLKnapsackCostModel
    ) throws(BasaltError) -> Double {
        switch budget {
        case .absolute(let value):
            guard value.isFinite, value >= 0 else {
                throw .invalidRequestStructure(details: "kl knapsack: budget must be finite and >= 0")
            }
            return value
        case .bitsPerWeight(let bpw):
            guard bpw.isFinite, bpw > 0 else {
                throw .invalidRequestStructure(details: "kl knapsack: bitsPerWeight budget must be > 0")
            }
            let totalWeights: Int64 = itemIDs.reduce(0) { acc, id in
                guard let sample = grouped[id]?.first, sample.item.kind != .kv else { return acc }
                return acc + sample.item.weightCount
            }
            return bpw * Double(totalWeights)
        case .matchReference(let reference, let scale):
            guard scale.isFinite, scale > 0 else {
                throw .invalidRequestStructure(details: "kl knapsack: match scale must be > 0")
            }
            var sumCost = 0.0
            for id in itemIDs {
                let opts = grouped[id]!
                guard let refOpt = reference[opts[0].item.kind],
                      let matched = opts.first(where: { $0.option == refOpt }) else {
                    throw .invalidRequestStructure(details: "kl knapsack: missing reference option for item '\(id)'")
                }
                sumCost += costModel.price(for: matched)
            }
            return sumCost * scale
        }
    }

    private static func solveMultipleChoiceDP(
        groups: [[KLKnapsackCandidate]],
        costModel: KLKnapsackCostModel,
        budget: Double,
        cells: Int
    ) throws(BasaltError) -> [Int] {
        let costs = groups.map { $0.map { costModel.price(for: $0) } }
        let losses = groups.map { $0.map { max(0.0, $0.klDivergence) } }
        let lows = costs.map { $0.min() ?? 0.0 }
        let room = budget - lows.reduce(0.0, +)
        guard room >= -1e-6 else {
            throw .invalidRequestStructure(details: "kl knapsack: budget \(budget) is \(-room) below minimum achievable cost")
        }
        let safeRoom = max(0.0, room)
        let effectiveCells = safeRoom > 0 ? cells : 0
        let unit = safeRoom > 0 ? safeRoom / Double(effectiveCells) : 1.0
        let strideLen = effectiveCells + 1
        var dp = [Double](repeating: 0.0, count: strideLen)
        var pick = [UInt8](repeating: 0, count: groups.count * strideLen)
        var stepsByItem: [[Int]] = []
        stepsByItem.reserveCapacity(groups.count)
        for idx in groups.indices {
            let itemSteps = costs[idx].map { max(0, Int(ceil(($0 - lows[idx]) / unit - 1e-9))) }
            stepsByItem.append(itemSteps)
            var nextDP = [Double](repeating: Double.infinity, count: strideLen)
            let rowOffset = idx * strideLen
            for optIdx in groups[idx].indices {
                let w = itemSteps[optIdx]
                guard w <= effectiveCells else { continue }
                let v = losses[idx][optIdx]
                let optByte = UInt8(optIdx)
                for c in w ... effectiveCells where dp[c - w] + v < nextDP[c] {
                    nextDP[c] = dp[c - w] + v
                    pick[rowOffset + c] = optByte
                }
            }
            dp = nextDP
        }
        return backtrack(pick: pick, stepsByItem: stepsByItem, itemCount: groups.count, cells: effectiveCells)
    }

    private static func backtrack(pick: [UInt8], stepsByItem: [[Int]], itemCount: Int, cells: Int) -> [Int] {
        let strideLen = cells + 1
        var chosen = [Int](repeating: 0, count: itemCount)
        var remaining = cells
        for idx in stride(from: itemCount - 1, through: 0, by: -1) {
            let opt = Int(pick[idx * strideLen + remaining])
            chosen[idx] = opt
            remaining = max(0, remaining - stepsByItem[idx][opt])
        }
        return chosen
    }

    private static func buildPlan(
        itemIDs: [String],
        optionGroups: [[KLKnapsackCandidate]],
        pickedIndices: [Int],
        costModel: KLKnapsackCostModel,
        budget: Double
    ) -> KLKnapsackAllocationPlan {
        var selections: [KLKnapsackSelection] = []
        selections.reserveCapacity(itemIDs.count)
        var totalCost = 0.0, totalKL = 0.0, totalWeightBits = 0.0
        var totalWeights: Int64 = 0
        var roleStats: [String: (bits: Double, weights: Int64)] = [:]
        var kindStats: [String: (bits: Double, weights: Int64)] = [:]
        for idx in itemIDs.indices {
            let cand = optionGroups[idx][pickedIndices[idx]]
            let cost = costModel.price(for: cand)
            totalCost += cost
            totalKL += cand.klDivergence
            if cand.item.kind != .kv {
                totalWeightBits += cand.bits
                totalWeights += cand.item.weightCount
                let rPrev = roleStats[cand.item.role] ?? (0.0, 0)
                roleStats[cand.item.role] = (rPrev.bits + cand.bits, rPrev.weights + cand.item.weightCount)
                let kPrev = kindStats[cand.item.kind.rawValue] ?? (0.0, 0)
                kindStats[cand.item.kind.rawValue] = (kPrev.bits + cand.bits, kPrev.weights + cand.item.weightCount)
            }
            selections.append(KLKnapsackSelection(
                itemID: cand.item.itemID, kind: cand.item.kind, layerIndex: cand.item.layerIndex,
                role: cand.item.role, option: cand.option, cost: cost, predictedKL: cand.klDivergence,
                bits: cand.bits, weightCount: cand.item.weightCount, isPredicted: cand.isPredicted))
        }
        return KLKnapsackAllocationPlan(
            target: costModel.target, costModel: costModel, budget: budget, totalCost: totalCost,
            totalPredictedKL: totalKL, totalWeightBits: totalWeightBits, totalWeights: totalWeights,
            selections: selections,
            summaryByRole: roleStats.mapValues { $0.weights > 0 ? $0.bits / Double($0.weights) : 0.0 },
            summaryByKind: kindStats.mapValues { $0.weights > 0 ? $0.bits / Double($0.weights) : 0.0 })
    }
}
