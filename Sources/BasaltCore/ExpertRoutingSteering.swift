import Foundation

public struct SpeculativeSSDMissCapPolicy: Sendable, Equatable, Codable {
    public var maxDraftOnlyMissesPerLayer: Int
    public var minKeptWeightMass: Float

    public init(maxDraftOnlyMissesPerLayer: Int, minKeptWeightMass: Float = 0.5) {
        self.maxDraftOnlyMissesPerLayer = maxDraftOnlyMissesPerLayer
        self.minKeptWeightMass = minKeptWeightMass.isFinite ? min(1, max(0, minKeptWeightMass)) : 0.5
    }

    public func filterDraftRows(
        routedIDs: [[Int]],
        weights: [[Float]],
        isResident: (Int) -> Bool
    ) -> (ids: [[Int]], weights: [[Float]], skippedCount: Int) {
        guard maxDraftOnlyMissesPerLayer >= 0,
              routedIDs.count >= 2,
              routedIDs.count == weights.count
        else {
            return (routedIDs, weights, 0)
        }
        let row0Misses = collectRow0Misses(row: routedIDs[0], isResident: isResident)
        let allowedDraftMisses = selectAllowedDraftMisses(
            routedIDs: routedIDs,
            weights: weights,
            row0Misses: row0Misses,
            isResident: isResident
        )
        let allowedMisses = row0Misses.union(allowedDraftMisses)
        return applyMaskAndRenormalize(
            routedIDs: routedIDs,
            weights: weights,
            allowedMisses: allowedMisses,
            isResident: isResident
        )
    }

    private func collectRow0Misses(row: [Int], isResident: (Int) -> Bool) -> Set<Int> {
        var misses: Set<Int> = []
        for expert in row where expert >= 0 && !isResident(expert) {
            misses.insert(expert)
        }
        return misses
    }

    private func selectAllowedDraftMisses(
        routedIDs: [[Int]],
        weights: [[Float]],
        row0Misses: Set<Int>,
        isResident: (Int) -> Bool
    ) -> Set<Int> {
        guard maxDraftOnlyMissesPerLayer > 0 else { return [] }
        var aggregate: [Int: Float] = [:]
        for rowIdx in 1 ..< routedIDs.count {
            let row = routedIDs[rowIdx]
            let rowW = weights[rowIdx]
            for k in 0 ..< min(row.count, rowW.count) {
                let expert = row[k]
                guard expert >= 0, !isResident(expert), !row0Misses.contains(expert) else { continue }
                aggregate[expert, default: 0] += rowW[k]
            }
        }
        let ranked = aggregate.sorted { lhs, rhs in
            lhs.value != rhs.value ? lhs.value > rhs.value : lhs.key < rhs.key
        }
        return Set(ranked.prefix(maxDraftOnlyMissesPerLayer).map(\.key))
    }

    private func applyMaskAndRenormalize(
        routedIDs: [[Int]],
        weights: [[Float]],
        allowedMisses: Set<Int>,
        isResident: (Int) -> Bool
    ) -> (ids: [[Int]], weights: [[Float]], skippedCount: Int) {
        var outIDs = routedIDs
        var outWeights = weights
        var totalSkipped = 0
        for rowIdx in 1 ..< routedIDs.count {
            let row = routedIDs[rowIdx]
            let rowW = weights[rowIdx]
            let count = min(row.count, rowW.count)
            var keepSum: Float = 0
            var hasKept = false
            for k in 0 ..< count {
                let expert = row[k]
                if expert >= 0 && (isResident(expert) || allowedMisses.contains(expert)) {
                    keepSum += rowW[k]
                    hasKept = true
                }
            }
            guard hasKept, keepSum >= minKeptWeightMass else { continue }
            var rowSkipped = 0
            for k in 0 ..< count {
                let expert = row[k]
                if expert >= 0 && !isResident(expert) && !allowedMisses.contains(expert) {
                    outIDs[rowIdx][k] = -1
                    outWeights[rowIdx][k] = 0
                    rowSkipped += 1
                    totalSkipped += 1
                }
            }
            if rowSkipped > 0, keepSum > 1e-6 {
                let inv = 1.0 / keepSum
                for k in 0 ..< count where outIDs[rowIdx][k] >= 0 {
                    outWeights[rowIdx][k] = rowW[k] * inv
                }
            }
        }
        return (outIDs, outWeights, totalSkipped)
    }
}

public struct ExpertRouteSteering: Sendable, Codable, Equatable {
    public var routePrior: Double
    public var routeMargin: Double?
    public var prefetchSteeredRouting: Bool
    public var tailSkipThreshold: Double?
    public var prefetchDepth: Int
    public var speculativeMissCap: Int?
    public var tailKeepMin: Double?

    public init(
        routePrior: Double = 0,
        routeMargin: Double? = nil,
        prefetchSteeredRouting: Bool = false,
        tailSkipThreshold: Double? = nil,
        prefetchDepth: Int = 1
    ) {
        self.routePrior = routePrior
        self.routeMargin = routeMargin
        self.prefetchSteeredRouting = prefetchSteeredRouting
        self.tailSkipThreshold = tailSkipThreshold
        self.prefetchDepth = prefetchDepth
        self.speculativeMissCap = nil
        self.tailKeepMin = nil
    }

    public func withSpeculativeCap(_ cap: Int?, tailKeepMin: Double? = nil) -> Self {
        var copy = self
        copy.speculativeMissCap = cap
        copy.tailKeepMin = tailKeepMin
        return copy
    }

    public var isActive: Bool {
        routePrior > 0
            || prefetchSteeredRouting
            || (tailSkipThreshold ?? 0) > 0
            || (speculativeMissCap ?? -1) >= 0
    }

    public var speculativeSSDMissPolicy: SpeculativeSSDMissCapPolicy? {
        guard let cap = speculativeMissCap, cap >= 0 else { return nil }
        return SpeculativeSSDMissCapPolicy(
            maxDraftOnlyMissesPerLayer: cap,
            minKeptWeightMass: Float(tailKeepMin ?? 0.5)
        )
    }

    public var effectiveBonus: Float {
        guard routePrior > 0 else { return 0 }
        let clamped = routeMargin.map { min(routePrior, $0) } ?? routePrior
        return Float(max(0, clamped))
    }

    public func validate() throws(BasaltError) {
        guard routePrior.isFinite, routePrior >= 0, routePrior <= 100 else {
            throw .invalidRequestStructure(
                details: "expert route_prior must be in [0, 100], got \(routePrior)"
            )
        }
        if let routeMargin {
            guard routeMargin.isFinite, routeMargin >= 0, routeMargin <= 100 else {
                throw .invalidRequestStructure(
                    details: "expert route_margin must be in [0, 100], got \(routeMargin)"
                )
            }
            guard routePrior > 0 else {
                throw .invalidRequestStructure(
                    details: "expert route_margin requires route_prior > 0"
                )
            }
        }
        if let tailSkipThreshold {
            guard tailSkipThreshold.isFinite, tailSkipThreshold > 0, tailSkipThreshold < 0.5 else {
                throw .invalidRequestStructure(
                    details: "expert tail_skip must be in (0, 0.5), got \(tailSkipThreshold)"
                )
            }
        }
        if let speculativeMissCap, speculativeMissCap < 0 {
            throw .invalidRequestStructure(
                details: "expert speculative_miss_cap must be >= 0, got \(speculativeMissCap)"
            )
        }
        if let tailKeepMin {
            guard tailKeepMin.isFinite, tailKeepMin > 0, tailKeepMin <= 1 else {
                throw .invalidRequestStructure(
                    details: "expert tail_keep_min must be in (0, 1], got \(tailKeepMin)"
                )
            }
        }
        guard (1 ... 4).contains(prefetchDepth) else {
            throw .invalidRequestStructure(
                details: "expert prefetch_depth must be in 1...4, got \(prefetchDepth)"
            )
        }
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        routePrior = try c.decodeIfPresent(Double.self, forKey: .routePrior) ?? 0
        routeMargin = try c.decodeIfPresent(Double.self, forKey: .routeMargin)
        prefetchSteeredRouting = try c.decodeIfPresent(Bool.self, forKey: .prefetchSteeredRouting) ?? false
        tailSkipThreshold = try c.decodeIfPresent(Double.self, forKey: .tailSkipThreshold)
        prefetchDepth = try c.decodeIfPresent(Int.self, forKey: .prefetchDepth) ?? 1
        speculativeMissCap = try c.decodeIfPresent(Int.self, forKey: .speculativeMissCap)
        tailKeepMin = try c.decodeIfPresent(Double.self, forKey: .tailKeepMin)
    }

    enum CodingKeys: String, CodingKey {
        case routePrior = "route_prior"
        case routeMargin = "route_margin"
        case prefetchSteeredRouting = "prefetch_steered_routing"
        case tailSkipThreshold = "tail_skip_threshold"
        case prefetchDepth = "prefetch_depth"
        case speculativeMissCap = "speculative_miss_cap"
        case tailKeepMin = "tail_keep_min"
    }
}
