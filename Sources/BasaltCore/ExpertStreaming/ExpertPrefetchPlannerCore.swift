import Foundation

public struct ExpertPrefetchStats: Sendable, Equatable, Codable {
    public var predictionsIssued = 0
    public var prefetchesScheduled = 0
    public var prefetchesCompleted = 0
    public var prefetchHits = 0
    public var prefetchMisses = 0
    public var wastedPrefetches = 0
    public var deduplicatedHotSkips = 0
    public var budgetCappedSkips = 0
    public var staleEpochDrops = 0
    public var cancelledDrops = 0
    public var madviseHintsIssued = 0
    public var bytesScheduled = ByteCount.zero
    public var bytesRead = ByteCount.zero
    public var bytesWasted = ByteCount.zero
    public var bytesSavedByHotCache = ByteCount.zero

    public init() {}

    public var hitRate: Double {
        let total = prefetchHits + prefetchMisses
        return total > 0 ? Double(prefetchHits) / Double(total) : 0
    }

    public var prefetchPrecision: Double {
        let resolved = prefetchHits + wastedPrefetches
        return resolved > 0 ? Double(prefetchHits) / Double(resolved) : 0
    }

    public var wastedPrefetchRate: Double {
        let resolved = prefetchHits + wastedPrefetches
        return resolved > 0 ? Double(wastedPrefetches) / Double(resolved) : 0
    }

    public var wastedByteRate: Double {
        bytesRead.rawValue > 0 ? Double(bytesWasted.rawValue) / Double(bytesRead.rawValue) : 0
    }
}

public struct ExpertPrefetchCandidate: Sendable, Equatable {
    public let key: ExpertKey
    public let score: UInt64
    public let lastSequence: UInt64
    public init(key: ExpertKey, score: UInt64, lastSequence: UInt64) { (self.key, self.score, self.lastSequence) = (key, score, lastSequence) }
}

public struct ExpertPrefetchRequest: Sendable, Equatable {
    public let fromLayer: Int
    public let activeExperts: [Int]
    public let residentHotExperts: Set<ExpertKey>
    public let activeProtectedExperts: Set<ExpertKey>
    public let topK: Int?
    public let byteRanges: [ExpertKey: ExpertPrefetchByteRange]

    public init(
        fromLayer: Int,
        activeExperts: [Int],
        residentHotExperts: Set<ExpertKey> = [],
        activeProtectedExperts: Set<ExpertKey> = [],
        topK: Int? = nil,
        byteRanges: [ExpertKey: ExpertPrefetchByteRange] = [:]
    ) {
        (self.fromLayer, self.activeExperts, self.residentHotExperts) = (fromLayer, activeExperts, residentHotExperts)
        (self.activeProtectedExperts, self.topK, self.byteRanges) = (activeProtectedExperts, topK, byteRanges)
    }
}

public struct ExpertPrefetchPlanEntry: Sendable, Equatable {
    public let key: ExpertKey
    public let score: UInt64
    public let byteRange: ExpertPrefetchByteRange?
    public let estimatedBytes: ByteCount

    public init(key: ExpertKey, score: UInt64, byteRange: ExpertPrefetchByteRange?, estimatedBytes: ByteCount) {
        (self.key, self.score, self.byteRange, self.estimatedBytes) = (key, score, byteRange, estimatedBytes)
    }
}

public struct ExpertPrefetchPlan: Sendable, Equatable {
    public struct BudgetSummary: Sendable, Equatable {
        public let totalBytes: ByteCount
        public let deduplicatedHotCount: Int
        public let budgetCappedCount: Int
        public let protectedSlotCount: Int

        public init(totalBytes: ByteCount = .zero, deduplicatedHotCount: Int = 0, budgetCappedCount: Int = 0, protectedSlotCount: Int = 0) {
            (self.totalBytes, self.deduplicatedHotCount, self.budgetCappedCount, self.protectedSlotCount) = (totalBytes, deduplicatedHotCount, budgetCappedCount, protectedSlotCount)
        }
    }

    public let epoch: UInt64
    public let fromLayer: Int
    public let targetLayer: Int
    public let entries: [ExpertPrefetchPlanEntry]
    public let summary: BudgetSummary

    public var totalBytes: ByteCount { summary.totalBytes }
    public var deduplicatedHotCount: Int { summary.deduplicatedHotCount }
    public var budgetCappedCount: Int { summary.budgetCappedCount }
    public var protectedSlotCount: Int { summary.protectedSlotCount }

    public init(epoch: UInt64, fromLayer: Int, targetLayer: Int, entries: [ExpertPrefetchPlanEntry], summary: BudgetSummary) {
        (self.epoch, self.fromLayer, self.targetLayer, self.entries, self.summary) = (epoch, fromLayer, targetLayer, entries, summary)
    }

    public static func empty(epoch: UInt64, fromLayer: Int, protectedSlotCount: Int = 0) -> ExpertPrefetchPlan {
        ExpertPrefetchPlan(
            epoch: epoch, fromLayer: fromLayer, targetLayer: fromLayer == .max ? .max : fromLayer + 1,
            entries: [], summary: BudgetSummary(protectedSlotCount: protectedSlotCount)
        )
    }
}

public struct ExpertContiguousSpan: Sendable, Equatable {
    public let alignedOffset: UInt64
    public let alignedLength: UInt64
    public let entries: [ExpertPrefetchPlanEntry]
    public init(alignedOffset: UInt64, alignedLength: UInt64, entries: [ExpertPrefetchPlanEntry]) {
        (self.alignedOffset, self.alignedLength, self.entries) = (alignedOffset, alignedLength, entries)
    }
}

public struct ExpertPrefetchResolution: Sendable, Equatable {
    public let layer: Int
    public let hits: [ExpertKey]
    public let misses: [ExpertKey]
    public let wasted: [ExpertKey]
    public init(layer: Int, hits: [ExpertKey], misses: [ExpertKey], wasted: [ExpertKey]) {
        (self.layer, self.hits, self.misses, self.wasted) = (layer, hits, misses, wasted)
    }
}

public struct ExpertPrefetchCompletionItem: Sendable, Equatable {
    public let key: ExpertKey
    public let bytesRead: ByteCount
    public init(key: ExpertKey, bytesRead: ByteCount) { (self.key, self.bytesRead) = (key, max(.zero, bytesRead)) }
}

public struct ExpertTransitionEntry: Sendable, Equatable {
    public var sourceExpert: Int32
    public var targetExpert: Int32
    public var count: UInt32
    public var lastSequence: UInt64
    public static let empty = ExpertTransitionEntry(sourceExpert: -1, targetExpert: -1, count: 0, lastSequence: 0)

    public init(sourceExpert: Int32, targetExpert: Int32, count: UInt32, lastSequence: UInt64) {
        (self.sourceExpert, self.targetExpert, self.count, self.lastSequence) = (sourceExpert, targetExpert, count, lastSequence)
    }
}

public struct ExpertTransitionRing: Sendable, Equatable {
    public static let capacity = 64
    public static let decayThreshold: UInt32 = 1_000_000_000

    private var entries = InlineArray<64, ExpertTransitionEntry>(repeating: .empty)
    public private(set) var count = 0

    public init() {}

    public static func == (lhs: Self, rhs: Self) -> Bool {
        guard lhs.count == rhs.count else { return false }
        for index in 0 ..< capacity where lhs.entries[index] != rhs.entries[index] { return false }
        return true
    }

    public mutating func record(source: Int, target: Int, sequence: UInt64) {
        guard let src32 = Int32(exactly: source), let dst32 = Int32(exactly: target), src32 >= 0, dst32 >= 0 else { return }
        for index in 0 ..< count where entries[index].sourceExpert == src32 && entries[index].targetExpert == dst32 {
            entries[index].count &+= 1
            entries[index].lastSequence = sequence
            if entries[index].count >= Self.decayThreshold { ageAllEntries() }
            return
        }
        let fresh = ExpertTransitionEntry(sourceExpert: src32, targetExpert: dst32, count: 1, lastSequence: sequence)
        if count < Self.capacity {
            entries[count] = fresh
            count += 1
        } else {
            entries[selectVictimIndex()] = fresh
        }
    }

    public func frequency(source: Int, target: Int) -> UInt32 {
        guard let src32 = Int32(exactly: source), let dst32 = Int32(exactly: target), src32 >= 0, dst32 >= 0 else { return 0 }
        for index in 0 ..< count where entries[index].sourceExpert == src32 && entries[index].targetExpert == dst32 {
            return entries[index].count
        }
        return 0
    }

    public func aggregateTargets(forSources sources: [Int]) -> [Int: (score: UInt64, lastSequence: UInt64)] {
        guard !sources.isEmpty, count > 0 else { return [:] }
        var sourceSet: Set<Int32> = []
        sourceSet.reserveCapacity(sources.count)
        for source in sources {
            if let src32 = Int32(exactly: source), src32 >= 0 { sourceSet.insert(src32) }
        }
        guard !sourceSet.isEmpty else { return [:] }
        var aggregated: [Int: (score: UInt64, lastSequence: UInt64)] = [:]
        for index in 0 ..< count {
            let entry = entries[index]
            guard sourceSet.contains(entry.sourceExpert), entry.count > 0 else { continue }
            let target = Int(entry.targetExpert)
            let previous = aggregated[target]
            let (nextScore, overflow) = (previous?.score ?? 0).addingReportingOverflow(UInt64(entry.count))
            aggregated[target] = (score: overflow ? UInt64.max : nextScore, lastSequence: max(previous?.lastSequence ?? 0, entry.lastSequence))
        }
        return aggregated
    }

    private func selectVictimIndex() -> Int {
        var best = 0
        for index in 1 ..< count {
            let (lhs, rhs) = (entries[index], entries[best])
            if lhs.count < rhs.count || (lhs.count == rhs.count && lhs.lastSequence < rhs.lastSequence) { best = index }
        }
        return best
    }

    private mutating func ageAllEntries() {
        for index in 0 ..< count { entries[index].count = max(1, (entries[index].count &+ 1) >> 1) }
    }
}

public struct ExpertPrefetchPlannerCore: Sendable, Equatable {
    public let config: ExpertPrefetchConfig
    private var layerRings: [ExpertTransitionRing]
    private var sequence: UInt64 = 0
    public private(set) var epoch: UInt64 = 0
    public private(set) var activePlanEpoch: UInt64?
    public private(set) var pendingByEpoch: [ExpertKey: ByteCount] = [:]
    public private(set) var completedPrefetches: [ExpertKey: ByteCount] = [:]
    public private(set) var stats = ExpertPrefetchStats()

    public init(config: ExpertPrefetchConfig) {
        self.config = config
        self.layerRings = Array(repeating: ExpertTransitionRing(), count: config.layerCount)
    }

    public func transitionCount(forLayer layer: Int) -> Int {
        layer >= 0 && layer < layerRings.count ? layerRings[layer].count : 0
    }

    public func transitionFrequency(fromLayer layer: Int, source: Int, target: Int) -> UInt32 {
        layer >= 0 && layer < layerRings.count ? layerRings[layer].frequency(source: source, target: target) : 0
    }

    public mutating func observeTransition(fromLayer: Int, sourceExperts: [Int], nextLayerExperts: [Int]) {
        guard isValidTransitionSource(fromLayer) else { return }
        let sources = validatedUniqueExperts(sourceExperts)
        let targets = validatedUniqueExperts(nextLayerExperts)
        guard !sources.isEmpty, !targets.isEmpty else { return }
        sequence &+= 1
        for source in sources {
            for target in targets { layerRings[fromLayer].record(source: source, target: target, sequence: sequence) }
        }
    }

    public func predictNextLayerCandidates(fromLayer: Int, activeExperts: [Int], topK: Int? = nil) -> [ExpertPrefetchCandidate] {
        let limit = max(0, topK ?? config.defaultTopK)
        guard isValidTransitionSource(fromLayer), limit > 0 else { return [] }
        let aggregated = layerRings[fromLayer].aggregateTargets(forSources: validatedUniqueExperts(activeExperts))
        guard !aggregated.isEmpty else { return [] }
        let targetLayer = fromLayer + 1
        var ranked = aggregated.map { expert, metrics in
            ExpertPrefetchCandidate(key: ExpertKey(layer: targetLayer, expert: expert), score: metrics.score, lastSequence: metrics.lastSequence)
        }
        ranked.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.lastSequence != rhs.lastSequence { return lhs.lastSequence > rhs.lastSequence }
            return lhs.key.expert < rhs.key.expert
        }
        return ranked.count <= limit ? ranked : Array(ranked.prefix(limit))
    }

    public mutating func planNextLayerPrefetch(
        _ request: ExpertPrefetchRequest,
        rangeLookup: (ExpertKey) -> ExpertPrefetchByteRange? = { _ in nil }
    ) -> ExpertPrefetchPlan {
        epoch &+= 1
        pendingByEpoch.removeAll(keepingCapacity: true)
        activePlanEpoch = nil
        let validActive = validatedUniqueExperts(request.activeExperts)
        let protectedKeys = computeProtectedKeys(fromLayer: request.fromLayer, active: validActive, explicit: request.activeProtectedExperts)
        guard isValidTransitionSource(request.fromLayer) else {
            return ExpertPrefetchPlan.empty(epoch: epoch, fromLayer: request.fromLayer, protectedSlotCount: protectedKeys.count)
        }
        let candidates = predictNextLayerCandidates(fromLayer: request.fromLayer, activeExperts: validActive, topK: request.topK)
        guard !candidates.isEmpty else {
            return ExpertPrefetchPlan.empty(epoch: epoch, fromLayer: request.fromLayer, protectedSlotCount: protectedKeys.count)
        }
        return buildBudgetedPlan(request: request, candidates: candidates, protectedKeys: protectedKeys, rangeLookup: rangeLookup)
    }

    private mutating func buildBudgetedPlan(
        request: ExpertPrefetchRequest,
        candidates: [ExpertPrefetchCandidate],
        protectedKeys: Set<ExpertKey>,
        rangeLookup: (ExpertKey) -> ExpertPrefetchByteRange?
    ) -> ExpertPrefetchPlan {
        let safeHeadroom = config.budget.cacheSlotCapacity > protectedKeys.count ? (config.budget.cacheSlotCapacity - protectedKeys.count) : 0
        let slotLimit = min(config.budget.maxSlots, safeHeadroom)
        var entries: [ExpertPrefetchPlanEntry] = []
        entries.reserveCapacity(min(candidates.count, slotLimit))
        var state = BudgetCursor(slotLimit: slotLimit, byteLimit: config.budget.maxBytes.rawValue)
        for candidate in candidates {
            let range = request.byteRanges[candidate.key] ?? rangeLookup(candidate.key)
            if let range, range.key != candidate.key { continue }
            let estBytes = estimatedBytes(for: range)
            if request.residentHotExperts.contains(candidate.key) || completedPrefetches[candidate.key] != nil {
                state.hotSkipped += 1
                stats.deduplicatedHotSkips += 1
                stats.bytesSavedByHotCache = Self.saturatingAdd(stats.bytesSavedByHotCache, estBytes)
            } else if tryAdmit(candidate, range: range, estBytes: estBytes, protectedKeys: protectedKeys, cursor: &state, entries: &entries) {
                pendingByEpoch[candidate.key] = estBytes
            } else {
                state.budgetSkipped += 1
                stats.budgetCappedSkips += 1
            }
        }
        let total = ByteCount(state.accumulatedBytes)
        if !entries.isEmpty {
            activePlanEpoch = epoch
            stats.predictionsIssued += 1
            stats.prefetchesScheduled += entries.count
            stats.bytesScheduled = Self.saturatingAdd(stats.bytesScheduled, total)
        }
        let summary = ExpertPrefetchPlan.BudgetSummary(
            totalBytes: total, deduplicatedHotCount: state.hotSkipped,
            budgetCappedCount: state.budgetSkipped, protectedSlotCount: protectedKeys.count
        )
        return ExpertPrefetchPlan(epoch: epoch, fromLayer: request.fromLayer, targetLayer: request.fromLayer + 1, entries: entries, summary: summary)
    }
}

extension ExpertPrefetchPlannerCore {
    @discardableResult
    public mutating func recordPrefetchCompletion(epoch completedEpoch: UInt64, completed: [ExpertPrefetchCompletionItem]) -> Bool {
        guard completedEpoch == epoch, activePlanEpoch == completedEpoch else {
            stats.staleEpochDrops += 1
            for item in completed where item.bytesRead > .zero {
                stats.bytesRead = Self.saturatingAdd(stats.bytesRead, item.bytesRead)
                stats.bytesWasted = Self.saturatingAdd(stats.bytesWasted, item.bytesRead)
            }
            return false
        }
        for item in completed where pendingByEpoch.removeValue(forKey: item.key) != nil {
            completedPrefetches[item.key] = item.bytesRead
            stats.prefetchesCompleted += 1
            stats.bytesRead = Self.saturatingAdd(stats.bytesRead, item.bytesRead)
        }
        pendingByEpoch.removeAll(keepingCapacity: true)
        activePlanEpoch = nil
        return true
    }

    public mutating func recordPrefetchCancelled(epoch cancelledEpoch: UInt64, bytesAlreadyRead: ByteCount = .zero) {
        stats.cancelledDrops += 1
        if bytesAlreadyRead > .zero {
            stats.bytesRead = Self.saturatingAdd(stats.bytesRead, bytesAlreadyRead)
            stats.bytesWasted = Self.saturatingAdd(stats.bytesWasted, bytesAlreadyRead)
        }
        if cancelledEpoch == epoch {
            pendingByEpoch.removeAll(keepingCapacity: true)
            activePlanEpoch = nil
        }
    }

    public mutating func recordMadviseHints(_ count: Int) {
        if count > 0 { stats.madviseHintsIssued += count }
    }

    public mutating func observeLayerRouting(
        layer: Int,
        routedExperts: [Int],
        residentHotExperts: Set<ExpertKey> = []
    ) -> ExpertPrefetchResolution {
        let routedKeys = validatedUniqueExperts(routedExperts).map { ExpertKey(layer: layer, expert: $0) }
        let routedSet = Set(routedKeys)
        var (hits, wasted, misses) = ([ExpertKey](), [ExpertKey](), [ExpertKey]())
        for key in completedPrefetches.keys.filter({ $0.layer == layer }).sorted() {
            let bytes = completedPrefetches.removeValue(forKey: key) ?? .zero
            if routedSet.contains(key) {
                hits.append(key)
                stats.prefetchHits += 1
            } else {
                wasted.append(key)
                stats.wastedPrefetches += 1
                stats.bytesWasted = Self.saturatingAdd(stats.bytesWasted, bytes)
            }
        }
        let hitSet = Set(hits)
        for key in routedKeys where !hitSet.contains(key) && !residentHotExperts.contains(key) {
            misses.append(key)
            stats.prefetchMisses += 1
        }
        for key in pendingByEpoch.keys.filter({ $0.layer == layer }) { pendingByEpoch.removeValue(forKey: key) }
        if pendingByEpoch.isEmpty { activePlanEpoch = nil }
        return ExpertPrefetchResolution(layer: layer, hits: hits, misses: misses, wasted: wasted)
    }

    public mutating func invalidateEpoch(countCompletedAsWasted: Bool = true) {
        epoch &+= 1
        pendingByEpoch.removeAll(keepingCapacity: true)
        activePlanEpoch = nil
        if countCompletedAsWasted {
            for bytes in completedPrefetches.values {
                stats.wastedPrefetches += 1
                stats.bytesWasted = Self.saturatingAdd(stats.bytesWasted, bytes)
            }
        }
        completedPrefetches.removeAll(keepingCapacity: true)
    }

    public mutating func resetTelemetry() { stats = ExpertPrefetchStats() }
}

extension ExpertPrefetchPlannerCore {
    private struct BudgetCursor {
        let slotLimit: Int
        let byteLimit: Int64
        var accumulatedBytes: Int64 = 0
        var hotSkipped = 0
        var budgetSkipped = 0
    }

    private func tryAdmit(
        _ candidate: ExpertPrefetchCandidate,
        range: ExpertPrefetchByteRange?,
        estBytes: ByteCount,
        protectedKeys: Set<ExpertKey>,
        cursor: inout BudgetCursor,
        entries: inout [ExpertPrefetchPlanEntry]
    ) -> Bool {
        guard !protectedKeys.contains(candidate.key), entries.count < cursor.slotLimit, cursor.byteLimit > 0 else { return false }
        let (nextBytes, overflow) = cursor.accumulatedBytes.addingReportingOverflow(estBytes.rawValue)
        guard !overflow, nextBytes <= cursor.byteLimit else { return false }
        cursor.accumulatedBytes = nextBytes
        entries.append(ExpertPrefetchPlanEntry(key: candidate.key, score: candidate.score, byteRange: range, estimatedBytes: estBytes))
        return true
    }

    public static func coalesceContiguousSpans(
        _ entries: [ExpertPrefetchPlanEntry],
        maxSpanBytes: UInt64 = 4_194_304
    ) -> [ExpertContiguousSpan] {
        guard maxSpanBytes > 0 else { return [] }
        var valid = entries.compactMap { entry -> (entry: ExpertPrefetchPlanEntry, range: ExpertPrefetchByteRange)? in
            guard let range = entry.byteRange, range.isPageAligned, range.key == entry.key,
                  range.alignedLength <= maxSpanBytes else { return nil }
            return (entry, range)
        }
        guard !valid.isEmpty else { return [] }
        valid.sort { lhs, rhs in
            if lhs.range.alignedOffset != rhs.range.alignedOffset { return lhs.range.alignedOffset < rhs.range.alignedOffset }
            if lhs.range.alignedLength != rhs.range.alignedLength { return lhs.range.alignedLength < rhs.range.alignedLength }
            return lhs.entry.key < rhs.entry.key
        }
        var spans: [ExpertContiguousSpan] = []
        spans.reserveCapacity(valid.count)
        var (start, end, grouped) = (valid[0].range.alignedOffset, valid[0].range.alignedEnd, [valid[0].entry])
        for item in valid.dropFirst() {
            let nextEnd = max(end, item.range.alignedEnd)
            if item.range.alignedOffset <= end, nextEnd - start <= maxSpanBytes {
                end = nextEnd
                grouped.append(item.entry)
            } else {
                spans.append(ExpertContiguousSpan(alignedOffset: start, alignedLength: end - start, entries: grouped))
                (start, end, grouped) = (item.range.alignedOffset, item.range.alignedEnd, [item.entry])
            }
        }
        spans.append(ExpertContiguousSpan(alignedOffset: start, alignedLength: end - start, entries: grouped))
        return spans
    }

    private func isValidTransitionSource(_ layer: Int) -> Bool { layer >= 0 && layer < layerRings.count - 1 }

    private func validatedUniqueExperts(_ experts: [Int]) -> [Int] {
        var (seen, result) = (Set<Int>(), [Int]())
        result.reserveCapacity(experts.count)
        for expert in experts where expert >= 0 {
            if config.expertsPerLayer > 0 && expert >= config.expertsPerLayer { continue }
            if seen.insert(expert).inserted { result.append(expert) }
        }
        return result
    }

    private func computeProtectedKeys(fromLayer: Int, active: [Int], explicit: Set<ExpertKey>) -> Set<ExpertKey> {
        guard config.budget.protectCurrentLayerSlots else { return explicit }
        var combined = explicit
        for expert in active { combined.insert(ExpertKey(layer: fromLayer, expert: expert)) }
        return combined
    }

    private func estimatedBytes(for range: ExpertPrefetchByteRange?) -> ByteCount {
        guard let range else { return config.defaultExpertBytes }
        return ByteCount(Int64(min(range.alignedLength, UInt64(Int64.max))))
    }

    private static func saturatingAdd(_ lhs: ByteCount, _ rhs: ByteCount) -> ByteCount {
        let (sum, overflow) = lhs.rawValue.addingReportingOverflow(max(0, rhs.rawValue))
        return ByteCount(overflow ? Int64.max : sum)
    }
}
