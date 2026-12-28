import BasaltCore
import Darwin
import Foundation
import MLX
import MLXNN
import ObjectiveC
import Synchronization

struct ModuleRAMTier: ~Copyable {
    var table: ExpertSlotTable
    var buffers: UniqueArray<RAMSlabBuffer>
    var gpuResidents: [Int?]

    init(layout: ExpertLayout, gpuSlots: Int, ramSlots: Int, buffers moduleBuffers: borrowing UniqueArray<SlotBuffer>, policy: ExpertEvictionPolicy) {
        let clampedRAM = layout.numExperts > gpuSlots ? min(layout.numExperts, max(0, ramSlots)) : 0
        self.table = ExpertSlotTable(slots: clampedRAM, evictionPolicy: policy)
        self.gpuResidents = [Int?](repeating: nil, count: max(0, gpuSlots))
        var built = UniqueArray<RAMSlabBuffer>()
        if clampedRAM > 0 {
            built.reserveCapacity(moduleBuffers.count)
            for index in 0 ..< moduleBuffers.count {
                built.append(RAMSlabBuffer(slots: clampedRAM, stride: moduleBuffers[index].tensor.expertBytes))
            }
        }
        self.buffers = built
    }

    var byteCount: Int {
        var total = 0
        for index in 0 ..< buffers.count { total += buffers[index].byteCount }
        return total
    }
}

extension ExpertStore {
    var allocatedRAMTierBytes: ByteCount {
        var total: Int64 = 0
        for index in 0 ..< ramTiers.count { total += Int64(ramTiers[index].byteCount) }
        return ByteCount(total)
    }

    func configureRAMTier(_ bytes: ByteCount) {
        ramTierBytes = max(.zero, bytes)
        rebuildRAMTiers()
    }

    func rebuildRAMTiers() {
        guard ramTierBytes > .zero else {
            ramTiers = UniqueArray()
            return
        }
        let perExpert = layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes }
        let maxExperts = layouts.map(\.numExperts).max() ?? 0
        let ramSlots = perExpert > .zero ? min(maxExperts, Int(ramTierBytes.rawValue / perExpert.rawValue)) : 0
        var built = UniqueArray<ModuleRAMTier>()
        built.reserveCapacity(layouts.count)
        for index in 0 ..< layouts.count {
            built.append(ModuleRAMTier(
                layout: layouts[index],
                gpuSlots: modules[index].table.capacity,
                ramSlots: ramSlots,
                buffers: modules[index].buffers,
                policy: evictionPolicy
            ))
        }
        ramTiers = built
    }

    func resolveLoadsThroughRAMTier(module: Int, loads: [ExpertSlotTable.Load]) -> [ExpertSlotTable.Load] {
        guard !loads.isEmpty, ramTiers.count == layouts.count, ramTiers[module].table.capacity > 0 else {
            return loads
        }
        synchronizeSlotWrites(modules: [module])
        var diskLoads: [ExpertSlotTable.Load] = []
        diskLoads.reserveCapacity(loads.count)
        for load in loads {
            if handleSingleLoadInRAM(module: module, load: load) {
                diskLoads.append(load)
            }
        }
        return diskLoads
    }

    private func handleSingleLoadInRAM(module: Int, load: ExpertSlotTable.Load) -> Bool {
        let gpuSlot = load.slot
        guard gpuSlot >= 0, gpuSlot < ramTiers[module].gpuResidents.count else { return true }
        let incoming = load.expert
        let evicted = ramTiers[module].gpuResidents[gpuSlot]
        if let ramSlot = ramTiers[module].table.slot(of: incoming) {
            promoteFromRAM(module: module, incoming: incoming, ramSlot: ramSlot, gpuSlot: gpuSlot, evicted: evicted)
            ramTiers[module].gpuResidents[gpuSlot] = incoming
            return false
        }
        if let evicted, evicted != incoming, ramTiers[module].table.slot(of: evicted) == nil {
            demoteToRAM(module: module, expert: evicted, gpuSlot: gpuSlot)
        }
        ramTiers[module].gpuResidents[gpuSlot] = incoming
        return true
    }

    private func promoteFromRAM(module: Int, incoming: Int, ramSlot: Int, gpuSlot: Int, evicted: Int?) {
        stats.ramHits += 1
        stats.ramPromotions += 1
        _ = ramTiers[module].table.remove(incoming)
        guard let evicted, evicted != incoming, ramTiers[module].table.slot(of: evicted) == nil else {
            if !rotateRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot) {
                copyRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
            }
            return
        }
        guard let demoteSlot = ramTiers[module].table.place([evicted])?.loads.first?.slot else {
            if !rotateRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot) {
                copyRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
            }
            return
        }
        stats.ramDemotions += 1
        if rotateExchangeBetweenTiers(module: module, gpuSlot: gpuSlot, ramSlot: ramSlot, demoteSlot: demoteSlot) {
            return
        }
        if demoteSlot == ramSlot {
            swapGPUAndRAM(module: module, gpuSlot: gpuSlot, ramSlot: ramSlot)
        } else {
            copyGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: demoteSlot)
            copyRAMToGPU(module: module, ramSlot: ramSlot, gpuSlot: gpuSlot)
        }
    }

    private func demoteToRAM(module: Int, expert: Int, gpuSlot: Int) {
        guard let demoteSlot = ramTiers[module].table.place([expert])?.loads.first?.slot else { return }
        if !rotateGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: demoteSlot) {
            copyGPUToRAM(module: module, gpuSlot: gpuSlot, ramSlot: demoteSlot)
        }
        stats.ramDemotions += 1
    }

    private func copyGPUToRAM(module: Int, gpuSlot: Int, ramSlot: Int) {
        let count = min(modules[module].buffers.count, ramTiers[module].buffers.count)
        for index in 0 ..< count {
            let bytes = modules[module].buffers[index].tensor.expertBytes
            guard bytes > 0 else { continue }
            memcpy(ramTiers[module].buffers[index].address(slot: ramSlot), modules[module].buffers[index].destination(slot: gpuSlot), bytes)
        }
    }

    private func copyRAMToGPU(module: Int, ramSlot: Int, gpuSlot: Int) {
        let count = min(modules[module].buffers.count, ramTiers[module].buffers.count)
        for index in 0 ..< count {
            let bytes = modules[module].buffers[index].tensor.expertBytes
            guard bytes > 0 else { continue }
            memcpy(modules[module].buffers[index].destination(slot: gpuSlot), ramTiers[module].buffers[index].address(slot: ramSlot), bytes)
        }
    }

    private func swapGPUAndRAM(module: Int, gpuSlot: Int, ramSlot: Int) {
        let count = min(modules[module].buffers.count, ramTiers[module].buffers.count)
        for index in 0 ..< count {
            let bytes = modules[module].buffers[index].tensor.expertBytes
            guard bytes > 0 else { continue }
            Self.swapMemory(modules[module].buffers[index].destination(slot: gpuSlot), ramTiers[module].buffers[index].address(slot: ramSlot), count: bytes)
        }
    }

    private static func swapMemory(_ lhs: UnsafeMutableRawPointer, _ rhs: UnsafeMutableRawPointer, count: Int) {
        withUnsafeTemporaryAllocation(byteCount: min(4096, count), alignment: 16) { temp in
            guard let tmp = temp.baseAddress else { return }
            var offset = 0
            while offset < count {
                let chunk = min(4096, count - offset)
                memcpy(tmp, lhs + offset, chunk)
                memcpy(lhs + offset, rhs + offset, chunk)
                memcpy(rhs + offset, tmp, chunk)
                offset += chunk
            }
        }
    }
}

extension ExpertStore {
    func lookaheadHiddens(for x: MLXArray) -> (hyper: MLXArray, standard: MLXArray, requiresHyperRouter: Bool)? {
        let width = x.dim(-1)
        guard x.size > 0, width > 0 else { return nil }
        if x.size == width { let flat = x.reshaped(1, width); return (flat, flat, false) }
        guard x.ndim >= 2, x.shape.dropLast(2).reduce(1, *) == 1, x.dim(-2) > 1 else { return nil }
        return (x.reshaped(1, x.size), x.mean(axis: -2).reshaped(1, width), true)
    }

    func lookaheadPredictions(from state: LayerState, x: MLXArray, topK: Int) -> [(group: Int, indices: MLXArray)] {
        let (obsGroup, obsLayer, priorCounts) = (state.group, state.layer, routing.counts[state.layer] ?? [:])
        contiguousPrefetchState?.state.withLock {
            if !$0.isShutDown { $0.pendingObs = (group: obsGroup, layer: obsLayer, priorCounts: priorCounts); $0.pendingExplicit = nil }
        }
        guard nextLayerPrefetch || routingSteering.prefetchSteeredRouting, topK > 0, let hiddens = lookaheadHiddens(for: x) else { return [] }
        let depth = max(1, min(4, routingSteering.prefetchDepth))
        let unnormedHidden = state.normWeight.map { LayerRouter.unnormForLookahead(hiddens.standard, weight: $0) } ?? hiddens.standard
        var predictions: [(group: Int, indices: MLXArray)] = []
        predictions.reserveCapacity(depth)
        for offset in 1 ... depth {
            let nextGroup = state.group + offset
            guard nextGroup < groups.count else { break }
            let next = groups[nextGroup]
            guard next.layer > state.layer else { break }
            guard next.inFlight == nil, next.packFlight == nil, next.speculativeCooldown == 0,
                  let router = next.router, !hiddens.requiresHyperRouter || router.expectsHyperInput,
                  modules[next.entry].table.capacity >= topK * 2, shouldRunNextLayerPrediction(next: next)
            else { continue }
            guard let scores = router.scores(router.expectsHyperInput ? hiddens.hyper : unnormedHidden) else { continue }
            let count = min(topK, scores.dim(-1))
            guard count > 0 else { continue }
            let idx = FusedMoERouterKernel.supports(scores, k: count)
                ? FusedMoERouterKernel.route(scores, k: count).indices
                : MLX.argSort(-scores, axis: -1)[0..., ..<count].asType(.int32)
            predictions.append((group: nextGroup, indices: idx))
        }
        return predictions
    }

    func evaluateIndicesWithLookahead(group: Int, x: MLXArray, indices: MLXArray) -> (routed: [Int], predictions: [(group: Int, indices: MLXArray)]) {
        let predictions = lookaheadPredictions(from: groups[group], x: x, topK: indices.dim(-1))
        if !predictions.isEmpty { eval([indices] + predictions.map(\.indices)) } else { eval(indices) }
        let routed = indices.asType(.int32).asArray(Int32.self).map(Int.init)
        contiguousPrefetchState?.state.withLock { if !$0.isShutDown { $0.pendingExplicit = (group: group, experts: routed) } }
        return (routed, predictions)
    }

    func scheduleLookaheadPrefetches(_ predictions: [(group: Int, indices: MLXArray)]) {
        let explicit = predictions.compactMap { p -> (group: Int, experts: [Int])? in
            guard p.group >= 0, p.group < groups.count else { return nil }
            let ids = p.indices.asArray(Int32.self).map(Int.init)
            return ids.isEmpty ? nil : (group: p.group, experts: ids)
        }
        guard let live = contiguousPrefetchState else {
            for item in explicit { startPrefetch(group: item.group, predicted: item.experts) }
            return
        }
        let pending = live.state.withLock { $0.takePending() }
        var recovered: (group: Int, experts: [Int])?
        if let explicitRouted = pending.explicit { recovered = explicitRouted }
        else if let obs = pending.obs, let after = routing.counts[obs.layer] {
            recovered = (group: obs.group, experts: after.keys.sorted().filter { (after[$0] ?? 0) > (obs.priorCounts[$0] ?? 0) })
        }
        _ = recordRoutingAndPrefetch(live: live, fromGroup: recovered?.group, routedExperts: recovered?.experts ?? [], explicitPredictions: explicit)
    }
}

struct LiveContiguousPrefetchStats: Sendable, Equatable {
    var routingEventsRecorded = 0, coalescedPlansExecuted = 0, coalescedIORequests = 0, uncoalescedIORequests = 0
    var contiguousSpansSubmitted = 0, expertsPrefetchedViaSpans = 0, emptyOrOutOfRangeDropped = 0
    var bytesScheduled: UInt64 = 0
    var ioRequestsSaved: Int { max(0, uncoalescedIORequests - coalescedIORequests) }
}

struct ContiguousPrefetchHandle: Sendable {
    fileprivate let live: LiveContiguousPrefetchState
    var primaryPrefetcher: ContiguousExpertPrefetcher? { live.primaryPrefetcher }
    var stats: LiveContiguousPrefetchStats { live.state.withLock { $0.telemetry } }
    func drain() async { await live.drain() }
    func invalidateEpoch(countCompletedAsWasted: Bool = true) async { await live.invalidateEpoch(countCompletedAsWasted: countCompletedAsWasted) }
    func shutdown() async { await live.shutdown() }
}

private final class StorePrefetchAssociationTag: Sendable { static let shared = StorePrefetchAssociationTag() }

private struct PrefetchRelayEvent: Sendable {
    let fromGroup: Int, lookaheadDepth: Int, selectedExperts: [Int], residentHotExperts: Set<ExpertKey>, predictedByLayer: [Int: [Int]]
}

private struct RelayMutableState: Sendable {
    var planner: ExpertPrefetchPlannerCore
    var lastRouted: (group: Int, experts: [Int])?
    var pendingObs: (group: Int, layer: Int, priorCounts: [Int: Int])?
    var pendingExplicit: (group: Int, experts: [Int])?
    var telemetry = LiveContiguousPrefetchStats()
    var generation: UInt64 = 0, lastRelayID: UInt64 = 0, isShutDown = false
    var relayTail: Task<Void, Never>?
    mutating func takePending() -> (explicit: (group: Int, experts: [Int])?, obs: (group: Int, layer: Int, priorCounts: [Int: Int])?) {
        let taken = (explicit: pendingExplicit, obs: pendingObs); (pendingExplicit, pendingObs) = (nil, nil); return taken
    }
    mutating func observeAndPlan(fromGroup: Int, valid: [Int], hot: Set<ExpertKey>, needsPlan: Bool) -> [Int] {
        guard !isShutDown else { return [] }
        telemetry.routingEventsRecorded += 1
        if let prev = lastRouted, prev.group + 1 == fromGroup, !prev.experts.isEmpty, !valid.isEmpty {
            planner.observeTransition(fromLayer: prev.group, sourceExperts: prev.experts, nextLayerExperts: valid)
        }
        _ = planner.observeLayerRouting(layer: fromGroup, routedExperts: valid, residentHotExperts: hot)
        lastRouted = valid.isEmpty ? nil : (group: fromGroup, experts: valid)
        guard needsPlan, !valid.isEmpty else { return [] }
        return planner.planNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: fromGroup, activeExperts: valid, residentHotExperts: hot)).entries.map(\.key.expert)
    }
    mutating func recordBatch(coalesced: Int, uncoalesced: Int, spans: Int, experts: Int, bytes: UInt64) {
        telemetry.coalescedPlansExecuted += 1; telemetry.coalescedIORequests += coalesced; telemetry.uncoalescedIORequests += uncoalesced
        telemetry.contiguousSpansSubmitted += spans; telemetry.expertsPrefetchedViaSpans += experts; telemetry.bytesScheduled &+= bytes
    }
}

private final class LiveContiguousPrefetchState: Sendable {
    let prefetchersByFile: [Int: ContiguousExpertPrefetcher]
    let primaryPrefetcher: ContiguousExpertPrefetcher?
    let fileSizesByFD: [Int32: UInt64]
    let maxCoalescedSpanBytes: UInt64, maxSingleReadBytes: Int
    let state: Synchronization::Mutex<RelayMutableState>
    init(config: ExpertPrefetchConfig, prefetchers: [Int: ContiguousExpertPrefetcher], primaryKey: Int?, fileSizesByFD: [Int32: UInt64], options: ContiguousExpertPrefetcherOptions) {
        (self.prefetchersByFile, self.primaryPrefetcher, self.fileSizesByFD) = (prefetchers, primaryKey.flatMap { prefetchers[$0] }, fileSizesByFD)
        (self.maxCoalescedSpanBytes, self.maxSingleReadBytes) = (options.maxCoalescedSpanBytes, options.maxSingleReadBytes)
        self.state = Synchronization::Mutex(RelayMutableState(planner: ExpertPrefetchPlannerCore(config: config)))
    }
    func enqueue(_ event: PrefetchRelayEvent) {
        state.withLock { s in
            guard !s.isShutDown else { return }
            let (prev, gen) = (s.relayTail, s.generation)
            s.lastRelayID &+= 1; let relayID = s.lastRelayID
            s.relayTail = Task { [weak self] in
                if let prev { await prev.value }
                guard let self, !Task.isCancelled else { return }
                await self.deliver(event, generation: gen)
                self.state.withLock { if $0.lastRelayID == relayID { $0.relayTail = nil } }
            }
        }
    }
    func drain() async {
        while true {
            let (task, id) = state.withLock { ($0.relayTail, $0.lastRelayID) }
            guard let task else { break }
            await task.value
            if state.withLock({ $0.lastRelayID == id }) { break }
        }
        for p in prefetchersByFile.values { await p.drainInFlight() }
    }
    @discardableResult
    func stopSync(shutDown: Bool = true) -> Task<Void, Never>? {
        let tail = state.withLock { s -> Task<Void, Never>? in
            if shutDown { s.isShutDown = true }
            s.generation &+= 1; (s.lastRouted, s.pendingObs, s.pendingExplicit) = (nil, nil, nil)
            let t = s.relayTail; s.relayTail = nil; return t
        }
        tail?.cancel(); return tail
    }
    func invalidateEpoch(countCompletedAsWasted: Bool = true) async {
        state.withLock { $0.planner.invalidateEpoch(countCompletedAsWasted: countCompletedAsWasted) }
        await stopSync(shutDown: false)?.value
        for p in prefetchersByFile.values { await p.invalidateEpoch(countCompletedAsWasted: countCompletedAsWasted) }
    }
    func shutdown() async {
        await withTaskCancellationShield {
            await stopSync(shutDown: true)?.value
            for p in prefetchersByFile.values { await p.shutdown() }
        }
    }
    private func deliver(_ event: PrefetchRelayEvent, generation: UInt64) async {
        for key in prefetchersByFile.keys.sorted() {
            guard let p = prefetchersByFile[key], state.withLock({ !$0.isShutDown && $0.generation == generation }), !Task.isCancelled else { return }
            _ = await p.recordRoutingAndScheduleLookahead(layer: event.fromGroup, selectedExperts: event.selectedExperts, residentHotExperts: event.residentHotExperts, predictedByLayer: event.predictedByLayer, lookaheadDepth: event.lookaheadDepth)
            if !state.withLock({ !$0.isShutDown && $0.generation == generation }) { await p.invalidateEpoch(countCompletedAsWasted: false); return }
        }
    }
    deinit { stopSync(shutDown: true) }
}

extension ExpertStore {
    var contiguousPrefetcher: ContiguousExpertPrefetcher? { contiguousPrefetchState?.primaryPrefetcher }
    var contiguousPrefetchStats: LiveContiguousPrefetchStats { contiguousPrefetchState?.state.withLock { $0.telemetry } ?? LiveContiguousPrefetchStats() }
    var contiguousPrefetchHandle: ContiguousPrefetchHandle? { contiguousPrefetchState.map { ContiguousPrefetchHandle(live: $0) } }
    func detachContiguousPrefetcher() -> ContiguousPrefetchHandle? {
        guard let live = contiguousPrefetchState else { return nil }
        setContiguousPrefetchState(nil); return ContiguousPrefetchHandle(live: live)
    }
    nonisolated(nonsending) func drainContiguousPrefetcher() async { let live = contiguousPrefetchState; await live?.drain() }
    nonisolated(nonsending) func invalidateContiguousPrefetchEpoch(countCompletedAsWasted: Bool = true) async { let live = contiguousPrefetchState; await live?.invalidateEpoch(countCompletedAsWasted: countCompletedAsWasted) }
    nonisolated(nonsending) func shutdownContiguousPrefetcher() async { await detachContiguousPrefetcher()?.shutdown() }
    @discardableResult
    func configureContiguousPrefetcher(
        config: ExpertPrefetchConfig? = nil, options: ContiguousExpertPrefetcherOptions? = nil,
        fileURLs: [URL]? = nil, beforeReadHook: ContiguousExpertPrefetcher.PrefetchReadHook? = nil
    ) -> Bool {
        if let existing = contiguousPrefetchState { existing.stopSync(shutDown: true); setContiguousPrefetchState(nil) }
        guard !groups.isEmpty else { return false }
        let (cfg, opts) = (config ?? defaultPrefetchConfig(), options ?? ContiguousExpertPrefetcherOptions(ioMode: .madviseWillNeed))
        let built = buildPrefetcherBindings(config: cfg, options: opts, fileURLs: fileURLs, beforeReadHook: beforeReadHook)
        guard !built.prefetchers.isEmpty else { return false }
        setContiguousPrefetchState(LiveContiguousPrefetchState(config: cfg, prefetchers: built.prefetchers, primaryKey: built.primaryKey, fileSizesByFD: built.fileSizesByFD, options: opts))
        return true
    }
    private var contiguousPrefetchState: LiveContiguousPrefetchState? { objc_getAssociatedObject(self, Self.prefetchAssociationKey) as? LiveContiguousPrefetchState }
    private func setContiguousPrefetchState(_ state: LiveContiguousPrefetchState?) { objc_setAssociatedObject(self, Self.prefetchAssociationKey, state, .OBJC_ASSOCIATION_RETAIN) }
    private static var prefetchAssociationKey: UnsafeRawPointer { UnsafeRawPointer(Unmanaged.passUnretained(StorePrefetchAssociationTag.shared).toOpaque()) }
    private func defaultPrefetchConfig() -> ExpertPrefetchConfig {
        let page = Int64(ExpertPrefetchByteRange.pageAlignment)
        let experts = groups.map { layouts[$0.entry].numExperts }.max() ?? 0
        let rawExpert = groups.map { $0.modules.reduce(ByteCount.zero) { $0 + layouts[$1].expertBytes } }.max() ?? .zero
        let perExpert = ByteCount(rawExpert.rawValue.addingReportingOverflow(page).overflow ? Int64.max : max(page, rawExpert.rawValue + page))
        let cap = groups.map { modules[$0.entry].table.capacity }.min() ?? 0
        let maxSlots = cap > 0 ? max(1, min(8, cap)) : 0
        let (raw, ov) = Int64(maxSlots).multipliedReportingOverflow(by: perExpert.rawValue)
        return ExpertPrefetchConfig(layerCount: groups.count, expertsPerLayer: experts, defaultTopK: max(1, min(8, experts)), defaultExpertBytes: perExpert, budget: ExpertPrefetchBudget(maxSlots: maxSlots, maxBytes: ByteCount(ov ? Int64.max : max(0, raw)), cacheSlotCapacity: cap, protectCurrentLayerSlots: true))
    }
    private func buildPrefetcherBindings(
        config: ExpertPrefetchConfig, options: ContiguousExpertPrefetcherOptions, fileURLs: [URL]?, beforeReadHook: ContiguousExpertPrefetcher.PrefetchReadHook?
    ) -> (prefetchers: [Int: ContiguousExpertPrefetcher], fileSizesByFD: [Int32: UInt64], primaryKey: Int?) {
        if let pack = packSource, let info = Self.resolvedFileInfo(forDescriptor: pack.handle.fileDescriptor),
           let p = try? ContiguousExpertPrefetcher(fileURL: info.url, config: config, ranges: collectPackRanges(pack), options: options, beforeReadHook: beforeReadHook) {
            return ([-1: p], [pack.handle.fileDescriptor: info.size], -1)
        }
        let rangesByFile = collectShardRanges()
        var (prefetchers, sizes) = ([Int: ContiguousExpertPrefetcher](), [Int32: UInt64]())
        for (idx, handle) in files.enumerated() {
            let info = Self.resolvedFileInfo(forDescriptor: handle.fileDescriptor)
            if let size = info?.size { sizes[handle.fileDescriptor] = size }
            guard let shardRanges = rangesByFile[idx], !shardRanges.isEmpty else { continue }
            let url = info?.url ?? (fileURLs.flatMap { idx < $0.count ? $0[idx].resolvingSymlinksInPath() : nil })
            if let url, let p = try? ContiguousExpertPrefetcher(fileURL: url, config: config, ranges: shardRanges, options: options, beforeReadHook: beforeReadHook) { prefetchers[idx] = p }
        }
        return (prefetchers, sizes, prefetchers.keys.min())
    }
    private func collectPackRanges(_ pack: ContiguousExpertPack) -> [ExpertKey: ExpertPrefetchByteRange] {
        var ranges: [ExpertKey: ExpertPrefetchByteRange] = [:]
        for (g, state) in groups.enumerated() {
            for e in 0 ..< layouts[state.entry].numExperts {
                if let s = pack.payloadRange(layer: g, expert: e), s.lowerBound >= 0, s.upperBound > s.lowerBound,
                   let r = ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: g, expert: e), offset: UInt64(s.lowerBound), length: UInt64(s.upperBound - s.lowerBound)) { ranges[r.key] = r }
            }
        }
        return ranges
    }
    private func collectShardRanges() -> [Int: [ExpertKey: ExpertPrefetchByteRange]] {
        var byFile: [Int: [ExpertKey: ExpertPrefetchByteRange]] = [:]
        for (g, state) in groups.enumerated() {
            for e in 0 ..< layouts[state.entry].numExperts {
                var spans: [Int: (lo: UInt64, hi: UInt64)] = [:]
                for modIdx in state.modules {
                    let w = layouts[modIdx].weight; guard w.expertBytes > 0 else { continue }
                    let loc = w.location(expert: e); guard loc.file >= 0, loc.file < files.count, loc.offset >= 0 else { continue }
                    let lo = UInt64(loc.offset)
                    let hi = lo.addingReportingOverflow(UInt64(w.expertBytes)).overflow ? UInt64.max : lo + UInt64(w.expertBytes)
                    spans[loc.file] = spans[loc.file].map { (min($0.lo, lo), max($0.hi, hi)) } ?? (lo, hi)
                }
                for (fileIdx, s) in spans where s.hi > s.lo {
                    if let r = ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: g, expert: e), offset: s.lo, length: s.hi - s.lo) { byFile[fileIdx, default: [:]][r.key] = r }
                }
            }
        }
        return byFile
    }
    private static func resolvedFileInfo(forDescriptor fd: Int32) -> (url: URL, size: UInt64)? {
        guard fd >= 0 else { return nil }
        var (st, pathBuf) = (Darwin.stat(), [UInt8](repeating: 0, count: Int(MAXPATHLEN)))
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 0, Darwin.fcntl(fd, F_GETPATH, &pathBuf) != -1 else { return nil }
        let path = String(decoding: pathBuf.prefix(while: { $0 != 0 }), as: UTF8.self)
        return path.isEmpty ? nil : (URL(fileURLWithPath: path), UInt64(st.st_size))
    }
}

extension ExpertStore {
    @discardableResult
    func recordLayerRoutingAndPrefetch(group: Int, selectedExperts: [Int], predictedByGroup: [Int: [Int]] = [:]) -> [ExpertContiguousSpan] {
        guard let live = contiguousPrefetchState else { return [] }
        guard group >= 0, group < groups.count else { live.state.withLock { $0.telemetry.emptyOrOutOfRangeDropped += 1 }; return [] }
        let explicit = predictedByGroup.keys.sorted().compactMap { t -> (group: Int, experts: [Int])? in t >= 0 && t < groups.count ? predictedByGroup[t].flatMap { $0.isEmpty ? nil : (group: t, experts: $0) } : nil }
        return recordRoutingAndPrefetch(live: live, fromGroup: group, routedExperts: selectedExperts, explicitPredictions: explicit)
    }
    private func recordRoutingAndPrefetch(live: LiveContiguousPrefetchState, fromGroup: Int?, routedExperts: [Int], explicitPredictions: [(group: Int, experts: [Int])]) -> [ExpertContiguousSpan] {
        guard nextLayerPrefetch || routingSteering.prefetchSteeredRouting else { return [] }
        let depth = max(1, min(4, routingSteering.prefetchDepth))
        var targets = explicitPredictions
        let explicitMap = Dictionary(explicitPredictions.map { ($0.group, $0.experts) }, uniquingKeysWith: { first, _ in first })
        if let fromGroup, fromGroup >= 0, fromGroup < groups.count {
            let validRouted = uniqueValidExperts(routedExperts, limit: layouts[groups[fromGroup].entry].numExperts)
            if validRouted.isEmpty && explicitPredictions.isEmpty { live.state.withLock { $0.telemetry.emptyOrOutOfRangeDropped += 1 }; return [] }
            let hot = residentKeys(forLayer: fromGroup).union(fromGroup + 1 < groups.count ? residentKeys(forLayer: fromGroup + 1) : [])
            let hasExplicitNext = explicitPredictions.contains { $0.group == fromGroup + 1 }
            let plannerNext = live.state.withLock { $0.observeAndPlan(fromGroup: fromGroup, valid: validRouted, hot: hot, needsPlan: !hasExplicitNext) }
            if !hasExplicitNext, !plannerNext.isEmpty, fromGroup + 1 < groups.count, canRunPlannerPrefetch(targetGroup: fromGroup + 1, routedCount: validRouted.count) { targets.append((group: fromGroup + 1, experts: plannerNext)) }
            live.enqueue(PrefetchRelayEvent(fromGroup: fromGroup, lookaheadDepth: depth, selectedExperts: validRouted, residentHotExperts: hot, predictedByLayer: explicitMap))
        } else if let first = explicitPredictions.first, first.group > 0 {
            live.enqueue(PrefetchRelayEvent(fromGroup: first.group - 1, lookaheadDepth: depth, selectedExperts: [], residentHotExperts: residentKeys(forLayer: first.group), predictedByLayer: explicitMap))
        }
        return targets.flatMap { executeCoalescedPrefetch(live: live, targetGroup: $0.group, candidates: $0.experts) }
    }
    private func executeCoalescedPrefetch(live: LiveContiguousPrefetchState, targetGroup: Int, candidates: [Int]) -> [ExpertContiguousSpan] {
        guard targetGroup >= 0, targetGroup < groups.count else { return [] }
        let next = groups[targetGroup]; finishInFlight(next)
        if next.speculativeCooldown > 0 { next.speculativeCooldown -= 1; return [] }
        let validPredicted = uniqueValidExperts(candidates, limit: layouts[next.entry].numExperts)
        guard !validPredicted.isEmpty else { return [] }
        if next.gate.scores.isEmpty { next.gate = ExpertPrefetchGate(topK: validPredicted.count) }
        next.lastPredicted = validPredicted
        let missing = next.gate.select(validPredicted).filter { id in next.modules.contains { modules[$0].table.slot(of: id) == nil } }
        guard !missing.isEmpty else { return [] }
        var aheadByModule: [(module: Int, loads: [ExpertSlotTable.Load])] = []
        for member in next.modules {
            guard let ahead = modules[member].table.place(missing, prefetch: true, speculative: true) else { continue }
            aheadByModule.append((module: member, loads: ahead.loads)); stats.prefetched += ahead.loads.count; stats.evictions += ahead.evictions
            recordCarryoverWaste(module: member, wastedSlots: ahead.carryoverWasted)
        }
        guard !aheadByModule.allSatisfy(\.loads.isEmpty) else { return [] }
        synchronizeSlotWrites(modules: aheadByModule.compactMap { $0.loads.isEmpty ? nil : $0.module })
        let disk = aheadByModule.compactMap { item -> (module: Int, loads: [ExpertSlotTable.Load])? in
            let rem = resolveLoadsThroughRAMTier(module: item.module, loads: item.loads)
            return rem.isEmpty ? nil : (module: item.module, loads: rem)
        }
        return disk.isEmpty ? [] : dispatchCoalescedDiskLoads(live: live, targetGroup: targetGroup, missingCount: missing.count, diskByModule: disk)
    }
    private func canRunPlannerPrefetch(targetGroup: Int, routedCount: Int) -> Bool {
        let next = groups[targetGroup]
        return next.inFlight == nil && next.packFlight == nil && next.speculativeCooldown == 0 && modules[next.entry].table.capacity >= max(2, routedCount) && shouldRunNextLayerPrediction(next: next)
    }
    private func residentKeys(forLayer g: Int) -> Set<ExpertKey> { g >= 0 && g < groups.count ? Set(modules[groups[g].entry].table.residents.map { ExpertKey(layer: g, expert: $0) }) : [] }
    private func uniqueValidExperts(_ experts: [Int], limit: Int) -> [Int] {
        var (seen, unique) = (Set<Int>(), [Int]())
        for e in experts where e >= 0 && e < limit && seen.insert(e).inserted { unique.append(e) }
        return unique
    }
}

extension ExpertStore {
    private func dispatchCoalescedDiskLoads(live: LiveContiguousPrefetchState, targetGroup: Int, missingCount: Int, diskByModule: [(module: Int, loads: [ExpertSlotTable.Load])]) -> [ExpertContiguousSpan] {
        let packRequests = buildPackRequests(targetGroup: targetGroup, diskByModule: diskByModule)
        let loadRequests = packRequests ?? diskByModule.flatMap { requests(module: $0.module, $0.loads) }
        guard !loadRequests.isEmpty else { return [] }
        let byFD = Dictionary(grouping: loadRequests, by: \.descriptor)
        var (batches, allSpans) = ([ExpertReader.SpanBatch](), [ExpertContiguousSpan]())
        for fd in byFD.keys.sorted() {
            let built = buildCoalescedBatches(requests: byFD[fd] ?? [], descriptor: fd, fileSize: live.fileSizesByFD[fd] ?? Self.resolvedFileInfo(forDescriptor: fd)?.size ?? 0, live: live)
            batches.append(contentsOf: built.batches); allSpans.append(contentsOf: built.spans)
        }
        let (coalescedCount, uncoalescedCount, spanCount, spanBytes) = (batches.count, loadRequests.count, allSpans.count, allSpans.reduce(UInt64(0)) { $0 &+ $1.alignedLength })
        let usefulBytes = loadRequests.reduce(Int64(0)) { $0 + Int64($1.count) }
        if packRequests != nil { issuedPackRequests += coalescedCount; stats.bytesRead += ByteCount(usefulBytes) }
        stats.reqBytesHidden += ByteCount(usefulBytes)
        live.state.withLock { $0.recordBatch(coalesced: coalescedCount, uncoalesced: uncoalescedCount, spans: spanCount, experts: missingCount, bytes: spanBytes) }
        while batches.count > ExpertReader.window {
            var head = Array(batches.prefix(ExpertReader.window))
            for i in 0 ..< ExpertReader.window { batches[i].bounce = nil }
            batches.removeFirst(ExpertReader.window); ExpertReader.InFlight(ownedBatches: &head).finish()
        }
        groups[targetGroup].inFlight = batches.isEmpty ? nil : ExpertReader.InFlight(ownedBatches: &batches)
        return allSpans
    }
    private func buildPackRequests(targetGroup: Int, diskByModule: [(module: Int, loads: [ExpertSlotTable.Load])]) -> [ExpertReader.Request]? {
        guard let pack = packSource, let targets = pack.targetsByGroup[targetGroup], !targets.isEmpty else { return nil }
        var slotMap: [Int: [Int: Int]] = [:]
        for item in diskByModule { for load in item.loads { slotMap[item.module, default: [:]][load.expert] = load.slot } }
        let neededModules = Set(diskByModule.map(\.module))
        guard neededModules.isSubset(of: Set(targets.map(\.module))) else { return nil }
        var out: [ExpertReader.Request] = []
        for expert in Set(diskByModule.flatMap { $0.loads.map(\.expert) }).sorted() {
            guard let range = pack.payloadRange(layer: targetGroup, expert: expert) else { return nil }
            for target in targets where neededModules.contains(target.module) {
                guard let slot = slotMap[target.module]?[expert], slot >= 0, target.bufferIndex < modules[target.module].buffers.count else { return nil }
                out.append(ExpertReader.Request(descriptor: pack.handle.fileDescriptor, offset: range.lowerBound + Int64(target.field.byteOffset), destination: modules[target.module].buffers[target.bufferIndex].destination(slot: slot), count: target.field.byteCount))
            }
        }
        guard !out.isEmpty else { return nil }
        for item in diskByModule {
            for load in item.loads {
                if let scales = modules[item.module].expertGlobalScales, load.slot < modules[item.module].slotGlobalScales.count { modules[item.module].slotGlobalScales[load.slot] = scales[load.expert] }
            }
        }
        return out
    }
    private func buildCoalescedBatches(requests: [ExpertReader.Request], descriptor: Int32, fileSize: UInt64, live: LiveContiguousPrefetchState) -> (batches: [ExpertReader.SpanBatch], spans: [ExpertContiguousSpan]) {
        let entries = requests.enumerated().compactMap { idx, req -> ExpertPrefetchPlanEntry? in
            guard req.offset >= 0, req.count > 0, let r = ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: idx, expert: 0), offset: UInt64(req.offset), length: UInt64(req.count)) else { return nil }
            return ExpertPrefetchPlanEntry(key: r.key, score: 1, byteRange: r, estimatedBytes: ByteCount(Int64(r.alignedLength)))
        }
        let spans = ContiguousExpertPrefetcher.coalesceExpertSpans(entries: entries, fileSize: fileSize, maxSpanBytes: live.maxCoalescedSpanBytes, maxReadBytes: live.maxSingleReadBytes)
        var (batches, covered) = ([ExpertReader.SpanBatch](), Set<Int>())
        for span in spans {
            guard let built = makeSpanBatch(span: span, requests: requests, descriptor: descriptor, fileSize: fileSize) else { continue }
            for entry in span.entries { covered.insert(entry.key.layer) }
            batches.append(built)
        }
        for (idx, req) in requests.enumerated() where !covered.contains(idx) { batches.append(singleRequestBatch(req)) }
        return (batches, spans)
    }
    private func makeSpanBatch(span: ExpertContiguousSpan, requests: [ExpertReader.Request], descriptor: Int32, fileSize: UInt64) -> ExpertReader.SpanBatch? {
        guard span.alignedOffset < fileSize, let batchLen = Int(exactly: min(span.alignedLength, fileSize - span.alignedOffset)), batchLen > 0 else { return nil }
        var (targets, useful) = ([ExpertReader.SpanTarget](), 0)
        for entry in span.entries {
            let req = requests[entry.key.layer], rel = Int(req.offset - Int64(span.alignedOffset))
            guard rel >= 0, rel + req.count <= batchLen else { return nil }
            targets.append(ExpertReader.SpanTarget(relativeOffset: rel, destination: req.destination, count: req.count)); useful += req.count
        }
        guard !targets.isEmpty else { return nil }
        if targets.count == 1 { return singleRequestBatch(requests[span.entries[0].key.layer]) }
        var batch = ExpertReader.SpanBatch(descriptor: descriptor, offset: Int64(span.alignedOffset), totalLength: batchLen, usefulBytes: useful, bounce: nil, targets: targets)
        batch.allocateBounceIfNeeded(); return batch
    }
    private func singleRequestBatch(_ req: ExpertReader.Request) -> ExpertReader.SpanBatch {
        ExpertReader.SpanBatch(descriptor: req.descriptor, offset: req.offset, totalLength: req.count, usefulBytes: req.count, bounce: nil, targets: [ExpertReader.SpanTarget(relativeOffset: 0, destination: req.destination, count: req.count)])
    }
}
