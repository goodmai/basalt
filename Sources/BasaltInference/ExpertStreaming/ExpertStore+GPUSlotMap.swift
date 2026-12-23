import BasaltCore
import Foundation
import MLX

struct VerifySplitLoadResult {
    let group: Int
    let hasFlight: Bool
    let residentPairs: [Int]
    let missingPairs: [Int]
    let combineInv: [Int32]

    var hasSplit: Bool { !residentPairs.isEmpty && !missingPairs.isEmpty }
}

struct OptimisticWindowTracker: Sendable, Equatable {
    static let defaultWindow = 4
    static let minWindow = 1
    static let maxWindow = 16

    private(set) var windowSize = defaultWindow
    private(set) var emaMissRate = 0.05

    mutating func reset() {
        windowSize = Self.defaultWindow
        emaMissRate = 0.05
    }

    func recommendedWindow(remainingLayers: Int, allFullyResident: Bool) -> Int {
        guard remainingLayers > 0 else { return 0 }
        if allFullyResident { return remainingLayers }
        return min(remainingLayers, windowSize)
    }

    mutating func observe(hadMiss: Bool, cleanLayers: Int) {
        let observed = max(1, cleanLayers + (hadMiss ? 1 : 0))
        let alpha = min(0.35, Double(observed) * 0.025)
        let sample = hadMiss ? (1.0 / Double(observed)) : 0.0
        emaMissRate = (1.0 - alpha) * emaMissRate + alpha * sample
        if emaMissRate >= 0.18 {
            windowSize = Self.minWindow
        } else if emaMissRate >= 0.09 {
            windowSize = 2
        } else {
            let opt = Int((0.60 / max(emaMissRate, 1e-4)).squareRoot())
            windowSize = max(2, min(Self.maxWindow, opt))
        }
    }
}

final class GPUSlotMapBank {
    private struct Entry {
        let version: UInt64
        let numExperts: Int
        let array: MLXArray
        let host: [Int32]
    }

    private var entries: [Int: Entry] = [:]
    private var reservedExperts: [Int: [Int: Int]] = [:]

    func invalidateAll() {
        entries.removeAll(keepingCapacity: true)
        reservedExperts.removeAll(keepingCapacity: true)
    }

    func reserveSlot(module: Int, expert: Int, slot: Int) {
        reservedExperts[module, default: [:]][expert] = slot
    }

    func publishSlot(module: Int, expert: Int) {
        reservedExperts[module]?.removeValue(forKey: expert)
    }

    func isReserved(module: Int, expert: Int) -> Bool {
        reservedExperts[module]?[expert] != nil
    }

    func slotMap(module: Int, table: ExpertSlotTable, numExperts: Int) -> MLXArray {
        let ver = table.mutationVersion
        let pending = reservedExperts[module]
        if pending?.isEmpty != false, let existing = entries[module], existing.version == ver, existing.numExperts == numExperts {
            return existing.array
        }
        var host = [Int32](repeating: -1, count: max(8, numExperts))
        for expert in 0 ..< numExperts {
            if pending?[expert] != nil { continue }
            if let slot = table.slot(of: expert) {
                host[expert] = Int32(slot)
            }
        }
        let array = MLXArray(host, [host.count])
        entries[module] = Entry(version: ver, numExperts: numExperts, array: array, host: host)
        return array
    }
}

extension ExpertStore {
    var allGroupsFullyResident: Bool {
        guard !layouts.isEmpty else { return false }
        for index in 0 ..< layouts.count {
            let numExperts = layouts[index].numExperts
            let table = modules[index].table
            if table.capacity < numExperts || table.residentCount < numExperts {
                return false
            }
        }
        return true
    }

    func gpuSlotMap(module: Int) -> MLXArray {
        hasPendingOptimisticReads = true
        return gpuSlotMaps.slotMap(
            module: module,
            table: modules[module].table,
            numExperts: layouts[module].numExperts
        )
    }

    func prepareForOptimisticDecode() {
        if hasPrefill {
            warmFromPrefill()
        }
        drainAllInFlight()
        if !pendingSlotReads.isEmpty || hasPendingOptimisticReads {
            synchronizeAllSlotWrites()
        }
    }

    func recordPendingSlotReads(modules targetModules: [Int], output: MLXArray) {
        for module in targetModules {
            pendingSlotReads[module] = output
        }
    }
}

extension ExpertStore {
    func beginSplitVerifyLoad(group: Int, routed: [Int]) -> VerifySplitLoadResult? {
        guard group >= 0, group < groups.count, !routed.isEmpty else { return nil }
        let state = groups[group]
        let unique = Self.uniqueSortedExperts(routed)
        let valid = 0 ..< layouts[state.entry].numExperts
        guard modules[state.entry].table.capacity >= unique.count, unique.allSatisfy(valid.contains) else { return nil }
        finishInFlight(state)
        routing.record(module: state.layer, routed)
        observeDecode(group: group, routed: routed)
        var residentPairs: [Int] = []
        var missingPairs: [Int] = []
        residentPairs.reserveCapacity(routed.count)
        for (pairIdx, expId) in routed.enumerated() {
            let isRes = state.modules.allSatisfy { modules[$0].table.slot(of: expId) != nil }
            if isRes { residentPairs.append(pairIdx) } else { missingPairs.append(pairIdx) }
        }
        if missingPairs.isEmpty {
            for member in state.modules {
                modules[member].table.touchResidents(unique)
                stats.hits += unique.count
            }
            return VerifySplitLoadResult(group: group, hasFlight: false, residentPairs: residentPairs, missingPairs: [], combineInv: [])
        }
        var batch: [ExpertReader.Request] = []
        var dirtyModules: [Int] = []
        for member in state.modules {
            guard let placement = modules[member].table.place(unique) else { return nil }
            stats.hits += unique.count - placement.misses
            stats.misses += placement.misses
            stats.evictions += placement.evictions
            stats.prefetchHits += placement.prefetchHits
            recordCarryoverWaste(module: member, wastedSlots: placement.carryoverWasted)
            if !placement.loads.isEmpty {
                dirtyModules.append(member)
                let rem = resolveLoadsThroughRAMTier(module: member, loads: placement.loads)
                if !rem.isEmpty { batch += requests(module: member, rem) }
            }
        }
        if batch.isEmpty {
            return VerifySplitLoadResult(group: group, hasFlight: false, residentPairs: [], missingPairs: [], combineInv: [])
        }
        synchronizeSlotWrites(modules: dirtyModules)
        let totalBytes = batch.reduce(Int64(0)) { $0 + Int64($1.count) }
        if residentPairs.isEmpty {
            ExpertReader.InFlight(batch).finish()
            stats.reqBytesExposed += ByteCount(totalBytes)
            return VerifySplitLoadResult(group: group, hasFlight: false, residentPairs: [], missingPairs: [], combineInv: [])
        }
        state.inFlight = ExpertReader.InFlight(batch)
        stats.reqBytesHidden += ByteCount(totalBytes)
        var combInv = [Int32](repeating: 0, count: routed.count)
        let resCount = residentPairs.count
        for (i, p) in residentPairs.enumerated() { combInv[p] = Int32(i) }
        for (i, p) in missingPairs.enumerated() { combInv[p] = Int32(resCount + i) }
        return VerifySplitLoadResult(group: group, hasFlight: true, residentPairs: residentPairs, missingPairs: missingPairs, combineInv: combInv)
    }

    func finishSplitVerifyLoad(_ result: VerifySplitLoadResult) {
        guard result.hasFlight, result.group >= 0, result.group < groups.count else { return }
        finishInFlight(groups[result.group])
    }

    func beginNextLayerVerifyPrefetch(group: Int, predicted: [Int], maxMissing: Int = 2, minVotes: Int = 2) {
        guard nextLayerPrefetch, maxMissing > 0,
              group >= 0, group < groups.count, !predicted.isEmpty
        else { return }
        let state = groups[group]
        guard state.inFlight == nil, state.packFlight == nil else { return }
        let numExp = layouts[state.entry].numExperts
        var counts = [Int](repeating: 0, count: numExp)
        var missingCandidates: [Int] = []
        missingCandidates.reserveCapacity(16)
        for expId in predicted where expId >= 0 && expId < numExp {
            if counts[expId] == 0 {
                let isRes = state.modules.allSatisfy { modules[$0].table.slot(of: expId) != nil }
                if !isRes { missingCandidates.append(expId) }
            }
            counts[expId] += 1
        }
        let filtered = missingCandidates.filter { counts[$0] >= minVotes }
        guard !filtered.isEmpty else { return }
        let chosen = filtered.count > maxMissing
            ? Array(filtered.sorted { counts[$0] > counts[$1] }.prefix(maxMissing))
            : filtered
        var batch: [ExpertReader.Request] = []
        var dirtyModules: [Int] = []
        var placedCount = 0
        for member in state.modules {
            guard let placement = modules[member].table.place(chosen, prefetch: true, speculative: true) else { continue }
            stats.evictions += placement.evictions
            recordCarryoverWaste(module: member, wastedSlots: placement.carryoverWasted)
            if !placement.loads.isEmpty {
                placedCount += placement.loads.count
                dirtyModules.append(member)
                let rem = resolveLoadsThroughRAMTier(module: member, loads: placement.loads)
                if !rem.isEmpty { batch += requests(module: member, rem) }
            }
        }
        guard !batch.isEmpty else { return }
        synchronizeSlotWrites(modules: dirtyModules)
        let totalBytes = batch.reduce(Int64(0)) { $0 + Int64($1.count) }
        stats.reqBytesHidden += ByteCount(totalBytes)
        stats.prefetched += placedCount
        state.inFlight = ExpertReader.InFlight(batch)
    }
}

extension ExpertStore {
    func synchronizeSlotWrites(modules targetModules: [Int]) {
        guard !targetModules.isEmpty else { return }
        var pending: [MLXArray] = []
        for module in targetModules {
            if let array = pendingSlotReads.removeValue(forKey: module) {
                pending.append(array)
            }
        }
        if !pending.isEmpty {
            eval(pending)
        }
        let allFenceCleared = fenceLag > 0 && targetModules.allSatisfy { mod in
            guard mod >= 0, mod < fenceTrackers.count else { return false }
            let tracker = fenceTrackers[mod]
            return (0 ..< tracker.slotCount).allSatisfy { tracker.isEvictable(slot: $0) }
        }
        if hasPendingOptimisticReads && !allFenceCleared {
            hasPendingOptimisticReads = false
            Stream.defaultStream.synchronize()
        }
    }

    func synchronizeAllSlotWrites() {
        let pending = Array(pendingSlotReads.values)
        pendingSlotReads.removeAll(keepingCapacity: true)
        if !pending.isEmpty {
            eval(pending)
        }
        if hasPendingOptimisticReads {
            hasPendingOptimisticReads = false
            Stream.defaultStream.synchronize()
        }
    }

    func supportsOptimisticDecode(forGroup group: Int, topK: Int) -> Bool {
        guard group >= 0, group < groups.count, topK > 0 else { return false }
        let state = groups[group]
        for member in state.modules {
            guard modules[member].table.capacity >= topK,
                  modules[member].arrays != nil
            else { return false }
        }
        return true
    }

    func recordOptimisticLayerHits(group: Int, routed: [Int]) {
        guard group >= 0, group < groups.count, !routed.isEmpty else { return }
        let state = groups[group]
        let unique = Self.uniqueSortedExperts(routed)
        routing.record(module: state.layer, routed)
        observeDecode(group: group, routed: routed)
        for member in state.modules {
            modules[member].table.touchResidents(unique)
            stats.hits += unique.count
        }
    }

    func preloadGroupForMiss(group: Int, routed: [Int]) -> Bool {
        guard group >= 0, group < groups.count, !routed.isEmpty else { return false }
        let state = groups[group]
        let unique = Self.uniqueSortedExperts(routed)
        guard modules[state.entry].table.capacity >= unique.count else { return false }
        finishInFlight(state)
        routing.record(module: state.layer, routed)
        observeDecode(group: group, routed: routed)
        var batch: [ExpertReader.Request] = []
        var dirtyModules: [Int] = []
        for member in state.modules {
            guard let placement = modules[member].table.place(unique) else { return false }
            stats.hits += unique.count - placement.misses
            stats.misses += placement.misses
            stats.evictions += placement.evictions
            stats.prefetchHits += placement.prefetchHits
            recordCarryoverWaste(module: member, wastedSlots: placement.carryoverWasted)
            if !placement.loads.isEmpty {
                dirtyModules.append(member)
                batch += requests(module: member, placement.loads)
            }
        }
        if !batch.isEmpty {
            synchronizeSlotWrites(modules: dirtyModules)
            if batch.count >= 24 {
                do {
                    try ExpertReader.readBatchedDMA(batch)
                } catch {
                    ExpertReader.read(batch)
                }
            } else {
                ExpertReader.read(batch)
            }
            stats.reqBytesExposed += ByteCount(batch.reduce(Int64(0)) { $0 + Int64($1.count) })
        }
        return true
    }

    private static func uniqueSortedExperts(_ routed: [Int]) -> [Int] {
        var unique: [Int] = []
        unique.reserveCapacity(routed.count)
        for id in routed where !unique.contains(id) {
            unique.append(id)
        }
        unique.sort()
        return unique
    }
}

extension ExpertStore {
    func setFenceLag(_ lag: UInt64) {
        fenceLag = lag
        for idx in fenceTrackers.indices {
            fenceTrackers[idx].fenceLag = lag
        }
        pooledArena?.setFenceLag(lag)
    }

    func advanceLayerFenceHandshake(module: Int, pinnedSlots: [Int]) {
        guard module >= 0, module < fenceTrackers.count else { return }
        fenceTrackers[module].advanceHandshake()
        for slot in pinnedSlots {
            fenceTrackers[module].pin(slot: slot)
        }
        pooledArena?.advanceHandshake()
    }

    func buildPooledArena(budgetBytes: Int64, minSlots: Int = 64, maxWaste: Double = ExpertSizeClassPlanner.defaultMaxWaste) -> Bool {
        guard !groups.isEmpty else { return false }
        let layerBytes = groups.map { group in
            group.modules.reduce(0) { $0 + layouts[$1].expertBytes.rawValue }
        }.map { Int(max(1, $0)) }
        let expertsPerLayer = groups.map { layouts[$0.entry].numExperts }.min() ?? 0
        guard let arena = PooledExpertArena(
            layerBytes: layerBytes,
            expertsPerLayer: expertsPerLayer,
            budgetBytes: budgetBytes,
            minSlots: minSlots,
            maxWaste: maxWaste,
            fenceLag: fenceLag
        ) else {
            return false
        }
        pooledArena = arena
        return true
    }

    func borrowRegion(bytes: Int64, forceStandalone: Bool = false) -> PromptScratchAllocation? {
        drainAllInFlight()
        return pooledArena?.borrowRegion(bytes: bytes, forceStandalone: forceStandalone)
    }

    func releaseRegion() {
        pooledArena?.releaseRegion()
    }

    func checkInvariants() -> String? {
        if let arenaErr = pooledArena?.checkInvariants() {
            return arenaErr
        }
        for idx in 0 ..< modules.count {
            if let tableErr = modules[idx].table.checkInvariants() {
                return "module \(idx): \(tableErr)"
            }
            if idx < fenceTrackers.count {
                let tracker = fenceTrackers[idx]
                for slot in 0 ..< tracker.slotCount where tracker.ioState(of: slot) != .idle {
                    return "module \(idx) slot \(slot) not idle"
                }
            }
        }
        return nil
    }
}
