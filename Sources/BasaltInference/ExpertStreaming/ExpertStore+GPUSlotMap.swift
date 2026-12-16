import BasaltCore
import Foundation
import MLX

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
        if emaMissRate >= 0.14 {
            windowSize = Self.minWindow
        } else if emaMissRate >= 0.075 {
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

    func invalidateAll() {
        entries.removeAll(keepingCapacity: true)
    }

    func slotMap(module: Int, table: ExpertSlotTable, numExperts: Int) -> MLXArray {
        let ver = table.mutationVersion
        if let existing = entries[module], existing.version == ver, existing.numExperts == numExperts {
            return existing.array
        }
        var host = [Int32](repeating: -1, count: max(8, numExperts))
        for expert in 0 ..< numExperts {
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
        synchronizeAllSlotWrites()
    }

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
        if hasPendingOptimisticReads {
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
            ExpertReader.read(batch)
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
