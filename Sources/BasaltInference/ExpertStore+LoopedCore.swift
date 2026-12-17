import BasaltCore
import Darwin
import Foundation

extension ExpertStore {
    func setCoreRange(_ range: Range<Int>, passes: Int, tailScanDepth: Int = 24) {
        let bias = CoreRangeEvictionBias(
            coreRange: range,
            corePassMultiplier: UInt64(max(1, passes)),
            tailScanDepth: tailScanDepth
        )
        for state in groups {
            for member in state.modules {
                modules[member].table.configureCoreRange(layer: state.layer, bias: bias)
            }
        }
    }

    func setStreamingMode(_ mode: ExpertIOMode) {
        for index in 0 ..< modules.count {
            modules[index].table.setStreamingMode(mode)
        }
    }

    func advanceCoreDecodeWindow() {
        for index in 0 ..< modules.count {
            modules[index].table.advanceCoreDecodeWindow()
        }
    }

    func seedColdStartFrequencyPriors(from profile: ExpertRoutingProfile) {
        var rankedPairs: [(layer: Int, expert: Int)] = []
        for layerProfile in profile.layers {
            for item in layerProfile.rankedExperts {
                rankedPairs.append((layer: layerProfile.layer, expert: item.expert))
            }
        }
        guard !rankedPairs.isEmpty else { return }
        for index in 0 ..< modules.count {
            modules[index].table.seedSTRPPriors(rankedPairs: rankedPairs)
        }
    }

    func dumpSTRPProfile(to url: URL) throws(BasaltError) {
        guard !groups.isEmpty else {
            throw .inferenceError("dumpSTRPProfile: expert store has no layer groups")
        }
        let maxLayer = groups.map(\.layer).max() ?? 0
        let nl = max(groups.count, maxLayer + 1)
        let ne = groups.map { layouts[$0.entry].numExperts }.max() ?? 0
        guard nl > 0, ne > 0 else {
            throw .inferenceError("dumpSTRPProfile: invalid geometry nl=\(nl) ne=\(ne)")
        }
        let ranked = collectSortedSTRPPairs(numLayers: nl, expertsPerLayer: ne)
        let totalSlots = groups.reduce(0) { $0 + modules[$1.entry].table.capacity }
        let payload = Edge0RoutingProfileFormat.encode(
            slots: max(totalSlots, ranked.count),
            numLayers: nl,
            expertsPerLayer: ne,
            ranked: ranked
        )
        try Self.writeAtomic(data: payload, to: url)
    }

    private func collectSortedSTRPPairs(
        numLayers: Int,
        expertsPerLayer: Int
    ) -> [(layer: UInt16, expert: UInt16)] {
        struct HitItem {
            let hits: Int
            let isCore: Bool
            let layer: Int
            let expert: Int
        }
        var items: [HitItem] = []
        items.reserveCapacity(groups.count * expertsPerLayer)
        for state in groups {
            let table = modules[state.entry].table
            let coreBias = table.coreState?.bias
            let isCore = coreBias?.coreRange.contains(state.layer) ?? false
            let placementHits = placement?.counts.hits
            let groupHits = (placementHits != nil && state.group < placementHits!.count)
                ? placementHits![state.group]
                : nil
            for expert in 0 ..< layouts[state.entry].numExperts {
                let pHits = (groupHits != nil && expert < groupHits!.count) ? groupHits![expert] : 0
                let coreFreq = Int(table.coreFrequency(of: expert))
                let tableHits = table.totalUseCount(of: expert)
                let prefill = state.prefillCounts[expert] ?? 0
                let hits = max(pHits, tableHits, coreFreq) + prefill
                items.append(HitItem(hits: hits, isCore: isCore, layer: state.layer, expert: expert))
            }
        }
        items.sort { lhs, rhs in
            if lhs.hits != rhs.hits { return lhs.hits > rhs.hits }
            if lhs.isCore != rhs.isCore { return lhs.isCore && !rhs.isCore }
            if lhs.expert != rhs.expert { return lhs.expert < rhs.expert }
            return lhs.layer < rhs.layer
        }
        return items.compactMap { item in
            guard item.layer >= 0, item.layer <= Int(UInt16.max),
                  item.expert >= 0, item.expert <= Int(UInt16.max)
            else { return nil }
            return (UInt16(item.layer), UInt16(item.expert))
        }
    }

    private static func writeAtomic(data: Data, to url: URL) throws(BasaltError) {
        let dir = url.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            throw .inferenceError("dumpSTRPProfile: cannot create directory \(dir.path): \(error.localizedDescription)")
        }
        let tmpURL = dir.appending(component: ".\(url.lastPathComponent).tmp.\(UUID().uuidString)")
        do {
            try data.write(to: tmpURL, options: .noFileProtection)
        } catch {
            try? FileManager.default.removeItem(at: tmpURL)
            throw .inferenceError("dumpSTRPProfile: failed writing temp file: \(error.localizedDescription)")
        }
        if Darwin.rename(tmpURL.path, url.path) != 0 {
            let err = String(cString: strerror(errno))
            try? FileManager.default.removeItem(at: tmpURL)
            throw .inferenceError("dumpSTRPProfile: rename failed: \(err)")
        }
    }
}
