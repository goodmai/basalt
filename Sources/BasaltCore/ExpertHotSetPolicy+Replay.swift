import Foundation

extension ExpertHotSetPolicy {
    public static func replay(
        trace: [[ExpertKey]],
        capacity: Int,
        evictionPolicy: ExpertEvictionPolicy,
        bytesPerExpert: ByteCount = .zero
    ) -> ExpertReplayStats {
        let cap = max(0, capacity)
        guard cap > 0 else {
            let misses = trace.reduce(0) { $0 + deduplicated($1).count }
            return ExpertReplayStats(
                misses: misses,
                bytesRead: saturatingBytes(count: misses, perExpert: bytesPerExpert)
            )
        }
        var tables: [Int: ExpertSlotTable] = [:]
        var stats = ExpertReplayStats()
        for stepKeys in trace {
            let unique = deduplicated(stepKeys)
            guard !unique.isEmpty else { continue }
            var byLayer: [Int: [Int]] = [:]
            for key in unique { byLayer[key.layer, default: []].append(key.expert) }
            for (layer, experts) in byLayer {
                var table = tables[layer] ?? ExpertSlotTable(slots: cap, evictionPolicy: evictionPolicy)
                let slice = experts.count <= cap ? experts : Array(experts.prefix(cap))
                if let placed = table.place(slice) {
                    stats.hits += slice.count - placed.misses
                    stats.misses += placed.misses
                    stats.evictions += placed.evictions
                }
                if experts.count > cap {
                    let overflow = experts.count - cap
                    stats.misses += overflow
                }
                tables[layer] = table
            }
        }
        stats.bytesRead = saturatingBytes(count: stats.misses, perExpert: bytesPerExpert)
        return stats
    }

    public static func replay(
        trace: [[Int]],
        capacity: Int,
        evictionPolicy: ExpertEvictionPolicy,
        layer: Int = 0,
        bytesPerExpert: ByteCount = .zero
    ) -> ExpertReplayStats {
        let keys = trace.map { $0.map { ExpertKey(layer: layer, expert: $0) } }
        return replay(trace: keys, capacity: capacity, evictionPolicy: evictionPolicy, bytesPerExpert: bytesPerExpert)
    }

    private static func saturatingBytes(count: Int, perExpert: ByteCount) -> ByteCount {
        guard count > 0, perExpert.rawValue > 0 else { return .zero }
        let (val, ov) = Int64(count).multipliedReportingOverflow(by: perExpert.rawValue)
        return ov ? ByteCount(Int64.max) : ByteCount(val)
    }
}
