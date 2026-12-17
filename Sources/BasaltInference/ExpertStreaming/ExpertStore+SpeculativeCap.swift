import BasaltCore
import Foundation
import MLX

struct SpeculativeVerifyFilterResult: Sendable, Equatable {
    let ids: [[Int]]
    let weights: [[Float]]
    let activeUniqueIDs: [Int]
    let skippedCount: Int
}

extension ExpertStore {
    func applySpeculativeMissCap(
        module: Int,
        routedRows: [[Int]],
        weightRows: [[Float]]
    ) -> SpeculativeVerifyFilterResult {
        guard let policy = routingSteering.speculativeSSDMissPolicy,
              module >= 0,
              module < modules.count
        else {
            let unique = Self.collectValidUniqueIDs(routedRows)
            return SpeculativeVerifyFilterResult(
                ids: routedRows,
                weights: weightRows,
                activeUniqueIDs: unique,
                skippedCount: 0
            )
        }
        let filtered = policy.filterDraftRows(routedIDs: routedRows, weights: weightRows) { expert in
            modules[module].table.slot(of: expert) != nil
        }
        let unique = Self.collectValidUniqueIDs(filtered.ids)
        return SpeculativeVerifyFilterResult(
            ids: filtered.ids,
            weights: filtered.weights,
            activeUniqueIDs: unique,
            skippedCount: filtered.skippedCount
        )
    }

    private static func collectValidUniqueIDs(_ rows: [[Int]]) -> [Int] {
        var seen: Set<Int> = []
        var unique: [Int] = []
        for row in rows {
            for expert in row where expert >= 0 && seen.insert(expert).inserted {
                unique.append(expert)
            }
        }
        return unique.sorted()
    }
}

extension StreamedSwitchLinear {
    func filterSpeculativeVerify(
        routedRows: [[Int]],
        weightRows: [[Float]]
    ) -> SpeculativeVerifyFilterResult {
        store.applySpeculativeMissCap(module: module, routedRows: routedRows, weightRows: weightRows)
    }
}
