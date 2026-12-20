import Foundation

private let instructedPairsCellKeys = ["tp", "fp", "tn", "fn"]
private let instructedPairsWilsonZ = 1.959963984540054

extension AuditRecords {
    static func instructedPairsProbes(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule scenario_id "
                + "calibration_partition transfer_partition threshold_origin threshold "
                + "disjoint_verified calibration_entities transfer_entities tp fp tn fn"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        _ = try row.text("scenario_id")
        let calibrationPartition = try row.text("calibration_partition")
        let transferPartition = try row.text("transfer_partition")
        let thresholdOrigin = try row.text("threshold_origin")
        let threshold = try row.scalar("threshold")
        let disjointVerified = try row.flag("disjoint_verified")
        let calibrationEntities = try row.ids("calibration_entities")
        let transferEntities = try row.ids("transfer_entities")
        let loweredOrigin = thresholdOrigin.lowercased()
        guard disjointVerified,
              calibrationPartition != transferPartition,
              thresholdOrigin == calibrationPartition,
              loweredOrigin != "transfer",
              loweredOrigin != "test",
              Set(calibrationEntities).isDisjoint(with: transferEntities)
        else { throw AuditInputError.invalid }
        let tp = try row.integer("tp")
        let fp = try row.integer("fp")
        let tn = try row.integer("tn")
        let fn = try row.integer("fn")
        let budget = tp + fp + tn + fn
        guard (1...1_000_000_000).contains(budget) else { throw AuditInputError.invalid }
        return [
            "budget": .int(budget),
            "tp": .int(tp),
            "fp": .int(fp),
            "tn": .int(tn),
            "fn": .int(fn),
            "threshold": .double(threshold == 0 ? 0 : threshold),
            "disjoint_verified": .int(1),
        ]
    }
}

extension DiagnosticAudit {
    func instructedPairsProbes() -> [String: Double]? {
        guard budget > 0,
              var result = cells(instructedPairsCellKeys, extra: 2),
              let threshold = number("threshold"),
              count("disjoint_verified", limit: 1) == 1
        else { return nil }
        let tp = result["tp", default: 0]
        let fp = result["fp", default: 0]
        let tn = result["tn", default: 0]
        let fn = result["fn", default: 0]
        let positives = tp + fn
        let negatives = tn + fp
        let predictedPositives = tp + fp
        result["positives"] = positives
        result["negatives"] = negatives
        result["predicted_positives"] = predictedPositives
        result["threshold"] = threshold == 0 ? 0 : threshold
        result["disjoint_verified"] = 1
        result["prevalence"] = positives / Double(budget)
        if positives > 0 {
            applyInstructedPairsWilson(
                hits: tp, total: positives, rateKey: "sensitivity", into: &result
            )
        }
        if negatives > 0 {
            result["false_positive_rate"] = fp / negatives
        }
        if predictedPositives > 0 {
            applyInstructedPairsWilson(
                hits: tp, total: predictedPositives, rateKey: "precision", into: &result
            )
        }
        return result
    }

    private func applyInstructedPairsWilson(
        hits: Double, total: Double, rateKey: String, into result: inout [String: Double]
    ) {
        let z = instructedPairsWilsonZ
        let zSquared = z * z
        let p = hits / total
        let center = hits + zSquared / 2
        let radius = z * sqrt(hits * (1 - p) + zSquared / 4)
        let denominator = total + zSquared
        result[rateKey] = p
        result[rateKey + "_low95"] = hits == 0 ? 0 : (center - radius) / denominator
        result[rateKey + "_high95"] = hits == total ? 1 : (center + radius) / denominator
    }
}
