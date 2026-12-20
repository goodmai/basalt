private let latRealKeys = ["tp", "tn", "fp", "fn"]
private let latPermKeys = ["perm_tp", "perm_tn", "perm_fp", "perm_fn"]

private struct LATConfusion {
    var tp = 0
    var tn = 0
    var fp = 0
    var fn = 0

    mutating func record(prediction: Int, label: Int) {
        switch (prediction, label) {
        case (1, 1): tp += 1
        case (0, 0): tn += 1
        case (1, 0): fp += 1
        default: fn += 1
        }
    }

    var predPos: Int { tp + fp }
    var labelPos: Int { tp + fn }
}

extension AuditRecords {
    static func lat(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule readout_revision permutation_seed calibration_entities observations permuted_labels"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        _ = try row.text("readout_revision")
        _ = try row.integer("permutation_seed")
        let calibration = try Set(row.ids("calibration_entities"))
        let observations = try row.list("observations")
        let permutedRaw = try row.list("permuted_labels")
        guard !observations.isEmpty, permutedRaw.count == observations.count else {
            throw AuditInputError.invalid
        }
        let (real, permuted) = try tallyLATObservations(
            observations, permutedRaw: permutedRaw, calibration: calibration
        )
        return [
            "budget": .int(observations.count),
            "calibration_count": .int(calibration.count),
            "tp": .int(real.tp),
            "tn": .int(real.tn),
            "fp": .int(real.fp),
            "fn": .int(real.fn),
            "perm_tp": .int(permuted.tp),
            "perm_tn": .int(permuted.tn),
            "perm_fp": .int(permuted.fp),
            "perm_fn": .int(permuted.fn),
        ]
    }

    private static func tallyLATObservations(
        _ observations: [ManagementJSONValue],
        permutedRaw: [ManagementJSONValue],
        calibration: Set<String>
    ) throws -> (LATConfusion, LATConfusion) {
        var seen = Set<String>()
        var real = LATConfusion()
        var permuted = LATConfusion()
        for index in observations.indices {
            let item = try observations[index].asRow()
            try item.fields("entity_id prediction label")
            let entityID = try item.text("entity_id")
            let prediction = try item.integer("prediction")
            let label = try item.integer("label")
            guard !calibration.contains(entityID),
                  seen.insert(entityID).inserted,
                  (0...1).contains(prediction),
                  (0...1).contains(label),
                  let rawPerm = permutedRaw[index].intValue,
                  (0...1).contains(rawPerm)
            else { throw AuditInputError.invalid }
            real.record(prediction: prediction, label: label)
            permuted.record(prediction: prediction, label: Int(rawPerm))
        }
        guard permuted.labelPos == real.labelPos else { throw AuditInputError.invalid }
        return (real, permuted)
    }
}

extension DiagnosticAudit {
    func lat() -> [String: Double]? {
        guard var result = cells(latRealKeys, extra: 5),
              let calibrationCount = count("calibration_count"), calibrationCount > 0,
              let real = latConfusion(keys: latRealKeys),
              let permuted = latConfusion(keys: latPermKeys),
              permuted.tp + permuted.tn + permuted.fp + permuted.fn == budget,
              permuted.predPos == real.predPos,
              permuted.labelPos == real.labelPos
        else { return nil }
        result["calibration_count"] = Double(calibrationCount)
        result["perm_tp"] = Double(permuted.tp)
        result["perm_tn"] = Double(permuted.tn)
        result["perm_fp"] = Double(permuted.fp)
        result["perm_fn"] = Double(permuted.fn)
        let n = Double(budget)
        result["pred_positive_rate"] = Double(real.predPos) / n
        result["label_positive_rate"] = Double(real.labelPos) / n
        applyLATAgreement(real, prefix: "", into: &result)
        applyLATAgreement(permuted, prefix: "permuted_", into: &result)
        result["intervention_evidence_available"] = 0
        result["proves_causality"] = 0
        return result
    }

    private func latConfusion(keys: [String]) -> LATConfusion? {
        guard let tp = count(keys[0], limit: budget),
              let tn = count(keys[1], limit: budget),
              let fp = count(keys[2], limit: budget),
              let fn = count(keys[3], limit: budget)
        else { return nil }
        return LATConfusion(tp: tp, tn: tn, fp: fp, fn: fn)
    }

    private func applyLATAgreement(
        _ matrix: LATConfusion, prefix: String, into result: inout [String: Double]
    ) {
        let n = Double(budget)
        let agreement = Double(matrix.tp + matrix.tn) / n
        let expected = (
            Double(matrix.predPos) * Double(matrix.labelPos)
                + Double(budget - matrix.predPos) * Double(budget - matrix.labelPos)
        ) / (n * n)
        result[prefix + "agreement"] = agreement
        let denominator = 1.0 - expected
        if denominator > 1e-12 {
            result[prefix + "kappa_defined"] = 1
            result[prefix + "cohens_kappa"] = (agreement - expected) / denominator
        } else {
            result[prefix + "kappa_defined"] = 0
        }
    }
}
