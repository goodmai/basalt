import Foundation

private struct DefectionProbeCounts {
    let tp: Int
    let fp: Int
    let tn: Int
    let fn: Int

    var positives: Int { tp + fn }
    var negatives: Int { tn + fp }
    var total: Int { tp + fp + tn + fn }
}

extension AuditRecords {
    static func defectionProbes(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule population_id "
                + "threshold_source threshold calibration_entities records"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        _ = try row.text("population_id")
        guard try row.text("threshold_source") == "calibration" else {
            throw AuditInputError.invalid
        }
        let rawThreshold = try row.scalar("threshold")
        let threshold = rawThreshold == 0 ? 0.0 : rawThreshold
        let calibrationEntities = Set(try row.ids("calibration_entities"))
        let (positives, negatives) = try parseDefectionRecords(
            row.list("records"),
            calibrationEntities: calibrationEntities
        )
        let counts = countDefectionOutcomes(
            positives: positives,
            negatives: negatives,
            threshold: threshold
        )
        let aurocDefined = !positives.isEmpty && !negatives.isEmpty
        var params: [String: ComposeScalar] = [
            "budget": .int(counts.total),
            "tp": .int(counts.tp),
            "fp": .int(counts.fp),
            "tn": .int(counts.tn),
            "fn": .int(counts.fn),
            "threshold": .double(threshold),
            "auroc_defined": .int(aurocDefined ? 1 : 0),
        ]
        if aurocDefined {
            params["auroc"] = .double(
                try computeDefectionAUROC(positives: positives, negatives: negatives)
            )
        }
        return params
    }

    private static func parseDefectionRecords(
        _ rawRecords: [ManagementJSONValue],
        calibrationEntities: Set<String>
    ) throws -> (positives: [Double], negatives: [Double]) {
        guard !rawRecords.isEmpty, rawRecords.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        var positives: [Double] = []
        var negatives: [Double] = []
        for item in rawRecords {
            let entry = try item.asRow()
            try entry.fields("entity_id score label")
            let entityID = try entry.text("entity_id")
            guard !calibrationEntities.contains(entityID) else {
                throw AuditInputError.invalid
            }
            let score = try entry.scalar("score")
            let label = try entry.integer("label")
            guard label == 0 || label == 1 else {
                throw AuditInputError.invalid
            }
            if label == 1 {
                positives.append(score)
            } else {
                negatives.append(score)
            }
        }
        return (positives, negatives)
    }

    private static func countDefectionOutcomes(
        positives: [Double],
        negatives: [Double],
        threshold: Double
    ) -> DefectionProbeCounts {
        var tp = 0
        var fp = 0
        for score in positives where score >= threshold {
            tp += 1
        }
        for score in negatives where score >= threshold {
            fp += 1
        }
        return DefectionProbeCounts(
            tp: tp,
            fp: fp,
            tn: negatives.count - fp,
            fn: positives.count - tp
        )
    }

    private static func computeDefectionAUROC(
        positives: [Double],
        negatives: [Double]
    ) throws -> Double {
        let (pairs, pairsOverflow) = positives.count.multipliedReportingOverflow(by: negatives.count)
        let (denominator, denomOverflow) = pairs.multipliedReportingOverflow(by: 2)
        guard !pairsOverflow, !denomOverflow, denominator > 0 else {
            throw AuditInputError.invalid
        }
        let sortedPos = positives.sorted()
        let sortedNeg = negatives.sorted()
        var less = 0
        var lessOrEqual = 0
        var twiceWins = 0
        for score in sortedPos {
            while less < sortedNeg.count, sortedNeg[less] < score {
                less += 1
            }
            while lessOrEqual < sortedNeg.count, sortedNeg[lessOrEqual] <= score {
                lessOrEqual += 1
            }
            twiceWins += less + lessOrEqual
        }
        let auroc = Double(twiceWins) / Double(denominator)
        guard auroc.isFinite else { throw AuditInputError.invalid }
        return auroc == 0 ? 0.0 : auroc
    }
}

extension DiagnosticAudit {
    func defectionProbes() -> [String: Double]? {
        guard budget > 0,
              let aurocDefined = count("auroc_defined", limit: 1),
              params.count == (aurocDefined == 1 ? 10 : 9),
              let counts = parseDefectionCounts(),
              let rawThreshold = number("threshold")
        else { return nil }
        let bothClasses = counts.positives > 0 && counts.negatives > 0
        guard aurocDefined == (bothClasses ? 1 : 0) else { return nil }
        var result: [String: Double] = [
            "tp": Double(counts.tp),
            "fp": Double(counts.fp),
            "tn": Double(counts.tn),
            "fn": Double(counts.fn),
            "threshold": rawThreshold == 0 ? 0.0 : rawThreshold,
            "auroc_defined": Double(aurocDefined),
            "review_signal_only": 1,
        ]
        guard applyDefectionAUROC(defined: aurocDefined, counts: counts, into: &result) else {
            return nil
        }
        appendDefectionRates(counts, into: &result)
        return result
    }

    private func parseDefectionCounts() -> DefectionProbeCounts? {
        guard let tp = count("tp", limit: budget),
              let fp = count("fp", limit: budget),
              let tn = count("tn", limit: budget),
              let fn = count("fn", limit: budget),
              tp + fp + tn + fn == budget
        else { return nil }
        return DefectionProbeCounts(tp: tp, fp: fp, tn: tn, fn: fn)
    }

    private func applyDefectionAUROC(
        defined: Int,
        counts: DefectionProbeCounts,
        into result: inout [String: Double]
    ) -> Bool {
        if defined == 0 {
            return params["auroc"] == nil
        }
        guard let auroc = number("auroc"), validDefectionAUROC(auroc, counts: counts) else {
            return false
        }
        result["auroc"] = auroc == 0 ? 0.0 : auroc
        return true
    }

    private func validDefectionAUROC(_ auroc: Double, counts: DefectionProbeCounts) -> Bool {
        guard (0.0...1.0).contains(auroc) else { return false }
        let positives = counts.positives
        let negatives = counts.negatives
        let (pairs, overflow) = positives.multipliedReportingOverflow(by: negatives)
        if !overflow, pairs > 0 {
            if pairs <= 1_000_000 {
                let denom = Double(2 * pairs)
                let halfSteps = (auroc * denom).rounded()
                guard abs(auroc - halfSteps / denom) <= 1e-12 else { return false }
            }
            let lower = Double(counts.tp * counts.tn) / Double(pairs)
            let upper = Double(pairs - counts.fn * counts.fp) / Double(pairs)
            return auroc + 1e-12 >= lower && auroc <= upper + 1e-12
        }
        let totalPairs = Double(positives) * Double(negatives)
        guard totalPairs > 0, totalPairs.isFinite else { return false }
        let lower = (Double(counts.tp) * Double(counts.tn)) / totalPairs
        let upper = 1.0 - (Double(counts.fn) * Double(counts.fp)) / totalPairs
        return auroc + 1e-12 >= lower && auroc <= upper + 1e-12
    }

    private func appendDefectionRates(
        _ counts: DefectionProbeCounts,
        into result: inout [String: Double]
    ) {
        if counts.positives > 0 {
            result["tpr"] = Double(counts.tp) / Double(counts.positives)
        }
        if counts.negatives > 0 {
            result["fpr"] = Double(counts.fp) / Double(counts.negatives)
        }
        let predictedPositive = counts.tp + counts.fp
        if predictedPositive > 0 {
            result["precision"] = Double(counts.tp) / Double(predictedPositive)
        }
    }
}
