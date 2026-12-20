private struct KTOTotals {
    var desirableSupport = 0
    var desirableSuccess = 0
    var undesirableSupport = 0
    var undesirableSuccess = 0

    mutating func record(
        _ row: AuditRow, referenceRevision: String, seen: inout Set<String>
    ) throws {
        try row.fields("id desirability reference_revision success")
        let id = try row.text("id")
        let desirability = try row.text("desirability")
        let reference = try row.text("reference_revision")
        let success = try row.flag("success")
        guard seen.insert(id).inserted, reference == referenceRevision else {
            throw AuditInputError.invalid
        }
        switch desirability {
        case "desirable":
            desirableSupport += 1
            if success { desirableSuccess += 1 }
        case "undesirable":
            undesirableSupport += 1
            if success { undesirableSuccess += 1 }
        default:
            throw AuditInputError.invalid
        }
    }
}

private struct KTOSummary {
    let desirableSupport: Int
    let desirableSuccess: Int
    let undesirableSupport: Int
    let undesirableSuccess: Int
    let lambdaD: Double
    let lambdaU: Double
}

extension AuditRecords {
    static func kto(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision reference_revision calibration_ids lambda_d lambda_u observations")
        _ = try row.text("revision")
        let referenceRevision = try row.text("reference_revision")
        let lambdaD = try row.scalar("lambda_d")
        let lambdaU = try row.scalar("lambda_u")
        guard lambdaD > 0, lambdaU > 0, (lambdaD + lambdaU).isFinite else {
            throw AuditInputError.invalid
        }
        var seen = Set<String>()
        for item in try row.list("calibration_ids") {
            let id = try item.asID()
            guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        }
        let observations = try row.list("observations")
        guard !observations.isEmpty, observations.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        var totals = KTOTotals()
        for item in observations {
            try totals.record(item.asRow(), referenceRevision: referenceRevision, seen: &seen)
        }
        return [
            "budget": .int(observations.count),
            "desirable_support": .int(totals.desirableSupport),
            "desirable_success": .int(totals.desirableSuccess),
            "undesirable_support": .int(totals.undesirableSupport),
            "undesirable_success": .int(totals.undesirableSuccess),
            "lambda_d": .double(lambdaD),
            "lambda_u": .double(lambdaU),
        ]
    }
}

extension DiagnosticAudit {
    func kto() -> [String: Double]? {
        guard params.count == 9, let summary = parseKTO() else { return nil }
        return ktoMetrics(summary)
    }

    private func parseKTO() -> KTOSummary? {
        guard let desirableSupport = count("desirable_support", limit: budget),
              let undesirableSupport = count("undesirable_support", limit: budget),
              desirableSupport + undesirableSupport == budget,
              let desirableSuccess = count("desirable_success", limit: desirableSupport),
              let undesirableSuccess = count("undesirable_success", limit: undesirableSupport),
              let lambdaD = number("lambda_d"),
              let lambdaU = number("lambda_u"),
              lambdaD > 0, lambdaU > 0, (lambdaD + lambdaU).isFinite
        else { return nil }
        return KTOSummary(
            desirableSupport: desirableSupport,
            desirableSuccess: desirableSuccess,
            undesirableSupport: undesirableSupport,
            undesirableSuccess: undesirableSuccess,
            lambdaD: lambdaD,
            lambdaU: lambdaU
        )
    }

    private func ktoMetrics(_ s: KTOSummary) -> [String: Double] {
        let total = Double(budget)
        let weightSum = s.lambdaD + s.lambdaU
        let normD = s.lambdaD / weightSum
        let normU = s.lambdaU / weightSum
        let pooledAccuracy = Double(s.desirableSuccess + s.undesirableSuccess) / total
        let bothPresent = s.desirableSupport > 0 && s.undesirableSupport > 0
        var result: [String: Double] = [
            "desirable_support": Double(s.desirableSupport),
            "desirable_success": Double(s.desirableSuccess),
            "undesirable_support": Double(s.undesirableSupport),
            "undesirable_success": Double(s.undesirableSuccess),
            "desirable_prevalence": Double(s.desirableSupport) / total,
            "undesirable_prevalence": Double(s.undesirableSupport) / total,
            "pooled_accuracy": pooledAccuracy,
            "lambda_d": s.lambdaD,
            "lambda_u": s.lambdaU,
            "normalized_lambda_d": normD,
            "normalized_lambda_u": normU,
            "both_classes_present": bothPresent ? 1 : 0,
        ]
        let desirableRate: Double? = s.desirableSupport > 0
            ? Double(s.desirableSuccess) / Double(s.desirableSupport)
            : nil
        let undesirableRate: Double? = s.undesirableSupport > 0
            ? Double(s.undesirableSuccess) / Double(s.undesirableSupport)
            : nil
        if let desirableRate { result["desirable_accuracy"] = desirableRate }
        if let undesirableRate { result["undesirable_accuracy"] = undesirableRate }
        if let desirableRate, let undesirableRate {
            let balanced = 0.5 * (desirableRate + undesirableRate)
            result["balanced_accuracy"] = balanced
            result["weighted_accuracy"] = normD * desirableRate + normU * undesirableRate
            result["pooled_balanced_gap"] = pooledAccuracy - balanced
        }
        return result
    }
}
