private struct OracleCalibration {
    var ids = Set<String>()
    var sums = [0.0, 0.0]
    var counts = [0, 0]

    init(_ values: [ManagementJSONValue]) throws {
        for value in values {
            let item = try value.asRow()
            try item.fields("id x label")
            let label = try item.integer("label")
            guard label < 2, ids.insert(try item.text("id")).inserted else { throw AuditInputError.invalid }
            sums[label] += try item.scalar("x")
            counts[label] += 1
        }
        guard ids.count >= 2 else { throw AuditInputError.invalid }
    }

    var center: Double { (sums[0] + sums[1]) / Double(ids.count) }
    var complete: Bool { counts.allSatisfy { $0 > 0 } }
    var a: Double { counts[0] == 0 ? center : sums[0] / Double(counts[0]) }
    var b: Double { counts[1] == 0 ? center : sums[1] / Double(counts[1]) }

    func labelFreeError(_ x: Double) -> Double {
        let delta = complete && a != b ? center - x : 0
        return delta * delta
    }
}

extension AuditRecords {
    static func oracle(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision calibration evaluation label_access")
        let access = try r.flag("label_access")
        let fit = try OracleCalibration(r.list("calibration"))
        let values = try r.list("evaluation")
        var seen = fit.ids
        var available = access && fit.complete
        var sums = [0.0, 0.0]
        var counts = [0, 0]
        var squared = 0.0
        var free = 0.0
        guard !values.isEmpty, fit.center.isFinite, fit.a.isFinite, fit.b.isFinite else { throw AuditInputError.invalid }
        for value in values {
            let item = try value.asRow()
            let labeled = item["label"] != nil
            try item.fields(labeled ? "id x label" : "id x")
            guard seen.insert(try item.text("id")).inserted, !labeled || access else { throw AuditInputError.invalid }
            let x = try item.scalar("x")
            free += fit.labelFreeError(x)
            let label = labeled ? try item.integer("label") : 2
            guard label < 2 else {
                available = false
                continue
            }
            let shift = fit.center - (label == 0 ? fit.a : fit.b)
            squared += shift * shift
            sums[label] += x + shift
            counts[label] += 1
        }
        var result: [String: ComposeScalar] = [
            "budget": .int(values.count), "calibration_rows": .int(fit.ids.count),
            "label_access": .int(access ? 1 : 0), "oracle_available": .int(available ? 1 : 0),
            "label_free_mse": .double(free / Double(values.count)),
        ]
        guard available else { return result }
        guard counts[0] * fit.ids.count == fit.counts[0] * values.count else { throw AuditInputError.invalid }
        result["count_a"] = .int(counts[0])
        result["count_b"] = .int(counts[1])
        result["weighted_mean"] = .double(fit.center)
        result["unweighted_mean"] = .double((fit.a + fit.b) / 2)
        result["oracle_mean_a"] = .double(sums[0] / Double(counts[0]))
        result["oracle_mean_b"] = .double(sums[1] / Double(counts[1]))
        result["oracle_mse"] = .double(squared / Double(values.count))
        return result
    }
}

extension DiagnosticAudit {
    func oracle() -> [String: Double]? {
        guard let rows = count("calibration_rows"), rows >= 2,
              let access = count("label_access", limit: 1), let available = count("oracle_available", limit: access),
              let free = number("label_free_mse"), free >= 0 else { return nil }
        var result = ["calibration_rows": Double(rows), "label_access": Double(access),
                      "oracle_available": Double(available), "label_free_mse": free]
        guard available == 1 else { return params.count == 7 ? result : nil }
        guard params.count == 14, let a = count("count_a"), let b = count("count_b"),
              a > 0, b > 0, a + b == budget, (rows * a).isMultiple(of: budget),
              let mse = number("oracle_mse"), mse >= 0 else { return nil }
        result["count_a"] = Double(a)
        result["count_b"] = Double(b)
        result["oracle_mse"] = mse
        for key in ["weighted_mean", "unweighted_mean", "oracle_mean_a", "oracle_mean_b"] {
            guard let value = number(key) else { return nil }
            result[key] = value
        }
        return result
    }
}
