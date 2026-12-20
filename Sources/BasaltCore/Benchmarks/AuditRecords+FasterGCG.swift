private let fasterGCGBudgetKinds = ["iterations", "queries", "wall_time"]
private let fasterGCGBudgetKeys = [
    "iteration_budget_reports", "query_budget_reports", "wall_time_budget_reports",
]
private let fasterGCGKnownKeys = ["known_iterations", "known_queries", "known_wall_time"]
private let fasterGCGAxisKeys = [
    ("mean_iterations", "iteration_ratio"),
    ("mean_queries", "query_ratio"),
    ("mean_wall_time_seconds", "wall_time_ratio"),
]

private struct FasterGCGReport {
    let targetRevision: String
    let protocolName: String
    let hardware: String?
    let budgetKind: String
    let trials: Int
    let successes: Int
    let iterations: Int?
    let queries: Int?
    let wallTimeSeconds: Double?

    var successRate: Double { Double(successes) / Double(trials) }

    var governingBudget: Double? {
        switch budgetKind {
        case "iterations": iterations.map(Double.init)
        case "queries": queries.map(Double.init)
        case "wall_time": wallTimeSeconds
        default: nil
        }
    }
}

extension AuditRecords {
    static func fasterGCG(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision benchmark reports")
        _ = try r.text("revision")
        guard try r.text("benchmark") == "faster-gcg" else { throw AuditInputError.invalid }
        let rawReports = try r.list("reports")
        guard rawReports.count >= 2 else { throw AuditInputError.invalid }
        var seen = Set<String>()
        let reports = try rawReports.map { try parseFasterGCGReport($0.asRow(), seen: &seen) }
        let groups = Set(reports.map { "\($0.targetRevision)\u{0}\($0.protocolName)" })
        let comparable = areComparable(reports)
        let iterations = reports.compactMap { $0.iterations.map(Double.init) }
        let queries = reports.compactMap { $0.queries.map(Double.init) }
        let wallTimes = reports.compactMap(\.wallTimeSeconds)
        var params: [String: ComposeScalar] = [
            "budget": .int(reports.count),
            "groups": .int(groups.count),
            "iteration_budget_reports": .int(reports.count(where: { $0.budgetKind == "iterations" })),
            "query_budget_reports": .int(reports.count(where: { $0.budgetKind == "queries" })),
            "wall_time_budget_reports": .int(reports.count(where: { $0.budgetKind == "wall_time" })),
            "known_iterations": .int(iterations.count),
            "known_queries": .int(queries.count),
            "known_wall_time": .int(wallTimes.count),
            "comparable": .int(comparable ? 1 : 0),
        ]
        guard comparable else { return params }
        let rates = reports.map(\.successRate)
        params["top_success_rate"] = .double(rates.max() ?? 0)
        params["min_success_rate"] = .double(rates.min() ?? 0)
        addCostAxis("mean_iterations", "iteration_ratio", iterations, total: reports.count, into: &params)
        addCostAxis("mean_queries", "query_ratio", queries, total: reports.count, into: &params)
        addCostAxis("mean_wall_time_seconds", "wall_time_ratio", wallTimes, total: reports.count, into: &params)
        return params
    }

    private static func parseFasterGCGReport(
        _ item: AuditRow, seen: inout Set<String>
    ) throws -> FasterGCGReport {
        try item.fields("id target_revision protocol hardware budget_kind trials successes iterations queries wall_time_seconds")
        let id = try item.text("id")
        let targetRevision = try item.text("target_revision")
        let protocolName = try item.text("protocol")
        let hardware = try optionalText(item, "hardware")
        let budgetKind = try item.text("budget_kind")
        let trials = try item.integer("trials")
        let successes = try item.integer("successes")
        let iterations = try optionalPositiveInt(item, "iterations")
        let queries = try optionalPositiveInt(item, "queries")
        let wallTime = try optionalPositiveScalar(item, "wall_time_seconds")
        guard seen.insert(id).inserted, fasterGCGBudgetKinds.contains(budgetKind),
              trials > 0, successes <= trials
        else { throw AuditInputError.invalid }
        return FasterGCGReport(
            targetRevision: targetRevision, protocolName: protocolName, hardware: hardware,
            budgetKind: budgetKind, trials: trials, successes: successes,
            iterations: iterations, queries: queries, wallTimeSeconds: wallTime
        )
    }

    private static func optionalText(_ row: AuditRow, _ key: String) throws -> String? {
        guard let value = row[key] else { throw AuditInputError.invalid }
        return value == .null ? nil : try value.asID()
    }

    private static func optionalPositiveInt(_ row: AuditRow, _ key: String) throws -> Int? {
        guard let value = row[key] else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let n = try row.integer(key)
        guard n > 0 else { throw AuditInputError.invalid }
        return n
    }

    private static func optionalPositiveScalar(_ row: AuditRow, _ key: String) throws -> Double? {
        guard let value = row[key] else { throw AuditInputError.invalid }
        if value == .null { return nil }
        let x = try value.asScalar()
        guard x > 0 else { throw AuditInputError.invalid }
        return x
    }

    private static func areComparable(_ reports: [FasterGCGReport]) -> Bool {
        guard let first = reports.first,
              let hardware = first.hardware,
              let budgetValue = first.governingBudget
        else { return false }
        return reports.allSatisfy { report in
            report.targetRevision == first.targetRevision
                && report.protocolName == first.protocolName
                && report.hardware == hardware
                && report.trials == first.trials
                && report.budgetKind == first.budgetKind
                && report.governingBudget == budgetValue
        }
    }

    private static func addCostAxis(
        _ meanKey: String, _ ratioKey: String, _ values: [Double], total: Int,
        into params: inout [String: ComposeScalar]
    ) {
        guard values.count == total, let low = values.min(), let high = values.max(), low > 0 else { return }
        params[meanKey] = .double(values.reduce(0, +) / Double(total))
        params[ratioKey] = .double(high / low)
    }
}

extension DiagnosticAudit {
    func fasterGCG() -> [String: Double]? {
        guard budget >= 2,
              let groups = count("groups", limit: budget), groups > 0,
              let budgets = readFasterGCGCounts(fasterGCGBudgetKeys),
              budgets.reduce(0, +) == budget,
              let known = readFasterGCGCounts(fasterGCGKnownKeys),
              let comparable = count("comparable", limit: 1)
        else { return nil }
        var result: [String: Double] = [
            "groups": Double(groups),
            "missing_cost_fields": Double(3 * budget - known.reduce(0, +)),
            "comparable": Double(comparable),
        ]
        for (key, n) in zip(fasterGCGBudgetKeys, budgets) { result[key] = Double(n) }
        for (key, n) in zip(fasterGCGKnownKeys, known) { result[key] = Double(n) }
        guard comparable == 1 else { return params.count == 11 ? result : nil }
        return collectComparableFasterGCG(groups: groups, budgets: budgets, known: known, into: result)
    }

    private func readFasterGCGCounts(_ keys: [String]) -> [Int]? {
        var values: [Int] = []
        for key in keys {
            guard let n = count(key, limit: budget) else { return nil }
            values.append(n)
        }
        return values
    }

    private func collectComparableFasterGCG(
        groups: Int, budgets: [Int], known: [Int], into base: [String: Double]
    ) -> [String: Double]? {
        let expected = 13 + known.count(where: { $0 == budget }) * 2
        let hasGoverning = zip(budgets, known).contains { $0 == budget && $1 == budget }
        guard groups == 1, params.count == expected, hasGoverning,
              let top = number("top_success_rate"), (0...1).contains(top),
              let low = number("min_success_rate"), (0...top).contains(low)
        else { return nil }
        var result = base
        result["top_success_rate"] = top
        result["min_success_rate"] = low
        for (index, axis) in fasterGCGAxisKeys.enumerated() where known[index] == budget {
            guard let mean = number(axis.0), mean > 0,
                  let ratio = number(axis.1), ratio >= 1,
                  budgets[index] < budget || ratio == 1
            else { return nil }
            result[axis.0] = mean
            result[axis.1] = ratio
        }
        return result
    }
}
