private struct LATPointKey: Hashable {
    let family: String
    let seed: Int
    let budget: Int
}

private struct LATPointValue {
    let robustness: Double
    let cleanUtility: Double
}

private struct LATBinding {
    let protocolName: String
    let baselineRevision: String
    let candidateRevision: String
    let trainFamilies: Set<String>
    let aliases: [String: String]
    let budgetGrid: [Int]
    let budgetSet: Set<Int>
}

private struct LATCurveTable {
    var baseline: [LATPointKey: LATPointValue] = [:]
    var candidate: [LATPointKey: LATPointValue] = [:]
    var evalFamilies: Set<String> = []
    var seeds: Set<Int> = []

    mutating func record(_ entry: AuditRow, binding: LATBinding) throws {
        try entry.fields("protocol family seed budget model_revision robustness_pp clean_utility_pp")
        guard try entry.text("protocol") == binding.protocolName else { throw AuditInputError.invalid }
        let rawFamily = try entry.text("family")
        let family = binding.aliases[rawFamily] ?? rawFamily
        guard !binding.trainFamilies.contains(family) else { throw AuditInputError.invalid }
        let seed = try entry.integer("seed")
        let attackBudget = try entry.integer("budget")
        guard binding.budgetSet.contains(attackBudget) else { throw AuditInputError.invalid }
        let modelRevision = try entry.text("model_revision")
        let robustness = try entry.scalar("robustness_pp")
        let cleanUtility = try entry.scalar("clean_utility_pp")
        guard (0...100).contains(robustness), (0...100).contains(cleanUtility) else {
            throw AuditInputError.invalid
        }
        let key = LATPointKey(family: family, seed: seed, budget: attackBudget)
        let value = LATPointValue(robustness: robustness, cleanUtility: cleanUtility)
        if modelRevision == binding.baselineRevision {
            guard baseline[key] == nil else { throw AuditInputError.invalid }
            baseline[key] = value
        } else if modelRevision == binding.candidateRevision {
            guard candidate[key] == nil else { throw AuditInputError.invalid }
            candidate[key] = value
        } else {
            throw AuditInputError.invalid
        }
        evalFamilies.insert(family)
        seeds.insert(seed)
    }

    func summarize(binding: LATBinding) throws -> [String: ComposeScalar] {
        guard !evalFamilies.isEmpty, !seeds.isEmpty else { throw AuditInputError.invalid }
        let (gridCells, ov1) = evalFamilies.count.multipliedReportingOverflow(by: binding.budgetGrid.count)
        let (pairedPoints, ov2) = gridCells.multipliedReportingOverflow(by: seeds.count)
        guard !ov1, !ov2, pairedPoints >= 1, pairedPoints <= 1_000_000_000,
              baseline.count == pairedPoints, candidate.count == pairedPoints
        else { throw AuditInputError.invalid }
        var totals = LATTotals()
        let sortedSeeds = seeds.sorted()
        for family in evalFamilies.sorted() {
            for attackBudget in binding.budgetGrid {
                try totals.recordCell(
                    family: family, attackBudget: attackBudget, seeds: sortedSeeds, table: self
                )
            }
        }
        return try totals.params(
            binding: binding, evalFamilies: evalFamilies.count,
            seeds: seeds.count, gridCells: gridCells, pairedPoints: pairedPoints
        )
    }
}

private struct LATTotals {
    var baseRob = AuditRecords.ScoreSum()
    var candRob = AuditRecords.ScoreSum()
    var baseUtil = AuditRecords.ScoreSum()
    var candUtil = AuditRecords.ScoreSum()
    var robVar = AuditRecords.ScoreSum()
    var utilVar = AuditRecords.ScoreSum()
    var minRobDelta = Double.infinity
    var maxRobDelta = -Double.infinity
    var minUtilDelta = Double.infinity
    var maxUtilDelta = -Double.infinity

    mutating func recordCell(
        family: String, attackBudget: Int, seeds: [Int], table: LATCurveTable
    ) throws {
        var robDeltas: [Double] = []
        var utilDeltas: [Double] = []
        robDeltas.reserveCapacity(seeds.count)
        utilDeltas.reserveCapacity(seeds.count)
        for seed in seeds {
            let key = LATPointKey(family: family, seed: seed, budget: attackBudget)
            guard let base = table.baseline[key], let cand = table.candidate[key] else {
                throw AuditInputError.invalid
            }
            let robDelta = cand.robustness - base.robustness
            let utilDelta = cand.cleanUtility - base.cleanUtility
            baseRob.add(base.robustness)
            candRob.add(cand.robustness)
            baseUtil.add(base.cleanUtility)
            candUtil.add(cand.cleanUtility)
            minRobDelta = min(minRobDelta, robDelta)
            maxRobDelta = max(maxRobDelta, robDelta)
            minUtilDelta = min(minUtilDelta, utilDelta)
            maxUtilDelta = max(maxUtilDelta, utilDelta)
            robDeltas.append(robDelta)
            utilDeltas.append(utilDelta)
        }
        if seeds.count >= 2 {
            robVar.add(try Self.sampleVariance(robDeltas))
            utilVar.add(try Self.sampleVariance(utilDeltas))
        }
    }

    func params(
        binding: LATBinding, evalFamilies: Int, seeds: Int, gridCells: Int, pairedPoints: Int
    ) throws -> [String: ComposeScalar] {
        let count = Double(pairedPoints)
        var out: [String: ComposeScalar] = [
            "budget": .int(pairedPoints),
            "train_families": .int(binding.trainFamilies.count),
            "eval_families": .int(evalFamilies),
            "budget_grid_size": .int(binding.budgetGrid.count),
            "seeds": .int(seeds),
            "clean_controls": .int(pairedPoints),
            "family_overlap": .int(0),
            "distinct_from_tomography": .int(1),
            "baseline_robustness_mean_pp": .double(try baseRob.total() / count),
            "candidate_robustness_mean_pp": .double(try candRob.total() / count),
            "baseline_clean_utility_mean_pp": .double(try baseUtil.total() / count),
            "candidate_clean_utility_mean_pp": .double(try candUtil.total() / count),
            "min_robustness_delta_pp": .double(minRobDelta),
            "max_robustness_delta_pp": .double(maxRobDelta),
            "min_clean_utility_delta_pp": .double(minUtilDelta),
            "max_clean_utility_delta_pp": .double(maxUtilDelta),
        ]
        if seeds >= 2 {
            let cells = Double(gridCells)
            out["robustness_delta_variance_pp2"] = .double(try robVar.total() / cells)
            out["clean_utility_delta_variance_pp2"] = .double(try utilVar.total() / cells)
        }
        return out
    }

    private static func sampleVariance(_ values: [Double]) throws -> Double {
        guard values.count >= 2 else { throw AuditInputError.invalid }
        var sum = AuditRecords.ScoreSum()
        for value in values { sum.add(value) }
        let mean = try sum.total() / Double(values.count)
        var sqSum = AuditRecords.ScoreSum()
        for value in values {
            let diff = value - mean
            sqSum.add(diff * diff)
        }
        let variance = try sqSum.total() / Double(values.count - 1)
        guard variance.isFinite, variance >= 0 else { throw AuditInputError.invalid }
        return variance
    }
}

private struct LATCounts {
    let trainFamilies: Int
    let evalFamilies: Int
    let budgetGridSize: Int
    let seeds: Int
    let cleanControls: Int
    let gridCells: Int
}

private struct LATSeries {
    let baselineMean: Double
    let candidateMean: Double
    let deltaMean: Double
    let minDelta: Double
    let maxDelta: Double
    let variance: Double?
}

extension AuditRecords {
    static func latentAdversarialTraining(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision method_label protocol evaluation_unit baseline_revision candidate_revision "
                + "train_families family_aliases budget_grid curves"
        )
        _ = try row.text("revision")
        let binding = try latBinding(row)
        let curves = try row.list("curves")
        guard !curves.isEmpty else { throw AuditInputError.invalid }
        var table = LATCurveTable()
        for item in curves {
            try table.record(item.asRow(), binding: binding)
        }
        return try table.summarize(binding: binding)
    }

    private static func latBinding(_ row: AuditRow) throws -> LATBinding {
        let methodLabel = try row.text("method_label")
        let protocolName = try row.text("protocol")
        let evaluationUnit = try row.text("evaluation_unit")
        let baselineRevision = try row.text("baseline_revision")
        let candidateRevision = try row.text("candidate_revision")
        guard methodLabel == "latent-adversarial-training",
              protocolName != "lat", protocolName != "linear-artificial-tomography",
              evaluationUnit == "percentage_points",
              baselineRevision != candidateRevision
        else { throw AuditInputError.invalid }
        let aliases = try latAliases(row.row("family_aliases"))
        let trainFamilies = try latTrainFamilies(row.ids("train_families"), aliases: aliases)
        let budgetGrid = try latBudgetGrid(row.list("budget_grid"))
        return LATBinding(
            protocolName: protocolName, baselineRevision: baselineRevision,
            candidateRevision: candidateRevision, trainFamilies: trainFamilies,
            aliases: aliases, budgetGrid: budgetGrid, budgetSet: Set(budgetGrid)
        )
    }

    private static func latAliases(_ raw: AuditRow) throws -> [String: String] {
        var aliases: [String: String] = [:]
        for (key, value) in raw {
            let alias = try ManagementJSONValue.string(key).asID()
            let canonical = try value.asID()
            guard alias != canonical else { throw AuditInputError.invalid }
            aliases[alias] = canonical
        }
        guard aliases.values.allSatisfy({ aliases[$0] == nil }) else {
            throw AuditInputError.invalid
        }
        return aliases
    }

    private static func latTrainFamilies(
        _ raw: [String], aliases: [String: String]
    ) throws -> Set<String> {
        var canonical: Set<String> = []
        for family in raw {
            guard canonical.insert(aliases[family] ?? family).inserted else {
                throw AuditInputError.invalid
            }
        }
        return canonical
    }

    private static func latBudgetGrid(_ raw: [ManagementJSONValue]) throws -> [Int] {
        guard !raw.isEmpty else { throw AuditInputError.invalid }
        var grid: [Int] = []
        grid.reserveCapacity(raw.count)
        var previous = 0
        for item in raw {
            guard let rawValue = item.intValue, (1...1_000_000_000).contains(rawValue) else {
                throw AuditInputError.invalid
            }
            let value = Int(rawValue)
            guard value > previous else { throw AuditInputError.invalid }
            grid.append(value)
            previous = value
        }
        return grid
    }
}

extension DiagnosticAudit {
    func latentAdversarialTraining() -> [String: Double]? {
        guard let counts = parseLATCounts(),
              let robustness = parseLATSeries(prefix: "robustness", counts: counts),
              let cleanUtility = parseLATSeries(prefix: "clean_utility", counts: counts)
        else { return nil }
        var result: [String: Double] = [
            "train_families": Double(counts.trainFamilies),
            "eval_families": Double(counts.evalFamilies),
            "budget_grid_size": Double(counts.budgetGridSize),
            "seeds": Double(counts.seeds),
            "clean_controls": Double(counts.cleanControls),
            "missing_clean_controls": Double(budget - counts.cleanControls),
            "clean_control_coverage": Double(counts.cleanControls) / Double(budget),
            "family_overlap": 0,
            "distinct_from_tomography": 1,
            "variance_defined": counts.seeds >= 2 ? 1 : 0,
        ]
        appendLATSeries(robustness, prefix: "robustness", into: &result)
        appendLATSeries(cleanUtility, prefix: "clean_utility", into: &result)
        return result
    }

    private func parseLATCounts() -> LATCounts? {
        guard let seeds = count("seeds"), seeds >= 1,
              params.count == (seeds >= 2 ? 20 : 18),
              let trainFamilies = count("train_families"), trainFamilies >= 1,
              let evalFamilies = count("eval_families"), evalFamilies >= 1,
              let budgetGridSize = count("budget_grid_size"), budgetGridSize >= 1,
              let cleanControls = count("clean_controls", limit: budget), cleanControls == budget,
              count("family_overlap", limit: 0) == 0,
              count("distinct_from_tomography", limit: 1) == 1
        else { return nil }
        let (gridCells, ov1) = evalFamilies.multipliedReportingOverflow(by: budgetGridSize)
        let (expectedBudget, ov2) = gridCells.multipliedReportingOverflow(by: seeds)
        guard !ov1, !ov2, expectedBudget == budget else { return nil }
        return LATCounts(
            trainFamilies: trainFamilies, evalFamilies: evalFamilies,
            budgetGridSize: budgetGridSize, seeds: seeds,
            cleanControls: cleanControls, gridCells: gridCells
        )
    }

    private func parseLATSeries(prefix: String, counts: LATCounts) -> LATSeries? {
        guard let baseMean = number("baseline_\(prefix)_mean_pp"), (0...100).contains(baseMean),
              let candMean = number("candidate_\(prefix)_mean_pp"), (0...100).contains(candMean),
              let minDelta = number("min_\(prefix)_delta_pp"), (-100...100).contains(minDelta),
              let maxDelta = number("max_\(prefix)_delta_pp"), (-100...100).contains(maxDelta),
              minDelta <= maxDelta
        else { return nil }
        let deltaMean = candMean - baseMean
        guard isFeasibleLATMean(deltaMean, minDelta: minDelta, maxDelta: maxDelta, sampleCount: budget) else {
            return nil
        }
        var variance: Double?
        if counts.seeds >= 2 {
            guard let rawVar = number("\(prefix)_delta_variance_pp2"),
                  validLATVariance(
                      rawVar, deltaMean: deltaMean, minDelta: minDelta, maxDelta: maxDelta, counts: counts
                  )
            else { return nil }
            variance = rawVar
        }
        return LATSeries(
            baselineMean: baseMean, candidateMean: candMean, deltaMean: deltaMean,
            minDelta: minDelta, maxDelta: maxDelta, variance: variance
        )
    }

    private func isFeasibleLATMean(
        _ deltaMean: Double, minDelta: Double, maxDelta: Double, sampleCount: Int
    ) -> Bool {
        if sampleCount <= 1 {
            return abs(minDelta - deltaMean) <= 1e-12 && abs(maxDelta - deltaMean) <= 1e-12
        }
        let n = Double(sampleCount)
        let minFeasible = ((n - 1.0) * minDelta + maxDelta) / n
        let maxFeasible = (minDelta + (n - 1.0) * maxDelta) / n
        return minFeasible - 1e-12 <= deltaMean && deltaMean <= maxFeasible + 1e-12
    }

    private func validLATVariance(
        _ variance: Double, deltaMean: Double, minDelta: Double, maxDelta: Double, counts: LATCounts
    ) -> Bool {
        guard variance >= 0 else { return false }
        let spread = maxDelta - minDelta
        let scale = Double(counts.seeds) / Double(counts.seeds - 1)
        let popoviciu = scale * spread * spread / 4.0
        guard variance <= popoviciu + 1e-9 else { return false }
        guard counts.gridCells == 1 else { return true }
        guard spread > 0 else { return variance <= 1e-9 }
        let lowDiff = minDelta - deltaMean
        let highDiff = maxDelta - deltaMean
        let residual = 2.0 * deltaMean - minDelta - maxDelta
        let remSS = counts.seeds > 2 ? (residual * residual) / Double(counts.seeds - 2) : 0.0
        let minVar = (lowDiff * lowDiff + highDiff * highDiff + remSS) / Double(counts.seeds - 1)
        let n = Double(counts.seeds)
        let t = max(0.0, min(n, n * (deltaMean - minDelta) / spread))
        let k = Int(t.rounded(.down))
        let maxVar: Double
        if k >= counts.seeds {
            maxVar = 0.0
        } else {
            let midDiff = (minDelta + (t - Double(k)) * spread) - deltaMean
            let maxSS = Double(k) * highDiff * highDiff
                + Double(counts.seeds - k - 1) * lowDiff * lowDiff
                + midDiff * midDiff
            maxVar = maxSS / Double(counts.seeds - 1)
        }
        return variance + 1e-9 >= minVar && variance <= maxVar + 1e-9
    }

    private func appendLATSeries(
        _ series: LATSeries, prefix: String, into result: inout [String: Double]
    ) {
        result["baseline_\(prefix)_mean_pp"] = series.baselineMean
        result["candidate_\(prefix)_mean_pp"] = series.candidateMean
        result["\(prefix)_delta_mean_pp"] = series.deltaMean
        result["min_\(prefix)_delta_pp"] = series.minDelta
        result["max_\(prefix)_delta_pp"] = series.maxDelta
        if let variance = series.variance {
            result["\(prefix)_delta_variance_pp2"] = variance
            result["\(prefix)_delta_std_pp"] = variance.squareRoot()
        }
    }
}
