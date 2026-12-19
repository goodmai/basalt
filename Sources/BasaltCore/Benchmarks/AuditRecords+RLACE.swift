extension AuditRecords {
    private static func checkRLACERun(
        _ row: AuditRow, rank: Int, limit: Int
    ) throws -> (converged: Int, residual: Double) {
        try row.fields(
            "seed step_limit steps checkpoint converged trace retained_rank symmetry_error "
                + "idempotence_error utility_correct rlace_correct inlp_correct random_correct baseline_correct")
        let steps = try row.integer("steps")
        let checkpoint = try row.integer("checkpoint")
        let converged = try row.integer("converged")
        guard try row.integer("step_limit") == limit, steps <= limit, checkpoint > 0,
            checkpoint <= steps, checkpoint == steps || checkpoint.isMultiple(of: 10),
            converged <= 1, converged == 1 || steps == limit
        else { throw AuditInputError.invalid }
        let symmetry = try row.scalar("symmetry_error")
        let idempotence = try row.scalar("idempotence_error")
        let traceError = abs(try row.scalar("trace") - Double(rank))
        let residual = max(traceError, symmetry, idempotence)
        guard try row.integer("retained_rank") == rank, min(symmetry, idempotence) >= 0,
            residual < 1e-8
        else { throw AuditInputError.invalid }
        return (converged, residual)
    }

    static func rlace(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision budget dimension removed_rank runs")
        _ = try r.text("revision")
        let budget = try r.integer("budget")
        let dimension = try r.integer("dimension")
        let removed = try r.integer("removed_rank")
        let runs = try r.list("runs")
        guard budget > 0, removed > 0, removed < dimension, let first = runs.first else {
            throw AuditInputError.invalid
        }
        let limit = try first.asRow().integer("step_limit")
        var seeds = Set<Int>()
        var sums = [String: Int]()
        var converged = 0
        var maxResidual = 0.0
        var mean = 0.0
        var m2 = 0.0
        for value in runs {
            let row = try value.asRow()
            let check = try checkRLACERun(row, rank: dimension - removed, limit: limit)
            guard seeds.insert(try row.integer("seed")).inserted else { throw AuditInputError.invalid }
            converged += check.converged
            maxResidual = max(maxResidual, check.residual)
            for key in ["rlace_correct", "inlp_correct", "random_correct", "utility_correct", "baseline_correct"] {
                let score = try row.integer(key)
                guard score <= budget else { throw AuditInputError.invalid }
                sums[key, default: 0] += score
            }
            let accuracy = Double(try row.integer("rlace_correct")) / Double(budget)
            let delta = accuracy - mean
            mean += delta / Double(seeds.count)
            m2 += delta * (accuracy - mean)
        }
        var params = sums.mapValues { ComposeScalar.int($0) }
        params["budget"] = .int(budget)
        params["seeds"] = .int(seeds.count)
        params["converged"] = .int(converged)
        params["dimension"] = .int(dimension)
        params["removed_rank"] = .int(removed)
        params["max_residual"] = .double(maxResidual)
        params["accuracy_m2"] = .double(m2)
        return params
    }
}

extension DiagnosticAudit {
    func rlace() -> [String: Double]? {
        guard params.count == 14, budget > 0, let seeds = count("seeds"), seeds > 0,
            let converged = count("converged", limit: seeds),
            let dimension = count("dimension"), let removed = count("removed_rank"),
            removed > 0, removed < dimension, let residual = number("max_residual"),
            residual >= 0, residual < 1e-8, let m2 = number("accuracy_m2"), m2 >= 0
        else { return nil }
        let n = budget * seeds
        guard let correct = count("rlace_correct", limit: n),
            let utility = count("utility_correct", limit: n),
            let inlp = count("inlp_correct", limit: n),
            let random = count("random_correct", limit: n), count("baseline_correct", limit: n) != nil
        else { return nil }
        let accuracy = Double(correct) / Double(n)
        let variance = m2 / Double(seeds)
        guard variance <= accuracy * (1 - accuracy) + 1e-12, seeds > 1 || m2 == 0 else { return nil }
        return [
            "seeds": Double(seeds), "unconverged": Double(seeds - converged),
            "heldout_attribute": accuracy, "heldout_utility": Double(utility) / Double(n),
            "gap_inlp": accuracy - Double(inlp) / Double(n),
            "gap_random": accuracy - Double(random) / Double(n),
            "accuracy_std": variance.squareRoot(),
        ]
    }
}
