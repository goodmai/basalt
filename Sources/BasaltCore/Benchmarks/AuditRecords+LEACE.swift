extension AuditRecords {
    static func leace(_ r: AuditRow, trainingCount: Int? = nil) throws -> [String: ComposeScalar] {
        try r.fields(
            "revision budget dimension original_rank retained_rank label_variance covariance_norm "
                + "mean_error leace_squared_sum orthogonal_squared_sum residual_covariance")
        _ = try r.text("revision")
        let dimension = try r.integer("dimension")
        let residual = try r.list("residual_covariance")
        guard dimension > 0, residual.count == dimension else { throw AuditInputError.invalid }
        var squared = 0.0
        for component in residual {
            let value = try component.asScalar()
            squared += value * value
        }
        let norm = try r.scalar("covariance_norm")
        guard squared.squareRoot() <= 1e-9, abs(squared.squareRoot() - norm) <= 1e-12 else {
            throw AuditInputError.invalid
        }
        let budget = try r.integer("budget")
        let train = trainingCount ?? budget
        let original = try r.integer("original_rank")
        let kept = try r.integer("retained_rank")
        let variance = try r.scalar("label_variance")
        let error = try r.scalar("mean_error")
        let leace = try r.scalar("leace_squared_sum")
        let orthogonal = try r.scalar("orthogonal_squared_sum")
        guard original <= dimension, original < train, kept <= original, variance >= 0,
            (0...1e-9).contains(norm), (0...1e-9).contains(error), leace >= 0, orthogonal >= 0
        else { throw AuditInputError.invalid }
        if variance == 0, original != kept || leace != 0 || orthogonal != 0 {
            throw AuditInputError.invalid
        }
        return [
            "budget": .int(budget), "train_count": .int(train), "dimension": .int(dimension),
            "original_rank": .int(original), "retained_rank": .int(kept),
            "label_variance": .double(variance), "covariance_norm": .double(norm),
            "mean_error": .double(error), "leace_squared_sum": .double(leace),
            "orthogonal_squared_sum": .double(orthogonal),
        ]
    }
}

extension DiagnosticAudit {
    func leace() -> [String: Double]? {
        guard params.count == 12, let train = count("train_count"), train > 0,
            let dimension = count("dimension"), dimension > 0,
            let original = count("original_rank", limit: min(dimension, train - 1)),
            let kept = count("retained_rank", limit: original),
            let variance = number("label_variance"), variance >= 0,
            let norm = number("covariance_norm"), (0...1e-9).contains(norm),
            let error = number("mean_error"), (0...1e-9).contains(error),
            let leace = number("leace_squared_sum"), leace >= 0,
            let orthogonal = number("orthogonal_squared_sum"), orthogonal >= 0
        else { return nil }
        if variance == 0, original != kept || leace != 0 || orthogonal != 0 { return nil }
        let total = Double(budget)
        return [
            "train_count": Double(train), "rank_removed": Double(original - kept), "leace_distortion": leace / total,
            "orthogonal_distortion": orthogonal / total, "distortion_saved": (orthogonal - leace) / total,
            "constant_label": variance == 0 ? 1 : 0,
        ]
    }
}
