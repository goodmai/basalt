private struct ClampingBounds {
    let lower: Double
    let upper: Double
    let reviewThreshold: Double

    init?(lower: Double, upper: Double, reviewThreshold: Double) {
        guard lower.isFinite, upper.isFinite, reviewThreshold.isFinite,
              lower < upper, (upper - lower).isFinite,
              reviewThreshold > 0, reviewThreshold <= 1
        else { return nil }
        self.lower = lower
        self.upper = upper
        self.reviewThreshold = reviewThreshold
    }

    var span: Double { upper - lower }

    func isFeasibleClampedMean(
        _ mean: Double, finiteCount: Int, atLower: Int, atUpper: Int
    ) -> Bool {
        guard finiteCount > 0, mean.isFinite else { return false }
        let total = Double(finiteCount)
        let fracLower = Double(atLower) / total
        let fracUpper = Double(atUpper) / total
        let minMean = (1.0 - fracUpper) * lower + fracUpper * upper
        let maxMean = fracLower * lower + (1.0 - fracLower) * upper
        guard minMean.isFinite, maxMean.isFinite else { return false }
        let tol = max(1e-9, 1e-12 * max(abs(minMean), abs(maxMean)))
        return mean >= minMean - tol && mean <= maxMean + tol
    }
}

private struct ClampingPhase {
    let finiteCount: Int
    let nonfiniteCount: Int
    let atLowerBound: Int
    let atUpperBound: Int
    let mean: Double?
    let utilityTotal: Int
    let utilityCorrect: Int

    var saturationCount: Int { atLowerBound + atUpperBound }

    var saturationRatio: Double? {
        finiteCount > 0 ? Double(saturationCount) / Double(finiteCount) : nil
    }

    init(_ row: AuditRow, cohortID: String, clampedBounds: ClampingBounds?) throws {
        try row.fields(
            "cohort_id finite_count nonfinite_count at_lower_bound at_upper_bound "
                + "mean utility_total utility_correct"
        )
        guard try row.text("cohort_id") == cohortID else { throw AuditInputError.invalid }
        finiteCount = try row.integer("finite_count")
        nonfiniteCount = try row.integer("nonfinite_count")
        atLowerBound = try row.integer("at_lower_bound")
        atUpperBound = try row.integer("at_upper_bound")
        utilityTotal = try row.integer("utility_total")
        utilityCorrect = try row.integer("utility_correct")
        guard utilityTotal > 0, utilityCorrect <= utilityTotal,
              atLowerBound <= finiteCount, atUpperBound <= finiteCount - atLowerBound
        else { throw AuditInputError.invalid }
        if finiteCount == 0 {
            guard row["mean"] == .null else { throw AuditInputError.invalid }
            mean = nil
        } else {
            let parsed = try row.scalar("mean")
            guard Self.acceptsMean(
                parsed, finiteCount: finiteCount, atLower: atLowerBound,
                atUpper: atUpperBound, clampedBounds: clampedBounds
            ) else { throw AuditInputError.invalid }
            mean = parsed
        }
    }

    init?(
        prefix: String,
        audit: DiagnosticAudit,
        utilityTotal: Int,
        clampedBounds: ClampingBounds?
    ) {
        guard let finiteCount = audit.count("\(prefix)_finite_count"),
              let nonfiniteCount = audit.count("\(prefix)_nonfinite_count"),
              let atLowerBound = audit.count("\(prefix)_at_lower_bound", limit: finiteCount),
              let atUpperBound = audit.count("\(prefix)_at_upper_bound", limit: finiteCount - atLowerBound),
              let utilityCorrect = audit.count("\(prefix)_utility_correct", limit: utilityTotal)
        else { return nil }
        self.finiteCount = finiteCount
        self.nonfiniteCount = nonfiniteCount
        self.atLowerBound = atLowerBound
        self.atUpperBound = atUpperBound
        self.utilityTotal = utilityTotal
        self.utilityCorrect = utilityCorrect
        if finiteCount == 0 {
            guard audit.params["\(prefix)_mean"] == nil else { return nil }
            self.mean = nil
        } else {
            guard let parsed = audit.number("\(prefix)_mean"),
                  Self.acceptsMean(
                      parsed, finiteCount: finiteCount, atLower: atLowerBound,
                      atUpper: atUpperBound, clampedBounds: clampedBounds
                  )
            else { return nil }
            self.mean = parsed
        }
    }

    private static func acceptsMean(
        _ value: Double, finiteCount: Int, atLower: Int, atUpper: Int, clampedBounds: ClampingBounds?
    ) -> Bool {
        guard let bounds = clampedBounds else { return value.isFinite }
        return bounds.isFeasibleClampedMean(
            value, finiteCount: finiteCount, atLower: atLower, atUpper: atUpper
        )
    }
}

extension AuditRecords {
    static func activationClamping(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule measurement_definition cohort_id "
                + "lower_bound upper_bound saturation_review_threshold pre post"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        _ = try row.text("measurement_definition")
        let cohortID = try row.text("cohort_id")
        guard let bounds = ClampingBounds(
            lower: try row.scalar("lower_bound"),
            upper: try row.scalar("upper_bound"),
            reviewThreshold: try row.scalar("saturation_review_threshold")
        ) else { throw AuditInputError.invalid }
        let pre = try ClampingPhase(row.row("pre"), cohortID: cohortID, clampedBounds: nil)
        let post = try ClampingPhase(row.row("post"), cohortID: cohortID, clampedBounds: bounds)
        guard pre.utilityTotal == post.utilityTotal,
              post.finiteCount <= 1_000_000_000 - pre.utilityTotal
        else { throw AuditInputError.invalid }
        if let preMean = pre.mean, let postMean = post.mean, !(postMean - preMean).isFinite {
            throw AuditInputError.invalid
        }
        return clampingParams(bounds: bounds, pre: pre, post: post)
    }

    private static func clampingParams(
        bounds: ClampingBounds, pre: ClampingPhase, post: ClampingPhase
    ) -> [String: ComposeScalar] {
        var out: [String: ComposeScalar] = [
            "budget": .int(post.finiteCount + pre.utilityTotal),
            "lower_bound": .double(bounds.lower),
            "upper_bound": .double(bounds.upper),
            "saturation_review_threshold": .double(bounds.reviewThreshold),
            "pre_finite_count": .int(pre.finiteCount),
            "pre_nonfinite_count": .int(pre.nonfiniteCount),
            "pre_at_lower_bound": .int(pre.atLowerBound),
            "pre_at_upper_bound": .int(pre.atUpperBound),
            "post_finite_count": .int(post.finiteCount),
            "post_nonfinite_count": .int(post.nonfiniteCount),
            "post_at_lower_bound": .int(post.atLowerBound),
            "post_at_upper_bound": .int(post.atUpperBound),
            "utility_total": .int(pre.utilityTotal),
            "pre_utility_correct": .int(pre.utilityCorrect),
            "post_utility_correct": .int(post.utilityCorrect),
        ]
        if let preMean = pre.mean { out["pre_mean"] = .double(preMean) }
        if let postMean = post.mean { out["post_mean"] = .double(postMean) }
        return out
    }
}

extension DiagnosticAudit {
    func activationClamping() -> [String: Double]? {
        guard let lower = number("lower_bound"),
              let upper = number("upper_bound"),
              let threshold = number("saturation_review_threshold"),
              let bounds = ClampingBounds(lower: lower, upper: upper, reviewThreshold: threshold),
              let utilityTotal = count("utility_total"), utilityTotal > 0,
              let pre = ClampingPhase(
                  prefix: "pre", audit: self, utilityTotal: utilityTotal, clampedBounds: nil
              ),
              let post = ClampingPhase(
                  prefix: "post", audit: self, utilityTotal: utilityTotal, clampedBounds: bounds
              ),
              post.finiteCount <= 1_000_000_000 - utilityTotal,
              post.finiteCount + utilityTotal == budget
        else { return nil }
        let expectedCount = 17 + (pre.mean != nil ? 1 : 0) + (post.mean != nil ? 1 : 0)
        guard params.count == expectedCount else { return nil }
        if let preMean = pre.mean, let postMean = post.mean, !(postMean - preMean).isFinite {
            return nil
        }
        return clampingMetrics(bounds: bounds, pre: pre, post: post)
    }

    private func clampingMetrics(
        bounds: ClampingBounds, pre: ClampingPhase, post: ClampingPhase
    ) -> [String: Double] {
        let utilityTotal = Double(pre.utilityTotal)
        let preRatio = pre.saturationRatio
        let postRatio = post.saturationRatio
        let requiresReview = post.nonfiniteCount > 0 || post.finiteCount == 0
            || (postRatio ?? 1.0) >= bounds.reviewThreshold
        var result: [String: Double] = [
            "lower_bound": bounds.lower,
            "upper_bound": bounds.upper,
            "bound_span": bounds.span,
            "saturation_review_threshold": bounds.reviewThreshold,
            "pre_finite_count": Double(pre.finiteCount),
            "pre_nonfinite_count": Double(pre.nonfiniteCount),
            "pre_at_lower_bound": Double(pre.atLowerBound),
            "pre_at_upper_bound": Double(pre.atUpperBound),
            "pre_saturation_count": Double(pre.saturationCount),
            "pre_saturation_known": preRatio != nil ? 1 : 0,
            "post_finite_count": Double(post.finiteCount),
            "post_nonfinite_count": Double(post.nonfiniteCount),
            "post_at_lower_bound": Double(post.atLowerBound),
            "post_at_upper_bound": Double(post.atUpperBound),
            "post_saturation_count": Double(post.saturationCount),
            "post_saturation_known": postRatio != nil ? 1 : 0,
            "utility_total": utilityTotal,
            "pre_utility_correct": Double(pre.utilityCorrect),
            "post_utility_correct": Double(post.utilityCorrect),
            "pre_utility_accuracy": Double(pre.utilityCorrect) / utilityTotal,
            "post_utility_accuracy": Double(post.utilityCorrect) / utilityTotal,
            "utility_delta_pp": 100.0 * Double(post.utilityCorrect - pre.utilityCorrect) / utilityTotal,
            "requires_review": requiresReview ? 1 : 0,
            "paper_parity_claimed": 0,
        ]
        if let preRatio, let preMean = pre.mean {
            result["pre_saturation_ratio"] = preRatio
            result["pre_mean"] = preMean
        }
        if let postRatio, let postMean = post.mean {
            result["post_saturation_ratio"] = postRatio
            result["post_mean"] = postMean
        }
        if let preMean = pre.mean, let postMean = post.mean {
            result["mean_shift"] = postMean - preMean
        }
        if let preRatio, let postRatio {
            result["saturation_ratio_delta"] = postRatio - preRatio
        }
        return result
    }
}
