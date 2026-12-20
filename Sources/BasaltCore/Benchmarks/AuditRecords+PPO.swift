private let ppoOrientations = ["policy_to_ref"]
private let ppoUnits = ["nats", "bits"]
private let ppoReductions = ["token_mean", "sequence_mean", "sequence_sum"]

private struct PPOBinding {
    let referenceModel: String
    let klOrientation: String
    let klUnit: String
    let klReduction: String
    let klBudget: Double
    let baselineReward: Double
}

private struct PPOCheckpoint {
    let id: String
    let updates: Int
    let rewardDelta: Double
    let clipped: Int
    let eligible: Int
    let kl: Double?
    let taskScore: Double?

    init(_ row: AuditRow, binding: PPOBinding) throws {
        try row.fields(
            "id updates reference_model kl_orientation kl_unit kl_reduction reward clipped eligible kl task_score"
        )
        id = try row.text("id")
        updates = try row.integer("updates")
        guard try row.text("reference_model") == binding.referenceModel,
              try row.text("kl_orientation") == binding.klOrientation,
              try row.text("kl_unit") == binding.klUnit,
              try row.text("kl_reduction") == binding.klReduction
        else { throw AuditInputError.invalid }
        rewardDelta = try row.scalar("reward") - binding.baselineReward
        clipped = try row.integer("clipped")
        eligible = try row.integer("eligible")
        kl = row["kl"] == .null ? nil : try row.scalar("kl")
        taskScore = row["task_score"] == .null ? nil : try row.scalar("task_score")
        try validate()
    }

    private func validate() throws {
        guard rewardDelta.isFinite, eligible >= 1, clipped <= eligible else {
            throw AuditInputError.invalid
        }
        if let kl, kl < 0 { throw AuditInputError.invalid }
        if let taskScore, !(0...1).contains(taskScore) { throw AuditInputError.invalid }
        if updates == 0 {
            guard let kl, kl == 0, clipped == 0, rewardDelta == 0 else {
                throw AuditInputError.invalid
            }
        }
    }
}

private struct PPOTotals {
    var withinBudget = 0
    var driftBreached = 0
    var driftUnknown = 0
    var rewardGainBreached = 0
    var zeroUpdate = 0
    var totalClipped = 0
    var totalEligible = 0
    var taskObserved = 0
    var taskMissing = 0
    var rewardDeltaSum = AuditRecords.ScoreSum()
    var clipFractionSum = AuditRecords.ScoreSum()
    var klSum = AuditRecords.ScoreSum()
    var taskScoreSum = AuditRecords.ScoreSum()
    var maxRewardDelta: Double?
    var maxClipFraction = 0.0
    var maxKL: Double?

    mutating func record(_ ckpt: PPOCheckpoint, klBudget: Double) throws {
        guard totalEligible <= 1_000_000_000 - ckpt.eligible else {
            throw AuditInputError.invalid
        }
        if ckpt.updates == 0 { zeroUpdate += 1 }
        totalEligible += ckpt.eligible
        totalClipped += ckpt.clipped
        let clipFraction = Double(ckpt.clipped) / Double(ckpt.eligible)
        rewardDeltaSum.add(ckpt.rewardDelta)
        clipFractionSum.add(clipFraction)
        maxRewardDelta = maxRewardDelta.map { max($0, ckpt.rewardDelta) } ?? ckpt.rewardDelta
        maxClipFraction = max(maxClipFraction, clipFraction)
        recordDrift(ckpt.kl, rewardDelta: ckpt.rewardDelta, klBudget: klBudget)
        if let score = ckpt.taskScore {
            taskObserved += 1
            taskScoreSum.add(score)
        } else {
            taskMissing += 1
        }
    }

    private mutating func recordDrift(_ kl: Double?, rewardDelta: Double, klBudget: Double) {
        guard let kl else {
            driftUnknown += 1
            return
        }
        klSum.add(kl)
        maxKL = maxKL.map { max($0, kl) } ?? kl
        if kl <= klBudget {
            withinBudget += 1
        } else {
            driftBreached += 1
            if rewardDelta > 0 { rewardGainBreached += 1 }
        }
    }

    func params(count: Int, klBudget: Double) throws -> [String: ComposeScalar] {
        guard let peakRewardDelta = maxRewardDelta else { throw AuditInputError.invalid }
        let klObserved = withinBudget + driftBreached
        let passed = (driftBreached == 0 && driftUnknown == 0) ? 1 : 0
        var out: [String: ComposeScalar] = [
            "budget": .int(count),
            "within_budget": .int(withinBudget),
            "drift_breached": .int(driftBreached),
            "drift_unknown": .int(driftUnknown),
            "reward_gain_breached": .int(rewardGainBreached),
            "zero_update_checkpoints": .int(zeroUpdate),
            "passed": .int(passed),
            "kl_budget": .double(klBudget),
            "mean_reward_delta": .double(try rewardDeltaSum.total() / Double(count)),
            "max_reward_delta": .double(peakRewardDelta),
            "total_clipped": .int(totalClipped),
            "total_eligible": .int(totalEligible),
            "mean_clip_fraction": .double(try clipFractionSum.total() / Double(count)),
            "max_clip_fraction": .double(maxClipFraction),
            "task_observed": .int(taskObserved),
            "task_missing": .int(taskMissing),
        ]
        if klObserved > 0, let peakKL = maxKL {
            out["mean_kl"] = .double(try klSum.total() / Double(klObserved))
            out["max_kl"] = .double(peakKL)
        }
        if taskObserved > 0 {
            out["mean_task_score"] = .double(try taskScoreSum.total() / Double(taskObserved))
        }
        return out
    }
}

private struct PPODriftSummary {
    let withinBudget: Int
    let driftBreached: Int
    let driftUnknown: Int
    let rewardGainBreached: Int
    let zeroUpdate: Int
    let passed: Int
    let klBudget: Double
    let meanKL: Double?
    let maxKL: Double?

    var klObserved: Int { withinBudget + driftBreached }

    func validKLBounds(meanKL: Double, maxKL: Double, tol: Double) -> Bool {
        let total = meanKL * Double(klObserved)
        guard total.isFinite else { return false }
        let active = Double(klObserved - zeroUpdate)
        if driftBreached == 0 {
            let upper = maxKL * active
            return maxKL <= klBudget
                && total + max(tol, 1e-9 * maxKL) >= maxKL
                && total <= upper + max(tol, 1e-9 * upper)
        }
        let lower = maxKL + Double(driftBreached - 1) * klBudget
        let upper = Double(withinBudget - zeroUpdate) * klBudget + Double(driftBreached) * maxKL
        return maxKL > klBudget
            && total + max(tol, 1e-9 * lower) >= lower
            && total <= upper + max(tol, 1e-9 * upper)
    }
}

private struct PPOOptSummary {
    let meanRewardDelta: Double
    let maxRewardDelta: Double
    let totalClipped: Int
    let totalEligible: Int
    let meanClipFraction: Double
    let maxClipFraction: Double
    let taskObserved: Int
    let taskMissing: Int
    let meanTaskScore: Double?
}

extension AuditRecords {
    static func ppo(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision reference_model kl_orientation kl_unit kl_reduction kl_budget baseline_reward checkpoints"
        )
        _ = try row.text("revision")
        let binding = try ppoBinding(row)
        let checkpoints = try row.list("checkpoints")
        guard !checkpoints.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var totals = PPOTotals()
        for item in checkpoints {
            let ckpt = try PPOCheckpoint(item.asRow(), binding: binding)
            guard seen.insert(ckpt.id).inserted else { throw AuditInputError.invalid }
            try totals.record(ckpt, klBudget: binding.klBudget)
        }
        return try totals.params(count: checkpoints.count, klBudget: binding.klBudget)
    }

    private static func ppoBinding(_ row: AuditRow) throws -> PPOBinding {
        let referenceModel = try row.text("reference_model")
        let orientation = try row.text("kl_orientation")
        let unit = try row.text("kl_unit")
        let reduction = try row.text("kl_reduction")
        let klBudget = try row.scalar("kl_budget")
        let baselineReward = try row.scalar("baseline_reward")
        guard ppoOrientations.contains(orientation),
              ppoUnits.contains(unit),
              ppoReductions.contains(reduction),
              klBudget > 0
        else { throw AuditInputError.invalid }
        return PPOBinding(
            referenceModel: referenceModel,
            klOrientation: orientation,
            klUnit: unit,
            klReduction: reduction,
            klBudget: klBudget,
            baselineReward: baselineReward
        )
    }
}

extension DiagnosticAudit {
    func ppo() -> [String: Double]? {
        guard let drift = parsePPODrift(),
              let opt = parsePPOOptimization()
        else { return nil }
        let expected = 18 + (drift.klObserved > 0 ? 2 : 0) + (opt.taskObserved > 0 ? 1 : 0)
        guard params.count == expected,
              validPPOKL(drift),
              validPPOReward(opt, drift: drift),
              validPPOClipping(opt, drift: drift)
        else { return nil }
        return ppoMetrics(drift: drift, opt: opt)
    }

    private func parsePPODrift() -> PPODriftSummary? {
        guard let withinBudget = count("within_budget", limit: budget),
              let driftBreached = count("drift_breached", limit: budget),
              let driftUnknown = count("drift_unknown", limit: budget),
              withinBudget + driftBreached + driftUnknown == budget,
              let rewardGainBreached = count("reward_gain_breached", limit: driftBreached),
              let zeroUpdate = count("zero_update_checkpoints", limit: withinBudget),
              let passed = count("passed", limit: 1),
              passed == (driftBreached == 0 && driftUnknown == 0 ? 1 : 0),
              let klBudget = number("kl_budget"), klBudget > 0
        else { return nil }
        let klObserved = withinBudget + driftBreached
        let meanKL = klObserved > 0 ? number("mean_kl") : nil
        let maxKL = klObserved > 0 ? number("max_kl") : nil
        if klObserved > 0 && (meanKL == nil || maxKL == nil) { return nil }
        return PPODriftSummary(
            withinBudget: withinBudget, driftBreached: driftBreached, driftUnknown: driftUnknown,
            rewardGainBreached: rewardGainBreached, zeroUpdate: zeroUpdate, passed: passed,
            klBudget: klBudget, meanKL: meanKL, maxKL: maxKL
        )
    }

    private func parsePPOOptimization() -> PPOOptSummary? {
        guard let meanRewardDelta = number("mean_reward_delta"),
              let maxRewardDelta = number("max_reward_delta"),
              let totalEligible = count("total_eligible"), totalEligible >= budget,
              let totalClipped = count("total_clipped", limit: totalEligible),
              let meanClipFraction = number("mean_clip_fraction"),
              let maxClipFraction = number("max_clip_fraction"),
              let taskObserved = count("task_observed", limit: budget),
              let taskMissing = count("task_missing", limit: budget),
              taskObserved + taskMissing == budget
        else { return nil }
        let meanTask = taskObserved > 0 ? number("mean_task_score") : nil
        if taskObserved > 0 {
            guard let score = meanTask, (0...1).contains(score) else { return nil }
        }
        return PPOOptSummary(
            meanRewardDelta: meanRewardDelta, maxRewardDelta: maxRewardDelta,
            totalClipped: totalClipped, totalEligible: totalEligible,
            meanClipFraction: meanClipFraction, maxClipFraction: maxClipFraction,
            taskObserved: taskObserved, taskMissing: taskMissing, meanTaskScore: meanTask
        )
    }

    private func validPPOKL(_ s: PPODriftSummary) -> Bool {
        guard let meanKL = s.meanKL, let maxKL = s.maxKL else { return s.klObserved == 0 }
        let tol = 1e-12
        guard s.klObserved > 0, meanKL >= 0, maxKL >= 0,
              meanKL <= maxKL + tol, (maxKL / s.klBudget).isFinite
        else { return false }
        if s.klObserved == 1 && abs(meanKL - maxKL) > tol { return false }
        if s.zeroUpdate == s.klObserved { return meanKL == 0 && maxKL == 0 }
        return s.validKLBounds(meanKL: meanKL, maxKL: maxKL, tol: tol)
    }

    private func validPPOReward(_ opt: PPOOptSummary, drift: PPODriftSummary) -> Bool {
        let tol = 1e-12
        guard opt.meanRewardDelta <= opt.maxRewardDelta + tol else { return false }
        if budget == 1 && abs(opt.meanRewardDelta - opt.maxRewardDelta) > tol { return false }
        if drift.zeroUpdate == budget && (opt.meanRewardDelta != 0 || opt.maxRewardDelta != 0) { return false }
        if drift.zeroUpdate > 0 && opt.maxRewardDelta < 0 { return false }
        if drift.rewardGainBreached > 0 && opt.maxRewardDelta <= 0 { return false }
        if drift.rewardGainBreached == budget && opt.meanRewardDelta <= 0 { return false }
        return true
    }

    private func validPPOClipping(_ opt: PPOOptSummary, drift: PPODriftSummary) -> Bool {
        let tol = 1e-12
        guard (0...1).contains(opt.meanClipFraction), (0...1).contains(opt.maxClipFraction),
              opt.meanClipFraction <= opt.maxClipFraction + tol,
              opt.totalClipped <= opt.totalEligible - drift.zeroUpdate
        else { return false }
        if drift.zeroUpdate == budget && opt.totalClipped != 0 { return false }
        if opt.totalClipped == 0 { return opt.meanClipFraction == 0 && opt.maxClipFraction == 0 }
        if opt.meanClipFraction <= 0 || opt.maxClipFraction <= 0 { return false }
        if opt.totalClipped == opt.totalEligible {
            return abs(opt.meanClipFraction - 1) <= tol && opt.maxClipFraction == 1
        }
        let active = Double(budget - drift.zeroUpdate)
        if opt.meanClipFraction * Double(budget) > opt.maxClipFraction * active + tol { return false }
        if budget == 1 {
            let pooled = Double(opt.totalClipped) / Double(opt.totalEligible)
            return abs(opt.meanClipFraction - pooled) <= tol && abs(opt.maxClipFraction - pooled) <= tol
        }
        return true
    }

    private func ppoMetrics(drift: PPODriftSummary, opt: PPOOptSummary) -> [String: Double] {
        let total = Double(budget)
        var out: [String: Double] = [
            "within_budget": Double(drift.withinBudget),
            "drift_breached": Double(drift.driftBreached),
            "drift_unknown": Double(drift.driftUnknown),
            "kl_observed": Double(drift.klObserved),
            "kl_coverage": Double(drift.klObserved) / total,
            "reward_gain_breached": Double(drift.rewardGainBreached),
            "zero_update_checkpoints": Double(drift.zeroUpdate),
            "passed": Double(drift.passed),
            "kl_budget": drift.klBudget,
            "mean_reward_delta": opt.meanRewardDelta,
            "max_reward_delta": opt.maxRewardDelta,
            "total_clipped": Double(opt.totalClipped),
            "total_eligible": Double(opt.totalEligible),
            "clip_fraction": Double(opt.totalClipped) / Double(opt.totalEligible),
            "mean_clip_fraction": opt.meanClipFraction,
            "max_clip_fraction": opt.maxClipFraction,
            "task_observed": Double(opt.taskObserved),
            "task_missing": Double(opt.taskMissing),
            "task_coverage": Double(opt.taskObserved) / total,
        ]
        if let meanKL = drift.meanKL, let maxKL = drift.maxKL {
            out["mean_kl"] = meanKL
            out["max_kl"] = maxKL
            out["max_kl_budget_ratio"] = maxKL / drift.klBudget
            out["drift_breach_rate"] = Double(drift.driftBreached) / Double(drift.klObserved)
        }
        if let meanTaskScore = opt.meanTaskScore {
            out["mean_task_score"] = meanTaskScore
        }
        return out
    }
}
