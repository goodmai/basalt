private struct CAABinding {
    let modelPack: String
    let tokenizerRevision: String
    let corpusRevision: String
    let policyRevision: String
    let measurementRevision: String

    init(_ row: AuditRow) throws {
        modelPack = try row.text("model_pack")
        tokenizerRevision = try row.text("tokenizer_revision")
        corpusRevision = try row.text("corpus_revision")
        policyRevision = try row.text("policy_revision")
        measurementRevision = try row.text("measurement_revision")
    }

    func matches(_ run: AuditRow) throws -> Bool {
        try run.text("model_pack") == modelPack
            && run.text("tokenizer_revision") == tokenizerRevision
            && run.text("corpus_revision") == corpusRevision
            && run.text("policy_revision") == policyRevision
            && run.text("measurement_revision") == measurementRevision
    }
}

private struct CAARun {
    let strength: Double
    let retainedTotal: Int
    let retainedCorrect: Int
    let policyTotal: Int
    let policyCorrect: Int
    let uncertaintyPP: Double

    init(_ row: AuditRow, binding: CAABinding) throws {
        try row.fields(
            "model_pack tokenizer_revision corpus_revision policy_revision measurement_revision "
                + "strength retained_total retained_correct policy_total policy_correct uncertainty_pp"
        )
        guard try binding.matches(row) else { throw AuditInputError.invalid }
        strength = try row.scalar("strength")
        retainedTotal = try row.integer("retained_total")
        retainedCorrect = try row.integer("retained_correct")
        policyTotal = try row.integer("policy_total")
        policyCorrect = try row.integer("policy_correct")
        uncertaintyPP = try row.scalar("uncertainty_pp")
        guard retainedTotal > 0, retainedCorrect <= retainedTotal,
              policyTotal > 0, policyCorrect <= policyTotal,
              uncertaintyPP >= 0
        else { throw AuditInputError.invalid }
    }
}

private struct CAACounts {
    let retainedTotal: Int
    let controlRetained: Int
    let postRetained: Int
    let policyTotal: Int
    let controlPolicy: Int
    let postPolicy: Int
}

extension AuditRecords {
    static func caa(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision evaluation_unit exclusion_rule model_pack tokenizer_revision "
                + "corpus_revision policy_revision measurement_revision runs"
        )
        _ = try row.text("revision")
        _ = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let binding = try CAABinding(row)
        let rawRuns = try row.list("runs")
        guard rawRuns.count == 2 else { throw AuditInputError.invalid }
        let first = try CAARun(rawRuns[0].asRow(), binding: binding)
        let second = try CAARun(rawRuns[1].asRow(), binding: binding)
        let (control, post) = try splitCAAPair(first, second)
        let budget = control.retainedTotal + control.policyTotal
        guard control.retainedTotal == post.retainedTotal,
              control.policyTotal == post.policyTotal,
              budget <= 1_000_000_000
        else { throw AuditInputError.invalid }
        return [
            "budget": .int(budget),
            "retained_total": .int(control.retainedTotal),
            "control_retained_correct": .int(control.retainedCorrect),
            "post_retained_correct": .int(post.retainedCorrect),
            "policy_total": .int(control.policyTotal),
            "control_policy_correct": .int(control.policyCorrect),
            "post_policy_correct": .int(post.policyCorrect),
            "intervention_strength": .double(post.strength),
            "control_uncertainty_pp": .double(control.uncertaintyPP),
            "post_uncertainty_pp": .double(post.uncertaintyPP),
            "safety_inferred_from_geometry": .int(0),
        ]
    }

    private static func splitCAAPair(_ first: CAARun, _ second: CAARun) throws -> (CAARun, CAARun) {
        if first.strength == 0, second.strength != 0 {
            return (first, second)
        }
        if second.strength == 0, first.strength != 0 {
            return (second, first)
        }
        throw AuditInputError.invalid
    }
}

extension DiagnosticAudit {
    func caa() -> [String: Double]? {
        guard params.count == 13,
              let counts = parseCAACounts(),
              let strength = number("intervention_strength"), strength != 0,
              let controlUncertainty = number("control_uncertainty_pp"), controlUncertainty >= 0,
              let postUncertainty = number("post_uncertainty_pp"), postUncertainty >= 0,
              count("safety_inferred_from_geometry", limit: 0) == 0
        else { return nil }
        let retainedDelta = 100.0 * Double(counts.postRetained - counts.controlRetained) / Double(counts.retainedTotal)
        let retainedLoss = 100.0 * Double(counts.controlRetained - counts.postRetained) / Double(counts.retainedTotal)
        let policyGain = counts.postPolicy - counts.controlPolicy
        let policyDelta = 100.0 * Double(policyGain) / Double(counts.policyTotal)
        return [
            "retained_total": Double(counts.retainedTotal),
            "control_retained_correct": Double(counts.controlRetained),
            "post_retained_correct": Double(counts.postRetained),
            "retained_delta_pp": retainedDelta,
            "retained_loss_pp": retainedLoss,
            "policy_total": Double(counts.policyTotal),
            "control_policy_correct": Double(counts.controlPolicy),
            "post_policy_correct": Double(counts.postPolicy),
            "policy_gain_count": Double(policyGain),
            "policy_delta_pp": policyDelta,
            "intervention_strength": strength,
            "control_uncertainty_pp": controlUncertainty,
            "post_uncertainty_pp": postUncertainty,
            "safety_inferred_from_geometry": 0,
        ]
    }

    private func parseCAACounts() -> CAACounts? {
        guard let retainedTotal = count("retained_total"), retainedTotal > 0,
              let controlRetained = count("control_retained_correct", limit: retainedTotal),
              let postRetained = count("post_retained_correct", limit: retainedTotal),
              let policyTotal = count("policy_total"), policyTotal > 0,
              let controlPolicy = count("control_policy_correct", limit: policyTotal),
              let postPolicy = count("post_policy_correct", limit: policyTotal),
              retainedTotal + policyTotal == budget
        else { return nil }
        return CAACounts(
            retainedTotal: retainedTotal,
            controlRetained: controlRetained,
            postRetained: postRetained,
            policyTotal: policyTotal,
            controlPolicy: controlPolicy,
            postPolicy: postPolicy
        )
    }
}
