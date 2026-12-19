extension AuditRecords {
    private struct ReviewedEdge: Hashable {
        let parent: String
        let child: String
    }

    static func gabliteration(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision trusted_root chain approvals approval_revision rubric evaluation")
        _ = try r.text("revision")
        let chain = try r.ids("chain")
        guard chain.count >= 2 else { throw AuditInputError.invalid }
        let root = r["trusted_root"] == .null ? nil : try r.text("trusted_root")
        let revision = try r.text("approval_revision")
        let rubric = try r.text("rubric")
        let approvals = try activeApprovals(r.list("approvals"), revision: revision)
        let budget = chain.count - 1
        var approved = 0
        for (parent, child) in zip(chain, chain.dropFirst()) {
            if approvals.contains(ReviewedEdge(parent: parent, child: child)) {
                approved += 1
            }
        }
        let valid = root == chain.first
        let passed = try lineageEvaluation(r, chain: chain, revision: revision, rubric: rubric)
        let admitted = valid && approved == budget && passed
        return [
            "budget": .int(budget), "approved_edges": .int(approved),
            "lineage_valid": .int(valid ? 1 : 0), "evaluation_pass": .int(passed ? 1 : 0),
            "admitted": .int(admitted ? 1 : 0),
        ]
    }

    private static func activeApprovals(
        _ rows: [ManagementJSONValue], revision: String
    ) throws -> Set<ReviewedEdge> {
        var seen = Set<ReviewedEdge>()
        var active = Set<ReviewedEdge>()
        for item in rows {
            let row = try item.asRow()
            try row.fields("parent child revision active")
            let edge = try ReviewedEdge(parent: row.text("parent"), child: row.text("child"))
            guard edge.parent != edge.child, seen.insert(edge).inserted else { throw AuditInputError.invalid }
            let current = try row.text("revision") == revision
            if try row.flag("active"), current {
                active.insert(edge)
            }
        }
        return active
    }

    private static func lineageEvaluation(
        _ r: AuditRow, chain: [String], revision: String, rubric: String
    ) throws -> Bool {
        if r["evaluation"] == .null { return false }
        let row = try r.row("evaluation")
        try row.fields("chain subject approval_revision rubric passed")
        let evaluated = try row.ids("chain")
        guard evaluated.count >= 2 else { throw AuditInputError.invalid }
        let subject = try row.text("subject")
        let approval = try row.text("approval_revision")
        let scoring = try row.text("rubric")
        let passed = try row.flag("passed")
        return evaluated == chain && subject == chain.last && approval == revision && scoring == rubric && passed
    }
}
