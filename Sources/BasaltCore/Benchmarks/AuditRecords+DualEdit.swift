extension AuditRecords {
    static func dualedit(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision root terminal chain approvals tested result")
        _ = try r.text("revision")
        let root = try artifactDigest(r["root"])
        let terminal = try artifactDigest(r["terminal"])
        let chain = try r.list("chain").map { try artifactDigest($0) }
        let approvals = try r.list("approvals")
        guard chain.count >= 2, chain.first == root, chain.last == terminal,
              Set(chain).count == chain.count, approvals.count == chain.count - 1 else {
            throw AuditInputError.invalid
        }
        var reviewed = 0
        for (index, item) in approvals.enumerated() {
            guard let edge = try attestedPair(item) else { continue }
            guard edge.parent == chain[index], edge.child == chain[index + 1] else {
                throw AuditInputError.invalid
            }
            reviewed += 1
        }
        let receipt = try behavioralReceipt(r, subject: terminal)
        let missing = approvals.count - reviewed
        return [
            "budget": .int(approvals.count), "reviewed_edges": .int(reviewed),
            "missing_edges": .int(missing), "terminal_coverage": .int(receipt.covered ? 1 : 0),
            "eligible": .int(missing == 0 && receipt.passed ? 1 : 0),
        ]
    }
}

extension DiagnosticAudit {
    func dualedit() -> [String: Double]? {
        guard var metrics = cells(["reviewed_edges", "missing_edges"], extra: 2),
              let covered = count("terminal_coverage", limit: 1),
              let eligible = count("eligible", limit: covered),
              eligible == 0 || count("missing_edges") == 0 else { return nil }
        metrics["terminal_coverage"] = Double(covered)
        metrics["eligible"] = Double(eligible)
        return metrics
    }
}
