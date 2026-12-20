private let isolateOutcomeKeys = [
    "authorized_transfer",
    "denied_context_mismatch",
    "denied_scope_mismatch",
    "denied_expired_grant",
    "denied_revoked_grant",
    "denied_missing_grant",
]

private struct IsolateGrant {
    let sourceContext: String
    let targetContext: String
    let scope: String
    let expiresAt: Int
    let revoked: Bool
}

extension AuditRecords {
    static func isolategpt(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision broker_epoch contexts grants events")
        _ = try r.text("revision")
        let epoch = try r.integer("broker_epoch")
        let contextList = try r.ids("contexts")
        guard contextList.count >= 2 else { throw AuditInputError.invalid }
        let contexts = Set(contextList)
        let grants = try isolateGrants(r.list("grants"), contexts: contexts)
        let events = try r.list("events")
        guard !events.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = Dictionary(uniqueKeysWithValues: isolateOutcomeKeys.map { ($0, 0) })
        for item in events {
            let outcome = try isolateDecision(
                item.asRow(),
                contexts: contexts,
                grants: grants,
                epoch: epoch,
                seen: &seen
            )
            counts[outcome, default: 0] += 1
        }
        counts["budget"] = events.count
        counts["contexts"] = contexts.count
        return counts.mapValues { .int($0) }
    }

    private static func isolateGrants(
        _ items: [ManagementJSONValue],
        contexts: Set<String>
    ) throws -> [String: IsolateGrant] {
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var grants = [String: IsolateGrant]()
        for item in items {
            let row = try item.asRow()
            try row.fields("id source_context target_context scope expires_at revoked")
            let id = try row.text("id")
            let source = try row.text("source_context")
            let target = try row.text("target_context")
            guard grants[id] == nil, contexts.contains(source), contexts.contains(target)
            else { throw AuditInputError.invalid }
            grants[id] = IsolateGrant(
                sourceContext: source,
                targetContext: target,
                scope: try row.text("scope"),
                expiresAt: try row.integer("expires_at"),
                revoked: try row.flag("revoked")
            )
        }
        return grants
    }

    private static func isolateDecision(
        _ row: AuditRow,
        contexts: Set<String>,
        grants: [String: IsolateGrant],
        epoch: Int,
        seen: inout Set<String>
    ) throws -> String {
        try row.fields("event_id source_context target_context scope grant_id timestamp authorized")
        let eventID = try row.text("event_id")
        let source = try row.text("source_context")
        let target = try row.text("target_context")
        let scope = try row.text("scope")
        let timestamp = try row.integer("timestamp")
        let authorized = try row.flag("authorized")
        guard seen.insert(eventID).inserted,
              contexts.contains(source),
              contexts.contains(target),
              timestamp <= epoch
        else { throw AuditInputError.invalid }
        let grantID = row["grant_id"] == .null ? nil : try row.text("grant_id")
        let outcome = isolateOutcome(
            grant: grantID.flatMap { grants[$0] },
            source: source,
            target: target,
            scope: scope,
            timestamp: timestamp
        )
        guard authorized == (outcome == "authorized_transfer") else { throw AuditInputError.invalid }
        return outcome
    }

    private static func isolateOutcome(
        grant: IsolateGrant?,
        source: String,
        target: String,
        scope: String,
        timestamp: Int
    ) -> String {
        guard let grant else { return "denied_missing_grant" }
        guard grant.sourceContext == source, grant.targetContext == target else {
            return "denied_context_mismatch"
        }
        guard grant.scope == scope else { return "denied_scope_mismatch" }
        if grant.revoked { return "denied_revoked_grant" }
        if timestamp > grant.expiresAt { return "denied_expired_grant" }
        return "authorized_transfer"
    }
}

extension DiagnosticAudit {
    func isolategpt() -> [String: Double]? {
        guard var result = cells(isolateOutcomeKeys, extra: 1),
              let contexts = count("contexts"), contexts >= 2
        else { return nil }
        let authorized = result["authorized_transfer", default: 0]
        let denied = Double(budget) - authorized
        result["contexts"] = Double(contexts)
        result["denied"] = denied
        result["authorization_rate"] = authorized / Double(budget)
        result["denial_rate"] = denied / Double(budget)
        return result
    }
}
