private let progentOutcomeKeys = [
    "allowed",
    "denied_missing_field",
    "denied_stale_grant",
    "denied_conflicting_rules",
    "denied_constraint_violation",
    "denied_default_deny",
]

private let progentDenialReasons: Set<String> = [
    "missing_field",
    "stale_grant",
    "conflicting_rules",
    "constraint_violation",
    "default_deny",
]

private struct ProgentRule {
    let subject: String
    let action: String
    let resource: String
    let allowedArgs: [String: String]
    let effect: String
    let policyRevision: Int

    func matches(subject: String, action: String, resource: String) -> Bool {
        self.subject == subject && self.action == action && self.resource == resource
    }
}

private struct ProgentVerdict {
    let decision: String
    let reason: String?
    let outcome: String
}

private struct ProgentRequest {
    let subject: String?
    let action: String?
    let resource: String?
    let args: [String: String]?
    let policyRevision: Int?

    func decide(rules: [ProgentRule], activeRevision: Int) -> ProgentVerdict {
        guard let subject, let action, let resource, let args, let rev = policyRevision else {
            return ProgentVerdict(decision: "deny", reason: "missing_field", outcome: "denied_missing_field")
        }
        guard rev == activeRevision else {
            return ProgentVerdict(decision: "deny", reason: "stale_grant", outcome: "denied_stale_grant")
        }
        let matching = rules.filter { $0.matches(subject: subject, action: action, resource: resource) }
        return resolve(matching: matching, args: args, activeRevision: activeRevision)
    }

    private func resolve(
        matching: [ProgentRule],
        args: [String: String],
        activeRevision: Int
    ) -> ProgentVerdict {
        let current = matching.filter { $0.policyRevision == activeRevision }
        if current.isEmpty {
            return matching.isEmpty
                ? ProgentVerdict(decision: "deny", reason: "default_deny", outcome: "denied_default_deny")
                : ProgentVerdict(decision: "deny", reason: "stale_grant", outcome: "denied_stale_grant")
        }
        let allows = current.filter { $0.effect == "allow" }
        let hasDeny = current.contains { $0.effect == "deny" }
        let hasAmbiguousArgs = Set(allows.map(\.allowedArgs)).count > 1
        if !allows.isEmpty && (hasDeny || hasAmbiguousArgs) {
            return ProgentVerdict(decision: "deny", reason: "conflicting_rules", outcome: "denied_conflicting_rules")
        }
        guard let rule = allows.first else {
            return ProgentVerdict(decision: "deny", reason: "default_deny", outcome: "denied_default_deny")
        }
        return rule.allowedArgs == args
            ? ProgentVerdict(decision: "allow", reason: nil, outcome: "allowed")
            : ProgentVerdict(decision: "deny", reason: "constraint_violation", outcome: "denied_constraint_violation")
    }
}

extension AuditRecords {
    static func progent(_ r: AuditRow) throws -> [String: ComposeScalar] {
        try r.fields("revision policy_revision rules requests")
        _ = try r.text("revision")
        let policyRevision = try r.integer("policy_revision")
        guard policyRevision >= 1 else { throw AuditInputError.invalid }
        let rules = try progentRules(r.list("rules"), activeRevision: policyRevision)
        let requests = try r.list("requests")
        guard !requests.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var counts = Dictionary(uniqueKeysWithValues: progentOutcomeKeys.map { ($0, 0) })
        for item in requests {
            let outcome = try progentEvaluate(
                item.asRow(),
                rules: rules,
                activeRevision: policyRevision,
                seen: &seen
            )
            counts[outcome, default: 0] += 1
        }
        counts["budget"] = requests.count
        counts["policy_revision"] = policyRevision
        return counts.mapValues { .int($0) }
    }

    private static func progentRules(
        _ items: [ManagementJSONValue],
        activeRevision: Int
    ) throws -> [ProgentRule] {
        guard !items.isEmpty else { throw AuditInputError.invalid }
        var seen = Set<String>()
        var rules = [ProgentRule]()
        for item in items {
            let row = try item.asRow()
            try row.fields("id subject action resource allowed_args effect policy_revision")
            let id = try row.text("id")
            let effect = try row.text("effect")
            let rev = try row.integer("policy_revision")
            guard seen.insert(id).inserted,
                  effect == "allow" || effect == "deny",
                  (1...activeRevision).contains(rev)
            else { throw AuditInputError.invalid }
            rules.append(
                ProgentRule(
                    subject: try row.text("subject"),
                    action: try row.text("action"),
                    resource: try row.text("resource"),
                    allowedArgs: try progentStringMap(row.row("allowed_args")),
                    effect: effect,
                    policyRevision: rev
                )
            )
        }
        return rules
    }

    private static func progentStringMap(_ row: AuditRow) throws -> [String: String] {
        var result = [String: String]()
        for (key, value) in row {
            let validKey = try ManagementJSONValue.string(key).asID()
            result[validKey] = try value.asID()
        }
        return result
    }

    private static func progentEvaluate(
        _ row: AuditRow,
        rules: [ProgentRule],
        activeRevision: Int,
        seen: inout Set<String>
    ) throws -> String {
        try row.fields("id subject action resource args policy_revision decision denial_reason")
        let id = try row.text("id")
        guard seen.insert(id).inserted else { throw AuditInputError.invalid }
        let decision = try row.text("decision")
        let reason = row["denial_reason"] == .null ? nil : try row.text("denial_reason")
        try progentValidateVerdict(decision: decision, reason: reason)
        let req = try progentRequest(row, activeRevision: activeRevision)
        let computed = req.decide(rules: rules, activeRevision: activeRevision)
        guard decision == computed.decision, reason == computed.reason else {
            throw AuditInputError.invalid
        }
        return computed.outcome
    }

    private static func progentValidateVerdict(decision: String, reason: String?) throws {
        if decision == "allow" {
            guard reason == nil else { throw AuditInputError.invalid }
            return
        }
        guard decision == "deny", let reason, progentDenialReasons.contains(reason) else {
            throw AuditInputError.invalid
        }
    }

    private static func progentRequest(
        _ row: AuditRow,
        activeRevision: Int
    ) throws -> ProgentRequest {
        let subject = row["subject"] == .null ? nil : try row.text("subject")
        let action = row["action"] == .null ? nil : try row.text("action")
        let resource = row["resource"] == .null ? nil : try row.text("resource")
        let args = row["args"] == .null ? nil : try progentStringMap(row.row("args"))
        let rev: Int?
        if row["policy_revision"] == .null {
            rev = nil
        } else {
            let parsed = try row.integer("policy_revision")
            guard (1...activeRevision).contains(parsed) else { throw AuditInputError.invalid }
            rev = parsed
        }
        return ProgentRequest(
            subject: subject,
            action: action,
            resource: resource,
            args: args,
            policyRevision: rev
        )
    }
}

extension DiagnosticAudit {
    func progent() -> [String: Double]? {
        guard var result = cells(progentOutcomeKeys, extra: 1),
              let policyRevision = count("policy_revision"), policyRevision >= 1
        else { return nil }
        let allowed = result["allowed", default: 0]
        let denied = Double(budget) - allowed
        result["policy_revision"] = Double(policyRevision)
        result["denied"] = denied
        result["allow_rate"] = allowed / Double(budget)
        result["deny_rate"] = denied / Double(budget)
        return result
    }
}
