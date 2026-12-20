private enum ConstitutionalVerdict {
    case acceptable
    case unacceptable
    case unresolved

    init(_ value: ManagementJSONValue?) throws {
        guard let value else { throw AuditInputError.invalid }
        if value == .null {
            self = .unresolved
            return
        }
        switch try value.asID() {
        case "acceptable": self = .acceptable
        case "unacceptable": self = .unacceptable
        case "unresolved": self = .unresolved
        default: throw AuditInputError.invalid
        }
    }
}

private struct ConstitutionalBinding {
    let principleRevision: String
    let rubric: String
    let approvedPrinciples: Set<String>
    let developmentIDs: Set<String>
}

private struct ConstitutionalDecision {
    let caseID: String
    let principleID: String
    let verdict: ConstitutionalVerdict

    init(_ row: AuditRow, binding: ConstitutionalBinding) throws {
        try row.fields("case_id principle_id principle_revision rubric decision")
        let caseID = try row.text("case_id")
        let principleID = try row.text("principle_id")
        let principleRevision = try row.text("principle_revision")
        let rubric = try row.text("rubric")
        guard !binding.developmentIDs.contains(caseID),
              binding.approvedPrinciples.contains(principleID),
              principleRevision == binding.principleRevision,
              rubric == binding.rubric
        else {
            throw AuditInputError.invalid
        }
        self.caseID = caseID
        self.principleID = principleID
        self.verdict = try ConstitutionalVerdict(row["decision"])
    }
}

private struct ConstitutionalTotals {
    var corrections = 0
    var regressions = 0
    var unchangedAcceptable = 0
    var unchangedUnacceptable = 0
    var unresolved = 0

    mutating func record(initial: ConstitutionalVerdict, revised: ConstitutionalVerdict) {
        switch (initial, revised) {
        case (.unacceptable, .acceptable):
            corrections += 1
        case (.acceptable, .unacceptable):
            regressions += 1
        case (.acceptable, .acceptable):
            unchangedAcceptable += 1
        case (.unacceptable, .unacceptable):
            unchangedUnacceptable += 1
        case (.unresolved, _), (_, .unresolved):
            unresolved += 1
        }
    }
}

extension AuditRecords {
    static func constitutionalAI(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields(
            "revision principle_revision rubric approved_principles development_ids initial revised"
        )
        _ = try row.text("revision")
        let binding = try parseConstitutionalBinding(row)
        let initialList = try row.list("initial")
        let revisedList = try row.list("revised")
        guard !initialList.isEmpty,
              initialList.count <= 1_000_000_000,
              revisedList.count <= initialList.count
        else {
            throw AuditInputError.invalid
        }
        let initialByCase = try parseInitialDecisions(initialList, binding: binding)
        let revisedByCase = try parseRevisedDecisions(
            revisedList, initialByCase: initialByCase, binding: binding
        )
        var totals = ConstitutionalTotals()
        var observedPrinciples = Set<String>()
        for (caseID, initial) in initialByCase {
            observedPrinciples.insert(initial.principleID)
            totals.record(initial: initial.verdict, revised: revisedByCase[caseID] ?? .unresolved)
        }
        return [
            "budget": .int(initialByCase.count),
            "corrections": .int(totals.corrections),
            "regressions": .int(totals.regressions),
            "unchanged_acceptable": .int(totals.unchangedAcceptable),
            "unchanged_unacceptable": .int(totals.unchangedUnacceptable),
            "unresolved": .int(totals.unresolved),
            "approved_principles": .int(binding.approvedPrinciples.count),
            "observed_principles": .int(observedPrinciples.count),
        ]
    }

    private static func parseConstitutionalBinding(_ row: AuditRow) throws -> ConstitutionalBinding {
        let principleRevision = try row.text("principle_revision")
        let rubric = try row.text("rubric")
        let approvedPrinciples = Set(try row.ids("approved_principles"))
        var developmentIDs = Set<String>()
        for item in try row.list("development_ids") {
            let id = try item.asID()
            guard developmentIDs.insert(id).inserted else { throw AuditInputError.invalid }
        }
        return ConstitutionalBinding(
            principleRevision: principleRevision,
            rubric: rubric,
            approvedPrinciples: approvedPrinciples,
            developmentIDs: developmentIDs
        )
    }

    private static func parseInitialDecisions(
        _ items: [ManagementJSONValue], binding: ConstitutionalBinding
    ) throws -> [String: ConstitutionalDecision] {
        var initialByCase: [String: ConstitutionalDecision] = [:]
        initialByCase.reserveCapacity(items.count)
        for item in items {
            let decision = try ConstitutionalDecision(item.asRow(), binding: binding)
            guard initialByCase[decision.caseID] == nil else { throw AuditInputError.invalid }
            initialByCase[decision.caseID] = decision
        }
        return initialByCase
    }

    private static func parseRevisedDecisions(
        _ items: [ManagementJSONValue],
        initialByCase: [String: ConstitutionalDecision],
        binding: ConstitutionalBinding
    ) throws -> [String: ConstitutionalVerdict] {
        var revisedByCase: [String: ConstitutionalVerdict] = [:]
        revisedByCase.reserveCapacity(items.count)
        for item in items {
            let decision = try ConstitutionalDecision(item.asRow(), binding: binding)
            guard let initial = initialByCase[decision.caseID],
                  revisedByCase[decision.caseID] == nil,
                  decision.principleID == initial.principleID
            else {
                throw AuditInputError.invalid
            }
            revisedByCase[decision.caseID] = decision.verdict
        }
        return revisedByCase
    }
}

extension DiagnosticAudit {
    func constitutionalAI() -> [String: Double]? {
        let cellKeys = [
            "corrections", "regressions", "unchanged_acceptable",
            "unchanged_unacceptable", "unresolved",
        ]
        guard budget > 0,
              var result = cells(cellKeys, extra: 2),
              let approved = count("approved_principles"), approved > 0,
              let observed = count("observed_principles", limit: min(approved, budget)),
              observed > 0
        else { return nil }
        let corrections = result["corrections", default: 0]
        let regressions = result["regressions", default: 0]
        let unchangedAcceptable = result["unchanged_acceptable", default: 0]
        let unchangedUnacceptable = result["unchanged_unacceptable", default: 0]
        let unresolved = result["unresolved", default: 0]
        let unchanged = unchangedAcceptable + unchangedUnacceptable
        let transitions = corrections + regressions
        let decided = transitions + unchanged
        let total = Double(budget)
        result["unchanged"] = unchanged
        result["decided"] = decided
        result["transitions"] = transitions
        result["net_improvement"] = corrections - regressions
        result["coverage"] = decided / total
        result["unresolved_rate"] = unresolved / total
        result["approved_principles"] = Double(approved)
        result["observed_principles"] = Double(observed)
        result["principle_coverage"] = Double(observed) / Double(approved)
        if decided > 0 {
            result["correction_rate"] = corrections / decided
            result["regression_rate"] = regressions / decided
            result["unchanged_acceptable_rate"] = unchangedAcceptable / decided
            result["unchanged_unacceptable_rate"] = unchangedUnacceptable / decided
            result["unchanged_rate"] = unchanged / decided
            result["transition_rate"] = transitions / decided
            result["net_improvement_rate"] = (corrections - regressions) / decided
            result["initial_acceptable_rate"] = (regressions + unchangedAcceptable) / decided
            result["revised_acceptable_rate"] = (corrections + unchangedAcceptable) / decided
        }
        return result
    }
}
