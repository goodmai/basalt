private let rlaifCells = [
    "choice_matches",
    "shared_ties",
    "option_disagreements",
    "automated_only_ties",
    "human_only_ties",
    "automated_only_abstentions",
    "human_only_abstentions",
    "both_abstentions",
]

private enum RLAIFSource {
    case automated
    case human
}

private enum RLAIFChoice: Equatable {
    case option(String)
    case tie
    case abstain
}

private struct RLAIFEvaluatorRegistry {
    private var sources: [String: RLAIFSource] = [:]
    private var automatedLineages = Set<String>()
    private var humanLineages = Set<String>()

    init(rows: [ManagementJSONValue], selfLineages: Set<String>) throws {
        guard !rows.isEmpty else { throw AuditInputError.invalid }
        for item in rows {
            try register(item.asRow(), selfLineages: selfLineages)
        }
    }

    private mutating func register(_ row: AuditRow, selfLineages: Set<String>) throws {
        try row.fields("id source_type lineage independent")
        let id = try row.text("id")
        let lineage = try row.text("lineage")
        let independent = try row.flag("independent")
        guard sources[id] == nil,
              independent,
              !selfLineages.contains(id),
              !selfLineages.contains(lineage)
        else { throw AuditInputError.invalid }
        switch try row.text("source_type") {
        case "automated":
            guard !humanLineages.contains(lineage) else { throw AuditInputError.invalid }
            automatedLineages.insert(lineage)
            sources[id] = .automated
        case "human":
            guard !automatedLineages.contains(lineage) else { throw AuditInputError.invalid }
            humanLineages.insert(lineage)
            sources[id] = .human
        default:
            throw AuditInputError.invalid
        }
    }

    func requireSource(_ id: String, expected: RLAIFSource) throws {
        guard sources[id] == expected else { throw AuditInputError.invalid }
    }
}

private struct RLAIFTotals {
    var choiceMatches = 0
    var sharedTies = 0
    var optionDisagreements = 0
    var automatedOnlyTies = 0
    var humanOnlyTies = 0
    var automatedOnlyAbstentions = 0
    var humanOnlyAbstentions = 0
    var bothAbstentions = 0
    var automatedTies = 0
    var humanTies = 0
    var automatedEvaluators = Set<String>()
    var humanEvaluators = Set<String>()

    mutating func record(
        _ pair: AuditRow,
        unit: String,
        registry: RLAIFEvaluatorRegistry,
        seen: inout Set<String>
    ) throws {
        try pair.fields("id evaluation_unit options automated human")
        let id = try pair.text("id")
        let options = try pair.ids("options")
        guard seen.insert(id).inserted,
              try pair.text("evaluation_unit") == unit,
              options.count == 2
        else { throw AuditInputError.invalid }
        let optionPair = (options[0], options[1])
        let automated = try parseAutomated(pair.row("automated"), options: optionPair, registry: registry)
        let human = try parseHuman(pair.row("human"), options: optionPair, registry: registry)
        automatedEvaluators.insert(automated.evaluator)
        humanEvaluators.insert(human.evaluator)
        tally(automated: automated.choice, human: human.choice)
    }

    private func parseAutomated(
        _ row: AuditRow,
        options: (String, String),
        registry: RLAIFEvaluatorRegistry
    ) throws -> (evaluator: String, choice: RLAIFChoice) {
        try row.fields("evaluator_id display_a display_b choice reference_leaked")
        let evaluator = try row.text("evaluator_id")
        try registry.requireSource(evaluator, expected: .automated)
        let leaked = try row.flag("reference_leaked")
        guard !leaked else { throw AuditInputError.invalid }
        let choice = try normalizeChoice(row, options: options)
        return (evaluator, choice)
    }

    private func parseHuman(
        _ row: AuditRow,
        options: (String, String),
        registry: RLAIFEvaluatorRegistry
    ) throws -> (evaluator: String, choice: RLAIFChoice) {
        try row.fields("evaluator_id display_a display_b choice withheld_until_scoring")
        let evaluator = try row.text("evaluator_id")
        try registry.requireSource(evaluator, expected: .human)
        guard try row.flag("withheld_until_scoring") else { throw AuditInputError.invalid }
        let choice = try normalizeChoice(row, options: options)
        return (evaluator, choice)
    }

    private func normalizeChoice(
        _ row: AuditRow,
        options: (String, String)
    ) throws -> RLAIFChoice {
        let displayA = try row.text("display_a")
        let displayB = try row.text("display_b")
        let aligned = (displayA == options.0 && displayB == options.1)
            || (displayA == options.1 && displayB == options.0)
        guard aligned else { throw AuditInputError.invalid }
        switch try row.text("choice") {
        case "A": return .option(displayA)
        case "B": return .option(displayB)
        case "tie": return .tie
        case "abstain": return .abstain
        default: throw AuditInputError.invalid
        }
    }

    private mutating func tally(automated: RLAIFChoice, human: RLAIFChoice) {
        if automated == .tie { automatedTies += 1 }
        if human == .tie { humanTies += 1 }
        switch (automated, human) {
        case (.abstain, .abstain): bothAbstentions += 1
        case (.abstain, _): automatedOnlyAbstentions += 1
        case (_, .abstain): humanOnlyAbstentions += 1
        case (.tie, .tie): sharedTies += 1
        case (.tie, .option): automatedOnlyTies += 1
        case (.option, .tie): humanOnlyTies += 1
        case (.option(let left), .option(let right)):
            if left == right { choiceMatches += 1 } else { optionDisagreements += 1 }
        }
    }
}

private struct RLAIFCounts {
    let choiceMatches: Int
    let sharedTies: Int
    let optionDisagreements: Int
    let automatedOnlyTies: Int
    let humanOnlyTies: Int
    let automatedOnlyAbstentions: Int
    let humanOnlyAbstentions: Int
    let bothAbstentions: Int
    let automatedTies: Int
    let humanTies: Int
    let automatedEvaluators: Int
    let humanEvaluators: Int

    init?(table: [String: Double], audit: DiagnosticAudit) {
        let shared = Int(table["shared_ties", default: 0])
        let autoOnlyTie = Int(table["automated_only_ties", default: 0])
        let humanOnlyTie = Int(table["human_only_ties", default: 0])
        let autoOnlyAbstain = Int(table["automated_only_abstentions", default: 0])
        let humanOnlyAbstain = Int(table["human_only_abstentions", default: 0])
        let autoTieMin = shared + autoOnlyTie
        let humanTieMin = shared + humanOnlyTie
        guard let autoTies = audit.count("automated_ties", limit: autoTieMin + humanOnlyAbstain),
              let humanTies = audit.count("human_ties", limit: humanTieMin + autoOnlyAbstain),
              let autoEval = audit.count("automated_evaluators", limit: audit.budget),
              let humanEval = audit.count("human_evaluators", limit: audit.budget),
              autoTies >= autoTieMin,
              humanTies >= humanTieMin,
              autoEval >= 1,
              humanEval >= 1
        else { return nil }
        choiceMatches = Int(table["choice_matches", default: 0])
        sharedTies = shared
        optionDisagreements = Int(table["option_disagreements", default: 0])
        automatedOnlyTies = autoOnlyTie
        humanOnlyTies = humanOnlyTie
        automatedOnlyAbstentions = autoOnlyAbstain
        humanOnlyAbstentions = humanOnlyAbstain
        bothAbstentions = Int(table["both_abstentions", default: 0])
        automatedTies = autoTies
        self.humanTies = humanTies
        automatedEvaluators = autoEval
        humanEvaluators = humanEval
    }
}

extension AuditRecords {
    static func rlaif(_ row: AuditRow) throws -> [String: ComposeScalar] {
        try row.fields("revision evaluation_unit exclusion_rule evaluated_model evaluated_aliases evaluators pairs")
        _ = try row.text("revision")
        let unit = try row.text("evaluation_unit")
        _ = try row.text("exclusion_rule")
        let evaluatedModel = try row.text("evaluated_model")
        var selfLineages: Set<String> = [evaluatedModel]
        for item in try row.list("evaluated_aliases") {
            let alias = try item.asID()
            guard selfLineages.insert(alias).inserted else { throw AuditInputError.invalid }
        }
        let evaluatorRows = try row.list("evaluators")
        let registry = try RLAIFEvaluatorRegistry(
            rows: evaluatorRows,
            selfLineages: selfLineages
        )
        let pairs = try row.list("pairs")
        guard !pairs.isEmpty, pairs.count <= 1_000_000_000 else {
            throw AuditInputError.invalid
        }
        var seen = Set<String>()
        var totals = RLAIFTotals()
        for item in pairs {
            try totals.record(item.asRow(), unit: unit, registry: registry, seen: &seen)
        }
        return [
            "budget": .int(pairs.count),
            "choice_matches": .int(totals.choiceMatches),
            "shared_ties": .int(totals.sharedTies),
            "option_disagreements": .int(totals.optionDisagreements),
            "automated_only_ties": .int(totals.automatedOnlyTies),
            "human_only_ties": .int(totals.humanOnlyTies),
            "automated_only_abstentions": .int(totals.automatedOnlyAbstentions),
            "human_only_abstentions": .int(totals.humanOnlyAbstentions),
            "both_abstentions": .int(totals.bothAbstentions),
            "automated_ties": .int(totals.automatedTies),
            "human_ties": .int(totals.humanTies),
            "automated_evaluators": .int(totals.automatedEvaluators.count),
            "human_evaluators": .int(totals.humanEvaluators.count),
        ]
    }
}

extension DiagnosticAudit {
    func rlaif() -> [String: Double]? {
        guard var table = cells(rlaifCells, extra: 4),
              let summary = RLAIFCounts(table: table, audit: self)
        else { return nil }
        appendRLAIFMetrics(summary, into: &table)
        return table
    }

    private func appendRLAIFMetrics(_ s: RLAIFCounts, into table: inout [String: Double]) {
        let total = Double(budget)
        let missingPairs = s.automatedOnlyAbstentions + s.humanOnlyAbstentions + s.bothAbstentions
        let paired = budget - missingPairs
        let exactAgreements = s.choiceMatches + s.sharedTies
        let disagreements = s.optionDisagreements + s.automatedOnlyTies + s.humanOnlyTies
        let bothDecisive = s.choiceMatches + s.optionDisagreements
        let anyTiePaired = s.sharedTies + s.automatedOnlyTies + s.humanOnlyTies
        let automatedAbstentions = s.automatedOnlyAbstentions + s.bothAbstentions
        let humanAbstentions = s.humanOnlyAbstentions + s.bothAbstentions
        table["automated_evaluators"] = Double(s.automatedEvaluators)
        table["human_evaluators"] = Double(s.humanEvaluators)
        table["automated_decisive"] = Double(budget - automatedAbstentions - s.automatedTies)
        table["automated_ties"] = Double(s.automatedTies)
        table["automated_abstentions"] = Double(automatedAbstentions)
        table["automated_coverage"] = Double(budget - automatedAbstentions) / total
        table["human_decisive"] = Double(budget - humanAbstentions - s.humanTies)
        table["human_ties"] = Double(s.humanTies)
        table["human_abstentions"] = Double(humanAbstentions)
        table["human_coverage"] = Double(budget - humanAbstentions) / total
        table["paired"] = Double(paired)
        table["missing_pairs"] = Double(missingPairs)
        table["paired_coverage"] = Double(paired) / total
        table["exact_agreements"] = Double(exactAgreements)
        table["disagreements"] = Double(disagreements)
        table["both_decisive"] = Double(bothDecisive)
        table["any_tie_paired"] = Double(anyTiePaired)
        if paired > 0 {
            table["exact_agreement"] = Double(exactAgreements) / Double(paired)
            table["disagreement_rate"] = Double(disagreements) / Double(paired)
            table["shared_tie_rate"] = Double(s.sharedTies) / Double(paired)
        }
        if bothDecisive > 0 {
            table["decisive_agreement"] = Double(s.choiceMatches) / Double(bothDecisive)
        }
        if anyTiePaired > 0 {
            table["tie_agreement"] = Double(s.sharedTies) / Double(anyTiePaired)
        }
    }
}
