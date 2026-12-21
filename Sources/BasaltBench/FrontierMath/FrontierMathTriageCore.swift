import Foundation

public enum FrontierMathHypothesisAxis: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case quantization
    case inference
    case trainingDistillation = "training_distillation"
    case modelSurgery = "model_surgery"
    case metalKernels = "metal_kernels"
    case continuousWatch = "continuous_watch"

    public var displayName: String {
        switch self {
        case .quantization: "Quantization"
        case .inference: "Inference"
        case .trainingDistillation: "Training & Distillation"
        case .modelSurgery: "Model Surgery"
        case .metalKernels: "Metal Kernels"
        case .continuousWatch: "Continuous Watch"
        }
    }
}

public enum FrontierMathTriagePriority: String, Sendable, Codable, CaseIterable, Comparable, Equatable, Hashable {
    case p0
    case p1
    case p2

    private var sortRank: Int {
        switch self {
        case .p0: 0
        case .p1: 1
        case .p2: 2
        }
    }

    public var displayLabel: String {
        switch self {
        case .p0: "P0"
        case .p1: "P1"
        case .p2: "P2"
        }
    }

    public static func < (lhs: FrontierMathTriagePriority, rhs: FrontierMathTriagePriority) -> Bool {
        lhs.sortRank < rhs.sortRank
    }
}

public struct FrontierMathRepoTriageProfile: Sendable, Codable, Equatable {
    public var basePriority: FrontierMathTriagePriority
    public var axes: [FrontierMathHypothesisAxis]
    public var hypothesisIDs: [String]
    public var relatedIssues: [String]
    public var recommendedAction: String

    public init(
        basePriority: FrontierMathTriagePriority,
        axes: [FrontierMathHypothesisAxis],
        hypothesisIDs: [String],
        relatedIssues: [String],
        recommendedAction: String
    ) {
        self.basePriority = basePriority
        self.axes = axes
        self.hypothesisIDs = hypothesisIDs
        self.relatedIssues = relatedIssues
        self.recommendedAction = recommendedAction
    }

    enum CodingKeys: String, CodingKey {
        case axes
        case basePriority = "base_priority"
        case hypothesisIDs = "hypothesis_ids"
        case relatedIssues = "related_issues"
        case recommendedAction = "recommended_action"
    }
}

public struct FrontierMathTriageItem: Sendable, Codable, Equatable {
    public var repoFullName: String
    public var lab: FrontierMathLab
    public var changeKind: FrontierMathChangeKind
    public var priority: FrontierMathTriagePriority
    public var axes: [FrontierMathHypothesisAxis]
    public var hypothesisIDs: [String]
    public var relatedIssues: [String]
    public var recommendedAction: String
    public var dedupKey: String

    enum CodingKeys: String, CodingKey {
        case lab, priority, axes
        case repoFullName = "repo_full_name"
        case changeKind = "change_kind"
        case hypothesisIDs = "hypothesis_ids"
        case relatedIssues = "related_issues"
        case recommendedAction = "recommended_action"
        case dedupKey = "dedup_key"
    }
}

public struct FrontierMathTriageBrief: Sendable, Codable, Equatable {
    public var generatedAtISO8601: String
    public var changedRepoCount: Int
    public var items: [FrontierMathTriageItem]
    public var markdownSummary: String

    public init(
        generatedAtISO8601: String,
        changedRepoCount: Int,
        items: [FrontierMathTriageItem],
        markdownSummary: String
    ) {
        self.generatedAtISO8601 = generatedAtISO8601
        self.changedRepoCount = changedRepoCount
        self.items = items
        self.markdownSummary = markdownSummary
    }

    public func encodeJSON() throws -> Data {
        try FrontierMathFileIO.makeEncoder().encode(self)
    }

    enum CodingKeys: String, CodingKey {
        case items
        case generatedAtISO8601 = "generated_at_iso8601"
        case changedRepoCount = "changed_repo_count"
        case markdownSummary = "markdown_summary"
    }
}

public enum FrontierMathTriageEngine {
    public static func generateBrief(
        from report: FrontierMathWatchReport,
        generatedAtISO8601: String? = nil
    ) -> FrontierMathTriageBrief {
        let timestamp = resolveTimestamp(override: generatedAtISO8601, fallback: report.currentCapturedAt)
        var snapshotByRepo: [String: FrontierMathRepoSnapshot] = [:]
        for snapshot in report.snapshots {
            snapshotByRepo[normalizedRepoKey(snapshot.repo)] = snapshot
        }
        var deduped: [String: FrontierMathTriageItem] = [:]
        for change in report.changes where change.kind != .fetchWarning {
            let snap = snapshotByRepo[normalizedRepoKey(change.repo)]
            let candidate = buildItem(from: change, snapshot: snap)
            if let existing = deduped[candidate.dedupKey] {
                deduped[candidate.dedupKey] = mergeItems(existing, candidate)
            } else {
                deduped[candidate.dedupKey] = candidate
            }
        }
        let sortedItems = sortItems(Array(deduped.values))
        let changedCount = Set(sortedItems.map { normalizedRepoKey($0.repoFullName) }).count
        let markdown = renderMarkdown(
            generatedAtISO8601: timestamp,
            changedRepoCount: changedCount,
            items: sortedItems
        )
        return FrontierMathTriageBrief(
            generatedAtISO8601: timestamp,
            changedRepoCount: changedCount,
            items: sortedItems,
            markdownSummary: markdown
        )
    }

    public static func profile(for repoFullName: String) -> FrontierMathRepoTriageProfile {
        let key = normalizedRepoKey(repoFullName)
        if let profile = catalogProfiles[key] {
            return profile
        }
        let fallbackTags = FrontierMathRepoCatalog.entry(repo: repoFullName)?.hypothesisTags ?? ["H-Q1"]
        let hypotheses = mergeOrderedStrings(fallbackTags, ["H-W1"])
        let axes = inferAxes(from: hypotheses)
        let issues = inferIssues(from: axes)
        return FrontierMathRepoTriageProfile(
            basePriority: .p2,
            axes: axes,
            hypothesisIDs: hypotheses,
            relatedIssues: issues,
            recommendedAction: "Inspect upstream diff in \(repoFullName) and map affected artifacts to #1310 benchmark adapters."
        )
    }

    public static func renderMarkdown(
        generatedAtISO8601: String,
        changedRepoCount: Int,
        items: [FrontierMathTriageItem]
    ) -> String {
        var lines = [
            "# Frontier Math Diff Triage Brief (#1310 / H-W1)",
            "",
            "- Generated at: `\(generatedAtISO8601)`",
            "- Changed repositories: \(changedRepoCount)",
            "- Triage items: \(items.count)",
        ]
        if items.isEmpty {
            lines.append("")
            lines.append("No upstream frontier math repository diffs require triage.")
            return lines.joined(separator: "\n")
        }
        let allIssues = Array(Set(items.flatMap(\.relatedIssues))).sorted()
        if !allIssues.isEmpty {
            let formatted = allIssues.map { "`\($0)`" }.joined(separator: ", ")
            lines.append("- Related issues: \(formatted)")
        }
        lines.append("")
        lines.append("| Priority | Repository | Lab | Change | Axes | Hypotheses | Issues | Action |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for item in items {
            let axesText = item.axes.map(\.rawValue).joined(separator: ", ")
            let hypsText = item.hypothesisIDs.joined(separator: ", ")
            let issuesText = item.relatedIssues.joined(separator: ", ")
            let escapedAction = escapeMarkdownCell(item.recommendedAction)
            lines.append(
                "| `\(item.priority.displayLabel)` | `\(item.repoFullName)` | \(item.lab.displayName) | `\(item.changeKind.rawValue)` | \(axesText) | \(hypsText) | \(issuesText) | \(escapedAction) |"
            )
        }
        return lines.joined(separator: "\n")
    }
}

extension FrontierMathTriageEngine {
    static let catalogProfiles: [String: FrontierMathRepoTriageProfile] = [
        "openai/math": FrontierMathRepoTriageProfile(
            basePriority: .p0,
            axes: [.quantization, .inference, .trainingDistillation, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-T1", "H-K1", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1307", "#1308", "#1310"],
            recommendedAction: "Sync OpenAI math preprints and reasoning traces, re-run H-Q1/H-I2 quant and verifier checks, and refresh distillation corpus."
        ),
        "openai/prm800k": FrontierMathRepoTriageProfile(
            basePriority: .p1,
            axes: [.quantization, .inference, .trainingDistillation, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q1", "H-I1", "H-T1", "H-K2", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1307", "#1308", "#1310"],
            recommendedAction: "Validate PRM800K grading updates, refresh step-verifier benchmark parity, and check distillation labels."
        ),
        "anthropics/formal-math": FrontierMathRepoTriageProfile(
            basePriority: .p0,
            axes: [.quantization, .inference, .modelSurgery, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q2", "H-I2", "H-S1", "H-K1", "H-K2", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1308", "#1310", "#1340"],
            recommendedAction: "Run Anthropic Formal Math Lean comparator regression, verify H-Q2/H-I2 formal-proof pass rate, and inspect H-S1 circuit deltas."
        ),
        "anthropics/fermats-last-theorem": FrontierMathRepoTriageProfile(
            basePriority: .p1,
            axes: [.quantization, .inference, .modelSurgery, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q2", "H-I2", "H-S1", "H-K1", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1308", "#1310", "#1340"],
            recommendedAction: "Audit FLT Lean module changes against H-Q2/H-I2 proof-completion baselines and check model surgery steering stability."
        ),
        "google-deepmind/superhuman": FrontierMathRepoTriageProfile(
            basePriority: .p0,
            axes: [.quantization, .inference, .trainingDistillation, .modelSurgery, .continuousWatch],
            hypothesisIDs: ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-T1", "H-S1", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1307", "#1310", "#1340"],
            recommendedAction: "Re-run IMOBench and Aletheia verifier loop benchmarks across quantized checkpoints and inspect failure traces."
        ),
        "google-deepmind/alphaevolve": FrontierMathRepoTriageProfile(
            basePriority: .p0,
            axes: [.inference, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-I1", "H-K1", "H-K2", "H-W1"],
            relatedIssues: ["#1302", "#1308", "#1310"],
            recommendedAction: "Inspect new AlphaEvolve matmul tensor decompositions for KernelIR (#1308) Metal kernel admission and parity tests."
        ),
        "google-deepmind/alphaevolve_repository_of_problems": FrontierMathRepoTriageProfile(
            basePriority: .p1,
            axes: [.quantization, .inference, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q1", "H-I1", "H-K1", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1308", "#1310"],
            recommendedAction: "Diff AlphaEvolve problem status.json bounds and update math-frontier evolutionary search benchmarks."
        ),
        "google-deepmind/formal-conjectures": FrontierMathRepoTriageProfile(
            basePriority: .p1,
            axes: [.quantization, .inference, .modelSurgery, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q2", "H-I2", "H-S1", "H-K1", "H-K2", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1308", "#1310", "#1340"],
            recommendedAction: "Ingest new FormalConjectures Lean modules and schedule H-I2 theorem-proving and H-S1 surgery evaluations."
        ),
        "google-deepmind/alphageometry2": FrontierMathRepoTriageProfile(
            basePriority: .p2,
            axes: [.quantization, .inference, .metalKernels, .continuousWatch],
            hypothesisIDs: ["H-Q1", "H-I2", "H-K2", "H-W1"],
            relatedIssues: ["#1298", "#1302", "#1308", "#1310"],
            recommendedAction: "Verify IMO-AG-30 geometry problem updates against H-Q1/H-I2 symbolic-neural reasoning pipelines."
        ),
    ]
}

extension FrontierMathTriageEngine {
    private static func buildItem(
        from change: FrontierMathRepoChange,
        snapshot: FrontierMathRepoSnapshot?
    ) -> FrontierMathTriageItem {
        let canonicalRepo = FrontierMathRepoCatalog.entry(repo: change.repo)?.repo ?? change.repo
        let repoProfile = profile(for: canonicalRepo)
        let priority = resolvePriority(base: repoProfile.basePriority, kind: change.kind)
        let hypotheses = mergeOrderedStrings(repoProfile.hypothesisIDs, change.affectedHypotheses)
        let axes = mergeAxes(repoProfile.axes, inferAxes(from: hypotheses))
        let issues = Array(Set(repoProfile.relatedIssues).union(inferIssues(from: axes))).sorted()
        let key = makeDedupKey(repo: canonicalRepo, change: change, snapshot: snapshot)
        return FrontierMathTriageItem(
            repoFullName: canonicalRepo,
            lab: change.lab,
            changeKind: change.kind,
            priority: priority,
            axes: axes,
            hypothesisIDs: hypotheses,
            relatedIssues: issues,
            recommendedAction: repoProfile.recommendedAction,
            dedupKey: key
        )
    }

    private static func mergeItems(
        _ lhs: FrontierMathTriageItem,
        _ rhs: FrontierMathTriageItem
    ) -> FrontierMathTriageItem {
        let winner = changeKindRank(rhs.changeKind) < changeKindRank(lhs.changeKind) ? rhs : lhs
        let priority = min(lhs.priority, rhs.priority)
        let axes = mergeAxes(lhs.axes, rhs.axes)
        let hypotheses = mergeOrderedStrings(lhs.hypothesisIDs, rhs.hypothesisIDs)
        let issues = Array(Set(lhs.relatedIssues).union(rhs.relatedIssues)).sorted()
        return FrontierMathTriageItem(
            repoFullName: winner.repoFullName,
            lab: winner.lab,
            changeKind: winner.changeKind,
            priority: priority,
            axes: axes,
            hypothesisIDs: hypotheses,
            relatedIssues: issues,
            recommendedAction: winner.recommendedAction,
            dedupKey: lhs.dedupKey
        )
    }

    private static func resolvePriority(
        base: FrontierMathTriagePriority,
        kind: FrontierMathChangeKind
    ) -> FrontierMathTriagePriority {
        switch kind {
        case .manuscriptsAdded, .superhumanAdded, .alphaEvolveStatusChanged, .formalConjecturesAdded:
            base == .p2 ? .p1 : base
        case .pushUpdated, .fetchWarning:
            .p2
        case .addedRepo, .removedRepo, .commitUpdated, .topLevelAdded, .topLevelRemoved:
            base
        }
    }

    private static func changeKindRank(_ kind: FrontierMathChangeKind) -> Int {
        switch kind {
        case .manuscriptsAdded, .superhumanAdded, .alphaEvolveStatusChanged, .formalConjecturesAdded: 0
        case .addedRepo, .removedRepo: 1
        case .commitUpdated: 2
        case .topLevelAdded, .topLevelRemoved: 3
        case .pushUpdated: 4
        case .fetchWarning: 5
        }
    }

    private static func sortItems(_ items: [FrontierMathTriageItem]) -> [FrontierMathTriageItem] {
        items.sorted { lhs, rhs in
            if lhs.priority != rhs.priority {
                return lhs.priority < rhs.priority
            }
            if lhs.repoFullName != rhs.repoFullName {
                return lhs.repoFullName < rhs.repoFullName
            }
            return lhs.dedupKey < rhs.dedupKey
        }
    }
}

extension FrontierMathTriageEngine {
    private static func resolveTimestamp(override: String?, fallback: String) -> String {
        if let value = override?.trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty {
            return value
        }
        let cleaned = fallback.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleaned.isEmpty {
            return cleaned
        }
        return Date.now.ISO8601Format()
    }

    private static func normalizedRepoKey(_ repo: String) -> String {
        repo.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static func makeDedupKey(
        repo: String,
        change: FrontierMathRepoChange,
        snapshot: FrontierMathRepoSnapshot?
    ) -> String {
        let repoKey = normalizedRepoKey(repo)
        let detailToken = extractRevisionToken(from: change.detail)
        let snapSHA = snapshot?.headSHA?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let revision: String
        if let sha = snapSHA, !sha.isEmpty {
            if let token = detailToken, !sha.hasPrefix(token), !token.hasPrefix(sha) {
                revision = token
            } else {
                revision = sha
            }
        } else if let token = detailToken {
            revision = token
        } else if let pushed = snapshot?.pushedAt?.trimmingCharacters(in: .whitespacesAndNewlines), !pushed.isEmpty {
            revision = pushed.lowercased()
        } else {
            let trimmed = change.detail.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            revision = trimmed.isEmpty ? change.kind.rawValue : trimmed
        }
        return "\(repoKey)|\(revision)"
    }

    private static func extractRevisionToken(from detail: String) -> String? {
        if let range = detail.range(of: "->", options: .backwards) {
            return firstRevisionWord(in: detail[range.upperBound...])
        }
        let lowered = detail.lowercased()
        for marker in ["sha:", "tag:", "release:"] {
            if let range = lowered.range(of: marker) {
                return firstRevisionWord(in: lowered[range.upperBound...])
            }
        }
        return nil
    }

    private static func firstRevisionWord(in slice: Substring) -> String? {
        let trimmed = slice.trimmingCharacters(in: .whitespacesAndNewlines)
        let separators = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ",);"))
        let token = trimmed.components(separatedBy: separators).first ?? ""
        let normalized = token.trimmingCharacters(in: CharacterSet(charactersIn: "`\"'")).lowercased()
        return normalized.isEmpty ? nil : normalized
    }

    private static func inferAxes(from hypotheses: [String]) -> [FrontierMathHypothesisAxis] {
        var result: Set<FrontierMathHypothesisAxis> = [.continuousWatch]
        for tag in hypotheses {
            let upper = tag.uppercased()
            if upper.hasPrefix("H-Q") { result.insert(.quantization) }
            if upper.hasPrefix("H-I") { result.insert(.inference) }
            if upper.hasPrefix("H-T") { result.insert(.trainingDistillation) }
            if upper.hasPrefix("H-S") { result.insert(.modelSurgery) }
            if upper.hasPrefix("H-K") { result.insert(.metalKernels) }
            if upper.hasPrefix("H-W") { result.insert(.continuousWatch) }
        }
        return FrontierMathHypothesisAxis.allCases.filter { result.contains($0) }
    }

    private static func inferIssues(from axes: [FrontierMathHypothesisAxis]) -> [String] {
        var issues: Set<String> = ["#1310"]
        for axis in axes {
            switch axis {
            case .quantization: issues.insert("#1298")
            case .inference: issues.insert("#1302")
            case .trainingDistillation: issues.insert("#1307")
            case .modelSurgery: issues.insert("#1340")
            case .metalKernels: issues.insert("#1308")
            case .continuousWatch: issues.insert("#1310")
            }
        }
        return Array(issues).sorted()
    }

    private static func mergeAxes(
        _ lhs: [FrontierMathHypothesisAxis],
        _ rhs: [FrontierMathHypothesisAxis]
    ) -> [FrontierMathHypothesisAxis] {
        let combined = Set(lhs).union(rhs)
        return FrontierMathHypothesisAxis.allCases.filter { combined.contains($0) }
    }

    private static func mergeOrderedStrings(_ lhs: [String], _ rhs: [String]) -> [String] {
        var seen: Set<String> = []
        var out: [String] = []
        for value in lhs + rhs {
            if seen.insert(value).inserted {
                out.append(value)
            }
        }
        return out
    }

    private static func escapeMarkdownCell(_ text: String) -> String {
        text
            .replacingOccurrences(of: "|", with: "\\|")
            .replacingOccurrences(of: "\n", with: " ")
    }
}
