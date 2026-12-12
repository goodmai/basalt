import Foundation

public struct FrontierMathRepoSnapshot: Sendable, Codable, Equatable {
    public var id: String
    public var lab: FrontierMathLab
    public var repo: String
    public var defaultBranch: String
    public var headSHA: String?
    public var pushedAt: String?
    public var topLevelEntries: [String]
    public var manuscriptTitles: [String]
    public var alphaEvolveProblemStatuses: [String: String]
    public var formalConjectureModules: [String]
    public var superhumanSubdirs: [String]
    public var fetchError: String?

    public init(
        id: String,
        lab: FrontierMathLab,
        repo: String,
        defaultBranch: String = "main",
        headSHA: String? = nil,
        fetchError: String? = nil
    ) {
        self.id = id
        self.lab = lab
        self.repo = repo
        self.defaultBranch = defaultBranch
        self.headSHA = headSHA
        self.pushedAt = nil
        self.topLevelEntries = []
        self.manuscriptTitles = []
        self.alphaEvolveProblemStatuses = [:]
        self.formalConjectureModules = []
        self.superhumanSubdirs = []
        self.fetchError = fetchError
    }

    enum CodingKeys: String, CodingKey {
        case id, lab, repo
        case defaultBranch = "default_branch"
        case headSHA = "head_sha"
        case pushedAt = "pushed_at"
        case topLevelEntries = "top_level_entries"
        case manuscriptTitles = "manuscript_titles"
        case alphaEvolveProblemStatuses = "alphaevolve_problem_statuses"
        case formalConjectureModules = "formal_conjecture_modules"
        case superhumanSubdirs = "superhuman_subdirs"
        case fetchError = "fetch_error"
    }
}

public struct FrontierMathWatchSnapshot: Sendable, Codable, Equatable {
    public var schemaVersion: Int
    public var capturedAt: String
    public var repos: [FrontierMathRepoSnapshot]

    public init(schemaVersion: Int = 1, capturedAt: String, repos: [FrontierMathRepoSnapshot]) {
        self.schemaVersion = schemaVersion
        self.capturedAt = capturedAt
        self.repos = repos.sorted { $0.id < $1.id }
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case capturedAt = "captured_at"
        case repos
    }
}

public enum FrontierMathChangeKind: String, Sendable, Codable, Equatable {
    case addedRepo = "added_repo"
    case removedRepo = "removed_repo"
    case commitUpdated = "commit_updated"
    case pushUpdated = "push_updated"
    case topLevelAdded = "top_level_added"
    case topLevelRemoved = "top_level_removed"
    case manuscriptsAdded = "manuscripts_added"
    case alphaEvolveStatusChanged = "alphaevolve_status_changed"
    case formalConjecturesAdded = "formal_conjectures_added"
    case superhumanAdded = "superhuman_added"
    case fetchWarning = "fetch_warning"
}

public struct FrontierMathRepoChange: Sendable, Codable, Equatable {
    public var repoID: String
    public var repo: String
    public var lab: FrontierMathLab
    public var kind: FrontierMathChangeKind
    public var detail: String
    public var affectedHypotheses: [String]

    public init(
        repoID: String,
        repo: String,
        lab: FrontierMathLab,
        kind: FrontierMathChangeKind,
        detail: String,
        affectedHypotheses: [String]
    ) {
        self.repoID = repoID
        self.repo = repo
        self.lab = lab
        self.kind = kind
        self.detail = detail
        self.affectedHypotheses = affectedHypotheses
    }

    enum CodingKeys: String, CodingKey {
        case repo, lab, kind, detail
        case repoID = "repo_id"
        case affectedHypotheses = "affected_hypotheses"
    }
}

public struct FrontierMathWatchReport: Sendable, Codable, Equatable {
    public var previousCapturedAt: String?
    public var currentCapturedAt: String
    public var filter: FrontierMathLabFilter
    public var trackedCount: Int
    public var changedRepoCount: Int
    public var warningCount: Int
    public var changes: [FrontierMathRepoChange]
    public var affectedHypotheses: [String]
    public var snapshots: [FrontierMathRepoSnapshot]

    public var hasChanges: Bool {
        changes.contains { $0.kind != .fetchWarning }
    }

    enum CodingKeys: String, CodingKey {
        case filter, changes, snapshots
        case previousCapturedAt = "previous_captured_at"
        case currentCapturedAt = "current_captured_at"
        case trackedCount = "tracked_count"
        case changedRepoCount = "changed_repo_count"
        case warningCount = "warning_count"
        case affectedHypotheses = "affected_hypotheses"
    }

    public func encodeJSON() throws -> Data {
        try FrontierMathFileIO.makeEncoder().encode(self)
    }

    public func renderMarkdown() -> String {
        var lines = [
            "# Frontier Math Watch Report (#1310)",
            "",
            "- Filter: `\(filter.rawValue)` | Tracked: \(trackedCount) | Changed repos: \(changedRepoCount) | Warnings: \(warningCount)",
            "- Previous snapshot: `\(previousCapturedAt ?? "none (baseline)")`",
            "- Current snapshot: `\(currentCapturedAt)`",
        ]
        if !affectedHypotheses.isEmpty {
            lines.append("- Affected #1310 hypotheses: \(affectedHypotheses.map { "`\($0)`" }.joined(separator: ", "))")
        }
        lines.append("")
        if changes.isEmpty {
            lines.append("No repository updates detected.")
        } else {
            lines.append("| Repository | Lab | Change | Detail | Hypotheses |")
            lines.append("|---|---|---|---|---|")
            for change in changes {
                let hyps = change.affectedHypotheses.joined(separator: ", ")
                let escaped = change.detail.replacingOccurrences(of: "|", with: "\\|")
                lines.append("| `\(change.repo)` | \(change.lab.displayName) | `\(change.kind.rawValue)` | \(escaped) | \(hyps) |")
            }
        }
        lines.append("")
        lines.append("| Repository | Branch | HEAD | Pushed | Entries | Status |")
        lines.append("|---|---|---|---|---|---|")
        for snap in snapshots {
            let shortSHA = snap.headSHA.map { String($0.prefix(10)) } ?? "-"
            let pushed = snap.pushedAt ?? "-"
            let status = snap.fetchError.map { "warn: \($0)" } ?? "ok"
            lines.append("| `\(snap.repo)` | `\(snap.defaultBranch)` | `\(shortSHA)` | \(pushed) | \(snap.topLevelEntries.count) | \(status) |")
        }
        return lines.joined(separator: "\n")
    }
}

public enum FrontierMathWatchDiff {
    public static func diff(
        previous: FrontierMathWatchSnapshot?,
        current: FrontierMathWatchSnapshot,
        filter: FrontierMathLabFilter = .all
    ) -> FrontierMathWatchReport {
        let currentRepos = current.repos.filter { filter.matches($0.lab) }.sorted { $0.id < $1.id }
        let prevList = (previous?.repos ?? []).filter { filter.matches($0.lab) }
        let prevByID = Dictionary(prevList.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        let currByID = Dictionary(currentRepos.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        var changes: [FrontierMathRepoChange] = []
        for snap in currentRepos {
            let tags = hypothesisTags(for: snap.id)
            if let prev = prevByID[snap.id] {
                changes += diffExisting(previous: prev, current: snap, tags: tags)
            } else {
                changes += diffAdded(current: snap, isBaseline: previous == nil, tags: tags)
            }
        }
        for prev in prevList.sorted(by: { $0.id < $1.id }) where currByID[prev.id] == nil {
            changes.append(FrontierMathRepoChange(
                repoID: prev.id, repo: prev.repo, lab: prev.lab,
                kind: .removedRepo, detail: "repository no longer present in tracked snapshot",
                affectedHypotheses: hypothesisTags(for: prev.id)
            ))
        }
        let nonWarning = changes.filter { $0.kind != .fetchWarning }
        let changedRepoCount = Set(nonWarning.map(\.repoID)).count
        let warningCount = changes.count - nonWarning.count
        let affected = Array(Set(nonWarning.flatMap(\.affectedHypotheses))).sorted()
        return FrontierMathWatchReport(
            previousCapturedAt: previous?.capturedAt,
            currentCapturedAt: current.capturedAt,
            filter: filter,
            trackedCount: currentRepos.count,
            changedRepoCount: changedRepoCount,
            warningCount: warningCount,
            changes: changes,
            affectedHypotheses: affected,
            snapshots: currentRepos
        )
    }

    private static func diffAdded(
        current: FrontierMathRepoSnapshot,
        isBaseline: Bool,
        tags: [String]
    ) -> [FrontierMathRepoChange] {
        var out: [FrontierMathRepoChange] = []
        if let err = current.fetchError {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .fetchWarning, detail: err, affectedHypotheses: tags
            ))
            return out
        }
        let shaLabel = current.headSHA.map { String($0.prefix(10)) } ?? "unknown"
        let prefix = isBaseline ? "baseline initialized" : "new tracked repository"
        let detail = "\(prefix) (branch: \(current.defaultBranch), sha: \(shaLabel), entries: \(current.topLevelEntries.count))"
        out.append(FrontierMathRepoChange(
            repoID: current.id, repo: current.repo, lab: current.lab,
            kind: .addedRepo, detail: detail, affectedHypotheses: tags
        ))
        return out
    }

    private static func diffExisting(
        previous: FrontierMathRepoSnapshot,
        current: FrontierMathRepoSnapshot,
        tags: [String]
    ) -> [FrontierMathRepoChange] {
        if let err = current.fetchError {
            return [FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .fetchWarning, detail: err, affectedHypotheses: tags
            )]
        }
        var out: [FrontierMathRepoChange] = []
        appendCommitOrPushChanges(previous: previous, current: current, tags: tags, into: &out)
        appendDirectoryChanges(previous: previous, current: current, tags: tags, into: &out)
        appendArtifactChanges(previous: previous, current: current, tags: tags, into: &out)
        return out
    }

    private static func appendCommitOrPushChanges(
        previous: FrontierMathRepoSnapshot,
        current: FrontierMathRepoSnapshot,
        tags: [String],
        into out: inout [FrontierMathRepoChange]
    ) {
        if let currSHA = current.headSHA, currSHA != previous.headSHA {
            let prevShort = previous.headSHA.map { String($0.prefix(10)) } ?? "none"
            let currShort = String(currSHA.prefix(10))
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .commitUpdated, detail: "HEAD \(prevShort) -> \(currShort)", affectedHypotheses: tags
            ))
        } else if let currPush = current.pushedAt, currPush != previous.pushedAt {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .pushUpdated, detail: "pushed_at \(previous.pushedAt ?? "none") -> \(currPush)", affectedHypotheses: tags
            ))
        }
    }

    private static func appendDirectoryChanges(
        previous: FrontierMathRepoSnapshot,
        current: FrontierMathRepoSnapshot,
        tags: [String],
        into out: inout [FrontierMathRepoChange]
    ) {
        let prevSet = Set(previous.topLevelEntries)
        let currSet = Set(current.topLevelEntries)
        let added = currSet.subtracting(prevSet).sorted()
        if !added.isEmpty {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .topLevelAdded, detail: "added entries: \(added.joined(separator: ", "))", affectedHypotheses: tags
            ))
        }
        let removed = prevSet.subtracting(currSet).sorted()
        if !removed.isEmpty {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .topLevelRemoved, detail: "removed entries: \(removed.joined(separator: ", "))", affectedHypotheses: tags
            ))
        }
    }

    private static func appendArtifactChanges(
        previous: FrontierMathRepoSnapshot,
        current: FrontierMathRepoSnapshot,
        tags: [String],
        into out: inout [FrontierMathRepoChange]
    ) {
        let addedManuscripts = Set(current.manuscriptTitles).subtracting(previous.manuscriptTitles).sorted()
        if !addedManuscripts.isEmpty {
            let detail = "+\(addedManuscripts.count) manuscripts (total \(current.manuscriptTitles.count)): \(addedManuscripts.prefix(4).joined(separator: "; "))"
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .manuscriptsAdded, detail: detail, affectedHypotheses: tags
            ))
        }
        var statusDeltas: [String] = []
        for key in current.alphaEvolveProblemStatuses.keys.sorted() {
            let newVal = current.alphaEvolveProblemStatuses[key] ?? ""
            if previous.alphaEvolveProblemStatuses[key] != newVal {
                statusDeltas.append("\(key)=\(newVal)")
            }
        }
        if !statusDeltas.isEmpty {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .alphaEvolveStatusChanged, detail: "status.json updated: \(statusDeltas.prefix(5).joined(separator: ", "))",
                affectedHypotheses: tags
            ))
        }
        let addedConjectures = Set(current.formalConjectureModules).subtracting(previous.formalConjectureModules).sorted()
        if !addedConjectures.isEmpty {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .formalConjecturesAdded, detail: "new FormalConjectures: \(addedConjectures.prefix(6).joined(separator: ", "))",
                affectedHypotheses: tags
            ))
        }
        let addedSuperhuman = Set(current.superhumanSubdirs).subtracting(previous.superhumanSubdirs).sorted()
        if !addedSuperhuman.isEmpty {
            out.append(FrontierMathRepoChange(
                repoID: current.id, repo: current.repo, lab: current.lab,
                kind: .superhumanAdded, detail: "new superhuman entries: \(addedSuperhuman.prefix(6).joined(separator: ", "))",
                affectedHypotheses: tags
            ))
        }
    }

    private static func hypothesisTags(for repoID: String) -> [String] {
        FrontierMathRepoCatalog.entry(id: repoID)?.hypothesisTags ?? ["H-Q1"]
    }
}
