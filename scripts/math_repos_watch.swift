#!/usr/bin/env swift
import Darwin
import Foundation

enum WatchScriptError: Error, CustomStringConvertible {
    case usage(String)
    case ioFailure(String)
    case invalidSnapshot(String)

    var description: String {
        switch self {
        case .usage(let msg): "Usage error: \(msg)"
        case .ioFailure(let msg): "I/O error: \(msg)"
        case .invalidSnapshot(let msg): "Invalid snapshot: \(msg)"
        }
    }
}

enum LabFilter: String, CaseIterable, Codable {
    case all, openai, anthropic, deepmind

    func matches(_ lab: String) -> Bool {
        switch self {
        case .all: true
        case .openai: lab == "openai"
        case .anthropic: lab == "anthropic"
        case .deepmind: lab == "google-deepmind"
        }
    }
}

struct CatalogEntry: Codable, Equatable {
    let id: String
    let lab: String
    let repo: String
    let license: String
    let trackedArtifacts: [String]
    let hypothesisTags: [String]

    enum CodingKeys: String, CodingKey {
        case id, lab, repo, license
        case trackedArtifacts = "tracked_artifacts"
        case hypothesisTags = "hypothesis_tags"
    }
}

struct RepoSnapshot: Codable, Equatable {
    var id: String
    var lab: String
    var repo: String
    var defaultBranch: String
    var headSHA: String?
    var pushedAt: String?
    var topLevelEntries: [String]
    var manuscriptTitles: [String]
    var alphaEvolveProblemStatuses: [String: String]
    var formalConjectureModules: [String]
    var superhumanSubdirs: [String]
    var fetchError: String?

    init(
        id: String,
        lab: String,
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

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        lab = try c.decode(String.self, forKey: .lab)
        repo = try c.decode(String.self, forKey: .repo)
        defaultBranch = try c.decodeIfPresent(String.self, forKey: .defaultBranch) ?? "main"
        headSHA = try c.decodeIfPresent(String.self, forKey: .headSHA)
        pushedAt = try c.decodeIfPresent(String.self, forKey: .pushedAt)
        topLevelEntries = try c.decodeIfPresent([String].self, forKey: .topLevelEntries) ?? []
        manuscriptTitles = try c.decodeIfPresent([String].self, forKey: .manuscriptTitles) ?? []
        alphaEvolveProblemStatuses = try c.decodeIfPresent([String: String].self, forKey: .alphaEvolveProblemStatuses) ?? [:]
        formalConjectureModules = try c.decodeIfPresent([String].self, forKey: .formalConjectureModules) ?? []
        superhumanSubdirs = try c.decodeIfPresent([String].self, forKey: .superhumanSubdirs) ?? []
        fetchError = try c.decodeIfPresent(String.self, forKey: .fetchError)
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

struct WatchSnapshot: Codable, Equatable {
    var schemaVersion: Int
    var capturedAt: String
    var repos: [RepoSnapshot]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case capturedAt = "captured_at"
        case repos
    }
}

struct RepoChange: Codable, Equatable {
    let repoID: String
    let repo: String
    let lab: String
    let kind: String
    let detail: String
    let affectedHypotheses: [String]

    enum CodingKeys: String, CodingKey {
        case repo, lab, kind, detail
        case repoID = "repo_id"
        case affectedHypotheses = "affected_hypotheses"
    }
}

struct WatchReport: Codable, Equatable {
    let previousCapturedAt: String?
    let currentCapturedAt: String
    let filter: LabFilter
    let trackedCount: Int
    let changedRepoCount: Int
    let warningCount: Int
    let changes: [RepoChange]
    let affectedHypotheses: [String]
    let missingCatalogRepos: [String]
    let snapshots: [RepoSnapshot]

    enum CodingKeys: String, CodingKey {
        case filter, changes, snapshots
        case previousCapturedAt = "previous_captured_at"
        case currentCapturedAt = "current_captured_at"
        case trackedCount = "tracked_count"
        case changedRepoCount = "changed_repo_count"
        case warningCount = "warning_count"
        case affectedHypotheses = "affected_hypotheses"
        case missingCatalogRepos = "missing_catalog_repos"
    }
}

let trackedCatalog: [CatalogEntry] = [
    CatalogEntry(id: "openai-math", lab: "openai", repo: "openai/math", license: "Apache-2.0", trackedArtifacts: ["CONTENTS.md", "preprints", "lean", "reasoning_traces"], hypothesisTags: ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-T2", "H-K1"]),
    CatalogEntry(id: "openai-prm800k", lab: "openai", repo: "openai/prm800k", license: "MIT", trackedArtifacts: ["prm800k/data", "prm800k/grading"], hypothesisTags: ["H-Q1", "H-I1", "H-T1", "H-K2"]),
    CatalogEntry(id: "anthropic-formal-math", lab: "anthropic", repo: "anthropics/formal-math", license: "Apache-2.0", trackedArtifacts: ["README.md", "formalization.yaml", "Challenge.lean", "Solution.lean", "comparator"], hypothesisTags: ["H-Q2", "H-Q3", "H-I2", "H-I3", "H-S1", "H-S2", "H-K1", "H-K2"]),
    CatalogEntry(id: "anthropic-fermats-last-theorem", lab: "anthropic", repo: "anthropics/fermats-last-theorem", license: "Apache-2.0", trackedArtifacts: ["README.md", "lakefile.toml", "FLT"], hypothesisTags: ["H-Q2", "H-I2", "H-T2", "H-K1"]),
    CatalogEntry(id: "deepmind-superhuman", lab: "google-deepmind", repo: "google-deepmind/superhuman", license: "Apache-2.0", trackedArtifacts: ["imobench", "aletheia"], hypothesisTags: ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-T1"]),
    CatalogEntry(id: "deepmind-alphaevolve", lab: "google-deepmind", repo: "google-deepmind/alphaevolve", license: "Apache-2.0", trackedArtifacts: ["matmul_tensor_decompositions", "omega"], hypothesisTags: ["H-I1", "H-T3", "H-K1", "H-K2"]),
    CatalogEntry(id: "deepmind-alphaevolve-problems", lab: "google-deepmind", repo: "google-deepmind/alphaevolve_repository_of_problems", license: "Apache-2.0", trackedArtifacts: ["status.json", "problems"], hypothesisTags: ["H-Q1", "H-I1", "H-K1"]),
    CatalogEntry(id: "deepmind-formal-conjectures", lab: "google-deepmind", repo: "google-deepmind/formal-conjectures", license: "Apache-2.0", trackedArtifacts: ["FormalConjectures", "lakefile.toml"], hypothesisTags: ["H-Q2", "H-I2", "H-T2", "H-K1", "H-K2"]),
    CatalogEntry(id: "deepmind-alphageometry2", lab: "google-deepmind", repo: "google-deepmind/alphageometry2", license: "Apache-2.0", trackedArtifacts: ["README.md", "imo_ag_30.txt"], hypothesisTags: ["H-Q1", "H-I2", "H-K2"]),
]

enum WatchEngine {
    static func tags(for repoID: String) -> [String] {
        trackedCatalog.first(where: { $0.id == repoID })?.hypothesisTags ?? ["H-Q1"]
    }

    static func readRegularFile(at path: String, maxBytes: Int = 32 * 1024 * 1024) throws -> Data {
        var st = stat()
        guard Darwin.lstat(path, &st) == 0 else {
            throw WatchScriptError.ioFailure("cannot stat '\(path)': \(String(cString: strerror(errno)))")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG else {
            throw WatchScriptError.ioFailure("path '\(path)' must be a regular non-symlink file")
        }
        guard st.st_size <= maxBytes else {
            throw WatchScriptError.ioFailure("file '\(path)' exceeds \(maxBytes) bytes")
        }
        let handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
        defer { try? handle.close() }
        return handle.readDataToEndOfFile()
    }

    static func loadSnapshot(at path: String) throws -> WatchSnapshot {
        let data = try readRegularFile(at: path)
        do {
            return try JSONDecoder().decode(WatchSnapshot.self, from: data)
        } catch {
            throw WatchScriptError.invalidSnapshot("'\(path)': \(error.localizedDescription)")
        }
    }

    static func diff(previous: WatchSnapshot?, current: WatchSnapshot, filter: LabFilter) -> WatchReport {
        let currRepos = current.repos.filter { filter.matches($0.lab) }.sorted { $0.id < $1.id }
        let prevRepos = (previous?.repos ?? []).filter { filter.matches($0.lab) }
        let prevByID = Dictionary(prevRepos.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        let currByID = Dictionary(currRepos.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        var changes: [RepoChange] = []
        for snap in currRepos {
            let hyps = tags(for: snap.id)
            changes += prevByID[snap.id].map { diffExisting($0, snap, tags: hyps) }
                ?? diffAdded(snap, isBaseline: previous == nil, tags: hyps)
        }
        for prev in prevRepos.sorted(by: { $0.id < $1.id }) where currByID[prev.id] == nil {
            changes.append(RepoChange(repoID: prev.id, repo: prev.repo, lab: prev.lab, kind: "removed_repo", detail: "repository no longer present in tracked snapshot", affectedHypotheses: tags(for: prev.id)))
        }
        let nonWarn = changes.filter { $0.kind != "fetch_warning" }
        let expectedIDs = Set(trackedCatalog.filter { filter.matches($0.lab) }.map(\.id))
        let missing = expectedIDs.subtracting(currByID.keys).sorted()
        return WatchReport(
            previousCapturedAt: previous?.capturedAt,
            currentCapturedAt: current.capturedAt,
            filter: filter,
            trackedCount: currRepos.count,
            changedRepoCount: Set(nonWarn.map(\.repoID)).count,
            warningCount: changes.count - nonWarn.count,
            changes: changes,
            affectedHypotheses: Array(Set(nonWarn.flatMap(\.affectedHypotheses))).sorted(),
            missingCatalogRepos: missing,
            snapshots: currRepos
        )
    }

    private static func diffAdded(_ snap: RepoSnapshot, isBaseline: Bool, tags: [String]) -> [RepoChange] {
        if let err = snap.fetchError {
            return [RepoChange(repoID: snap.id, repo: snap.repo, lab: snap.lab, kind: "fetch_warning", detail: err, affectedHypotheses: tags)]
        }
        let sha = snap.headSHA.map { String($0.prefix(10)) } ?? "unknown"
        let prefix = isBaseline ? "baseline initialized" : "new tracked repository"
        return [RepoChange(repoID: snap.id, repo: snap.repo, lab: snap.lab, kind: "added_repo", detail: "\(prefix) (branch: \(snap.defaultBranch), sha: \(sha), entries: \(snap.topLevelEntries.count))", affectedHypotheses: tags)]
    }

    private static func diffExisting(_ prev: RepoSnapshot, _ curr: RepoSnapshot, tags: [String]) -> [RepoChange] {
        if let err = curr.fetchError {
            return [RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "fetch_warning", detail: err, affectedHypotheses: tags)]
        }
        var out: [RepoChange] = []
        if let sha = curr.headSHA, sha != prev.headSHA {
            let oldShort = prev.headSHA.map { String($0.prefix(10)) } ?? "none"
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "commit_updated", detail: "HEAD \(oldShort) -> \(String(sha.prefix(10)))", affectedHypotheses: tags))
        } else if let push = curr.pushedAt, push != prev.pushedAt {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "push_updated", detail: "pushed_at \(prev.pushedAt ?? "none") -> \(push)", affectedHypotheses: tags))
        }
        appendDirectoryDeltas(prev: prev, curr: curr, tags: tags, into: &out)
        appendArtifactDeltas(prev: prev, curr: curr, tags: tags, into: &out)
        return out
    }

    private static func appendDirectoryDeltas(prev: RepoSnapshot, curr: RepoSnapshot, tags: [String], into out: inout [RepoChange]) {
        let added = Set(curr.topLevelEntries).subtracting(prev.topLevelEntries).sorted()
        if !added.isEmpty {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "top_level_added", detail: "added: \(added.joined(separator: ", "))", affectedHypotheses: tags))
        }
        let removed = Set(prev.topLevelEntries).subtracting(curr.topLevelEntries).sorted()
        if !removed.isEmpty {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "top_level_removed", detail: "removed: \(removed.joined(separator: ", "))", affectedHypotheses: tags))
        }
    }

    private static func appendArtifactDeltas(prev: RepoSnapshot, curr: RepoSnapshot, tags: [String], into out: inout [RepoChange]) {
        let newM = Set(curr.manuscriptTitles).subtracting(prev.manuscriptTitles).sorted()
        if !newM.isEmpty {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "manuscripts_added", detail: "+\(newM.count) manuscripts: \(newM.prefix(4).joined(separator: "; "))", affectedHypotheses: tags))
        }
        let statusDeltas = curr.alphaEvolveProblemStatuses.keys.sorted().compactMap { key -> String? in
            let val = curr.alphaEvolveProblemStatuses[key] ?? ""
            return prev.alphaEvolveProblemStatuses[key] == val ? nil : "\(key)=\(val)"
        }
        if !statusDeltas.isEmpty {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "alphaevolve_status_changed", detail: "status.json updated: \(statusDeltas.prefix(5).joined(separator: ", "))", affectedHypotheses: tags))
        }
        let newConj = Set(curr.formalConjectureModules).subtracting(prev.formalConjectureModules).sorted()
        if !newConj.isEmpty {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "formal_conjectures_added", detail: "new FormalConjectures: \(newConj.prefix(6).joined(separator: ", "))", affectedHypotheses: tags))
        }
        let newSup = Set(curr.superhumanSubdirs).subtracting(prev.superhumanSubdirs).sorted()
        if !newSup.isEmpty {
            out.append(RepoChange(repoID: curr.id, repo: curr.repo, lab: curr.lab, kind: "superhuman_added", detail: "new superhuman entries: \(newSup.prefix(6).joined(separator: ", "))", affectedHypotheses: tags))
        }
    }

    static func encodeJSON<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return String(decoding: try encoder.encode(value), as: UTF8.self)
    }

    static func renderCatalogMarkdown(filter: LabFilter) -> String {
        let rows = trackedCatalog.filter { filter.matches($0.lab) }
        var lines = ["# Frontier Math Repository Catalog (#1310)", "", "| ID | Lab | Repository | License | Tracked Artifacts | #1310 Hypotheses |", "|---|---|---|---|---|---|"]
        for entry in rows {
            lines.append("| `\(entry.id)` | \(entry.lab) | `\(entry.repo)` | \(entry.license) | \(entry.trackedArtifacts.joined(separator: ", ")) | \(entry.hypothesisTags.joined(separator: ", ")) |")
        }
        return lines.joined(separator: "\n")
    }

    static func renderReportMarkdown(_ report: WatchReport) -> String {
        var lines = [
            "# Frontier Math Watch Report (#1310)", "",
            "- Filter: `\(report.filter.rawValue)` | Tracked: \(report.trackedCount) | Changed repos: \(report.changedRepoCount) | Warnings: \(report.warningCount)",
            "- Previous snapshot: `\(report.previousCapturedAt ?? "none (baseline)")`",
            "- Current snapshot: `\(report.currentCapturedAt)`",
        ]
        if !report.affectedHypotheses.isEmpty {
            lines.append("- Affected #1310 hypotheses: \(report.affectedHypotheses.map { "`\($0)`" }.joined(separator: ", "))")
        }
        if !report.missingCatalogRepos.isEmpty {
            lines.append("- Missing from snapshot: \(report.missingCatalogRepos.joined(separator: ", "))")
        }
        lines.append("")
        if report.changes.isEmpty {
            lines.append("No repository updates detected.")
        } else {
            lines.append("| Repository | Lab | Change | Detail | Hypotheses |")
            lines.append("|---|---|---|---|---|")
            for c in report.changes {
                lines.append("| `\(c.repo)` | \(c.lab) | `\(c.kind)` | \(c.detail.replacingOccurrences(of: "|", with: "\\|")) | \(c.affectedHypotheses.joined(separator: ", ")) |")
            }
        }
        return lines.joined(separator: "\n")
    }
}

struct WatchOptions {
    var snapshotPath: String?
    var diffOldPath: String?
    var diffNewPath: String?
    var lab: LabFilter = .all
    var jsonOutput = false
    var selfTest = false
    var catalog = false
    var showHelp = false
}

enum WatchCLI {
    static func parse(_ args: [String]) throws -> WatchOptions {
        var opts = WatchOptions()
        var idx = 1
        while idx < args.count {
            switch args[idx] {
            case "--snapshot":
                idx += 1
                guard idx < args.count else { throw WatchScriptError.usage("--snapshot requires a path") }
                opts.snapshotPath = args[idx]
            case "--diff":
                guard idx + 2 < args.count else { throw WatchScriptError.usage("--diff requires <old> <new>") }
                opts.diffOldPath = args[idx + 1]
                opts.diffNewPath = args[idx + 2]
                idx += 2
            case "--lab":
                idx += 1
                guard idx < args.count, let filter = LabFilter(rawValue: args[idx]) else {
                    throw WatchScriptError.usage("--lab must be one of: all, openai, anthropic, deepmind")
                }
                opts.lab = filter
            case "--json": opts.jsonOutput = true
            case "--self-test": opts.selfTest = true
            case "--catalog": opts.catalog = true
            case "--help", "-h": opts.showHelp = true
            default: throw WatchScriptError.usage("unknown argument '\(args[idx])'")
            }
            idx += 1
        }
        return opts
    }

    static func runSelfTest() throws {
        assertCondition(trackedCatalog.count == 9, "catalog must track 9 repositories")
        let base = sampleSnapshot(capturedAt: "2026-12-10T00:00:00Z", openaiSHA: "aaaa1111bbbb", manuscripts: ["001. Spectral Gap"])
        let same = WatchEngine.diff(previous: base, current: base, filter: .all)
        assertCondition(same.changes.isEmpty && same.changedRepoCount == 0, "identical snapshots must produce zero changes")
        var next = sampleSnapshot(capturedAt: "2026-12-12T00:00:00Z", openaiSHA: "999988887777", manuscripts: ["001. Spectral Gap", "002. Zeta Bound"])
        next.repos[4].superhumanSubdirs = ["imobench/answerbench.jsonl", "aletheia/round2.jsonl"]
        next.repos[6].alphaEvolveProblemStatuses = ["kissing_11": "improved:594"]
        next.repos[7].formalConjectureModules = ["Erdos.lean", "Ramanujan.lean"]
        let report = WatchEngine.diff(previous: base, current: next, filter: .all)
        let kinds = Set(report.changes.map(\.kind))
        assertCondition(report.changedRepoCount == 4, "expected 4 changed repos")
        assertCondition(kinds.contains("commit_updated") && kinds.contains("manuscripts_added") && kinds.contains("superhuman_added") && kinds.contains("alphaevolve_status_changed") && kinds.contains("formal_conjectures_added"), "expected all update kinds")
        assertCondition(report.affectedHypotheses.contains("H-Q1") && report.affectedHypotheses.contains("H-S2") == false, "expected matching hypothesis tags")
        let encoded = try WatchEngine.encodeJSON(report)
        let decoded = try JSONDecoder().decode(WatchReport.self, from: Data(encoded.utf8))
        assertCondition(decoded == report, "JSON roundtrip must match")
        assertCondition(WatchEngine.renderReportMarkdown(report).contains("# Frontier Math Watch Report (#1310)"), "markdown header missing")
        print("math_repos_watch self-test passed (9 repos, offline diff + JSON/Markdown verified).")
    }

    private static func assertCondition(_ ok: Bool, _ message: String) {
        if !ok {
            FileHandle.standardError.write(Data("Self-test failed: \(message)\n".utf8))
            exit(1)
        }
    }

    private static func sampleSnapshot(capturedAt: String, openaiSHA: String, manuscripts: [String]) -> WatchSnapshot {
        let repos = trackedCatalog.map { entry -> RepoSnapshot in
            var snap = RepoSnapshot(id: entry.id, lab: entry.lab, repo: entry.repo, headSHA: entry.id == "openai-math" ? openaiSHA : "eeee5555ffff")
            snap.pushedAt = "2026-12-10T00:00:00Z"
            snap.topLevelEntries = entry.trackedArtifacts
            if entry.id == "openai-math" { snap.manuscriptTitles = manuscripts }
            if entry.id == "deepmind-alphaevolve-problems" { snap.alphaEvolveProblemStatuses = ["kissing_11": "improved:593"] }
            if entry.id == "deepmind-formal-conjectures" { snap.formalConjectureModules = ["Erdos.lean"] }
            if entry.id == "deepmind-superhuman" { snap.superhumanSubdirs = ["imobench/answerbench.jsonl"] }
            return snap
        }
        return WatchSnapshot(schemaVersion: 1, capturedAt: capturedAt, repos: repos)
    }

    static func execute(_ opts: WatchOptions) throws {
        if opts.showHelp {
            print("Usage: math_repos_watch.swift [--catalog] [--snapshot <path>] [--diff <old> <new>] [--lab all|openai|anthropic|deepmind] [--json] [--self-test]")
            return
        }
        if opts.selfTest {
            try runSelfTest()
            return
        }
        if let oldPath = opts.diffOldPath, let newPath = opts.diffNewPath {
            let oldSnap = try WatchEngine.loadSnapshot(at: oldPath)
            let newSnap = try WatchEngine.loadSnapshot(at: newPath)
            let report = WatchEngine.diff(previous: oldSnap, current: newSnap, filter: opts.lab)
            print(opts.jsonOutput ? try WatchEngine.encodeJSON(report) : WatchEngine.renderReportMarkdown(report))
            return
        }
        if let snapPath = opts.snapshotPath {
            let snap = try WatchEngine.loadSnapshot(at: snapPath)
            let report = WatchEngine.diff(previous: nil, current: snap, filter: opts.lab)
            print(opts.jsonOutput ? try WatchEngine.encodeJSON(report) : WatchEngine.renderReportMarkdown(report))
            return
        }
        let entries = trackedCatalog.filter { opts.lab.matches($0.lab) }
        print(opts.jsonOutput ? try WatchEngine.encodeJSON(entries) : WatchEngine.renderCatalogMarkdown(filter: opts.lab))
    }
}

do {
    let options = try WatchCLI.parse(CommandLine.arguments)
    try WatchCLI.execute(options)
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
