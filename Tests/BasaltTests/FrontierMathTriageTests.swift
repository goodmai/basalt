import Foundation
import Testing
@testable import BasaltBench

private enum FrontierMathTriageFixtures {
    static func emptyReport(
        capturedAt: String = "2026-12-21T08:00:00Z",
        changes: [FrontierMathRepoChange] = [],
        snapshots: [FrontierMathRepoSnapshot] = []
    ) -> FrontierMathWatchReport {
        FrontierMathWatchReport(
            previousCapturedAt: "2026-12-20T08:00:00Z",
            currentCapturedAt: capturedAt,
            filter: .all,
            trackedCount: FrontierMathRepoCatalog.all.count,
            changedRepoCount: 0,
            warningCount: changes.filter { $0.kind == .fetchWarning }.count,
            changes: changes,
            affectedHypotheses: [],
            snapshots: snapshots
        )
    }

    static func baselineSnapshot(capturedAt: String) -> FrontierMathWatchSnapshot {
        let repos = FrontierMathRepoCatalog.all.map { entry in
            var snap = FrontierMathRepoSnapshot(
                id: entry.id,
                lab: entry.lab,
                repo: entry.repo,
                defaultBranch: entry.defaultBranch,
                headSHA: "111111111111"
            )
            snap.pushedAt = "2026-12-19T00:00:00Z"
            snap.topLevelEntries = ["README.md"]
            return snap
        }
        return FrontierMathWatchSnapshot(capturedAt: capturedAt, repos: repos)
    }

    static func change(
        repoID: String,
        repo: String,
        lab: FrontierMathLab,
        kind: FrontierMathChangeKind,
        detail: String,
        hypotheses: [String]
    ) -> FrontierMathRepoChange {
        FrontierMathRepoChange(
            repoID: repoID,
            repo: repo,
            lab: lab,
            kind: kind,
            detail: detail,
            affectedHypotheses: hypotheses
        )
    }

    static func multiRepoChangesWithDuplicates() -> [FrontierMathRepoChange] {
        [
            change(
                repoID: "deepmind-alphageometry2", repo: "google-deepmind/alphageometry2",
                lab: .googleDeepMind, kind: .commitUpdated,
                detail: "HEAD 1111111111 -> ag22222222", hypotheses: ["H-Q1", "H-I2", "H-K2"]
            ),
            change(
                repoID: "openai-prm800k", repo: "openai/prm800k",
                lab: .openai, kind: .commitUpdated,
                detail: "tag: v1.4.0", hypotheses: ["H-Q1", "H-I1", "H-K2"]
            ),
            change(
                repoID: "openai-prm800k", repo: "openai/prm800k",
                lab: .openai, kind: .topLevelAdded,
                detail: "tag: v1.4.0", hypotheses: ["H-Q1"]
            ),
            change(
                repoID: "openai-math", repo: "openai/math",
                lab: .openai, kind: .commitUpdated,
                detail: "HEAD 1111111111 -> deadbeef01", hypotheses: ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-K1"]
            ),
            change(
                repoID: "openai-math", repo: "openai/math",
                lab: .openai, kind: .manuscriptsAdded,
                detail: "+1 manuscripts (total 12): Spectral Bounds", hypotheses: ["H-Q1", "H-K1"]
            ),
            change(
                repoID: "anthropic-formal-math", repo: "anthropics/formal-math",
                lab: .anthropic, kind: .commitUpdated,
                detail: "HEAD 1111111111 -> cafe000099", hypotheses: ["H-Q2", "H-I2", "H-K1", "H-K2"]
            ),
            change(
                repoID: "anthropic-formal-math", repo: "anthropics/formal-math",
                lab: .anthropic, kind: .commitUpdated,
                detail: "HEAD 1111111111 -> cafe000099", hypotheses: ["H-Q2", "H-I2", "H-K1", "H-K2"]
            ),
            change(
                repoID: "deepmind-alphaevolve", repo: "google-deepmind/alphaevolve",
                lab: .googleDeepMind, kind: .commitUpdated,
                detail: "HEAD 1111111111 -> ae99998888", hypotheses: ["H-I1", "H-K1", "H-K2"]
            ),
            change(
                repoID: "anthropic-fermats-last-theorem", repo: "anthropics/fermats-last-theorem",
                lab: .anthropic, kind: .commitUpdated,
                detail: "HEAD 1111111111 -> flt5555666", hypotheses: ["H-Q2", "H-I2", "H-K1"]
            ),
        ]
    }

    static func multiRepoReport() -> FrontierMathWatchReport {
        let snapshots = [
            FrontierMathRepoSnapshot(
                id: "openai-math", lab: .openai, repo: "openai/math", headSHA: "deadbeef0199"
            ),
            FrontierMathRepoSnapshot(
                id: "anthropic-formal-math", lab: .anthropic, repo: "anthropics/formal-math", headSHA: "cafe000099aa"
            ),
        ]
        return FrontierMathWatchReport(
            previousCapturedAt: "2026-12-20T00:00:00Z",
            currentCapturedAt: "2026-12-21T09:00:00Z",
            filter: .all,
            trackedCount: 9,
            changedRepoCount: 6,
            warningCount: 0,
            changes: multiRepoChangesWithDuplicates(),
            affectedHypotheses: ["H-I1", "H-I2", "H-K1", "H-K2", "H-Q1", "H-Q2"],
            snapshots: snapshots
        )
    }
}

@Suite("Frontier Math Diff Triage Brief Generator (#1310 H-W1)")
struct FrontierMathTriageTests {
    @Test("Empty and warning-only watch reports produce zero triage items and an idle Markdown summary")
    func emptyAndWarningOnlyReportsProduceIdleBrief() throws {
        let empty = FrontierMathTriageFixtures.emptyReport()
        let idleBrief = FrontierMathTriageEngine.generateBrief(from: empty)
        #expect(idleBrief.generatedAtISO8601 == "2026-12-21T08:00:00Z")
        #expect(idleBrief.changedRepoCount == 0)
        #expect(idleBrief.items.isEmpty)
        #expect(idleBrief.markdownSummary.contains("# Frontier Math Diff Triage Brief (#1310 / H-W1)"))
        #expect(idleBrief.markdownSummary.contains("No upstream frontier math repository diffs require triage."))

        let warningChange = FrontierMathTriageFixtures.change(
            repoID: "openai-math", repo: "openai/math", lab: .openai,
            kind: .fetchWarning, detail: "GitHub API rate limit exceeded", hypotheses: ["H-Q1"]
        )
        let warnBrief = FrontierMathTriageEngine.generateBrief(
            from: FrontierMathTriageFixtures.emptyReport(changes: [warningChange])
        )
        #expect(warnBrief.changedRepoCount == 0)
        #expect(warnBrief.items.isEmpty)

        let encoded = try idleBrief.encodeJSON()
        let decoded = try JSONDecoder().decode(FrontierMathTriageBrief.self, from: encoded)
        #expect(decoded == idleBrief)
    }

    @Test("Multi-repo diff across OpenAI, Anthropic, and DeepMind maps axes and hypotheses, sorts p0 < p1 < p2 then repo name, and deduplicates identical (repo, sha/tag) changes")
    func multiRepoDiffMapsSortsAndDeduplicatesDeterministically() throws {
        let brief = FrontierMathTriageEngine.generateBrief(from: FrontierMathTriageFixtures.multiRepoReport())
        #expect(brief.changedRepoCount == 6)
        #expect(brief.items.count == 6)

        let expectedRepos = [
            "anthropics/formal-math",
            "google-deepmind/alphaevolve",
            "openai/math",
            "anthropics/fermats-last-theorem",
            "openai/prm800k",
            "google-deepmind/alphageometry2",
        ]
        #expect(brief.items.map(\.repoFullName) == expectedRepos)
        #expect(brief.items.map(\.priority) == [.p0, .p0, .p0, .p1, .p1, .p2])
        #expect(FrontierMathTriagePriority.p0 < FrontierMathTriagePriority.p1)
        #expect(FrontierMathTriagePriority.p1 < FrontierMathTriagePriority.p2)

        let formalMath = try #require(brief.items.first { $0.repoFullName == "anthropics/formal-math" })
        #expect(formalMath.axes == [.quantization, .inference, .modelSurgery, .metalKernels, .continuousWatch])
        #expect(formalMath.hypothesisIDs == ["H-Q2", "H-I2", "H-S1", "H-K1", "H-K2", "H-W1"])
        #expect(formalMath.relatedIssues == ["#1298", "#1302", "#1308", "#1310", "#1340"])
        #expect(formalMath.dedupKey == "anthropics/formal-math|cafe000099aa")

        let openaiMath = try #require(brief.items.first { $0.repoFullName == "openai/math" })
        #expect(openaiMath.changeKind == .manuscriptsAdded)
        #expect(openaiMath.axes == [.quantization, .inference, .trainingDistillation, .metalKernels, .continuousWatch])
        #expect(openaiMath.hypothesisIDs == ["H-Q1", "H-Q2", "H-I1", "H-I2", "H-T1", "H-K1", "H-W1"])
        #expect(openaiMath.dedupKey == "openai/math|deadbeef0199")

        let prm = try #require(brief.items.first { $0.repoFullName == "openai/prm800k" })
        #expect(prm.changeKind == .commitUpdated)
        #expect(prm.dedupKey == "openai/prm800k|v1.4.0")

        #expect(brief.markdownSummary.contains("| `P0` | `anthropics/formal-math` | Anthropic |"))
        #expect(brief.markdownSummary.contains("| `P0` | `openai/math` | OpenAI | `manuscripts_added` |"))
        #expect(brief.markdownSummary.contains("| `P2` | `google-deepmind/alphageometry2` | Google DeepMind |"))
        #expect(brief.markdownSummary.contains("`#1340`"))
    }

    @Test("All 9 official catalog repositories in FrontierMathRepoCatalog.all have non-empty axes, hypotheses, issues, and actions")
    func allNineCatalogReposHaveCompleteTriageMappings() throws {
        #expect(FrontierMathRepoCatalog.all.count == 9)

        let baseline = FrontierMathTriageFixtures.baselineSnapshot(capturedAt: "2026-12-20T00:00:00Z")
        let updatedRepos = FrontierMathRepoCatalog.all.enumerated().map { idx, entry in
            var snap = FrontierMathRepoSnapshot(
                id: entry.id, lab: entry.lab, repo: entry.repo,
                defaultBranch: entry.defaultBranch, headSHA: "22222222220\(idx)"
            )
            snap.pushedAt = "2026-12-21T00:00:00Z"
            snap.topLevelEntries = ["README.md"]
            return snap
        }
        let updated = FrontierMathWatchSnapshot(capturedAt: "2026-12-21T10:00:00Z", repos: updatedRepos)
        let brief = FrontierMathTriageEngine.generateBrief(
            from: FrontierMathWatchDiff.diff(previous: baseline, current: updated)
        )
        #expect(brief.changedRepoCount == 9)
        #expect(brief.items.count == 9)

        var coveredAxes: Set<FrontierMathHypothesisAxis> = []
        var coveredIssues: Set<String> = []
        for entry in FrontierMathRepoCatalog.all {
            let item = try #require(brief.items.first { $0.repoFullName == entry.repo })
            #expect(item.lab == entry.lab)
            #expect(!item.axes.isEmpty && !item.hypothesisIDs.isEmpty)
            #expect(!item.relatedIssues.isEmpty && !item.recommendedAction.isEmpty)
            #expect(item.axes.contains(.continuousWatch) && item.hypothesisIDs.contains("H-W1"))
            let hasAllCatalogTags = entry.hypothesisTags.allSatisfy { item.hypothesisIDs.contains($0) }
            #expect(hasAllCatalogTags)
            coveredAxes.formUnion(item.axes)
            coveredIssues.formUnion(item.relatedIssues)
        }
        let allAxesCovered = coveredAxes == Set(FrontierMathHypothesisAxis.allCases)
        #expect(allAxesCovered)
        let expectedIssues: Set<String> = ["#1298", "#1302", "#1307", "#1308", "#1310", "#1340"]
        #expect(coveredIssues == expectedIssues)
    }

    @Test("Distinct SHAs for the same repo, push-only updates, and unknown repo fallbacks stay deterministic")
    func distinctSHAsPushUpdatesAndUnknownRepoFallback() throws {
        let changes = [
            FrontierMathTriageFixtures.change(
                repoID: "openai-math", repo: "openai/math", lab: .openai,
                kind: .commitUpdated, detail: "HEAD 1111 -> bbbb2222", hypotheses: ["H-Q1"]
            ),
            FrontierMathTriageFixtures.change(
                repoID: "openai-math", repo: "openai/math", lab: .openai,
                kind: .commitUpdated, detail: "HEAD 0000 -> aaaa1111", hypotheses: ["H-Q1"]
            ),
            FrontierMathTriageFixtures.change(
                repoID: "custom-math", repo: "org/new-math-bench", lab: .openai,
                kind: .pushUpdated, detail: "pushed_at 2026-12-20 -> 2026-12-21", hypotheses: ["H-T1"]
            ),
        ]
        let report = FrontierMathTriageFixtures.emptyReport(capturedAt: "", changes: changes)
        let brief = FrontierMathTriageEngine.generateBrief(from: report, generatedAtISO8601: "2026-12-21T11:30:00Z")
        #expect(brief.generatedAtISO8601 == "2026-12-21T11:30:00Z")
        #expect(brief.changedRepoCount == 2)
        #expect(brief.items.count == 3)
        let keys = brief.items.map(\.dedupKey)
        #expect(keys[0] == "openai/math|aaaa1111")
        #expect(keys[1] == "openai/math|bbbb2222")
        let fallback = try #require(brief.items.last)
        #expect(fallback.repoFullName == "org/new-math-bench")
        #expect(fallback.priority == .p2)
        #expect(fallback.axes.contains(.trainingDistillation))
        #expect(fallback.relatedIssues.contains("#1307"))
        #expect(fallback.relatedIssues.contains("#1310"))
    }
}
