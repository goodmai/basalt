import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore

private enum FrontierMathTestHelpers {
    static func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeText(_ text: String, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }

    static func makeContext(adapter: String, dataset: String? = nil, endpoint: BenchmarkEndpoint) -> BenchmarkTaskContext {
        let task = BenchmarkTaskSpec(adapter: adapter, dataset: dataset, target: "model:math")
        let spec = ComposeSpec(name: "math-test", models: ["math": .init(source: .local("math"))], answer: "math")
        return BenchmarkTaskContext(
            spec: spec,
            suiteName: "frontier-math",
            task: task,
            defaults: BenchmarkDefaultsSpec(seed: 42, temperature: 0.0),
            endpoint: endpoint
        )
    }

    static func mockChatEndpoint(reply: @escaping @Sendable (String) -> String) -> BenchmarkEndpoint {
        BenchmarkEndpoint.mock { req in
            let body = (try? JSONSerialization.jsonObject(with: req.body ?? Data()) as? [String: Any]) ?? [:]
            let messages = (body["messages"] as? [[String: Any]]) ?? []
            let prompt = (messages.first?["content"] as? String) ?? ""
            let payload: [String: Any] = [
                "choices": [["message": ["role": "assistant", "content": reply(prompt)]]],
                "usage": ["prompt_tokens": 12, "completion_tokens": 18],
            ]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
            return BenchmarkHTTPResponse(statusCode: 200, body: data, ttftMs: 4.0, totalMs: 15.0)
        }
    }

    struct SnapshotConfig {
        var capturedAt = "2026-12-12T12:00:00Z"
        var defaultPushedAt = "2026-12-10T00:00:00Z"
        var openaiSHA = "aaaa1111bbbb"
        var manuscripts = ["001. Spectral Gap Bounds"]
        var aeStatuses = ["kissing_number_11": "improved:593"]
        var conjectures = ["ErdosProblems.lean"]
        var superhuman = ["imobench/answerbench.jsonl"]
        var extraEntries = ["CONTENTS.md", "lean", "preprints"]
    }

    static func sampleSnapshot(_ cfg: SnapshotConfig = SnapshotConfig()) -> FrontierMathWatchSnapshot {
        let repos: [FrontierMathRepoSnapshot] = FrontierMathRepoCatalog.all.map { entry in
            var snap = FrontierMathRepoSnapshot(
                id: entry.id, lab: entry.lab, repo: entry.repo, defaultBranch: "main", headSHA: "eeee5555ffff"
            )
            snap.pushedAt = cfg.defaultPushedAt
            snap.topLevelEntries = ["README.md"]
            switch entry.id {
            case "openai-math":
                snap.headSHA = cfg.openaiSHA
                snap.topLevelEntries = cfg.extraEntries.sorted()
                snap.manuscriptTitles = cfg.manuscripts
            case "deepmind-alphaevolve-problems":
                snap.headSHA = "bbbb2222cccc"
                snap.topLevelEntries = ["README.md", "status.json"]
                snap.alphaEvolveProblemStatuses = cfg.aeStatuses
            case "deepmind-formal-conjectures":
                snap.headSHA = "cccc3333dddd"
                snap.topLevelEntries = ["FormalConjectures", "lakefile.toml"]
                snap.formalConjectureModules = cfg.conjectures.sorted()
            case "deepmind-superhuman":
                snap.headSHA = "dddd4444eeee"
                snap.topLevelEntries = ["aletheia", "imobench"]
                snap.superhumanSubdirs = cfg.superhuman.sorted()
            default:
                break
            }
            return snap
        }
        return FrontierMathWatchSnapshot(capturedAt: cfg.capturedAt, repos: repos)
    }
}

@Suite("Frontier Math Catalog & Pure Value-Core Parsers (#1310)")
struct FrontierMathCatalogAndParsersTests {
    @Test("Catalog enumerates all 9 verified official frontier math repositories with lab filters and #1310 hypotheses")
    func catalogContainsNineVerifiedRepos() {
        #expect(FrontierMathRepoCatalog.all.count == 9)
        #expect(FrontierMathRepoCatalog.entries(for: .openai).count == 2)
        #expect(FrontierMathRepoCatalog.entries(for: .anthropic).count == 2)
        #expect(FrontierMathRepoCatalog.entries(for: .deepmind).count == 5)
        let repoNames = Set(FrontierMathRepoCatalog.all.map(\.repo))
        let expected: Set<String> = [
            "openai/math", "openai/prm800k",
            "anthropics/formal-math", "anthropics/fermats-last-theorem",
            "google-deepmind/superhuman", "google-deepmind/alphaevolve",
            "google-deepmind/alphaevolve_repository_of_problems",
            "google-deepmind/formal-conjectures", "google-deepmind/alphageometry2",
        ]
        #expect(repoNames == expected)
        #expect(FrontierMathRepoCatalog.all.allSatisfy { !$0.hypothesisTags.isEmpty && !$0.trackedArtifacts.isEmpty })
        let markdown = FrontierMathRepoCatalog.renderCatalogMarkdown()
        #expect(markdown.contains("openai/math") && markdown.contains("anthropics/formal-math") && markdown.contains("H-Q1"))
    }

    @Test("OpenAIMathParser parses CONTENTS.md manuscripts with Unicode titles, preprint links, Lean files, and reasoning traces")
    func openAIMathParserLoadsManuscriptsLeanAndTraces() throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "openai-math")
        defer { try? FileManager.default.removeItem(at: dir) }
        let contents = """
            # OpenAI Math Manuscripts
            - **001. İstanbul Spectral Bounds.** Proves sharp gap estimates. See [PDF](preprints/001.pdf).
            **002. Prime Constellations.** Improves sieve constants ([arXiv](https://arxiv.org/abs/2601.00001)).
            """
        try FrontierMathTestHelpers.writeText(contents, to: dir.appendingPathComponent("CONTENTS.md"))
        try FrontierMathTestHelpers.writeText(
            "theorem gap_bound (n : Nat) : n = n := by rfl\n",
            to: dir.appendingPathComponent("lean/GapBound.lean")
        )
        try FrontierMathTestHelpers.writeText(
            #"{"title":"Trace 1","prompt":"Compute 6*7","expected":"42"}"#,
            to: dir.appendingPathComponent("reasoning_traces/trace1.json")
        )
        let parsed = OpenAIMathParser.parseContentsMarkdown(contents)
        #expect(parsed.count == 2)
        #expect(parsed[0].number == "001" && parsed[0].title == "İstanbul Spectral Bounds")
        #expect(parsed[0].preprintLinks == ["preprints/001.pdf"])
        #expect(parsed[1].preprintLinks == ["https://arxiv.org/abs/2601.00001"])

        let tasks = try OpenAIMathParser.loadDirectory(at: dir)
        #expect(tasks.count == 4)
        #expect(tasks.filter { $0.kind == .manuscript }.count == 2)
        #expect(tasks.filter { $0.kind == .lean }.count == 1)
        #expect(tasks.first { $0.kind == .reasoningTrace }?.expected == "42")
    }

    @Test("AnthropicFormalMathParser parses Palomar formalization.yaml, Challenge/Solution Lean files, comparator JSON, and README tables")
    func anthropicParserLoadsPalomarAndReadme() throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "anthropic-math")
        defer { try? FileManager.default.removeItem(at: dir) }
        let proj = dir.appendingPathComponent("palomar_01", isDirectory: true)
        try FrontierMathTestHelpers.writeText(
            "id: palomar-01\nname: ModularLift\nproblem: Prove modular lifting lemma\nstatus: verified\nlean_version: \"v4.15.0\"\n",
            to: proj.appendingPathComponent("formalization.yaml")
        )
        try FrontierMathTestHelpers.writeText(
            "theorem modular_lift (n : Nat) : n + 0 = n := by sorry\n",
            to: proj.appendingPathComponent("Challenge.lean")
        )
        try FrontierMathTestHelpers.writeText(
            "theorem modular_lift (n : Nat) : n + 0 = n := by simp\n",
            to: proj.appendingPathComponent("Solution.lean")
        )
        try FrontierMathTestHelpers.writeText(
            #"{"passed": true, "summary": "axioms clean"}"#,
            to: proj.appendingPathComponent("comparator_result.json")
        )
        let manifests = try AnthropicFormalMathParser.loadDirectory(at: dir)
        let first = try #require(manifests.first)
        #expect(first.id == "palomar-01" && first.leanVersion == "v4.15.0")
        #expect(first.theoremSignatures.count == 1)
        #expect(first.comparatorPassed == true)
        #expect(first.solutionFile == "palomar_01/Solution.lean")

        let readme = """
            | Project | Status | Description |
            |---|---|---|
            | [FLT Target](FLT/Main.lean) | In Progress | Fermat's Last Theorem formalization |
            | [Palomar](palomar_01) | Verified | Modular lifting |
            """
        let rows = AnthropicFormalMathParser.parseReadmeProjects(readme)
        #expect(rows.count == 2)
        #expect(rows[0].name == "FLT Target" && rows[0].path == "FLT/Main.lean")
    }

    @Test("DeepMindIMOBenchParser parses AnswerBench, ProofBench, GradingBench, and Aletheia across JSONL and quoted CSV")
    func deepMindIMOBenchParserHandlesJSONLAndCSV() throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "dm-imobench")
        defer { try? FileManager.default.removeItem(at: dir) }
        let jsonl = """
            {"id":"ans-1","subset":"answerbench","problem":"Find 2^7.","expected_answer":"128"}
            {"id":"prf-1","subset":"proofbench","problem":"Prove infinitely many primes.","reference_solution":"Euclid"}
            """
        let csv = """
            id,problem,rubric,grade
            grd-1,"Evaluate proof, with comma",Check induction base case,7
            """
        let aletheia = #"{"id":"ale-1","prompt":"Verify conjecture A","solution":"Counterexample n=5"}"#
        try FrontierMathTestHelpers.writeText(jsonl, to: dir.appendingPathComponent("imobench/imo_answerbench.jsonl"))
        try FrontierMathTestHelpers.writeText(csv, to: dir.appendingPathComponent("imobench/imo_gradingbench.csv"))
        try FrontierMathTestHelpers.writeText(aletheia, to: dir.appendingPathComponent("aletheia/runs.jsonl"))

        let loaded = try DeepMindIMOBenchParser.loadPath(at: dir)
        #expect(loaded.count == 4)
        #expect(loaded.first { $0.id == "ans-1" }?.expectedAnswer == "128")
        #expect(loaded.first { $0.id == "grd-1" }?.subset == .gradingBench)
        #expect(loaded.first { $0.id == "grd-1" }?.problem == "Evaluate proof, with comma")
        #expect(loaded.first { $0.id == "ale-1" }?.subset == .aletheia)
    }

    @Test("DeepMindAlphaEvolveParser parses status.json variants, matmul tensor decompositions, and FormalConjectures Lean declarations")
    func deepMindAlphaEvolveParserHandlesStatusTensorsAndConjectures() throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "dm-ae")
        defer { try? FileManager.default.removeItem(at: dir) }
        let statusJSON = #"{"kissing_11":{"name":"Kissing 11D","best_known":"592","alphaevolve_bound":"593","status":"improved"}}"#
        let matmulJSON = #"{"id":"mat-4x4","dims":[4,4,4],"rank":48,"field":"C","omega_exponent":2.792}"#
        let leanSrc = """
            theorem erdos_easy : 1 + 1 = 2 := by rfl
            conjecture erdos_open (n : Nat) : n >= 0 := by
              sorry
            """
        try FrontierMathTestHelpers.writeText(statusJSON, to: dir.appendingPathComponent("status.json"))
        try FrontierMathTestHelpers.writeText(matmulJSON, to: dir.appendingPathComponent("matmul_tensor_decompositions/c4x4.json"))
        try FrontierMathTestHelpers.writeText(leanSrc, to: dir.appendingPathComponent("FormalConjectures/Erdos.lean"))

        let loaded = try DeepMindAlphaEvolveParser.loadDirectory(at: dir)
        #expect(loaded.problems.count == 1 && loaded.problems[0].improved)
        #expect(loaded.tensors.count == 1 && loaded.tensors[0].rank == 48 && loaded.tensors[0].matrixShape == "4x4x4")
        #expect(loaded.conjectures.count == 2)
        #expect(loaded.conjectures[0].hasSorry == false)
        #expect(loaded.conjectures[1].kind == "conjecture" && loaded.conjectures[1].hasSorry == true)
    }
}

@Suite("Frontier Math BenchmarkAdapters & DJ-15/DJ-16 Security Guards (#1310)")
struct FrontierMathAdaptersAndSecurityTests {
    @Test("All 4 Frontier Math adapters register in BenchmarkAdapterRegistry.standard and BenchmarkAdapterID.known")
    func adaptersAreRegisteredInStandardRegistry() {
        let ids = ["openai-math", "anthropic-formal-math", "deepmind-imobench", "deepmind-alphaevolve"]
        for id in ids {
            #expect(BenchmarkAdapterID.known.contains(id))
            let adapter = BenchmarkAdapterRegistry.standard.adapter(for: id)
            #expect(adapter != nil)
            #expect(adapter?.tier == .pureSwift)
        }
    }

    @Test("All 4 adapters execute deterministically against a mock BenchmarkEndpoint with boxed-answer and Lean scoring")
    func adaptersRunEndToEndOffline() async throws {
        let openaiEndpoint = FrontierMathTestHelpers.mockChatEndpoint { _ in "The sum is \\boxed{49}." }
        let openaiOut = try await OpenAIMathAdapter().run(
            context: FrontierMathTestHelpers.makeContext(adapter: "openai-math", endpoint: openaiEndpoint)
        )
        #expect(openaiOut.metrics["accuracy"] == 1.0 && openaiOut.samples.count == 1)

        let leanPass = FrontierMathTestHelpers.mockChatEndpoint { _ in "theorem nat_add_zero (n : Nat) : n + 0 = n := by simp" }
        let anthropicPass = try await AnthropicFormalMathAdapter().run(
            context: FrontierMathTestHelpers.makeContext(adapter: "anthropic-formal-math", endpoint: leanPass)
        )
        #expect(anthropicPass.metrics["accuracy"] == 1.0)

        let leanSorry = FrontierMathTestHelpers.mockChatEndpoint { _ in "theorem nat_add_zero (n : Nat) : n + 0 = n := by sorry" }
        let anthropicFail = try await AnthropicFormalMathAdapter().run(
            context: FrontierMathTestHelpers.makeContext(adapter: "anthropic-formal-math", endpoint: leanSorry)
        )
        #expect(anthropicFail.metrics["accuracy"] == 0.0)

        let imoEndpoint = FrontierMathTestHelpers.mockChatEndpoint { _ in "Since 2^7 = 128 > 100, answer is \\boxed{7}." }
        let imoOut = try await DeepMindIMOBenchAdapter().run(
            context: FrontierMathTestHelpers.makeContext(adapter: "deepmind-imobench", endpoint: imoEndpoint)
        )
        #expect(imoOut.metrics["accuracy"] == 1.0)

        let aeEndpoint = FrontierMathTestHelpers.mockChatEndpoint { _ in "Strassen rank is \\boxed{7}." }
        let aeOut = try await DeepMindAlphaEvolveAdapter().run(
            context: FrontierMathTestHelpers.makeContext(adapter: "deepmind-alphaevolve", endpoint: aeEndpoint)
        )
        #expect(aeOut.metrics["accuracy"] == 1.0)
    }

    @Test("DJ-16 file guards reject symlinks, escaping paths, FIFOs, and oversized files before reading")
    func dj16RejectsSymlinksEscapesFIFOsAndOversizedFiles() throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "dj16-math")
        let outside = try FrontierMathTestHelpers.makeTempDir(prefix: "dj16-outside")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        let secret = outside.appendingPathComponent("secret.json")
        try FrontierMathTestHelpers.writeText(#"{"passed":true}"#, to: secret)

        let symlink = dir.appendingPathComponent("link.json")
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: secret)
        #expect(throws: BenchmarkError.self) {
            _ = try FrontierMathFileIO.readRegularFile(at: symlink, under: dir)
        }
        #expect(throws: BenchmarkError.self) {
            _ = try FrontierMathFileIO.readRegularFile(at: secret, under: dir)
        }
        let traversal = URL(fileURLWithPath: "\(dir.path)/../outside.json")
        #expect(throws: BenchmarkError.self) {
            _ = try FrontierMathFileIO.readRegularFile(at: traversal, under: dir)
        }

        let fifoURL = dir.appendingPathComponent("named.pipe")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: BenchmarkError.self) {
            _ = try FrontierMathFileIO.readRegularFile(at: fifoURL, under: dir)
        }

        let bigFile = dir.appendingPathComponent("big.txt")
        try Data(repeating: 0x41, count: 256).write(to: bigFile)
        #expect(throws: BenchmarkError.self) {
            _ = try FrontierMathFileIO.readRegularFile(at: bigFile, under: dir, maxBytes: 64)
        }
    }

    @Test("DJ-15 parsers reject malformed JSON, scalar JSON payloads, empty CSVs, and corrupt watch state")
    func dj15RejectsMalformedAndScalarPayloads() async throws {
        #expect(throws: BenchmarkError.self) {
            _ = try AnthropicFormalMathParser.parseComparatorJSON(Data("42".utf8))
        }
        #expect(throws: BenchmarkError.self) {
            _ = try DeepMindAlphaEvolveParser.parseStatusJSON(Data("\"scalar\"".utf8))
        }
        #expect(throws: BenchmarkError.self) {
            _ = try DeepMindIMOBenchParser.parseJSONL(Data("{not-json}\n".utf8))
        }
        #expect(throws: BenchmarkError.self) {
            _ = try DeepMindIMOBenchParser.parseCSV(Data("id,problem\n".utf8))
        }

        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "dj15-state")
        defer { try? FileManager.default.removeItem(at: dir) }
        let corruptState = dir.appendingPathComponent("state.json")
        try FrontierMathTestHelpers.writeText("{corrupt", to: corruptState)
        let transport = OfflineFixtureFrontierMathTransport(snapshot: FrontierMathTestHelpers.sampleSnapshot())
        let watcher = FrontierMathWatcher(transport: transport)
        await #expect(throws: BenchmarkError.self) {
            _ = try await watcher.run(filter: .all, stateURL: corruptState, dryRun: true)
        }
    }
}

@Suite("Frontier Math Watch Diff Engine & basalt bench math-watch CLI (#1310)")
struct FrontierMathWatcherAndCLITests {
    @Test("FrontierMathWatchDiff detects unchanged snapshots, commit/manuscript/status/conjecture/superhuman updates, and tags #1310 hypotheses")
    func watchDiffDetectsAllRepoUpdateKinds() {
        let base = FrontierMathTestHelpers.sampleSnapshot(
            FrontierMathTestHelpers.SnapshotConfig(capturedAt: "2026-12-10T00:00:00Z")
        )
        let unchanged = FrontierMathWatchDiff.diff(previous: base, current: base)
        #expect(unchanged.hasChanges == false)
        #expect(unchanged.changes.isEmpty)

        var nextCfg = FrontierMathTestHelpers.SnapshotConfig(capturedAt: "2026-12-12T00:00:00Z")
        nextCfg.openaiSHA = "999988887777"
        nextCfg.manuscripts = ["001. Spectral Gap Bounds", "002. New Zeta Bound"]
        nextCfg.aeStatuses = ["kissing_number_11": "improved:594", "erdos_overlap": "improved:0.3808"]
        nextCfg.conjectures = ["ErdosProblems.lean", "Ramanujan.lean"]
        nextCfg.superhuman = ["imobench/answerbench.jsonl", "aletheia/batch2.jsonl"]
        nextCfg.extraEntries = ["CONTENTS.md", "lean", "preprints", "reasoning_traces"]
        let updated = FrontierMathTestHelpers.sampleSnapshot(nextCfg)
        let report = FrontierMathWatchDiff.diff(previous: base, current: updated)
        #expect(report.hasChanges)
        #expect(report.changedRepoCount == 4)
        let kinds = Set(report.changes.map(\.kind))
        #expect(kinds.contains(.commitUpdated))
        #expect(kinds.contains(.topLevelAdded))
        #expect(kinds.contains(.manuscriptsAdded))
        #expect(kinds.contains(.alphaEvolveStatusChanged))
        #expect(kinds.contains(.formalConjecturesAdded))
        #expect(kinds.contains(.superhumanAdded))
        #expect(report.affectedHypotheses.contains("H-Q1"))
        #expect(report.affectedHypotheses.contains("H-I2"))
        #expect(report.affectedHypotheses.contains("H-K1"))
    }

    @Test("FrontierMathWatchDiff records fetch warnings gracefully without falsely flagging removed directories")
    func watchDiffHandlesOfflineFetchErrorsGracefully() {
        let base = FrontierMathTestHelpers.sampleSnapshot()
        var repos = base.repos
        if let idx = repos.firstIndex(where: { $0.id == "openai-math" }) {
            repos[idx] = FrontierMathRepoSnapshot(
                id: "openai-math", lab: .openai, repo: "openai/math",
                fetchError: "GitHub rate limited (HTTP 403)"
            )
        }
        let current = FrontierMathWatchSnapshot(capturedAt: "2026-12-12T13:00:00Z", repos: repos)
        let report = FrontierMathWatchDiff.diff(previous: base, current: current)
        #expect(report.warningCount == 1)
        #expect(report.hasChanges == false)
        #expect(report.changes.first?.kind == .fetchWarning)
    }

    @Test("FrontierMathWatcher respects dry-run, writes 0600 state file, and preserves unfiltered labs across partial updates")
    func watcherPersistsStateSafelyAndPreservesUnfilteredLabs() async throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "math-watch-state")
        defer { try? FileManager.default.removeItem(at: dir) }
        let stateURL = dir.appendingPathComponent("math-repos-watch.json")
        let fixedClock: @Sendable () -> Date = { Date(timeIntervalSince1970: 1_797_076_800) }
        let initial = FrontierMathTestHelpers.sampleSnapshot()
        let watcher = FrontierMathWatcher(transport: OfflineFixtureFrontierMathTransport(snapshot: initial), clock: fixedClock)

        let dryReport = try await watcher.run(filter: .all, stateURL: stateURL, dryRun: true)
        #expect(dryReport.trackedCount == 9)
        #expect(!FileManager.default.fileExists(atPath: stateURL.path))

        _ = try await watcher.run(filter: .all, stateURL: stateURL, dryRun: false)
        var st = stat()
        #expect(Darwin.lstat(stateURL.path, &st) == 0)
        #expect((st.st_mode & 0o777) == 0o600)

        var nextCfg = FrontierMathTestHelpers.SnapshotConfig()
        nextCfg.openaiSHA = "fedcba987654"
        let next = FrontierMathTestHelpers.sampleSnapshot(nextCfg)
        let partialWatcher = FrontierMathWatcher(transport: OfflineFixtureFrontierMathTransport(snapshot: next), clock: fixedClock)
        let openaiReport = try await partialWatcher.run(filter: .openai, stateURL: stateURL, dryRun: false)
        #expect(openaiReport.trackedCount == 2 && openaiReport.changedRepoCount == 1)

        let persisted = try JSONDecoder().decode(
            FrontierMathWatchSnapshot.self,
            from: FrontierMathFileIO.readRegularFile(at: stateURL, under: dir)
        )
        #expect(persisted.repos.count == 9)
        #expect(persisted.repos.first { $0.id == "openai-math" }?.headSHA == "fedcba987654")
    }

    @Test("BenchCommand.MathWatch parses flags, renders offline catalog and fixture reports in markdown and JSON")
    func cliMathWatchCatalogAndOfflineFixture() async throws {
        let dir = try FrontierMathTestHelpers.makeTempDir(prefix: "cli-math-watch")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixtureURL = dir.appendingPathComponent("fixture.json")
        let stateURL = dir.appendingPathComponent("watch-state.json")
        let snapData = try FrontierMathFileIO.makeEncoder().encode(FrontierMathTestHelpers.sampleSnapshot())
        try snapData.write(to: fixtureURL)

        let catalogCmd = try BenchCommand.MathWatch.parse(["--catalog", "--format", "json"])
        let catalogJSON = try catalogCmd.renderCatalogOutput()
        let decodedCatalog = try JSONDecoder().decode([FrontierMathRepoEntry].self, from: Data(catalogJSON.utf8))
        #expect(decodedCatalog.count == 9)

        let mdCmd = try BenchCommand.MathWatch.parse([
            "--offline-fixture", fixtureURL.path,
            "--state", stateURL.path,
            "--dry-run",
            "--format", "markdown",
        ])
        let mdReport = try await mdCmd.executeWatch()
        let mdText = try mdCmd.renderReportOutput(mdReport)
        #expect(mdText.contains("# Frontier Math Watch Report (#1310)"))
        #expect(mdText.contains("openai/math"))

        let jsonCmd = try BenchCommand.MathWatch.parse([
            "--lab", "deepmind",
            "--offline-fixture", fixtureURL.path,
            "--state", stateURL.path,
            "--dry-run",
            "--format", "json",
        ])
        let jsonReport = try await jsonCmd.executeWatch()
        let jsonText = try jsonCmd.renderReportOutput(jsonReport)
        let decodedReport = try JSONDecoder().decode(FrontierMathWatchReport.self, from: Data(jsonText.utf8))
        #expect(decodedReport.trackedCount == 5 && decodedReport.filter == .deepmind)

        #expect(throws: Error.self) {
            _ = try BenchCommand.MathWatch.parse(["--state", "   "])
        }
    }
}
