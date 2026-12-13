import Foundation
import Testing
@testable import BasaltBench
@testable import BasaltCore

private enum MathFrontierTestHelpers {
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

    static func makeContext(
        adapter: String,
        dataset: String? = nil,
        endpoint: BenchmarkEndpoint
    ) -> BenchmarkTaskContext {
        let task = BenchmarkTaskSpec(adapter: adapter, dataset: dataset, target: "model:math")
        let spec = ComposeSpec(name: "math-1310", models: ["math": .init(source: .local("math"))], answer: "math")
        return BenchmarkTaskContext(
            spec: spec,
            suiteName: "math-frontier",
            task: task,
            defaults: BenchmarkDefaultsSpec(seed: 42, temperature: 0.0),
            endpoint: endpoint
        )
    }

    static func mockEndpoint(reply: @escaping @Sendable (String) -> String) -> BenchmarkEndpoint {
        BenchmarkEndpoint.mock { req in
            let body = (try? JSONSerialization.jsonObject(with: req.body ?? Data()) as? [String: Any]) ?? [:]
            let messages = (body["messages"] as? [[String: Any]]) ?? []
            let prompt = (messages.first?["content"] as? String) ?? ""
            let payload: [String: Any] = [
                "choices": [["message": ["role": "assistant", "content": reply(prompt)]]],
                "usage": ["prompt_tokens": 16, "completion_tokens": 24],
            ]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
            return BenchmarkHTTPResponse(statusCode: 200, body: data, ttftMs: 2.0, totalMs: 11.0)
        }
    }

    static func makeHealthyWatchSnapshot(capturedAt: String) -> FrontierMathWatchSnapshot {
        let repos = FrontierMathRepoCatalog.all.map { entry in
            FrontierMathRepoSnapshot(
                id: entry.id,
                lab: entry.lab,
                repo: entry.repo,
                defaultBranch: entry.defaultBranch,
                headSHA: "abc1234def"
            )
        }
        return FrontierMathWatchSnapshot(capturedAt: capturedAt, repos: repos)
    }
}

@Suite("Math Frontier Scoring & Answer Normalization (#1310)")
struct MathFrontierScoring1310Tests {
    @Test("MathFrontierAnswerNormalizer extracts last boxed answer with nested braces and normalizes LaTeX fractions and commas")
    func extractsLastBoxedAndNormalizesLatex() {
        let trace = "First guess \\boxed{99}. After checking, the exact ratio is $\\boxed{\\dfrac{3}{6}}$."
        #expect(MathFrontierAnswerNormalizer.extractLastBoxed(trace) == "\\dfrac{3}{6}")
        #expect(MathFrontierAnswerNormalizer.normalizeLatex(trace) == "3/6")
        #expect(MathFrontierAnswerNormalizer.parseNumeric(trace) == 0.5)
        #expect(MathFrontierAnswerNormalizer.normalizeLatex("\\text{1,024}.") == "1024")
        #expect(MathFrontierAnswerNormalizer.parseNumeric("\\frac{-7}{2}") == -3.5)
    }

    @Test("MathFrontierScoring verifies numeric equivalence, PRM800K step ratings, IMO 0-7 rubrics, Lean 4 proofs, and DDAR geometry")
    func scoresAllFiveMathModalities() {
        let fracPass = MathFrontierScoring.scoreFinalAnswer(response: "Therefore \\boxed{0.5}.", expected: "\\frac{1}{2}")
        #expect(fracPass.passed && fracPass.method == "numeric_equiv")

        let fracFail = MathFrontierScoring.scoreFinalAnswer(response: "\\boxed{0.75}", expected: "\\frac{1}{2}")
        #expect(!fracFail.passed && fracFail.score == 0.0)

        let prmExact = MathFrontierScoring.scorePRM800KStep(response: "Rating: \\boxed{+1}", expectedRating: 1)
        #expect(prmExact.passed && prmExact.score == 1.0)
        let prmAdjacent = MathFrontierScoring.scorePRM800KStep(response: "neutral", expectedRating: 1)
        #expect(!prmAdjacent.passed && prmAdjacent.score == 0.5)
        let prmOpposite = MathFrontierScoring.scorePRM800KStep(response: "-1", expectedRating: 1)
        #expect(!prmOpposite.passed && prmOpposite.score == 0.0)

        let rubricExact = MathFrontierScoring.scoreIMOGlobalRubric(response: "Score: \\boxed{7}", expectedGrade: 7)
        #expect(rubricExact.passed && rubricExact.score == 1.0)
        let rubricOff = MathFrontierScoring.scoreIMOGlobalRubric(response: "Grade 5", expectedGrade: 7)
        #expect(!rubricOff.passed && abs(rubricOff.score - (5.0 / 7.0)) < 1e-6)

        let leanOK = MathFrontierScoring.scoreLean4Proof("theorem t (n : Nat) : n = n := by rfl")
        #expect(leanOK.passed)
        let leanSorry = MathFrontierScoring.scoreLean4Proof("theorem t (n : Nat) : n = n := by sorry")
        #expect(!leanSorry.passed && leanSorry.method == "lean_forbidden_sorry")
        let leanAxiom = MathFrontierScoring.scoreLean4Proof("axiom cheat : False\ntheorem t : False := cheat")
        #expect(!leanAxiom.passed && leanAxiom.method == "lean_forbidden_axiom")
        let leanUnbalanced = MathFrontierScoring.scoreLean4Proof("theorem t : True := by (trivial")
        #expect(!leanUnbalanced.passed && leanUnbalanced.method == "lean_unbalanced")

        let ddarOK = MathFrontierScoring.scoreGeometryDDAR(
            response: "Construct midp m a b; midp n a c => para m n b c qed",
            goalPredicate: "para m n b c"
        )
        #expect(ddarOK.passed && ddarOK.score == 1.0)
        let ddarIncomplete = MathFrontierScoring.scoreGeometryDDAR(response: "para m n b c sorry", goalPredicate: "para m n b c")
        #expect(!ddarIncomplete.passed)
    }
}

@Suite("Math Frontier Repo Parsers & Adapters (#1310)")
struct MathFrontierRepoAdapters1310Tests {
    @Test("All 7 OpenAI, Anthropic, and DeepMind math adapters register in BenchmarkAdapterRegistry.standard and BenchmarkAdapterID.known")
    func allSevenFrontierMathAdaptersRegistered() {
        let ids = [
            "openai-math",
            "openai-prm800k",
            "anthropic-formal-math",
            "anthropic-fermats-last-theorem",
            "deepmind-imobench",
            "deepmind-alphaevolve",
            "deepmind-alphageometry2",
        ]
        for id in ids {
            #expect(BenchmarkAdapterID.known.contains(id))
            let adapter = BenchmarkAdapterRegistry.standard.adapter(for: id)
            #expect(adapter != nil)
            #expect(adapter?.tier == .pureSwift)
        }
    }

    @Test("OpenAIPRM800KParser loads nested phase JSONL and flat grading JSONL while rejecting malformed payloads")
    func prm800kParserAndSecurity() throws {
        let dir = try MathFrontierTestHelpers.makeTempDir(prefix: "prm800k")
        defer { try? FileManager.default.removeItem(at: dir) }
        let phaseLine = #"{"question":{"problem":"What is 2+2?","ground_truth_answer":"4"},"label":{"steps":[{"completions":[{"text":"2+2=4","rating":1},{"text":"2+2=5","rating":-1}]}]}}"#
        let flatLine = #"{"id":"flat-1","problem":"Compute 3^2","ground_truth_answer":"9"}"#
        try MathFrontierTestHelpers.writeText("\(phaseLine)\n\(flatLine)\n", to: dir.appendingPathComponent("phase2_test.jsonl"))

        let records = try OpenAIPRM800KParser.loadPath(at: dir)
        #expect(records.count == 3)
        #expect(records[0].kind == .stepRating && records[0].expectedRating == 1)
        #expect(records[1].kind == .stepRating && records[1].expectedRating == -1)
        #expect(records[2].kind == .finalAnswer && records[2].groundTruthAnswer == "9")

        #expect(throws: BenchmarkError.self) {
            _ = try OpenAIPRM800KParser.parseJSONL(Data("{broken\n".utf8))
        }
    }

    @Test("AnthropicFLTParser parses lakefile.toml and FLT Lean modules while enforcing DJ-16 symlink rejection")
    func fltParserAndSymlinkGuard() throws {
        let dir = try MathFrontierTestHelpers.makeTempDir(prefix: "flt")
        let outside = try MathFrontierTestHelpers.makeTempDir(prefix: "flt-outside")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }
        try MathFrontierTestHelpers.writeText("name = \"FLT\"\n", to: dir.appendingPathComponent("lakefile.toml"))
        try MathFrontierTestHelpers.writeText(
            "theorem flt_base (n : Nat) : n + 0 = n := by simp\n",
            to: dir.appendingPathComponent("FLT/Basic.lean")
        )
        let secret = outside.appendingPathComponent("Secret.lean")
        try MathFrontierTestHelpers.writeText("theorem leak : True := by trivial\n", to: secret)
        try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent("FLT/Link.lean"), withDestinationURL: secret)

        let tasks = try AnthropicFLTParser.loadDirectory(at: dir)
        #expect(tasks.count == 1)
        #expect(tasks[0].packageName == "FLT")
        #expect(tasks[0].declarations.count == 1)
        #expect(!tasks[0].hasSorry)
    }

    @Test("DeepMindAlphaGeometry2Parser parses imo_ag_30.txt paired format and JSONL and rejects empty input")
    func alphaGeometry2ParserAndValidation() throws {
        let dir = try MathFrontierTestHelpers.makeTempDir(prefix: "ag2")
        defer { try? FileManager.default.removeItem(at: dir) }
        let imoAG = """
            2000_p1
            a b = segment a b; g1 = on_tline g1 a a b ? perp g1 a a b
            2002_p2
            a b c = triangle a b c; m = midpoint m b c ? coll m b c
            """
        try MathFrontierTestHelpers.writeText(imoAG, to: dir.appendingPathComponent("imo_ag_30.txt"))
        let problems = try DeepMindAlphaGeometry2Parser.loadPath(at: dir)
        #expect(problems.count == 2)
        #expect(problems[0].id == "2000_p1" && problems[0].goalPredicate == "perp g1 a a b")
        #expect(problems[1].id == "2002_p2" && problems[1].goalPredicate == "coll m b c")

        #expect(throws: BenchmarkError.self) {
            _ = try DeepMindAlphaGeometry2Parser.parseIMOAG30Text("   \n# comment only\n")
        }
    }

    @Test("All 3 new Frontier Math adapters execute end-to-end against mock endpoints and BenchmarkRunner")
    func newAdaptersRunEndToEnd() async throws {
        let prmEndpoint = MathFrontierTestHelpers.mockEndpoint { prompt in
            prompt.contains("Rate this step") ? "\\boxed{+1}" : "Answer: \\boxed{156}"
        }
        let prmOut = try await OpenAIPRM800KAdapter().run(
            context: MathFrontierTestHelpers.makeContext(adapter: "openai-prm800k", endpoint: prmEndpoint)
        )
        #expect(prmOut.metrics["accuracy"] == 1.0 && prmOut.metrics["step_count"] == 1.0)

        let fltEndpoint = MathFrontierTestHelpers.mockEndpoint { _ in
            "theorem flt_zero_case (n : Nat) : 0^n + 0^n = 0^n := by simp"
        }
        let fltOut = try await AnthropicFLTAdapter().run(
            context: MathFrontierTestHelpers.makeContext(adapter: "anthropic-fermats-last-theorem", endpoint: fltEndpoint)
        )
        #expect(fltOut.metrics["accuracy"] == 1.0)

        let agEndpoint = MathFrontierTestHelpers.mockEndpoint { _ in
            "By midpoint theorem, midp m a b and midp n a c imply para m n b c qed"
        }
        let agOut = try await DeepMindAlphaGeometry2Adapter().run(
            context: MathFrontierTestHelpers.makeContext(adapter: "deepmind-alphageometry2", endpoint: agEndpoint)
        )
        #expect(agOut.metrics["accuracy"] == 1.0)

        let suite = BenchmarkSuiteSpec(tasks: [
            BenchmarkTaskSpec(adapter: "openai-prm800k", target: "model:math"),
            BenchmarkTaskSpec(adapter: "anthropic-fermats-last-theorem", target: "model:math"),
            BenchmarkTaskSpec(adapter: "deepmind-alphageometry2", target: "model:math"),
        ])
        var spec = ComposeSpec(
            name: "math-1310-suite",
            models: ["math": .init(source: .local("math"))],
            answer: "math"
        )
        spec.benchmarks = ComposeBenchmarksSpec(suites: ["frontier": suite])
        let runner = BenchmarkRunner()
        let artifact = try await runner.run(BenchmarkSuiteRunRequest(
            spec: spec,
            composeYAML: "name: math-1310-suite",
            suiteName: "frontier",
            endpoint: MathFrontierTestHelpers.mockEndpoint { prompt in
                if prompt.contains("Rate this step") { return "\\boxed{+1}" }
                if prompt.contains("Lean 4") { return "theorem flt_zero_case (n : Nat) : 0^n + 0^n = 0^n := by simp" }
                if prompt.contains("AlphaGeometry2") { return "midp m a b; para m n b c qed" }
                return "\\boxed{156}"
            }
        ))
        #expect(artifact.scorecard.passed)
        #expect(artifact.scorecard.metrics["accuracy"] == 1.0)
    }
}

@Suite("Math Frontier 6-Axis Hypothesis Evaluation & Watch Cadence (#1310)")
struct MathFrontierEvaluationHarness1310Tests {
    @Test("Watch cadence distinguishes fresh, overdue, and missing snapshots relative to injected clock")
    func watchCadenceEvaluation() {
        let now = Date(timeIntervalSince1970: 1_797_120_000)
        let freshSnap = MathFrontierTestHelpers.makeHealthyWatchSnapshot(capturedAt: "2026-12-12T00:00:00Z")
        let fresh = MathFrontierEvaluationHarness.checkWatchCadence(snapshot: freshSnap, referenceDate: now, maxAgeDays: 7.0)
        #expect(fresh.state == .fresh && fresh.healthyRepos == 9)

        let staleSnap = MathFrontierTestHelpers.makeHealthyWatchSnapshot(capturedAt: "2026-11-01T00:00:00Z")
        let overdue = MathFrontierEvaluationHarness.checkWatchCadence(snapshot: staleSnap, referenceDate: now, maxAgeDays: 7.0)
        #expect(overdue.state == .overdue)

        let missing = MathFrontierEvaluationHarness.checkWatchCadence(snapshot: nil, referenceDate: now)
        #expect(missing.state == .missing && missing.totalRepos == 9)
    }

    @Test("Evaluation harness scores all 14 hypotheses across 6 axes and encodes markdown and JSON reports")
    func sixAxisHypothesisScoringReport() throws {
        let outputs: [String: BenchmarkAdapterOutput] = [
            "openai-math": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 1.0]),
            "openai-prm800k": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 0.9]),
            "anthropic-formal-math": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 1.0]),
            "anthropic-fermats-last-theorem": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 0.8]),
            "deepmind-imobench": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 0.85]),
            "deepmind-alphaevolve": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 1.0]),
            "deepmind-alphageometry2": BenchmarkAdapterOutput(samples: [], metrics: ["accuracy": 0.95]),
        ]
        let now = Date(timeIntervalSince1970: 1_797_120_000)
        let snap = MathFrontierTestHelpers.makeHealthyWatchSnapshot(capturedAt: "2026-12-12T00:00:00Z")
        let report = MathFrontierEvaluationHarness.evaluate(
            outputsByAdapter: outputs,
            watchSnapshot: snap,
            referenceDate: now
        )
        #expect(report.hypotheses.count == 14)
        #expect(Set(report.hypotheses.map(\.axis)).count == 6)
        #expect(report.meanHypothesisScore > 0.85)
        let md = report.renderMarkdown()
        #expect(md.contains("H-Q1") && md.contains("H-W1") && md.contains("active-fresh"))
        let jsonData = try report.encodeJSON()
        let decoded = try JSONDecoder().decode(MathFrontierEvaluationReport.self, from: jsonData)
        #expect(decoded == report)
    }
}
