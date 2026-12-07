import Foundation
import Hummingbird
import HummingbirdTesting
import NIOCore
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltServer

private actor SearchTestClock {
    var time = 0.0
    var calls = 0

    func advance(by delta: Double) -> Double {
        time += delta
        return time
    }

    func nextCall(advanceBy delta: Double) -> Int {
        calls += 1
        time += delta
        return calls
    }

    func current() -> Double { time }
}

private struct ScriptedModelTarget: AnswerTarget {
    let modelName: String
    let isCloud: Bool
    let tokensPerCall: Int
    let costPerCall: Double?
    let replyForPrompt: @Sendable (GenerationRequest) throws(BasaltError) -> String

    func answer(_ request: GenerationRequest) async throws(BasaltError) -> AnswerReply {
        let text = try replyForPrompt(request)
        return AnswerReply(text: text, model: modelName, tokens: tokensPerCall, cost: costPerCall)
    }
}

@Suite("Compose v3 P4-P5 evolutionary structure search and failed-variant persistence (#898)")
struct ComposeV3SearchAndExperienceTests {
    static func multiModelSpec() -> ComposeSpec {
        let models: [String: ComposeSpec.Model] = [
            "weak": ComposeSpec.Model(source: .local("org/weak-2b")),
            "strong": ComposeSpec.Model(source: .local("org/strong-9b")),
        ]
        var decide = GraphStepSpec(id: "route", type: .decide)
        decide.cascade = ["weak"]
        decide.inputs = ["state": .string("$input.text")]

        var draft = GraphStepSpec(id: "draft", type: .model)
        draft.needs = ["route"]
        draft.model = "weak"
        draft.maxTokens = 256
        draft.temperature = 0.4
        draft.inputs = ["prompt": .string("{{$input.text}}")]
        draft.out = .text

        var answer = GraphStepSpec(id: "answer", type: .model)
        answer.needs = ["draft"]
        answer.model = "weak"
        answer.maxTokens = 256
        answer.temperature = 0.4
        answer.inputs = ["prompt": .string("Refine: {{draft}} | {{$input.text}}")]
        answer.out = .text

        let graph = ComposeGraphSpec(
            budget: GraphBudgetSpec(maxModelCalls: 8, maxTokens: 4000),
            steps: [decide, draft, answer],
            output: "answer"
        )
        var spec = ComposeSpec(name: "search-desk", models: models, answer: "weak")
        spec.version = 3
        spec.hasPipeline = false
        spec.graphs[ComposeSpec.defaultPipeline] = graph
        return spec
    }
}

extension ComposeV3SearchAndExperienceTests {
    @Test("All 9 mutation operators produce valid mutated graphs and ComposeGraphValidator gates invalid mutations")
    func mutationOperatorsAndValidatorGating() {
        let spec = Self.multiModelSpec()
        let baseGraph = spec.graphs["default"]!
        let baseSignature = ComposeGraphMutator.signature(of: baseGraph)
        var rng = SplitMix64(seed: 123)

        for op in GraphMutationOperator.allCases {
            let proposal = ComposeGraphMutator.apply(op, to: baseGraph, spec: spec, rng: &rng)
            #expect(proposal != nil, "expected operator \(op.rawValue) to produce a mutation")
            if let proposal {
                #expect(proposal.signature != baseSignature, "operator \(op.rawValue) must change graph signature")
                let gate = ComposeGraphMutator.validate(proposal.graph, name: "default", in: spec)
                #expect(gate.isValid, "operator \(op.rawValue) produced invalid graph: \(gate.reasons)")
            }
        }

        var broken = baseGraph
        broken.steps[0].needs = ["ghost_step"]
        broken.steps[2].model = "undeclared_model"
        broken.output = "missing_output"
        let invalidGate = ComposeGraphMutator.validate(broken, name: "default", in: spec)
        #expect(!invalidGate.isValid)
        #expect(invalidGate.reasons.contains { $0.contains("ghost_step") })
        #expect(invalidGate.reasons.contains { $0.contains("undeclared_model") })
        #expect(invalidGate.reasons.contains { $0.contains("missing_output") })
    }

    @Test("Multi-task scoring evaluates terms, JSON keys, forbidden terms, step failures, and tie-breaks by cost/tokens")
    func multiTaskScoringAggregator() {
        var jsonTask = GraphSearchTask(id: "t2", text: "json")
        jsonTask.expectsJSON = true
        jsonTask.requiredJSONKeys = ["status", "count"]
        var safeTask = GraphSearchTask(id: "t3", text: "safe")
        safeTask.forbiddenTerms = ["leak"]
        let tasks = [
            GraphSearchTask(id: "t1", text: "summarize", requiredTerms: ["PASS", "ok"], expected: "ok"),
            jsonTask,
            safeTask,
        ]
        let ok1 = GraphRunResponse(
            graph: "default",
            outputStep: "answer",
            output: GraphStepOutput(text: "PASS: ok"),
            steps: [GraphStepReceipt(id: "answer", index: 0, type: .model, status: .ok).withMetrics(ms: 10, tokens: 20, cost: 0.01, modelCalls: 1)],
            ms: 10
        )
        let ok2 = GraphRunResponse(
            graph: "default",
            outputStep: "answer",
            output: GraphStepOutput(text: #"{"status":"ok","count":2}"#),
            steps: [GraphStepReceipt(id: "answer", index: 0, type: .model, status: .ok).withMetrics(ms: 12, tokens: 30, cost: 0.02, modelCalls: 1)],
            ms: 12
        )
        let bad3 = GraphRunResponse(
            graph: "default",
            outputStep: "answer",
            output: GraphStepOutput(text: "contains leak"),
            steps: [GraphStepReceipt(id: "answer", index: 0, type: .model, status: .failed, error: "boom").withMetrics(ms: 5, tokens: 5, modelCalls: 1)],
            ms: 5
        )
        let evals = [
            GraphSearchScorer.evaluateTask(tasks[0], response: ok1),
            GraphSearchScorer.evaluateTask(tasks[1], response: ok2),
            GraphSearchScorer.evaluateTask(tasks[2], response: bad3),
        ]
        #expect(evals[0].score == 1.0 && evals[0].conforms)
        #expect(evals[1].score == 1.0 && evals[1].conforms)
        #expect(!evals[2].conforms && evals[2].score <= 0.2)
        #expect(evals[2].failureReasons.contains { $0.contains("forbidden-term(leak)") })
        #expect(evals[2].failureReasons.contains { $0.contains("step 'answer' failed") })

        let agg = GraphSearchScorer.aggregate(evals)
        #expect(agg.totalTokens == 55)
        #expect(abs(agg.totalCost - 0.03) < 1e-9)
        #expect(agg.passRate < 0.7)
        #expect(agg.failureReasons.contains { $0.hasPrefix("t3:") })

        let cheaper = GraphMultiTaskScore(meanScore: 1.0, passRate: 1.0, totalTokens: 10, totalMs: 5, totalCost: 0.01)
        let pricier = GraphMultiTaskScore(meanScore: 1.0, passRate: 1.0, totalTokens: 10, totalMs: 5, totalCost: 0.05)
        #expect(GraphSearchScorer.isBetter(cheaper, than: pricier))
        #expect(!GraphSearchScorer.isBetter(pricier, than: cheaper))
    }
}

extension ComposeV3SearchAndExperienceTests {
    static func improveFixture(chat: any ModelOrchestrating) -> (spec: ComposeSpec, evaluator: GraphEvaluator, tasks: [GraphSearchTask]) {
        let models: [String: ComposeSpec.Model] = [
            "weak": ComposeSpec.Model(source: .local("org/weak")),
            "strong": ComposeSpec.Model(source: .local("org/strong")),
        ]
        var answer = GraphStepSpec(id: "answer", type: .model)
        answer.model = "weak"
        answer.maxTokens = 128
        answer.temperature = 0.4
        answer.inputs = ["prompt": .string("{{$input.text}}")]
        answer.out = .text
        var spec = ComposeSpec(name: "improve-test", models: models, answer: "weak")
        spec.version = 3
        spec.hasPipeline = false
        spec.graphs["default"] = ComposeGraphSpec(steps: [answer], output: "answer")
        let weakTarget = ScriptedModelTarget(modelName: "weak", isCloud: false, tokensPerCall: 10, costPerCall: 0) { req in
            req.prompt.contains("alpha") ? "alpha" : "bad"
        }
        let strongTarget = ScriptedModelTarget(modelName: "strong", isCloud: false, tokensPerCall: 12, costPerCall: 0) { req in
            if req.prompt.contains("alpha") { return "VERIFIED alpha" }
            if req.prompt.contains("beta") { return "VERIFIED beta" }
            return #"{"status":"ok","summary":"VERIFIED"}"#
        }
        let targets: [String: any AnswerTarget] = ["weak": weakTarget, "strong": strongTarget]
        let evaluator = GraphEvaluator { graph, candidateSpec, input in
            let runtime = GraphRuntimeSystem(name: "default", spec: graph, allGraphs: candidateSpec.graphs, targets: targets)
            return try await GraphRunner(chat: chat, system: runtime).run(
                input, origin: RequestOrigin(source: "test", endpoint: "search", stream: false), sessionId: nil
            )
        }
        var jsonTask = GraphSearchTask(id: "t-json", text: "json", requiredTerms: ["VERIFIED"])
        jsonTask.expectsJSON = true
        jsonTask.requiredJSONKeys = ["status", "summary"]
        let tasks = [
            GraphSearchTask(id: "t-alpha", text: "alpha", requiredTerms: ["VERIFIED"], expected: "alpha"),
            GraphSearchTask(id: "t-beta", text: "beta", requiredTerms: ["VERIFIED"], expected: "beta"),
            jsonTask,
        ]
        return (spec, evaluator, tasks)
    }

    @Test("Evolutionary search discovers stronger model/structure and outperforms baseline across multi-task suite")
    func evolutionarySearchImprovesOverBaseline() async throws {
        let (_, chat) = try await PipelineAPITests.chat()
        let fixture = Self.improveFixture(chat: chat)
        var budget = GraphSearchBudget(maxRollouts: 30, maxTokens: 5000, maxSeconds: 60, usdMax: 1.0, maxGenerations: 3, seed: 7)
        budget.candidatesPerGeneration = 6
        let result = try await GraphStructureSearch(evaluator: fixture.evaluator).search(
            spec: fixture.spec, tasks: fixture.tasks, budget: budget
        )

        #expect(result.improved)
        #expect(result.winningScore.meanScore > result.baselineScore.meanScore)
        #expect(result.winningScore.passRate == 1.0)
        #expect(result.winningGraph.steps.contains { $0.model == "strong" })
        #expect(result.run.entries.contains { $0.isWinner && $0.admitted })
        #expect(result.run.entries.contains { !$0.admitted && !$0.reasons.isEmpty })

        var wonSpec = fixture.spec
        wonSpec.graphs["default"] = result.winningGraph
        let usedModels = wonSpec.graphReferencedModels
        wonSpec.models = wonSpec.models.filter { usedModels.contains($0.key) }
        let parsed = try ComposeFile.parse(ComposeGraphLifter.liftYAML(wonSpec), file: "won.yaml")
        #expect(parsed.issues.isEmpty)
    }
}

extension ComposeV3SearchAndExperienceTests {
    @Test("Strict rollout, token, cost, and clock-injected time budget caps bound search execution")
    func budgetExhaustionBounds() async throws {
        let (_, chat) = try await PipelineAPITests.chat()
        let spec = Self.multiModelSpec()
        let targets: [String: any AnswerTarget] = [
            "weak": ScriptedModelTarget(modelName: "weak", isCloud: false, tokensPerCall: 20, costPerCall: 0.01) { _ in "ok" },
            "strong": ScriptedModelTarget(modelName: "strong", isCloud: false, tokensPerCall: 20, costPerCall: 0.01) { _ in "ok" },
        ]
        let tasks = [
            GraphSearchTask(id: "t1", text: "a", requiredTerms: ["ok"]),
            GraphSearchTask(id: "t2", text: "b", requiredTerms: ["ok"]),
        ]
        let evaluator = GraphEvaluator { graph, candidateSpec, input in
            let runtime = GraphRuntimeSystem(
                name: "default",
                spec: graph,
                allGraphs: candidateSpec.graphs,
                targets: targets,
                deciders: ["route": GatingDecisionEngine()]
            )
            return try await GraphRunner(chat: chat, system: runtime).run(
                input, origin: RequestOrigin(source: "test", endpoint: "search", stream: false), sessionId: nil
            )
        }

        let rolloutRes = try await GraphStructureSearch(evaluator: evaluator).search(
            spec: spec, tasks: tasks, budget: GraphSearchBudget(maxRollouts: 3, maxTokens: 5000, maxSeconds: 60, usdMax: 1.0, maxGenerations: 4)
        )
        #expect(rolloutRes.run.rolloutsUsed == 3)
        #expect(rolloutRes.run.stopReason == "budget exceeded: max_rollouts")

        let tokenRes = try await GraphStructureSearch(evaluator: evaluator).search(
            spec: spec, tasks: tasks, budget: GraphSearchBudget(maxRollouts: 20, maxTokens: 45, maxSeconds: 60, usdMax: 1.0, maxGenerations: 4)
        )
        #expect(tokenRes.run.tokensUsed <= 80)
        #expect(tokenRes.run.stopReason == "budget exceeded: max_tokens")

        let costRes = try await GraphStructureSearch(evaluator: evaluator).search(
            spec: spec, tasks: tasks, budget: GraphSearchBudget(maxRollouts: 20, maxTokens: 5000, maxSeconds: 60, usdMax: 0.03, maxGenerations: 4)
        )
        #expect(costRes.run.stopReason == "budget exceeded: usd_max")

        let clock = Mutex(0.0)
        let ticking = GraphEvaluator { graph, candidateSpec, input in
            clock.withLock { $0 += 3.0 }
            return try await evaluator.run(graph, candidateSpec, input)
        }
        let timeExceeded = try await GraphStructureSearch(
            evaluator: ticking,
            now: { clock.withLock { $0 } }
        ).search(
            spec: spec, tasks: tasks, budget: GraphSearchBudget(maxRollouts: 20, maxTokens: 5000, maxSeconds: 5.0, usdMax: 1.0, maxGenerations: 4)
        )
        #expect(timeExceeded.run.rolloutsUsed == 2)
        #expect(timeExceeded.run.stopReason == "budget exceeded: max_seconds")
    }

    @Test("Cancelled search shields persistence of partial ledger into Experience Library")
    func cancellationShieldsPersistence() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        let spec = Self.multiModelSpec()
        let tasks = [
            GraphSearchTask(id: "t1", text: "a", requiredTerms: ["ok"]),
            GraphSearchTask(id: "t2", text: "b", requiredTerms: ["ok"]),
        ]
        let (startedStream, startedCont) = AsyncStream.makeStream(of: Void.self)
        let (gateStream, gateCont) = AsyncStream.makeStream(of: Void.self)
        let counter = SearchTestClock()
        let evaluator = GraphEvaluator { graph, _, _ in
            let n = await counter.nextCall(advanceBy: 1.0)
            if n == 2 {
                startedCont.yield()
                for await _ in gateStream {}
            }
            return GraphRunResponse(
                graph: "default",
                outputStep: graph.output,
                output: GraphStepOutput(text: "ok"),
                steps: [GraphStepReceipt(id: graph.output, index: 0, type: .model, status: .ok).withMetrics(tokens: 5, modelCalls: 1)],
                ms: 1
            )
        }
        let searcher = GraphStructureSearch(evaluator: evaluator, library: library)
        let searchTask = Task {
            try await searcher.search(spec: spec, tasks: tasks, budget: GraphSearchBudget(maxRollouts: 10, maxGenerations: 2))
        }
        for await _ in startedStream { break }
        searchTask.cancel()
        gateCont.finish()

        await #expect(throws: CancellationError.self) {
            _ = try await searchTask.value
        }
        let persisted = try await library.recentSearchRuns(limit: 5)
        #expect(persisted.count == 1)
        #expect(persisted[0].stopReason == "cancelled")
    }
}

extension ComposeV3SearchAndExperienceTests {
    static func makeSeededFailedRun(spec: ComposeSpec, baseGraph: ComposeGraphSpec, badSignature: String) -> SearchRun {
        var failedEntry = SearchLedgerEntry(
            candidateId: "cand_1",
            mutation: "swap_model",
            score: 0.2,
            admitted: false,
            isWinner: false,
            reasons: ["t1: answer-mismatch"]
        )
        failedEntry.parentId = "baseline"
        failedEntry.generation = 1
        failedEntry.signature = badSignature

        var baseEntry = SearchLedgerEntry(
            candidateId: "baseline",
            mutation: "baseline",
            score: 0.8,
            admitted: true,
            isWinner: true
        )
        baseEntry.signature = ComposeGraphMutator.signature(of: baseGraph)

        var run = SearchRun(
            runId: "seed-run-1",
            kind: .composeGraph,
            domain: spec.name,
            targetName: "default",
            createdAt: "2026-12-07T00:00:00Z",
            winningCandidateId: "baseline"
        )
        run.baselineScore = 0.8
        run.winningScore = 0.8
        run.entries = [baseEntry, failedEntry]
        run.rolloutsUsed = 2
        run.tokensUsed = 20
        run.elapsedSeconds = 0.1
        run.taskIds = ["t1"]
        return run
    }

    @Test("HarnessExperienceLibrary persists winning and failed variants with attribution reasons across reload and avoids them")
    func libraryPersistenceReloadAndAvoidance() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        let spec = Self.multiModelSpec()
        let baseGraph = spec.graphs["default"]!
        var badGraph = baseGraph
        badGraph.steps[2].model = "strong"
        let badSig = ComposeGraphMutator.signature(of: badGraph)
        try await library.recordSearchRun(Self.makeSeededFailedRun(spec: spec, baseGraph: baseGraph, badSignature: badSig))

        let reloaded = HarnessExperienceLibrary(rootDirectory: root)
        let recent = try await reloaded.recentSearchRuns(limit: 5)
        #expect(recent.count == 1)
        #expect(recent[0].entries.count == 2)
        let failed = try await reloaded.failedVariants(domain: spec.name, kind: .composeGraph)
        #expect(failed.count == 1)
        #expect(failed[0].reasons == ["t1: answer-mismatch"])
        let avoided = try await reloaded.failedVariantSignatures(domain: spec.name, kind: .composeGraph)
        #expect(avoided.contains(badSig))

        let (_, chat) = try await PipelineAPITests.chat()
        let targets: [String: any AnswerTarget] = [
            "weak": ScriptedModelTarget(modelName: "weak", isCloud: false, tokensPerCall: 5, costPerCall: 0) { _ in "ok" },
            "strong": ScriptedModelTarget(modelName: "strong", isCloud: false, tokensPerCall: 5, costPerCall: 0) { _ in "bad" },
        ]
        let evaluator = GraphEvaluator { graph, candidateSpec, input in
            let sig = ComposeGraphMutator.signature(of: graph)
            #expect(sig != badSig, "previously failed variant signature must be avoided")
            let runtime = GraphRuntimeSystem(name: "default", spec: graph, allGraphs: candidateSpec.graphs, targets: targets)
            return try await GraphRunner(chat: chat, system: runtime).run(
                input, origin: RequestOrigin(source: "test", endpoint: "search", stream: false), sessionId: nil
            )
        }
        var avoidBudget = GraphSearchBudget(maxRollouts: 10, maxGenerations: 2, seed: 42)
        avoidBudget.candidatesPerGeneration = 4
        let result = try await GraphStructureSearch(evaluator: evaluator, library: reloaded).search(
            spec: spec,
            tasks: [GraphSearchTask(id: "t1", text: "q", requiredTerms: ["ok"])],
            budget: avoidBudget,
            avoidFailedVariants: true
        )
        #expect(result.run.entries.allSatisfy { $0.signature != badSig || !$0.evaluated })
        #expect(try await reloaded.recentSearchRuns(limit: 10).count == 2)
    }

    @Test("HarnessOptimizer persists both winning and rejected/losing variants to recentSearchRuns")
    func harnessOptimizerPersistsFailedVariants() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        var script = HarnessScript()
        script.invariant = "invalid json"
        let (optimizer, _) = try await HarnessOptimizerTests.optimizer(script, library: library)
        _ = try await optimizer.optimize(task: HarnessOptimizerTests.task, base: HarnessOptimizerTests.base, k: 1)

        let runs = try await library.recentSearchRuns(limit: 5)
        #expect(runs.count == 1)
        #expect(runs[0].kind == .harness)
        #expect(runs[0].entries.contains { $0.isWinner && $0.admitted })
        #expect(runs[0].entries.contains { !$0.admitted && !$0.evaluated && !$0.reasons.isEmpty })
        #expect(runs[0].entries.contains { !$0.isWinner && $0.evaluated && !$0.reasons.isEmpty })
    }
}

extension ComposeV3SearchAndExperienceTests {
    @Test("CLI compose search argument validation and REST /v1/compose/search + /v1/compose/search/runs round-trip")
    func cliAndRestSurface() async throws {
        #expect(throws: (any Error).self) {
            try ComposeCommand.Search.parse(["document-qa"])
        }
        #expect(throws: (any Error).self) {
            try ComposeCommand.Search.parse(["document-qa", "--task", "hi", "--max-rollouts", "0"])
        }
        let parsedCLI = try ComposeCommand.Search.parse(["document-qa", "--task", "hi", "--max-rollouts", "8", "--json"])
        #expect(parsedCLI.maxRollouts == 8 && parsedCLI.json)

        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let library = HarnessExperienceLibrary(rootDirectory: root)
        let (_, chat) = try await PipelineAPITests.chat { _ in "VERIFIED answer" }
        var services = GraphServices(harnessLibrary: library)
        services.harnessLibrary = library
        let server = RESTServer(orchestrator: chat, config: try ServerConfig(modelPath: "mock"))
            .withGraphServices(services)

        let body: [String: Any] = [
            "domain": "rest-search",
            "models": ["chat": "org/mock-chat"],
            "steps": [
                ["id": "answer", "type": "model", "model": "chat", "in": ["prompt": "{{$input.text}}"], "out": "text"],
            ],
            "output": "answer",
            "tasks": [
                ["id": "t1", "text": "hello", "required_terms": ["VERIFIED"]],
            ],
            "budget": ["max_rollouts": 4, "max_generations": 1, "candidates_per_generation": 2],
        ]
        let payload = try JSONSerialization.data(withJSONObject: body)
        try await Application(router: server.makeRouter()).test(.router) { client in
            let searchRes = try await client.execute(
                uri: "/v1/compose/search", method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(bytes: payload)
            ) { res -> ComposeSearchResponse in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(ComposeSearchResponse.self, from: Data(buffer: res.body))
            }
            #expect(searchRes.winningScore == 1.0)
            #expect(searchRes.run.rolloutsUsed >= 1)

            let runsRes = try await client.execute(uri: "/v1/compose/search/runs?limit=5", method: .get) { res -> ComposeSearchRunsResponse in
                #expect(res.status == .ok)
                return try JSONDecoder().decode(ComposeSearchRunsResponse.self, from: Data(buffer: res.body))
            }
            #expect(runsRes.runs.count == 1)
            #expect(runsRes.runs[0].runId == searchRes.run.runId)

            try await client.execute(uri: "/v1/compose/search/runs?limit=0", method: .get) { res in
                #expect(res.status == .badRequest)
            }
        }
    }

    @Test("Corrupt search-runs.jsonl errors on read without mutating disk, quarantines on write, and held_out tasks stay out of search selection")
    func corruptLedgerAndHeldOutSplit() async throws {
        let root = HarnessLibraryTests.tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let runsFile = root.appendingPathComponent("search-runs.jsonl")
        try "not-valid-jsonl\n".write(to: runsFile, atomically: true, encoding: .utf8)
        let library = HarnessExperienceLibrary(rootDirectory: root)
        await #expect(throws: HarnessLibraryError.self) {
            _ = try await library.recentSearchRuns(limit: 5)
        }
        #expect(try String(contentsOf: runsFile, encoding: .utf8) == "not-valid-jsonl\n")

        let (_, chat) = try await PipelineAPITests.chat()
        let spec = Self.multiModelSpec()
        let targets: [String: any AnswerTarget] = [
            "weak": ScriptedModelTarget(modelName: "weak", isCloud: false, tokensPerCall: 5, costPerCall: 0) { _ in "ok" },
            "strong": ScriptedModelTarget(modelName: "strong", isCloud: false, tokensPerCall: 5, costPerCall: 0) { _ in "ok" },
        ]
        let evaluator = GraphEvaluator { graph, candidateSpec, input in
            let runtime = GraphRuntimeSystem(name: "default", spec: graph, allGraphs: candidateSpec.graphs, targets: targets, deciders: ["route": GatingDecisionEngine()])
            return try await GraphRunner(chat: chat, system: runtime).run(
                input, origin: RequestOrigin(source: "test", endpoint: "search", stream: false), sessionId: nil
            )
        }
        let tasks = [
            GraphSearchTask(id: "train-1", text: "train", requiredTerms: ["ok"], split: .train),
            GraphSearchTask(id: "hold-1", text: "hold", requiredTerms: ["ok"], split: .heldOut),
        ]
        var heldBudget = GraphSearchBudget(maxRollouts: 4, maxGenerations: 1)
        heldBudget.candidatesPerGeneration = 1
        let result = try await GraphStructureSearch(evaluator: evaluator, library: library).search(
            spec: spec, tasks: tasks, budget: heldBudget
        )
        #expect(result.run.taskIds == ["train-1"])
        let quarantined = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { $0.hasPrefix("search-runs.jsonl.corrupt-") }
        #expect(quarantined.count == 1)
        #expect(try await library.recentSearchRuns(limit: 5).count == 1)
    }
}
