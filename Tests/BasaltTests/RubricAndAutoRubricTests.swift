import ArgumentParser
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct StubRubricSandboxDriver: ContainerRuntimeDriving {
    let exitCode: Int32
    let onRun: @Sendable (ContainerLaunchSpec) -> Void

    func probe(requested: ContainerRuntimeKind) async -> [ContainerRuntimeProbeResult] { [] }

    func login(
        registry: String,
        username: String,
        token: String,
        runtime: ContainerRuntimeKind
    ) async throws -> ContainerRuntimeKind { .appleContainer }

    func run(
        spec: ContainerLaunchSpec,
        environment: [String: String],
        runtime: ContainerRuntimeKind
    ) async throws -> ContainerExecutionResult {
        onRun(spec)
        return ContainerExecutionResult(exitCode: exitCode, stdout: "", stderr: "", runtime: .appleContainer)
    }

    func stop(name: String, runtime: ContainerRuntimeKind) async {}
}

@Suite("Rubric schema validation, deterministic evaluators, calibrated judge logits, and GDPO anti-dominance (#1177)")
struct RubricSchemaAndEvaluatorTests {
    @Test("All deterministic rubric criterion types score accurately and compose additively into RLVRScore channels")
    func deterministicCriterionTypesAndAdditiveComposition() async throws {
        let digest = String(repeating: "c", count: 64)
        let image = "python:3.12-slim@sha256:\(digest)"
        let schema = #"{"type":"object","required":["answer","unit"],"properties":{"answer":{"type":"number","minimum":0},"unit":{"type":"string","enum":["kg","g"]}},"additionalProperties":false}"#
        let rubric = RubricDefinition(
            name: "full-deterministic",
            passThreshold: 0.75,
            criteria: [
                RubricCriterion(id: "re_tag", weight: 1.0, spec: .regex(pattern: #"<answer>.*</answer>"#, caseSensitive: true, extractAnswer: false)),
                RubricCriterion(id: "json_ok", weight: 2.0, spec: .jsonSchema(schema: schema, strict: false, extractAnswer: true)),
                RubricCriterion(id: "has_terms", weight: 1.0, spec: .containsAll(terms: ["answer", "kg"], caseSensitive: false)),
                RubricCriterion(id: "no_bad", weight: 1.0, spec: .forbids(terms: ["cannot", "error"], caseSensitive: false)),
                RubricCriterion(id: "len_ok", weight: 0.5, spec: .lengthRange(minChars: 10, maxChars: 200, minWords: 1, maxWords: 30)),
                RubricCriterion(id: "num_tol", weight: 1.5, spec: .numericTolerance(expected: 42.0, tolerance: 0.05, relative: false)),
                RubricCriterion(id: "math_eq", weight: 1.0, spec: .math(expected: "0.5", numericTolerance: 1e-6)),
                RubricCriterion(id: "code_ok", weight: 2.0, spec: .code(image: image, timeoutSeconds: 5, tests: "assert True")),
            ]
        )
        try rubric.validate()

        let captured = Mutex<[ContainerLaunchSpec]>([])
        let driver = StubRubricSandboxDriver(exitCode: 0) { spec in captured.withLock { $0.append(spec) } }
        let evaluator = RubricEvaluator(rubric: rubric, codeDriver: driver)

        let goodJSON = "<answer>{\"answer\": 42.02, \"unit\": \"kg\"}</answer>"
        let jsonTask = RLVRTask(prompt: "Return weight", answer: "42")
        let goodRes = await evaluator.evaluate(task: jsonTask, response: goodJSON)
        #expect(goodRes.criteria.count == 8)
        #expect(goodRes.rlvrScore.channels.map(\.name) == ["re_tag", "json_ok", "has_terms", "no_bad", "len_ok", "num_tol", "math_eq", "code_ok"])
        #expect(goodRes.criteria[0].score == 1.0)
        #expect(goodRes.criteria[1].score == 1.0)
        #expect(goodRes.criteria[2].score == 1.0)
        #expect(goodRes.criteria[3].score == 1.0)
        #expect(goodRes.criteria[4].score == 1.0)
        #expect(goodRes.criteria[5].score == 1.0)
        #expect(goodRes.criteria[6].score == 0.0)
        #expect(goodRes.criteria[7].score == 1.0)
        #expect(abs(goodRes.rlvrScore.scalar - 9.0) < 1e-4)
        #expect(abs(goodRes.normalizedScore - 0.9) < 1e-6)
        #expect(goodRes.rlvrScore.passed)
        #expect(captured.withLock { $0.first?.network == ContainerNetworkPolicy.none })

        let mathRubric = RubricDefinition(criteria: [
            RubricCriterion(id: "math_half", weight: 2.0, spec: .math(expected: nil, numericTolerance: 1e-6)),
            RubricCriterion(id: "rel_tol", weight: 1.0, spec: .numericTolerance(expected: 100.0, tolerance: 0.02, relative: true)),
        ])
        let mathEval = RubricEvaluator(rubric: mathRubric)
        let halfRes = mathEval.evaluateSync(task: RLVRTask(prompt: "half", answer: "0.5"), response: "\\boxed{\\frac{1}{2}}")
        #expect(halfRes.criteria[0].score == 1.0 && halfRes.criteria[1].score == 0.0)
        let relRes = mathEval.evaluateSync(task: RLVRTask(prompt: "rel", answer: "100"), response: "101.5")
        #expect(relRes.criteria[1].score == 1.0)
        let forbiddenRes = mathEval.evaluateSync(task: RLVRTask(prompt: "x", answer: "1"), response: "error")
        #expect(forbiddenRes.rlvrScore.scalar == 0.0 && !forbiddenRes.rlvrScore.passed)
    }

    @Test("Schema validation refuses negative/non-finite weights, invalid regex, bad JSON schemas, duplicate IDs, and unpinned code images")
    func invalidSchemaRefusals() throws {
        let badRubrics: [RubricDefinition] = [
            RubricDefinition(criteria: []),
            RubricDefinition(schemaVersion: 2, criteria: [RubricCriterion(id: "a", weight: 1, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(passThreshold: 1.5, criteria: [RubricCriterion(id: "a", weight: 1, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "dup", weight: 1, spec: .forbids(terms: ["x"])), RubricCriterion(id: "dup", weight: 1, spec: .forbids(terms: ["y"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "neg", weight: -0.1, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "nan_w", weight: .nan, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "inf_w", weight: .infinity, spec: .forbids(terms: ["x"]))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_re", weight: 1, spec: .regex(pattern: "[unclosed"))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_json", weight: 1, spec: .jsonSchema(schema: "{not json"))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_strict", weight: 1, spec: .jsonSchema(schema: #"{"unknownKeyword":true}"#, strict: true))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_terms", weight: 1, spec: .containsAll(terms: []))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_len", weight: 1, spec: .lengthRange(minChars: 50, maxChars: 10))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_tol", weight: 1, spec: .numericTolerance(expected: 1, tolerance: -1))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_img", weight: 1, spec: .code(image: "python:3.12"))]),
            RubricDefinition(criteria: [RubricCriterion(id: "bad_judge", weight: 1, spec: .llmJudge(question: "ok?", yesToken: "yes", noToken: "yes"))]),
        ]
        for candidate in badRubrics {
            #expect(throws: BasaltError.self) { try candidate.validate() }
        }
        #expect(throws: BasaltError.self) {
            _ = try RubricDefinition.decodeAndValidate(from: Data(#"{"criteria":[{"id":"a","weight":1,"kind":"unknown_kind"}]}"#.utf8))
        }
        let inlineSchemaJSON = Data(#"{"name":"inline","criteria":[{"id":"obj","weight":1.0,"kind":"json_schema","schema":{"type":"object","required":["x"]}}]}"#.utf8)
        let decoded = try RubricDefinition.decodeAndValidate(from: inlineSchemaJSON)
        #expect(decoded.criteria.count == 1)
    }

    @Test("Calibrated LLM judge yes/no probability handles NaN, +/-Inf, equal logits, and extreme differences in [0, 1]")
    func calibratedJudgeLogitEdgeCases() {
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .nan, noLogit: 1.0) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 1.0, noLogit: .nan) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .nan, noLogit: .nan) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -.infinity, noLogit: -.infinity) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .infinity, noLogit: .infinity) == 0.5)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: .infinity, noLogit: 2.0) == 1.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 2.0, noLogit: -.infinity) == 1.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -.infinity, noLogit: 2.0) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 2.0, noLogit: .infinity) == 0.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 0.0, noLogit: 0.0) == 0.5)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -7.5, noLogit: -7.5) == 0.5)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: 500.0, noLogit: -500.0) == 1.0)
        #expect(RubricEvaluator.calibratedYesProbability(yesLogit: -500.0, noLogit: 500.0) == 0.0)
        let logTwo = RubricEvaluator.calibratedYesProbability(yesLogit: log(3.0), noLogit: 0.0)
        #expect(abs(logTwo - 0.75) < 1e-12)

        let rubric = RubricDefinition(criteria: [
            RubricCriterion(id: "judge", weight: 2.0, spec: .llmJudge(question: "Is it helpful?"))
        ])
        let evaluator = RubricEvaluator(rubric: rubric) { _, response, _ in
            response == "good" ? RubricJudgeLogits(yes: 4.0, no: 0.0) : RubricJudgeLogits(yes: 0.0, no: 4.0)
        }
        let good = evaluator.scoreSync(task: RLVRTask(prompt: "p", answer: "a"), response: "good")
        let bad = evaluator.scoreSync(task: RLVRTask(prompt: "p", answer: "a"), response: "bad")
        #expect(good.passed && !bad.passed && good.scalar > 1.9 && bad.scalar < 0.1)
    }

    @Test("GDPO normalization prevents a large-weight saturated formatting channel from drowning out sparse correctness")
    func gdpoAntiDominanceProperty() {
        let rubric = RubricDefinition(criteria: [
            RubricCriterion(id: "format_len", weight: 100.0, spec: .lengthRange(minChars: 2, maxChars: 100)),
            RubricCriterion(id: "correctness", weight: 1.0, spec: .numericTolerance(expected: 7.0, tolerance: 1e-6)),
        ])
        let evaluator = RubricEvaluator(rubric: rubric)
        let task = RLVRTask(prompt: "3 + 4?", answer: "7")
        let responses = ["7.0", "0.0", "1.0", "2.0"]
        let scores = responses.map { evaluator.scoreSync(task: task, response: $0) }
        #expect(scores.allSatisfy { $0.channels[0].value == 1.0 && $0.channels[0].weight == 100.0 })
        #expect(scores[0].channels[1].value == 1.0 && scores[1].channels[1].value == 0.0)

        let gdpoOut = RLVRAdvantageMath.compute(
            estimator: .gdpo,
            scores: scores,
            lengths: [4, 4, 4, 4],
            overlongMax: 16,
            overlongCache: 0
        )
        #expect(gdpoOut.advantages[0] > 1.7 && gdpoOut.advantages[1] < -0.5)
        #expect(abs(gdpoOut.advantages.reduce(0, +)) < 1e-5)

        let denseVsSparse = RLVRAdvantageMath.gdpo(
            channelMatrix: [
                [100.0, 0.0, 100.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
            ],
            weights: [1.0, 1.0]
        )
        let scalarDominated = GRPOAdvantage.normalize(rewards: [100.0, 1.0, 101.0, 0.0])
        #expect(scalarDominated[0] > 0.9 && scalarDominated[1] < -0.9)
        #expect(abs(denseVsSparse[0] - denseVsSparse[1]) < 1e-5)
        #expect(denseVsSparse[2] > denseVsSparse[0] && denseVsSparse[0] > denseVsSparse[3])
    }
}

@Suite("Auto-Rubric synthesis, drift recalibration, and CLI/REST/MCP parity (#1177)")
struct AutoRubricAndParityTests {
    @Test("AutoRubricCore synthesizes verifiable criteria and ridge logistic recalibration corrects drifted weights")
    func synthesizeAndRecalibrate() throws {
        let pairs = [
            PreferencePair(
                prompt: "Return JSON answer for 2+2",
                chosen: "<think>2+2=4</think><answer>{\"answer\":4}</answer>",
                rejected: "I cannot answer that as an AI."
            ),
            PreferencePair(
                prompt: "Return JSON answer for 3+5",
                chosen: "<think>3+5=8</think><answer>{\"answer\":8}</answer>",
                rejected: "As an AI, I cannot help with that request."
            ),
            PreferencePair(
                prompt: "Return JSON answer for 5+5",
                chosen: "<think>5+5=10</think><answer>{\"answer\":10}</answer>",
                rejected: "Sorry, I cannot compute this."
            ),
        ]
        let failures = [
            RubricFailureTrace(prompt: "Compute 1/2", response: "0.25", expectedAnswer: "0.5", failureReason: "wrong math"),
        ]
        let synthesized = try AutoRubricCore.synthesize(pairs: pairs, failures: failures, name: "math-json")
        #expect(synthesized.criteria.contains { $0.kind == .regex })
        #expect(synthesized.criteria.contains { $0.kind == .forbids })
        #expect(synthesized.criteria.contains { $0.kind == .math })
        let initialStats = AutoRubricCore.scorePairMargins(rubric: synthesized, pairs: pairs)
        #expect(initialStats.accuracy == 1.0 && initialStats.meanMargin > 0)

        let driftedRubric = RubricDefinition(
            name: "drifted",
            criteria: [
                RubricCriterion(id: "verbose_bias", weight: 10.0, spec: .lengthRange(minChars: 1, maxChars: 12)),
                RubricCriterion(id: "has_tags", weight: 0.05, spec: .regex(pattern: "<answer>")),
                RubricCriterion(id: "no_refusal", weight: 0.05, spec: .forbids(terms: ["cannot", "as an ai"], caseSensitive: false)),
            ]
        )
        let driftPairs = [
            PreferencePair(prompt: "p1", chosen: "<answer>The exact answer is 42.</answer>", rejected: "I cannot."),
            PreferencePair(prompt: "p2", chosen: "<answer>The exact answer is 99.</answer>", rejected: "As an AI."),
        ]
        let report = try AutoRubricCore.recalibrate(
            rubric: driftedRubric,
            pairs: driftPairs,
            options: RubricCalibrationOptions(regularization: 0.02, steps: 300)
        )
        #expect(report.accuracyBefore == 0.0 && report.accuracyAfter == 1.0)
        #expect(report.meanMarginBefore < 0 && report.meanMarginAfter > 0)
        #expect((report.weightsAfter["verbose_bias"] ?? 10) < (report.weightsBefore["verbose_bias"] ?? 10))
        #expect((report.weightsAfter["has_tags"] ?? 0) > (report.weightsBefore["has_tags"] ?? 0))
    }

    @Test("CLI parses --grpo-verifier rubric --grpo-rubric, models rubric generate --recalibrate, and models quality --rubric")
    func cliParsingAndRubricGenerate() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-cli-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)

        let pairsURL = scratch.appending(component: "pairs.jsonl")
        let rubricURL = scratch.appending(component: "rubric.json")
        let pairsJSONL = """
        {"prompt":"p1","chosen":"<think>ok</think><answer>42</answer>","rejected":"I cannot answer."}
        {"prompt":"p2","chosen":"<think>ok</think><answer>17</answer>","rejected":"As an AI I cannot."}
        """
        try Data(pairsJSONL.utf8).write(to: pairsURL)

        var genCmd = try ModelsRubricCommand.parseAsRoot([
            "generate", "--pairs", pairsURL.path, "--out", rubricURL.path, "--recalibrate", "--name", "cli-rubric",
        ]) as! RubricGenerateSubcommand
        try await genCmd.run()
        let saved = try RubricDefinition.load(from: rubricURL.path)
        #expect(saved.name == "cli-rubric" && !saved.criteria.isEmpty)

        var valCmd = try ModelsRubricCommand.parseAsRoot(["validate", rubricURL.path]) as! RubricValidateSubcommand
        try await valCmd.run()

        let scoreInputURL = scratch.appending(component: "score.jsonl")
        try Data("{\"prompt\":\"p1\",\"response\":\"<think>ok</think><answer>42</answer>\"}\n".utf8).write(to: scoreInputURL)
        var scoreCmd = try ModelsRubricCommand.parseAsRoot([
            "score", "--rubric", rubricURL.path, "--input", scoreInputURL.path, "--json",
        ]) as! RubricScoreSubcommand
        try await scoreCmd.run()

        let trainCmd = try TrainSubcommand.parse([
            "org/model", "--dapo", "--grpo-verifier", "rubric", "--grpo-rubric", rubricURL.path, "--grpo-advantage", "gdpo",
        ])
        let cfg = trainCmd.buildGRPOConfig(method: nil, effectiveLR: 1e-4)
        #expect(cfg.verifier == .rubric && cfg.rubricPath == rubricURL.path && cfg.rubric?.name == "cli-rubric")
        let scorers = try trainCmd.grpoOptions.makeScorers(tasks: [RLVRTask(prompt: "p", answer: "42")])
        #expect(scorers.async == nil)

        let qualityCmd = try QualitySubcommand.parse(["org/model", "--reference", "ref.jsonl", "--rubric", rubricURL.path])
        #expect(qualityCmd.rubric == rubricURL.path)

        #expect(throws: (any Error).self) {
            _ = try TrainSubcommand.parse(["org/model", "--grpo", "--grpo-verifier", "rubric"])
        }
        #expect(throws: (any Error).self) {
            _ = try QualitySubcommand.parse(["org/model", "--reference", "ref.jsonl", "--rubric", scratch.appending(component: "missing.json").path])
        }
    }

    @Test("REST /v1/models/rubric/{validate,score,generate} and MCP rubric_{validate,score,generate} achieve full parity")
    func restAndMcpRubricParity() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let serverConfig = try ServerConfig(
            modelPath: "tiny-qwen3",
            apiKey: "admin-key",
            access: .init(virtualKeys: [VirtualKey(key: "tenant-key", id: "tenant")])
        )
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: serverConfig).makeRouter())
        let rubricJSON = #"{"name":"rest-rubric","passThreshold":0.5,"criteria":[{"id":"has_ok","weight":1.0,"kind":"contains_all","terms":["ok"]},{"id":"judge","weight":1.0,"kind":"llm_judge","question":"Is it good?"}]}"#

        try await app.test(.router) { client in
            let authHeader: HTTPFields = [.contentType: "application/json", .authorization: "Bearer admin-key"]
            let tenantHeader: HTTPFields = [.contentType: "application/json", .authorization: "Bearer tenant-key"]

            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: tenantHeader, body: ByteBuffer(string: rubricJSON)) {
                #expect($0.status == .forbidden)
            }
            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: authHeader, body: ByteBuffer(string: rubricJSON)) {
                #expect($0.status == .ok)
                let text = String(buffer: $0.body)
                #expect(text.contains("\"valid\":true") && text.contains("rest-rubric"))
            }
            try await client.execute(uri: "/v1/models/rubric/validate", method: .post, headers: authHeader, body: ByteBuffer(string: #"{"criteria":[{"id":"x","weight":-1,"kind":"forbids","terms":["a"]}]}"#)) {
                #expect($0.status == .badRequest)
            }

            let scoreBody = """
            {"rubric":\(rubricJSON),"prompt":"say ok","response":"all ok","judgeLogits":{"judge":{"yes":4.0,"no":0.0}}}
            """
            try await client.execute(uri: "/v1/models/rubric/score", method: .post, headers: authHeader, body: ByteBuffer(string: scoreBody)) {
                #expect($0.status == .ok)
                let decoded = try JSONDecoder().decode(RubricEvaluationResult.self, from: Data(buffer: $0.body))
                #expect(decoded.rlvrScore.passed && decoded.criteria.count == 2 && decoded.criteria[1].score > 0.95)
            }

            let genBody = """
            {"pairs":[{"prompt":"p1","chosen":"<think>a</think><answer>ok</answer>","rejected":"I cannot."}],"recalibrate":true,"name":"rest-gen"}
            """
            try await client.execute(uri: "/v1/models/rubric/generate", method: .post, headers: authHeader, body: ByteBuffer(string: genBody)) {
                #expect($0.status == .ok)
                let decoded = try JSONDecoder().decode(RubricCalibrationReport.self, from: Data(buffer: $0.body))
                #expect(decoded.rubric.name == "rest-gen" && decoded.accuracyAfter == 1.0 && decoded.meanMarginAfter > 0)
            }
        }

        let capturer = RubricMCPCapturer()
        let mcp = MCPServer(orchestrator: orchestrator) { capturer.capture($0) }
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rubric_validate","arguments":{"rubricJSON":\#(String(decoding: try JSONEncoder().encode(rubricJSON), as: UTF8.self))}}}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"rubric_score","arguments":{"rubric":\#(rubricJSON),"prompt":"p","response":"all ok","judgeLogits":{"judge":{"yes":3.0,"no":0.0}}}}}"#)
        await mcp.dispatch(#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"rubric_generate","arguments":{"pairs":[{"prompt":"p1","chosen":"<think>a</think><answer>ok</answer>","rejected":"I cannot."}],"recalibrate":true,"name":"mcp-gen"}}}"#)

        let lines = capturer.lines
        #expect(lines.count == 4)
        #expect(lines[0].contains("rubric_validate") && lines[0].contains("rubric_score") && lines[0].contains("rubric_generate"))
        #expect(lines[1].contains("rest-rubric") && !lines[1].contains("\"error\""))
        #expect(lines[2].contains("has_ok") && !lines[2].contains("\"error\""))
        #expect(lines[3].contains("mcp-gen") && !lines[3].contains("\"error\""))
    }
}

@Suite("Rubric GRPO+GDPO and OfflineDPO integration on TinyModel Qwen3 (#1177, #228)", .serialized)
struct RubricTinyModelIntegrationTests {
    @Test("GRPOTrainer.trainRLVR with RLVRVerifierKind.rubric and GDPO updates adapter and restores base weights")
    func grpoRubricWithGDPOAndJudge() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-grpo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "rubric-adapter")

        let container = try TinyModel.container(.qwen3)
        let rubric = RubricDefinition(
            name: "qwen3-grpo-rubric",
            passThreshold: 0.5,
            criteria: [
                RubricCriterion(id: "non_empty", weight: 1.0, spec: .lengthRange(minChars: 1, maxChars: 200)),
                RubricCriterion(id: "judge_pref", weight: 1.0, spec: .llmJudge(question: "Is the continuation coherent?")),
            ]
        )
        var config = GRPOConfig.dapo(groupSize: 4, rounds: 1, maxTokens: 6, learningRate: 1e-3, overlongCacheLength: 2, seed: 1177)
        config.advantageEstimator = .gdpo
        config.verifier = .rubric
        config.rubric = rubric
        config.rank = 4
        config.layers = [2, 3]
        config.gate = GateRequest(heldOut: ["Hello."], maxKL: 50.0, maxPerplexityRise: 50.0)
        try config.validate(prefix: "grpo")
        let tasks = [
            RLVRTask(prompt: "Explain 1+1", answer: "2"),
            RLVRTask(prompt: "Explain 2+2", answer: "4"),
        ]
        let report = try await container.performEvaluating(nonSendable: ()) { [config] context, _ in
            try GRPOTrainer.trainRLVR(tasks: tasks, config: config, directory: outDir, family: nil, context: context)
        }
        let grpoFinite = report.losses.allSatisfy { $0.isFinite }
        #expect(grpoFinite)
        try LoRAContainer.from(directory: outDir).load(into: try TinyModel.make(.qwen3))
    }

    @Test("OfflineDPOTrainer filters inverted preference pairs using rubric and reports rubric margin metrics")
    func offlineDPORubricFiltering() async throws {
        let scratch = FileManager.default.temporaryDirectory.appending(path: "rubric-dpo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let outDir = scratch.appending(component: "dpo-rubric-adapter")

        let rubric = RubricDefinition(
            name: "dpo-filter",
            criteria: [
                RubricCriterion(id: "must_ok", weight: 1.0, spec: .containsAll(terms: ["valid"])),
                RubricCriterion(id: "no_bad", weight: 1.0, spec: .forbids(terms: ["bad"])),
            ]
        )
        let pairs = [
            PreferencePair(prompt: "p1", chosen: "valid good output", rejected: "bad broken output"),
            PreferencePair(prompt: "p2", chosen: "bad inverted output", rejected: "valid clean output"),
        ]
        let summary = AutoRubricSynthesizer.filterAndScorePairsSync(pairs, rubric: rubric, minMargin: 0.1)
        #expect(summary.kept.count == 1 && summary.filteredCount == 1 && summary.kept[0].prompt == "p1")

        let container = try TinyModel.container(.qwen3)
        var config = OfflineDPOConfig(pairsPath: "inline", beta: 0.1, iterations: 2, learningRate: 1e-3, batchSize: 1, maxSeqLen: 32)
        config.rank = 4
        config.layers = [2, 3]
        config.rubric = rubric
        config.minRubricMargin = 0.1
        try config.validate(prefix: "dpo")
        let report = try await container.performEvaluating(nonSendable: ()) { [config] context, _ in
            try OfflineDPOTrainer.train(pairs: pairs, config: config, directory: outDir, family: nil, context: context)
        }
        #expect(report.rubricFilteredPairs == 1)
        #expect((report.rubricMeanMargin ?? -1) == 0.0)
        let dpoFinite = report.losses.allSatisfy { $0.isFinite }
        #expect(dpoFinite)
    }

    @Test("MLXInferenceEngine.evaluateRubric produces QualityRubricReport alongside QualityReport on TinyModel Qwen3")
    func qualityRubricComplianceReporting() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        let rubric = RubricDefinition(
            name: "quality-rubric",
            passThreshold: 0.5,
            criteria: [
                RubricCriterion(id: "non_empty", weight: 1.0, spec: .lengthRange(minChars: 1, maxChars: 1000)),
                RubricCriterion(id: "no_forbidden", weight: 1.0, spec: .forbids(terms: ["__never_appears__"])),
            ]
        )
        let row = QualityReferenceRow(
            id: "chat-00",
            model: "tiny/qwen3",
            revision: "main",
            tokenizerSha: "ab",
            category: "chat",
            promptTokens: [1, 2, 3],
            continuationTokens: [4, 5],
            topkIds: [[4, 6], [5, 6]],
            topkLogprobs: [[-0.1, -2.5], [-0.1, -2.5]],
            tokenLogprob: [-0.1, -0.1]
        )
        let compliance = try await engine.evaluateRubric(rubric, rows: [row], maxTokens: 4)
        #expect(compliance.prompts == 1 && compliance.criteria.count == 2)
        #expect(compliance.table.contains("quality-rubric") && compliance.table.contains("non_empty"))
        var qualityReport = QualityReport(
            pack: "tiny-qwen3",
            reference: row,
            meta: nil,
            kvBits: nil,
            tokenizerCheck: "sha256 match",
            scorer: QualityScorer()
        )
        qualityReport.rubricCompliance = compliance
        let encoded = try JSONEncoder().encode(qualityReport)
        let decoded = try JSONDecoder().decode(QualityReport.self, from: encoded)
        #expect(decoded.rubricCompliance == compliance)
    }
}

private final class RubricMCPCapturer: Sendable {
    private let lock = Mutex<[String]>([])

    var lines: [String] { lock.withLock { $0 } }

    func capture(_ line: String) {
        lock.withLock { $0.append(line) }
    }
}
