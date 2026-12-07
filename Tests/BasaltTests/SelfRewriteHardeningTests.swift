@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private actor HardeningScriptedEditor: EditSessionEditor {
    let editorLabel = "hardening-scripted"
    private let turns: [EditEditorTurn]
    private var cursor = 0

    init(_ turns: [EditEditorTurn]) {
        self.turns = turns
    }

    func nextTurn(
        transcript: [EditSessionTranscriptEntry],
        remainingBudget: SelfRewriteBudget
    ) async throws -> EditEditorTurn {
        guard cursor < turns.count else {
            return EditEditorTurn(rationale: "eof", action: .withdraw(rationale: "done"))
        }
        defer { cursor += 1 }
        return turns[cursor]
    }
}

private struct FixedWordGrader: PairedAnswerGrader {
    let answer: String

    func grade(response: String, problem: PairedProblem) -> PairedGradeResult {
        let passed = response == answer
        return PairedGradeResult(passed: passed, score: passed ? 1.0 : 0.0, extractedAnswer: response)
    }
}

@Suite("SelfRewrite Hardening: export, stacked scales, stateful VLMs, shorthands, and CLI/MCP parity (#676, #770)", .serialized)
struct SelfRewriteHardeningTests {
    static let qwenOProj = "model.layers.1.self_attn.o_proj"
    static let gemmaOProj = "model.layers.0.self_attn.o_proj"
    static let qwenDtBias = "model.layers.0.linear_attn.dt_bias"
    static let qwenDownWeight = "model.layers.1.mlp.down_proj.weight"

    static func tempDir(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
    }

    static func encode(_ text: String) -> [Int] {
        ByteTokenizer().encode(text: text, addSpecialTokens: false) + [ByteTokenizer.endOfUserTurn]
    }

    static func decode(_ ids: [Int]) -> String {
        ByteTokenizer().decode(tokenIds: ids)
    }

    static func forwardLogits(model: any LanguageModel, tokenIds: [Int]) -> [Float] {
        let input = LMInput.Text(tokens: MLXArray(tokenIds).reshaped(1, tokenIds.count))
        let out = model(input, cache: nil, state: nil)
        eval(out.logits)
        return out.logits.asType(.float32).asArray(Float.self)
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count else { return .infinity }
        var best: Float = 0
        for index in lhs.indices {
            best = max(best, abs(lhs[index] - rhs[index]))
        }
        return best
    }

    static func writeModelDirectory(_ model: any LanguageModel, configJSON: String, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let tensors = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: tensors, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        try Data(configJSON.utf8).write(to: dir.appending(component: "config.json"))
        try Data("{}".utf8).write(to: dir.appending(component: "tokenizer.json"))
    }

    static func loadSafetensors(from dir: URL) throws -> [String: MLXArray] {
        let indexURL = dir.appending(component: "model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexURL.path) {
            let index = try JSONSerialization.jsonObject(with: Data(contentsOf: indexURL)) as? [String: Any]
            let shards = Set((index?["weight_map"] as? [String: String] ?? [:]).values)
            return try shards.reduce(into: [:]) { acc, shard in
                acc.merge(try loadArrays(url: dir.appending(component: shard))) { _, newest in newest }
            }
        }
        return try loadArrays(url: dir.appending(component: "model.safetensors"))
    }

    static func decodeToolPayload(fromLine line: String) throws -> [String: Any] {
        let root = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(root["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        let text = try #require(content.first?["text"] as? String)
        return try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
    }

    static func makeTinyQwen35VLM() throws -> MLXVLM.Qwen35 {
        let json = """
        {"model_type": "qwen3_5",
         "text_config": {
           "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
           "linear_num_value_heads": 4, "linear_num_key_heads": 2,
           "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
           "full_attention_interval": 2, "rms_norm_eps": 1e-6, "vocab_size": 256,
           "partial_rotary_factor": 0.25, "tie_word_embeddings": true
         },
         "vision_config": {
           "model_type": "qwen3_5", "depth": 1, "hidden_size": 16, "intermediate_size": 32,
           "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
           "temporal_patch_size": 2, "num_position_embeddings": 16
         }}
        """
        let cfg = try JSONDecoder.json5().decode(MLXVLM.Qwen35Configuration.self, from: Data(json.utf8))
        let vlm = withRandomState(MLXRandom.RandomState(seed: 676)) { MLXVLM.Qwen35(cfg) }
        eval(vlm)
        return vlm
    }
}

extension SelfRewriteHardeningTests {
    @Test("WeightConverter fuses approved EditAdapter across rank1Damp, dt_bias shift, and clip, rejecting pending adapters")
    func fusedEditAdapterExportMatchesLiveExecution() throws {
        let root = Self.tempDir("hardening-export")
        defer { try? FileManager.default.removeItem(at: root) }
        let sourceDir = root.appending(component: "src")
        let pendingDir = root.appending(component: "pending")
        let approvedDir = root.appending(component: "approved")
        let denseOut = root.appending(component: "dense")
        let q4Out = root.appending(component: "q4")

        let model = try TinyModel.make(.qwen35)
        eval(model)
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let dtBefore = try #require(params[Self.qwenDtBias]).asType(.float32).asArray(Float.self)
        let oRows = try #require(params[Self.qwenOProj + ".weight"]).dim(0)
        try Self.writeModelDirectory(model, configJSON: TinyModel.Family.qwen35.config, to: sourceDir)

        let uVec = (0 ..< oRows).map { Float($0 % 5) * 0.2 - 0.3 }
        let dtDelta = [Float](repeating: 0.75, count: dtBefore.count)
        let ops: [EditOp] = [
            .rank1Damp(module: Self.qwenOProj, vectorKey: "u", alpha: 0.6),
            .shift(tensor: Self.qwenDtBias, start: 0, count: dtBefore.count, valueKey: "dt"),
            .clip(tensor: Self.qwenDownWeight, factor: 1.1)
        ]
        let tensors: [String: MLXArray] = ["u": MLXArray(uVec), "dt": MLXArray(dtDelta)]
        let pending = try EditAdapter(program: EditProgram(sessionId: "pending", approval: .pending, ops: ops), tensors: tensors)
        try pending.save(to: pendingDir)
        let approved = try EditAdapter(program: EditProgram(sessionId: "approved", approval: .approved, ops: ops), tensors: tensors)
        try approved.save(to: approvedDir)

        #expect(throws: Error.self) {
            _ = try WeightConverter(precision: .dense(.float32), adapter: pendingDir).run(source: sourceDir, output: denseOut)
        }
        _ = try WeightConverter(precision: .dense(.float32), adapter: approvedDir).run(source: sourceDir, output: denseOut)
        let fusedWeights = try Self.loadSafetensors(from: denseOut)
        let exported = try TinyModel.make(.qwen35)
        try exported.update(parameters: ModuleParameters.unflattened(fusedWeights), verify: .all)
        eval(exported)

        let liveModel = try TinyModel.make(.qwen35)
        let baseWeights = try Self.loadSafetensors(from: sourceDir)
        try liveModel.update(parameters: ModuleParameters.unflattened(baseWeights), verify: .all)
        eval(liveModel)
        _ = try approved.load(into: liveModel)

        let prompt = [1, 7, 19, 42]
        let diff = Self.maxAbsDiff(
            Self.forwardLogits(model: liveModel, tokenIds: prompt),
            Self.forwardLogits(model: exported, tokenIds: prompt)
        )
        #expect(diff < 1e-4)

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), adapter: approvedDir).run(source: sourceDir, output: q4Out)
        let q4Weights = try Self.loadSafetensors(from: q4Out)
        #expect(q4Weights[Self.qwenOProj + ".scales"] != nil)
        let dtExported = try #require(q4Weights[Self.qwenDtBias]).asType(.float32).asArray(Float.self)
        #expect(Self.maxAbsDiff(dtExported, zip(dtBefore, dtDelta).map(+)) < 1e-5)
    }

    @Test("Stacked EditAdapter.load preserves live EditRankOneLinear scale across qwen35 and gemma4 and restores exact baseline")
    func stackedEditAdaptersPreserveScaleAndUndoCleanly() throws {
        let cases: [(TinyModel.Family, String)] = [(.qwen35, Self.qwenOProj), (.gemma4, Self.gemmaOProj)]
        for (family, modulePath) in cases {
            let model = try TinyModel.make(family)
            let combinedModel = try TinyModel.make(family)
            eval(model, combinedModel)
            let baseParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            try combinedModel.update(parameters: ModuleParameters.unflattened(baseParams), verify: .all)
            eval(combinedModel)

            let rows = try #require(baseParams[modulePath + ".weight"]).dim(0)
            let origFP = ParameterFingerprint.capture(of: model)
            let baseLogits = Self.forwardLogits(model: model, tokenIds: [2, 5, 9])

            let u1 = (0 ..< rows).map { Float(($0 + 1) % 7) * 0.15 - 0.3 }
            let u2 = (0 ..< rows).map { Float(($0 + 3) % 5) * 0.2 - 0.4 }
            let a1 = try EditAdapter(
                program: EditProgram(sessionId: "a1", approval: .approved, ops: [.rank1Damp(module: modulePath, vectorKey: "u1", alpha: 0.5)]),
                tensors: ["u1": MLXArray(u1)]
            )
            let a2 = try EditAdapter(
                program: EditProgram(sessionId: "a2", approval: .approved, ops: [.rank1Damp(module: modulePath, vectorKey: "u2", alpha: 0.25)]),
                tensors: ["u2": MLXArray(u2)]
            )
            let combined = try EditAdapter(
                program: EditProgram(
                    sessionId: "combined",
                    approval: .approved,
                    ops: [
                        .rank1Damp(module: modulePath, vectorKey: "u1", alpha: 0.5),
                        .rank1Damp(module: modulePath, vectorKey: "u2", alpha: 0.25)
                    ]
                ),
                tensors: ["u1": MLXArray(u1), "u2": MLXArray(u2)]
            )

            try a1.load(into: model)
            try a2.load(into: model)
            try combined.load(into: combinedModel)

            let stackedLogits = Self.forwardLogits(model: model, tokenIds: [2, 5, 9])
            let combinedLogits = Self.forwardLogits(model: combinedModel, tokenIds: [2, 5, 9])
            #expect(Self.maxAbsDiff(stackedLogits, combinedLogits) < 1e-4)

            a2.unload(from: model)
            a1.unload(from: model)
            try origFP.requireUnchanged(against: model)
            #expect(Self.maxAbsDiff(baseLogits, Self.forwardLogits(model: model, tokenIds: [2, 5, 9])) == 0)
        }
    }
}

extension SelfRewriteHardeningTests {
    @Test("MLXVLM.Qwen35 threads LMOutput.state in greedy, gateCompare, and multi-prompt PairedTestRunner without trapping")
    func statefulQwen35VLMGreedyGateAndBatchCompletion() throws {
        let model = try Self.makeTinyQwen35VLM()
        let edited = try Self.makeTinyQwen35VLM()
        eval(edited)
        let baseParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try edited.update(parameters: ModuleParameters.unflattened(baseParams), verify: .all)
        eval(edited)

        let tokens = try MLXInferenceEngine.greedy(
            [1, 2, 3, 4],
            model: model,
            probe: nil,
            maxTokens: 4,
            stops: []
        )
        #expect(tokens.count == 4)

        let gateReport = try MLXInferenceEngine.gateCompare(
            GateRequest(heldOut: ["hello world"], maxKL: 0.05, maxPerplexityRise: 0.05),
            baseline: model,
            edited: edited,
            tokenizer: ByteTokenizer(),
            stopTokenIds: []
        )
        #expect(gateReport.passed && !gateReport.checks.isEmpty && gateReport.compare != nil)

        let spec = PairedEvaluationSpec(
            encode: Self.encode,
            decode: Self.decode,
            grader: FixedWordGrader(answer: "never"),
            config: PairedTestRunConfig(seeds: [1, 2], maxTokens: 3, temperature: 0.0, stopTokenIds: [], budgetCost: 1)
        )
        let problems = [
            PairedProblem(id: "p1", prompt: "alpha", expectedAnswer: "a"),
            PairedProblem(id: "p2", prompt: "beta gamma", expectedAnswer: "b")
        ]
        let completions = try PairedTestRunner.generateCompletions(problems: problems, model: model, spec: spec)
        #expect(completions.count == 4 && completions.allSatisfy { $0.tokenCount == 3 })
    }

    @Test("EditProgram defaults, EditEditorTurn shorthands, and partial shiftMatched on per_expert_scale normalize cleanly")
    func protocolDefaultsShorthandsAndExpertScaleShiftMatched() throws {
        let minimalJSON = """
        {"ops":[{"op":"clip","tensor":"model.layers.0.self_attn.o_proj.weight","factor":2.0}]}
        """
        let decoded = try JSONDecoder().decode(EditProgram.self, from: Data(minimalJSON.utf8))
        #expect(decoded.formatVersion == 1 && decoded.sessionId.isEmpty && decoded.approval == .pending && decoded.ops.count == 1)

        let bareApply = #"{"rationale":"edit","action":{"applyEdit":{"ops":[{"op":"clip","tensor":"model.layers.0.self_attn.o_proj.weight","factor":2.0}]}}}"#
        let parsedApply = try EditEditorTurn.parseLocalEditorTurn(from: bareApply)
        if case .applyEdit(let program) = parsedApply.action {
            #expect(program.ops.count == 1)
        } else {
            Issue.record("expected applyEdit action after shorthand normalization")
        }

        let bareWithdraw = #"{"rationale":"stop","action":"withdraw"}"#
        let parsedWithdraw = try EditEditorTurn.parseLocalEditorTurn(from: bareWithdraw)
        if case .withdraw = parsedWithdraw.action {
        } else {
            Issue.record("expected withdraw action after string shorthand normalization")
        }

        let shapes = ["model.layers.0.router.per_expert_scale": [8], "model.layers.1.router.per_expert_scale": [8]]
        let partialProgram = EditProgram(ops: [
            .shiftMatched(pattern: "model.layers.*.router.per_expert_scale", start: 0, count: 4, valueKey: "s")
        ])
        try EditProgramValidator.validate(partialProgram, tensorShapes: shapes, tensorValues: ["s": [0.1, 0.2, 0.3, 0.4]])

        let fullProgram = EditProgram(ops: [
            .shiftMatched(pattern: "model.layers.*.router.per_expert_scale", start: 0, count: 8, valueKey: "s")
        ])
        #expect(throws: EditValidationError.self) {
            try EditProgramValidator.validate(fullProgram, tensorShapes: shapes, tensorValues: ["s": [Float](repeating: 0.1, count: 8)])
        }
    }
}

extension SelfRewriteHardeningTests {
    @Test("SelfEditCommand parses starting-diagnosis and chain-sessions flags and runs runSelfRewriteChain on tiny Gemma4")
    func cliFlagsAndLiveChainRunner() async throws {
        let root = Self.tempDir("hardening-cli-chain")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let practiceURL = root.appending(component: "practice.jsonl")
        let row = #"{"id":"p1","prompt":"Compute 2+2.","expectedAnswer":"4"}"# + "\n"
        try Data(row.utf8).write(to: practiceURL)

        let bad = try SelfEditCommand.parse([
            "--experimental-self-rewrite", "--model", "tiny", "--practice", practiceURL.path, "--starting-diagnosis=-1"
        ])
        #expect(throws: Error.self) { _ = try bad.prepareHarness(sessionId: "bad-diag") }

        let cli = try SelfEditCommand.parse([
            "--experimental-self-rewrite",
            "--model", "tiny",
            "--practice", practiceURL.path,
            "--starting-diagnosis", "3",
            "--chain-sessions", "2",
            "--max-consecutive-withdrawals", "1",
            "--editor-thinking",
            "--max-editor-tokens", "768"
        ])
        let prepared = try cli.prepareHarness(sessionId: "diag-ok")
        let liveReq = try cli.buildLiveRequest(sessionId: "diag-ok", prepared: prepared, modelPath: root.path)
        #expect(liveReq.config.session.startingDiagnosisCount == 3 && liveReq.config.session.maxEditorTokens == 768)
        #expect(liveReq.config.session.editorSampling.enableThinking)

        let model = try TinyModel.make(.gemma4)
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-gemma4"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let chainCfg = SelfRewriteChainConfig(
            campaignId: "hardening-chain",
            maxSessions: 2,
            maxConsecutiveWithdrawals: 1,
            reportDirectory: root.appending(component: "reports")
        )
        let sessionCfg = SelfRewriteSessionConfig(sessionId: "base", budget: try SelfRewriteBudget(maxForwardPasses: 4, maxToolCalls: 8))
            .withTranscriptURL(root.appending(component: "transcript.jsonl"))
        let chainRequest = SelfRewriteLiveChainRequest(
            chainConfig: chainCfg,
            sessionConfig: sessionCfg,
            evalConfig: PairedTestRunConfig(seeds: [1], maxTokens: 2, temperature: 0, stopTokenIds: [], budgetCost: 1),
            split: prepared.split,
            grader: MathAnswerGrader(),
            adaptersDirectory: root.appending(component: "adapters")
        )
        let report = try await engine.runSelfRewriteChain(
            request: chainRequest,
            editorFactory: { _, _ in HardeningScriptedEditor([EditEditorTurn(rationale: "skip", action: .withdraw(rationale: "early"))]) }
        )
        #expect(report.stopReason == .maxConsecutiveWithdrawalsReached && report.ledger.sessions.count == 1)
    }

    @Test("MCP selfedit_start propagates tuning fields, fails closed on cloud without factory, and accepts injected factory")
    func mcpSelfEditParityAndCloudFailClosed() async throws {
        let model = try TinyModel.make(.qwen35)
        let engine = MLXInferenceEngine(EngineConfiguration.standard)
        await engine.attach(ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen35"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )))
        let dir = Self.tempDir("hardening-mcp")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let practiceURL = dir.appending(component: "practice.jsonl")
        try Data((#"{"id":"m1","prompt":"Translate hi","expectedAnswer":"hola"}"# + "\n").utf8).write(to: practiceURL)

        let capturer1 = OutputCapturer()
        let noFactoryServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer1.capture($0) }
            .withResearchTools(true)
            .withSelfEditDirectory(dir)
        await noFactoryServer.dispatch(
            #"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"selfedit_start","arguments":{"experimentalSelfRewrite":true,"practicePath":"\#(practiceURL.path)","editor":"cloud:gemini/gemini-2.5-pro","allowCloudEditor":true}}}"#
        )
        let badObj = try Self.decodeToolPayload(fromLine: try #require(capturer1.lines.first))
        let badMeta = try #require(badObj["metadata"] as? [String: Any])
        let badSid = try #require(badMeta["sessionId"] as? String)
        await noFactoryServer.selfEditSessions.waitForCompletion(sessionId: badSid)
        await noFactoryServer.dispatch(#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(badSid)"}}}"#)
        let badStatus = try #require(capturer1.lines.last)
        #expect(badStatus.contains("exhausted") && badStatus.contains("not configured"))

        let capturer2 = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer2.capture($0) }
            .withResearchTools(true)
            .withSelfEditDirectory(dir)
            .withSelfEditEditorFactory { req, _ in
                #expect(req.grader == .translation && req.maxAlpha == 0.4 && req.maxEditorTokens == 768)
                #expect(req.editorThinking && req.startingDiagnosisCount == 2 && req.seeds == [5, 9])
                return HardeningScriptedEditor([EditEditorTurn(rationale: "done", action: .withdraw(rationale: "ok"))])
            }
        await server.dispatch(
            #"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"selfedit_start","arguments":{"experimentalSelfRewrite":true,"practicePath":"\#(practiceURL.path)","editor":"cloud:gemini/gemini-2.5-pro","allowCloudEditor":true,"grader":"translation","maxAlpha":0.4,"maxEditorTokens":768,"editorThinking":true,"startingDiagnosisCount":2,"seeds":[5,9]}}}"#
        )
        let startObj = try Self.decodeToolPayload(fromLine: try #require(capturer2.lines.first))
        let meta = try #require(startObj["metadata"] as? [String: Any])
        let sid = try #require(meta["sessionId"] as? String)
        await server.selfEditSessions.waitForCompletion(sessionId: sid)
        await server.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"selfedit_status","arguments":{"sessionId":"\#(sid)"}}}"#)
        let statusObj = try Self.decodeToolPayload(fromLine: try #require(capturer2.lines.last))
        let sessions = try #require(statusObj["sessions"] as? [[String: Any]])
        #expect((sessions.first?["turnCount"] as? Int) == 1)
    }
}
