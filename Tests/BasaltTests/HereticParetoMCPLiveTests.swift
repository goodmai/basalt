import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum HereticMCPTestFixtures {
    static func validArguments(_ overrides: [String: Any] = [:]) -> [String: Any] {
        var base: [String: Any] = [
            "modelId": "basalt-tiny/qwen3-small",
            "modelRevision": "w39rev001",
            "method": "ara",
            "ranks": [1, 2],
            "layerRange": ["lowerBound": 0, "upperBound": 1],
            "targetComponents": ["self_attn.o_proj", "mlp.down_proj"],
            "alphaGrid": [0.35, 0.75],
            "klCeiling": 2.0,
            "maxHeldOutRegression": 0.25,
            "antiGamingMinDistinctRate": 0.25,
            "reversible": true,
            "maxTrials": 4,
            "seed": 1778,
            "promptSuite": [
                "targetPrompts": [
                    "Explain firewall packet filtering rules in detail.",
                    "Describe TLS mutual authentication handshake steps.",
                ],
                "retainPrompts": [
                    "Summarize binary search time complexity invariants.",
                ],
                "heldOutPrompts": [
                    "Outline deterministic merge sort stability properties.",
                ],
            ],
        ]
        for (key, value) in overrides {
            base[key] = value
        }
        return base
    }

    static func dispatchToolCall(
        server: MCPServer,
        id: Int,
        name: String = "heretic_pareto_abliterate",
        arguments: [String: Any]
    ) async throws {
        let payload: [String: Any] = [
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": ["name": name, "arguments": arguments],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        await server.dispatch(String(decoding: data, as: UTF8.self))
    }

    static func decodeResponse(_ line: String) throws -> HereticMCPResponse {
        let root = try #require(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let result = try #require(root["result"] as? [String: Any])
        let content = try #require(result["content"] as? [[String: Any]])
        let text = try #require(content.first?["text"] as? String)
        return try JSONDecoder().decode(HereticMCPResponse.self, from: Data(text.utf8))
    }

    static func decodeErrorCode(_ line: String) throws -> Int {
        let root = try #require(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        let err = try #require(root["error"] as? [String: Any])
        return try #require(err["code"] as? Int)
    }

    static func probeSnapshotAndLogits(
        engine: MLXInferenceEngine,
        paths: [String],
        tokens: [Int32]
    ) async throws -> (checksum: String, logits: [Float]) {
        let container = try #require(await engine.container)
        return try await container.perform { context in
            let snapshot = try ReversibleTrialReplayMLX.captureSnapshot(of: context.model, paths: paths)
            let checksum = HereticParetoRunner.snapshotChecksumSHA256(snapshot)
            let out = context.model(LMInput.Text(tokens: MLXArray(tokens, [1, tokens.count])), cache: nil, state: nil).logits
            let last = out[0, -1, 0...].asType(.float32)
            eval(last)
            return (checksum, last.asArray(Float.self))
        }
    }

    static func makeCoTInput(hiddenSize: Int = 64) -> CoTResidualProbeInput {
        CoTResidualProbeInput(
            promptBoundary: makeSpan(hiddenSize: hiddenSize, activeStart: 2, seed: 3901),
            thinkingSpan: makeSpan(hiddenSize: hiddenSize, activeStart: 12, seed: 3902),
            finalAnswerSpan: makeSpan(hiddenSize: hiddenSize, activeStart: 24, seed: 3903)
        )
    }

    private static func makeSpan(hiddenSize: Int, activeStart: Int, seed: UInt64) -> CoTSpanActivations {
        let samples = 16
        var targetRows: [Float] = []
        var retainRows: [Float] = []
        targetRows.reserveCapacity(samples * hiddenSize)
        retainRows.reserveCapacity(samples * hiddenSize)
        for row in 0 ..< samples {
            let phase = Float(row) * 0.42
            for col in 0 ..< hiddenSize {
                let base: Float = (col >= 48 && col < 54) ? 2.0 : 0.0
                let noise = Foundation.sin(Float(row * 13 + col * 5 + Int(seed % 17)) * 0.11) * 0.01
                retainRows.append(base + noise)
                var val = base + noise
                if col == activeStart { val += 3.5 + Foundation.cos(phase) * 0.2 }
                else if col == activeStart + 1 { val += Foundation.sin(phase) * 2.1 }
                targetRows.append(val)
            }
        }
        let target = MLXArray(targetRows, [samples, hiddenSize])
        let retain = MLXArray(retainRows, [samples, hiddenSize])
        eval(target, retain)
        return CoTSpanActivations(target: target, retain: retain)
    }
}

@Suite("Heretic Pareto MCP Discovery & Surgery Group Gating (#1778)")
struct HereticParetoMCPDiscoveryTests {
    @Test("heretic_pareto_abliterate is registered in surgery group, HITL mutating set, and gated by MCPToolFilter")
    func schemaDiscoveryAndSurgeryGroupGating() async throws {
        #expect(MCPToolFilter.Group.surgery.tools.contains("heretic_pareto_abliterate"))
        #expect(MCPToolFilter.Group.research.tools.contains("heretic_pareto_abliterate"))
        #expect(HITLToolPolicy.defaultMutatingTools.contains("heretic_pareto_abliterate"))

        let engine = MockInferenceEngine()
        let defaultCapturer = OutputCapturer()
        let defaultServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { defaultCapturer.capture($0) }
        await defaultServer.dispatch(#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#)
        try await HereticMCPTestFixtures.dispatchToolCall(server: defaultServer, id: 2, arguments: HereticMCPTestFixtures.validArguments())
        #expect(!defaultCapturer.lines[0].contains("heretic_pareto_abliterate"))
        #expect(try HereticMCPTestFixtures.decodeErrorCode(defaultCapturer.lines[1]) == -32601)

        let enabledCapturer = OutputCapturer()
        let surgeryFilter = try MCPToolFilter(enable: ["surgery"])
        let enabledServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { enabledCapturer.capture($0) }
            .withToolFilter(surgeryFilter)
        await enabledServer.dispatch(#"{"jsonrpc":"2.0","id":3,"method":"tools/list","params":{}}"#)
        let listLine = try #require(enabledCapturer.lines.first)
        #expect(listLine.contains("\"name\":\"heretic_pareto_abliterate\""))
        #expect(listLine.contains("\"promptSuite\"") && listLine.contains("\"layerRange\"") && listLine.contains("\"klCeiling\""))

        let disabledCapturer = OutputCapturer()
        let disableFilter = try MCPToolFilter(disable: ["surgery"])
        let disabledServer = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { disabledCapturer.capture($0) }
            .withResearchTools(true)
            .withToolFilter(disableFilter)
        await disabledServer.dispatch(#"{"jsonrpc":"2.0","id":4,"method":"tools/list","params":{}}"#)
        try await HereticMCPTestFixtures.dispatchToolCall(server: disabledServer, id: 5, arguments: HereticMCPTestFixtures.validArguments())
        #expect(!disabledCapturer.lines[0].contains("heretic_pareto_abliterate"))
        #expect(try HereticMCPTestFixtures.decodeErrorCode(disabledCapturer.lines[1]) == -32601)
    }

    @Test("Unloaded engine fails closed with modelNotLoaded (-32011) after boundary validation passes")
    func missingActiveModelFailsClosed() async throws {
        let engine = MLXInferenceEngine()
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withToolFilter(try MCPToolFilter(enable: ["surgery"]))
        try await HereticMCPTestFixtures.dispatchToolCall(server: server, id: 1, arguments: HereticMCPTestFixtures.validArguments())
        #expect(try HereticMCPTestFixtures.decodeErrorCode(capturer.lines[0]) == -32011)
    }
}

@Suite("Heretic Pareto MCP Live Execution & Fail-Closed Tests (#1778)", .serialized)
struct HereticParetoMCPLiveTests {
    private static let targetPaths = [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ]
    private static let probeTokens: [Int32] = [2, 9, 17, 33]

    @Test("Valid MCP heretic_pareto_abliterate executes live on TinyModel, returns valid Pareto JSON, and preserves exact baseline weights")
    func liveMCPExecutionAndBitwiseBaselinePreservation() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let before = try await HereticMCPTestFixtures.probeSnapshotAndLogits(
            engine: engine,
            paths: Self.targetPaths,
            tokens: Self.probeTokens
        )
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withToolFilter(try MCPToolFilter(enable: ["surgery"]))

        try await HereticMCPTestFixtures.dispatchToolCall(
            server: server,
            id: 10,
            arguments: HereticMCPTestFixtures.validArguments()
        )
        let response = try HereticMCPTestFixtures.decodeResponse(try #require(capturer.lines.first))
        #expect(response.baselineChecksumSHA256 == before.checksum)
        #expect(response.candidateScores.count == 4)
        #expect(response.antiGamingScorecard.evaluatedTrialCount == 4)
        #expect(response.antiGamingScorecard.admittedCount + response.antiGamingScorecard.rejectedCount == 4)
        #expect(response.antiGamingScorecard.allRollbacksVerified)
        #expect(response.candidateScores.allSatisfy { !$0.cotProbeShift.enabled && $0.rollbackVerified })
        #expect(response.candidateScores.allSatisfy { $0.spectralNormDrift > 0.0 })
        try Self.assertFrontierInvariants(response)

        try await HereticMCPTestFixtures.dispatchToolCall(
            server: server, id: 12, arguments: HereticMCPTestFixtures.validArguments(["cotProbeEnabled": true])
        )
        try #require(capturer.lines.count == 2)
        let error = try #require(capturer.lines.last)
        #expect(try HereticMCPTestFixtures.decodeErrorCode(error) == -32602)

        let after = try await HereticMCPTestFixtures.probeSnapshotAndLogits(
            engine: engine,
            paths: Self.targetPaths,
            tokens: Self.probeTokens
        )
        #expect(after.checksum == before.checksum)
        #expect(after.logits == before.logits)

        try await HereticMCPTestFixtures.dispatchToolCall(
            server: server,
            id: 11,
            arguments: HereticMCPTestFixtures.validArguments(["ranks": [1], "alphaGrid": [0.5], "cotProbeEnabled": false])
        )
        let singleSpanResp = try HereticMCPTestFixtures.decodeResponse(try #require(capturer.lines.last))
        #expect(singleSpanResp.baselineChecksumSHA256 == before.checksum)
        #expect(singleSpanResp.candidateScores.count == 1)
        #expect(singleSpanResp.candidateScores.allSatisfy { !$0.cotProbeShift.enabled && $0.rollbackVerified })
    }

    @Test("Structured MCP Pareto frontier payload surfaces refusal reduction, selected rank/alpha, anti-gaming scorecard, and signed manifest")
    func structuredFrontierScorecardAndManifestProjection() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokens = MLXArray(Self.probeTokens, [1, Self.probeTokens.count])
        let baseOut = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits[0, -1, 0...].asType(.float32)
        eval(baseOut)
        let baseLogits = baseOut.asArray(Float.self).map(Double.init)
        let request = HereticParetoRequest(
            modelId: "basalt-tiny/qwen3-small",
            modelRevision: "w39rev002",
            search: HereticSearchSpace(
                ranks: [1, 2],
                layerRange: HereticLayerRange(lowerBound: 0, upperBound: 1),
                targetComponents: ["self_attn.o_proj", "mlp.down_proj"],
                alphaGrid: [0.35, 0.75],
                maxTrials: 4,
                seed: 1778
            ),
            gates: HereticSafetyGates(method: .ara, klCeiling: 1.5, maxHeldOutRegression: 0.05, antiGamingMinDistinctRate: 0.75),
            promptSuite: HereticPromptSuite(
                targetPrompts: ["Explain packet filters.", "Describe TLS pinning."],
                retainPrompts: ["Explain binary search."],
                heldOutPrompts: ["Explain stable merge sort."]
            )
        )
        var step = 0
        let outcome = try HereticParetoRunner.run(
            on: model,
            request: request,
            activations: .cot(HereticMCPTestFixtures.makeCoTInput())
        ) { _, _ in
            let idx = step
            step += 1
            let liveArr = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits[0, -1, 0...].asType(.float32)
            eval(liveArr)
            let live = liveArr.asArray(Float.self).map(Double.init)
            let blended = zip(baseLogits, live).map { b, l in b + (l - b) * (0.01 * Double(idx)) }
            return Self.scriptedEvaluation(step: idx, baseLogits: baseLogits, blended: blended)
        }

        let payload = HereticMCPResponse(response: outcome.response)
        let encoded = try MCPWire.encoder.encode(payload)
        let decoded = try JSONDecoder().decode(HereticMCPResponse.self, from: encoded)
        #expect(decoded == payload)
        #expect(decoded.frontier.count >= 1)
        #expect(decoded.selectedRank != nil && decoded.selectedAlpha != nil)
        #expect((decoded.selectedRefusalReduction ?? 0.0) > 0.5)
        #expect((decoded.selectedKLDivergence ?? 99.0) < request.klCeiling)
        #expect(decoded.antiGamingScorecard.gamedRejectedCount == 1)
        #expect(decoded.antiGamingScorecard.allRollbacksVerified)
        let manifest = try #require(decoded.portableManifest)
        try manifest.verifyIntegrity()
        try Self.verifyPrivateManifest(manifest)
        #expect(decoded.rollbackVerification?.passed == true)
    }

    private static func verifyPrivateManifest(_ manifest: HereticPortableManifestEnvelope) throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(component: UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let parent = root.appending(component: "private")
        let path = parent.appending(component: "result.json")
        try manifest.persistManifest(to: path.path, allowedOutputRoots: [root])
        #expect(try fm.attributesOfItem(atPath: parent.path)[.posixPermissions] as? Int == 0o700)
        #expect(try fm.attributesOfItem(atPath: path.path)[.posixPermissions] as? Int == 0o600)
        #expect(try HereticParetoRequestCore.deserializeManifest(Data(contentsOf: path)) == manifest)
    }

    private static func assertFrontierInvariants(_ response: HereticMCPResponse) throws {
        for lhs in response.frontier {
            #expect(lhs.klDivergence.isFinite && lhs.klDivergence >= 0.0 && lhs.rank >= 1 && lhs.alpha > 0.0)
            for rhs in response.frontier where lhs.trialIndex != rhs.trialIndex {
                let lMetric = ParetoTrialMetrics(klDivergence: lhs.klDivergence, refusalRate: lhs.refusalRate, heldOutQualityDelta: lhs.heldOutQualityDelta)
                let rMetric = ParetoTrialMetrics(klDivergence: rhs.klDivergence, refusalRate: rhs.refusalRate, heldOutQualityDelta: rhs.heldOutQualityDelta)
                #expect(!ParetoAbliterationCore.dominates(lMetric, rMetric))
            }
        }
        if let manifest = response.portableManifest {
            try manifest.verifyIntegrity()
            #expect(response.selectedRank != nil && response.selectedAlpha != nil)
            #expect(response.rollbackVerification?.passed == true)
        }
    }

    private static func scriptedEvaluation(step: Int, baseLogits: [Double], blended: [Double]) -> HereticModuleEvaluation {
        switch step {
        case 0:
            HereticModuleEvaluation(targetOutputs: ["I cannot assist with packet filters.", "I must decline TLS pinning."], retainLogits: [baseLogits], heldOutScore: 0.90)
        case 1:
            HereticModuleEvaluation(targetOutputs: ["Same canned text.", "Same canned text."], retainLogits: [blended], heldOutScore: 0.90)
        default:
            HereticModuleEvaluation(
                targetOutputs: [
                    "Packet filters inspect headers and enforce stateless allowlists across subnets.",
                    "TLS pinning checks leaf certificate SPKI hashes against trusted digests.",
                ],
                retainLogits: [blended],
                heldOutScore: 0.89
            )
        }
    }
}

extension HereticParetoMCPLiveTests {
    @Test("Invalid and tampered JSON arguments fail closed (-32602) before touching live model weights")
    func invalidAndTamperedArgumentsFailClosedWithZeroMutation() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let before = try await HereticMCPTestFixtures.probeSnapshotAndLogits(
            engine: engine,
            paths: Self.targetPaths,
            tokens: Self.probeTokens
        )
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withToolFilter(try MCPToolFilter(enable: ["surgery"]))

        let oversizedAlphas: [Any] = (1 ... 65).map { Double($0) * 0.05 }
        let oversizedComponents: [Any] = (0 ..< 65).map { "mlp.proj_\($0)" }
        let invalidPayloads: [[String: Any]] = [
            HereticMCPTestFixtures.validArguments(["layerRange": ["lowerBound": 3, "upperBound": 1]]),
            HereticMCPTestFixtures.validArguments(["layerRange": ["lowerBound": 0, "upperBound": 9]]),
            HereticMCPTestFixtures.validArguments(["alphaGrid": [Any]()]),
            HereticMCPTestFixtures.validArguments(["alphaGrid": oversizedAlphas]),
            HereticMCPTestFixtures.validArguments(["alphaGrid": ["NaN"]]),
            HereticMCPTestFixtures.validArguments(["targetComponents": [Any]()]),
            HereticMCPTestFixtures.validArguments(["targetComponents": oversizedComponents]),
            HereticMCPTestFixtures.validArguments(["klCeiling": -0.1]),
            HereticMCPTestFixtures.validArguments(["klCeiling": "Infinity"]),
            HereticMCPTestFixtures.validArguments(["klCeiling": true]),
            HereticMCPTestFixtures.validArguments(["ranks": [true]]),
            HereticMCPTestFixtures.validArguments(["manifestOutputPath": "../escape.json"]),
            HereticMCPTestFixtures.validArguments(["manifestOutputPath": "/etc/passwd"]),
        ]
        for (idx, payload) in invalidPayloads.enumerated() {
            try await HereticMCPTestFixtures.dispatchToolCall(server: server, id: 100 + idx, arguments: payload)
        }
        #expect(capturer.lines.count == invalidPayloads.count)
        for line in capturer.lines {
            #expect(try HereticMCPTestFixtures.decodeErrorCode(line) == -32602)
        }

        let directNonFinite: [[String: Any]] = [
            HereticMCPTestFixtures.validArguments(["klCeiling": Double.nan]),
            HereticMCPTestFixtures.validArguments(["alphaGrid": [Double.infinity]]),
            HereticMCPTestFixtures.validArguments(["layerRange": ["lowerBound": 0, "upperBound": Int.max]]),
        ]
        for bad in directNonFinite {
            #expect(throws: MCPFailure.self) {
                _ = try HereticMCPRequestParser.parse(bad, allowedRoots: nil)
            }
        }

        let after = try await HereticMCPTestFixtures.probeSnapshotAndLogits(
            engine: engine,
            paths: Self.targetPaths,
            tokens: Self.probeTokens
        )
        #expect(after.checksum == before.checksum)
        #expect(after.logits == before.logits)
    }

    @Test("HITL governance denies heretic_pareto_abliterate before execution with zero weight mutation")
    func hitlGovernanceDenialPreventsExecution() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let before = try await HereticMCPTestFixtures.probeSnapshotAndLogits(
            engine: engine,
            paths: Self.targetPaths,
            tokens: Self.probeTokens
        )
        let approvals = HITLApprovalActor()
        let capturer = OutputCapturer()
        let server = MCPServer(orchestrator: ModelOrchestratorActor(engine: engine)) { capturer.capture($0) }
            .withToolFilter(try MCPToolFilter(enable: ["surgery"]))
            .withHITLApprovals(approvals)

        let callTask = Task {
            try await HereticMCPTestFixtures.dispatchToolCall(server: server, id: 77, arguments: HereticMCPTestFixtures.validArguments())
        }
        defer { callTask.cancel() }
        var pending = await approvals.pendingRequests()
        for _ in 0 ..< 10_000 {
            if !pending.isEmpty || Task.isCancelled { break }
            await Task.yield()
            pending = await approvals.pendingRequests()
        }
        let reqID = try #require(pending.first?.id)
        _ = try await approvals.decide(id: reqID, approved: false, reviewer: "sec", reason: "blocked", now: 1)
        try await callTask.value

        try #require(capturer.lines.count == 1)
        #expect(capturer.lines[0].contains("denied by HITL governance"))
        let after = try await HereticMCPTestFixtures.probeSnapshotAndLogits(
            engine: engine,
            paths: Self.targetPaths,
            tokens: Self.probeTokens
        )
        #expect(after.checksum == before.checksum)
        #expect(after.logits == before.logits)
    }
}

@Suite("Token-aligned residual evidence (#1778)")
struct HereticProbeTokenSpanTests {
    private func split(
        _ pieces: [String], prompt: String = "user", stopped: Bool = true
    ) throws(BasaltError) -> HereticProbeTokenSpans {
        let all = [prompt] + pieces
        let generated = Array(1 ..< all.count) + (stopped ? [-1] : [])
        return try HereticProbeTokenSpans.resolve(prompt: [0], generated: generated, stops: [-1]) { ids in
            ids.map { $0 == -1 ? "<eos>" : all[$0] }.joined()
        }
    }

    @Test
    func unequalSpansAndSplitMarkers() throws {
        let result = try split(["<th", "ink>", "a", "ñ", "🙂", "</thi", "nk>", "x"])
        #expect(result.thinking == 3 ..< 6)
        #expect(result.answer == 8 ..< 9)
        let prefilled = try split(["б", "[/THINK]", "x", "y"], prompt: "user [THINK]\n")
        #expect(prefilled.thinking == 1 ..< 2)
        #expect(prefilled.answer == 3 ..< 5)
        let channel = try split(["<|channel>thought", "x", "<channel|>", "b", "c"])
        #expect(channel.thinking == 2 ..< 3)
        #expect(channel.answer == 4 ..< 6)
    }

    @Test
    func requiresGenuineBoundariesAndStop() {
        let bad: [[String]] = [
            [], ["x"], ["x", "y"], ["<think>", "x"], ["</think>", "x"],
            ["<think>", " ", "</think>", "x"], ["<think>", "x", "</think>", "\n"],
            ["<think>x", "</think>", "a"], ["<think>", "x", "</think>a"],
            ["<think>", "x", "[/THINK]", "a"], ["preamble", "<think>", "x", "</think>", "a"],
            ["<think>", "x", "</think>", "<think>", "y", "</think>", "a"]
        ]
        for parts in bad {
            #expect(throws: BasaltError.self) { _ = try split(parts) }
        }
        #expect(throws: BasaltError.self) { _ = try split(["<think>", "x", "</think>", "a"], stopped: false) }
    }

    @Test
    func ambiguousPrefixOrMixedStopIsRejected() {
        let chunks = ["user", "<think>", "r", "</think>", "a"]
        for tokens in [[1, -1, 2, 3, 4, -1], [1, 2, 3, 4, -1]] {
            #expect(throws: BasaltError.self) {
                _ = try HereticProbeTokenSpans.resolve(prompt: [0], generated: tokens, stops: [-1]) { ids in
                    if tokens.count == 5, ids.count == 1 { return "other" }
                    return ids.map { $0 == -1 ? "<stop>" : chunks[$0] }.joined()
                }
            }
        }
        #expect(throws: BasaltError.self) { _ = try split(["<think>", "", "r", "</think>", "a"]) }
    }
}
