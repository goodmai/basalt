import Foundation
import Testing
import MLX
import Hummingbird
import HummingbirdTesting
import NIOCore
import HTTPTypes
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltCLI

@Suite("Nemotron Decision specification, bundle detection, and packed masks (#1685)")
struct NemotronDecisionSpecTests {
    static let realHFConfigJSON = """
    {
      "architectures": ["NemotronForDecision"],
      "model_type": "ministral3",
      "is_causal": false,
      "use_cache": false,
      "num_hidden_layers": 34,
      "hidden_size": 4096,
      "intermediate_size": 14336,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "rms_norm_eps": 1e-5,
      "hidden_act": "silu",
      "vocab_size": 131072,
      "tie_word_embeddings": false,
      "bos_token_id": 1,
      "eos_token_id": 11,
      "mask_token_id": 100,
      "state_end_token_id": 101,
      "max_position_embeddings": 262144,
      "model_max_length": 131073,
      "rope_parameters": {
        "rope_type": "yarn",
        "factor": 16.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 5000000.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1
      }
    }
    """

    @Test("Decodes the real Hugging Face Nemotron-3.5-Decision-8B config and matches the 309-tensor geometry")
    func decodesRealConfig() throws {
        let config = try NemotronDecisionConfig.decode(from: Data(Self.realHFConfigJSON.utf8), path: "config.json")
        #expect(config.architectures == ["NemotronForDecision"])
        #expect(config.modelType == "ministral3")
        #expect(config.isCausal == false)
        #expect(config.useCache == false)
        #expect(config.hiddenLayers == 34)
        #expect(config.hiddenSize == 4096)
        #expect(config.intermediateSize == 14336)
        #expect(config.attentionHeads == 32)
        #expect(config.kvHeads == 8)
        #expect(config.resolvedHeadDim == 128)
        #expect(config.vocabSize == 131_072)
        #expect(config.tieWordEmbeddings == false)
        #expect(config.maskTokenId == 100)
        #expect(config.stateEndTokenId == 101)
        #expect(config.effectiveRopeTheta == 5_000_000.0)
        #expect(config.effectiveMaxLength == 131_073)
        #expect(config.ropeParameters?.ropeType == "yarn")
        #expect(config.ropeParameters?.factor == 16.0)
        #expect(config.ropeParameters?.originalMaxPositionEmbeddings == 16_384)
        #expect(config.ropeParameters?.llama4ScalingBeta == 0.1)
        #expect(3 + config.hiddenLayers * 9 == 309)
    }

    @Test("Bundle detection matches NemotronForDecision or non-causal decision.json and leaves causal ministral3 alone")
    func bundleDetection() {
        let decisionArch: [String: Any] = ["architectures": ["NemotronForDecision"], "model_type": "ministral3"]
        let nonCausalWithManifest: [String: Any] = ["architectures": ["Mistral3ForCausalLM"], "model_type": "ministral3", "is_causal": false]
        let causalMinistral: [String: Any] = ["architectures": ["Mistral3ForCausalLM"], "model_type": "ministral3", "is_causal": true]
        let defaultMinistral: [String: Any] = ["model_type": "ministral3"]
        #expect(NemotronDecisionConfig.describes(decisionArch, decisionFileExists: false))
        #expect(NemotronDecisionConfig.describes(nonCausalWithManifest, decisionFileExists: true))
        #expect(!NemotronDecisionConfig.describes(nonCausalWithManifest, decisionFileExists: false))
        #expect(!NemotronDecisionConfig.describes(causalMinistral, decisionFileExists: true))
        #expect(!NemotronDecisionConfig.describes(defaultMinistral, decisionFileExists: true))

        let dir = FileManager.default.temporaryDirectory.appending(component: "nemotron-decision-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try? Data(Self.realHFConfigJSON.utf8).write(to: dir.appending(component: "config.json"))
        #expect(NemotronDecisionConfig.isBundle(at: dir))
        try? Data(#"{"labels":{"noul":[1,2]},"temperature":{"noul":1.25}}"#.utf8).write(to: dir.appending(component: "decision.json"))
        let loaded = try? NemotronDecisionManifest.load(from: dir)
        #expect(loaded?.temperature(for: .noul) == 1.25)
    }

    @Test("Defensively decodes decision.json with 256 choice labels, mixed label encodings, and optional temperatures")
    func decodesDecisionManifest() throws {
        let choiceIDs = Array(0 ..< 256)
        let idPayload = try JSONSerialization.data(withJSONObject: [
            "labels": ["choice": choiceIDs, "score": [2, 3, 4, 5], "noul": [6, 7]],
            "temperature": ["choice": 1.4, "score": 0.8, "noul": 1.2],
        ])
        let manifest = try NemotronDecisionManifest.decode(from: idPayload, path: "decision.json")
        #expect(manifest.labels(for: .choice).count == 256)
        #expect(manifest.labels(for: .score) == [.id(2), .id(3), .id(4), .id(5)])
        #expect(manifest.labels(for: .noul) == [.id(6), .id(7)])
        #expect(manifest.temperature(for: .choice) == 1.4)
        #expect(manifest.temperature(for: .noul) == 1.2)
        #expect(manifest.layout == .stateSeesOwnQuestion)

        let textPayload = Data(#"{"labels":{"noul":["no","yes"]},"temperature":1.5}"#.utf8)
        let textManifest = try NemotronDecisionManifest.decode(from: textPayload, path: "decision.json")
        #expect(textManifest.labels(for: .noul) == [.text("no"), .text("yes")])
        #expect(textManifest.temperature(for: .score) == 1.5)

        let emptyManifest = try NemotronDecisionManifest.decode(from: Data("{}".utf8), path: "decision.json")
        #expect(emptyManifest.temperature(for: .choice) == 1.0)
        #expect(emptyManifest.labels(for: .choice).isEmpty)

        let badTemp = Data(#"{"temperature":{"noul":0.0}}"#.utf8)
        #expect(throws: BasaltError.self) {
            _ = try NemotronDecisionManifest.decode(from: badTemp, path: "decision.json")
        }
    }

    @Test("Builds exact bidirectional masks for all three packed attention layouts")
    func packedAttentionLayouts() throws {
        let config = TinyModel.nemotronDecisionConfig
        let state = [1, 10, 11]
        let questions = [[20, 21], [30, 31, 32]]

        let own = try NemotronDecisionCore.pack(stateTokens: state, questionTokens: questions, config: config, layout: .stateSeesOwnQuestion)
        #expect(own.stateRanges.count == 2)
        #expect(own.questionRanges.count == 2)
        #expect(own.marks == own.questionRanges.map(\.upperBound))
        #expect(own.tokenIDs[own.stateRanges[0].upperBound - 1] == config.stateEndTokenId)
        #expect(own.tokenIDs[own.marks[0] - 1] == config.maskTokenId)
        #expect(own.tokenIDs[own.marks[1] - 1] == config.maskTokenId)
        #expect(own.positions == [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7])
        let ownMask = try NemotronDecisionCore.attentionMask(for: own)
        let ownLen = own.tokenIDs.count
        #expect(ownMask[0 * ownLen + 5] == true)
        #expect(ownMask[0 * ownLen + 7] == false)
        #expect(ownMask[5 * ownLen + 0] == true)
        #expect(ownMask[5 * ownLen + 10] == false)
        #expect(ownMask[10 * ownLen + 7] == true)
        #expect(ownMask[10 * ownLen + 2] == false)

        let noQ = try NemotronDecisionCore.pack(stateTokens: state, questionTokens: questions, config: config, layout: .stateSeesNoQuestions)
        let noQLen = noQ.tokenIDs.count
        let noQMask = try NemotronDecisionCore.attentionMask(for: noQ)
        #expect(noQ.stateRanges.count == 1)
        #expect(noQ.positions == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7])
        #expect(noQMask[0 * noQLen + 3] == true)
        #expect(noQMask[0 * noQLen + 4] == false)
        #expect(noQMask[4 * noQLen + 0] == true)
        #expect(noQMask[4 * noQLen + 6] == true)
        #expect(noQMask[4 * noQLen + 7] == false)
        #expect(noQMask[7 * noQLen + 4] == false)
        #expect(noQMask[7 * noQLen + 0] == true)

        let allQ = try NemotronDecisionCore.pack(stateTokens: state, questionTokens: questions, config: config, layout: .stateSeesAllQuestions)
        let allQLen = allQ.tokenIDs.count
        let allQMask = try NemotronDecisionCore.attentionMask(for: allQ)
        #expect(allQ.positions == noQ.positions)
        #expect(!allQ.hasSequentialPositions)
        #expect(allQMask[0 * allQLen + 4] == true)
        #expect(allQMask[0 * allQLen + 7] == true)
        #expect(allQMask[4 * allQLen + 7] == false)
        #expect(allQMask[7 * allQLen + 4] == false)
        #expect(allQMask[7 * allQLen + 0] == true)
    }

    @Test("Temperature calibration scales logits into a normalized distribution")
    func calibrationMath() {
        let cold = NemotronDecisionCore.calibrate(logits: [2.0, 0.0], temperature: 0.5)
        let unit = NemotronDecisionCore.calibrate(logits: [2.0, 0.0], temperature: 1.0)
        let warm = NemotronDecisionCore.calibrate(logits: [2.0, 0.0], temperature: 4.0)
        #expect(abs(cold.reduce(0, +) - 1.0) < 1e-12)
        #expect(abs(unit.reduce(0, +) - 1.0) < 1e-12)
        #expect(abs(warm.reduce(0, +) - 1.0) < 1e-12)
        #expect(cold[0] > unit[0] && unit[0] > warm[0])
    }
}

@Suite("Nemotron Decision model parity, engine execution, CLI, and /v1/decide routing (#1685)")
struct NemotronDecisionRuntimeTests {
    @Test("Tiny fixture parameter names match the Hugging Face safetensors contract and sanitize handles tied heads")
    func parameterKeysAndSanitize() throws {
        let model = try TinyModel.makeNemotronDecision()
        let keys = Set(model.parameters().flattened().map(\.0))
        #expect(keys.count == 3 + model.config.hiddenLayers * 9)
        #expect(keys.contains("lm_head.weight"))
        #expect(keys.contains("model.embed_tokens.weight"))
        #expect(keys.contains("model.norm.weight"))
        #expect(keys.contains("model.layers.0.self_attn.q_proj.weight"))
        #expect(keys.contains("model.layers.0.self_attn.k_proj.weight"))
        #expect(keys.contains("model.layers.0.self_attn.v_proj.weight"))
        #expect(keys.contains("model.layers.0.self_attn.o_proj.weight"))
        #expect(keys.contains("model.layers.0.mlp.gate_proj.weight"))
        #expect(keys.contains("model.layers.0.mlp.up_proj.weight"))
        #expect(keys.contains("model.layers.0.mlp.down_proj.weight"))
        #expect(keys.contains("model.layers.0.input_layernorm.weight"))
        #expect(keys.contains("model.layers.0.post_attention_layernorm.weight"))

        var tiedConfig = TinyModel.nemotronDecisionConfig
        tiedConfig.tieWordEmbeddings = true
        let tied = try TinyModel.makeNemotronDecision(config: tiedConfig)
        let dummy = MLXArray.zeros([1])
        let sanitized = tied.sanitize(weights: [
            "lm_head.weight": dummy,
            "model.layers.0.self_attn.rotary_emb.inv_freq": dummy,
            "model.norm.weight": dummy,
        ])
        #expect(Set(sanitized.keys) == ["model.norm.weight"])
    }

    @Test("Readout-only lm_head matches full lm_head gathered at marks - 1 across all three layouts")
    func readoutParity() throws {
        let model = try TinyModel.makeNemotronDecision()
        for layout in NemotronAttentionLayout.allCases {
            let packed = try NemotronDecisionCore.pack(
                stateTokens: [10, 11, 12],
                questionTokens: [[20, 21], [30, 31, 32]],
                config: model.config,
                layout: layout
            )
            let length = packed.tokenIDs.count
            let ids = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, length)
            let mask = MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, length, length)
            let positions: MLXArray? = packed.hasSequentialPositions ? nil : MLXArray(packed.positions.map(Int32.init))
            let readout = try model.readoutLogits(ids, marks: packed.marks, attentionMask: mask, positions: positions).asType(.float32)
            let full = try model.fullLogits(ids, attentionMask: mask, positions: positions).asType(.float32)
            let indices = MLXArray(packed.marks.map { Int32($0 - 1) })
            let gathered = full[0].take(indices, axis: 0)
            let maxDiff = MLX.abs(readout - gathered).max().item(Float.self)
            #expect(maxDiff < 1e-4)
            #expect(readout.shape == [2, model.config.vocabSize])
        }
    }

    @Test("Bidirectional attention lets earlier tokens observe later tokens in the same segment")
    func bidirectionalSensitivity() throws {
        let model = try TinyModel.makeNemotronDecision()
        let first = MLXArray([Int32(1), 10, 11, 12]).reshaped(1, 4)
        let second = MLXArray([Int32(1), 10, 11, 99]).reshaped(1, 4)
        let fullTrue = MLXArray(Array(repeating: true, count: 16)).reshaped(1, 1, 4, 4)
        let h1 = try model.forwardHidden(first, attentionMask: fullTrue)[0, 0].asType(.float32)
        let h2 = try model.forwardHidden(second, attentionMask: fullTrue)[0, 0].asType(.float32)
        #expect(MLX.abs(h1 - h2).max().item(Float.self) > 1e-5)
    }

    @Test("NemotronDecisionEngine answers noul, choice, and score in one pass with zero decode tokens and honors calibration and unload")
    func engineEndToEnd() async throws {
        let manifest = NemotronDecisionManifest(
            labels: [
                .noul: [.id(10), .id(11)],
                .choice: [.id(12), .id(13), .id(14)],
                .score: [.id(15), .id(16), .id(17)],
            ],
            temperatures: [.noul: 2.0, .choice: 0.5, .score: 1.5],
            layout: .stateSeesNoQuestions
        )
        var config = TinyModel.nemotronDecisionConfig
        config.maskTokenId = 253
        config.stateEndTokenId = 254
        config.modelMaxLength = 1_024
        config.maxPositionEmbeddings = 1_024
        let engine = NemotronDecisionEngine(
            model: try TinyModel.makeNemotronDecision(config: config),
            tokenizer: ByteTokenizer(),
            prompt: try NemotronPromptTests.template(),
            manifest: manifest,
            modelID: "tiny-nemotron-decision"
        )
        let request = SystemOneRequest(
            state: "Server returned HTTP 503.",
            questions: [
                "down": SystemOneQuestion(type: .noul, instructions: "Is there an outage?"),
                "severity": SystemOneQuestion(type: .choice, instructions: "Pick severity.", criteria: .named(["low": "Minor", "high": "Major"])),
                "urgency": SystemOneQuestion(type: .score, instructions: "Urgency.", criteria: .levels(["Low", "Medium", "High"])),
            ],
            calibrated: true
        )
        let calibrated = try await engine.decide(request)
        #expect(calibrated.model == "tiny-nemotron-decision")
        #expect(calibrated.calibrated)
        #expect(calibrated.usage.outputDecodingTokens == 0)
        #expect(calibrated.usage.branchForwardCalls == 1)
        #expect(calibrated.usage.prefixEvaluations == 1)
        #expect(calibrated.answers["down"]?.noul != nil)
        #expect(calibrated.answers["severity"]?.choice != nil)
        #expect(calibrated.answers["urgency"]?.score != nil)

        var uncalRequest = request
        uncalRequest.calibrated = false
        let uncalibrated = try await engine.decide(uncalRequest)
        #expect(!uncalibrated.calibrated)
        #expect(uncalibrated.answers["severity"]?.probabilities != calibrated.answers["severity"]?.probabilities)

        await engine.unload()
        await #expect(throws: BasaltError.self) {
            _ = try await engine.decide(request)
        }
    }

    @Test("DecideCommand validates layout and questions and /v1/decide matches /v1/systemone routing")
    func cliAndRestAlias() async throws {
        #expect(throws: (any Error).self) {
            _ = try DecideCommand.parse([
                "--model", "/tmp/model",
                "--state", "hello",
                "--questions", #"{"q":{"type":"noul","instructions":"ok?"}}"#,
                "--layout", "invalid_layout",
            ])
        }
        #expect(DecideCommand.parseQuestions("{}") == nil)
        let parsed = try #require(DecideCommand.parseQuestions(#"{"q":{"type":"noul","instructions":"ok?"}}"#))
        #expect(parsed["q"]?.type == .noul)
        let validCmd = try DecideCommand.parse([
            "--model", "/tmp/model",
            "--state", "hello",
            "--questions", #"{"q":{"type":"noul","instructions":"ok?"}}"#,
            "--layout", "state_sees_all_questions",
        ])
        #expect(validCmd.layout == "state_sees_all_questions")

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), maxTokens: 65536, telemetry: TelemetryTracker())
        let stub = StubDecisionEngine()
        let app = Application(router: RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model")).withDecisions(stub).makeRouter())
        try await app.test(.router) { client in
            let body = ByteBuffer(string: SystemOneAPITests.body)
            let result = try await client.execute(uri: "/v1/decide", method: .post, headers: [.contentType: "application/json"], body: body) { res in
                (res.status, (try? JSONSerialization.jsonObject(with: Data(String(buffer: res.body).utf8)) as? [String: Any]) ?? [:])
            }
            #expect(result.0 == .ok)
            #expect(result.1["model"] as? String == "org/stub-jev")
            let answers = try #require(result.1["answers"] as? [String: [String: Any]])
            #expect(answers["color"]?["choice"] as? String == "red")
        }
        #expect(stub.calls.requests.withLock { $0.count } == 1)
    }
}

extension NemotronDecisionRuntimeTests {
    @Test
    func publicBoundaries() throws {
        let model = try TinyModel.makeNemotronDecision()
        let ids = MLXArray([Int32(1), 2]).reshaped(1, 2)
        for mark in [Int.min, -1, 0, 3, Int.max] {
            #expect(throws: BasaltError.self) { try model.readoutLogits(ids, marks: [1, mark]) }
        }
        let both = try model.readoutLogits(ids, marks: [1, 2])
        #expect(both.shape == [2, model.config.vocabSize])
        let empty = try model.readoutLogits(ids, marks: [])
        #expect(empty.shape == [0, model.config.vocabSize])
        let batch = ids.reshaped(2, 1)
        #expect(throws: BasaltError.self) { try model.readoutLogits(batch, marks: [1]) }
        #expect(throws: BasaltError.self) { try model.fullLogits(batch, positions: MLXArray([Int32(0)])) }
        let invalid = [
            ids.reshaped(2), ids.asType(.float32), MLXArray.zeros([1, 0], dtype: .int32),
            MLXArray([Int32(-1), 0]).reshaped(1, 2), MLXArray([Int32(0), 256]).reshaped(1, 2),
        ]
        for data in invalid {
            #expect(throws: BasaltError.self) { try model.forwardHidden(data) }
        }
    }

    @Test
    func rejectsBadGeometryBeforeAttention() throws {
        var config = TinyModel.nemotronDecisionConfig
        config.hiddenLayers = -1
        #expect(throws: BasaltError.self) { try NemotronDecisionModel(config) }
        let model = try TinyModel.makeNemotronDecision()
        let ids = MLXArray([Int32(1), 2]).reshaped(1, 2)
        for positions in [ids, MLXArray([Int32(0)]), MLXArray([Float(0), 1]), MLXArray([Int32(-1), 0]), MLXArray([Int32(0), 256])] {
            #expect(throws: BasaltError.self) { try model.forwardHidden(ids, positions: positions) }
        }
        for shape in [[1, 1], [1, 2, 2], [1, 1, 2, 3], [2, 1, 2, 2]] {
            let mask = MLXArray.zeros(shape, dtype: .bool)
            #expect(throws: BasaltError.self) { try model.fullLogits(ids, attentionMask: mask) }
        }
        let numeric = MLXArray.zeros([2, 2], dtype: .float32)
        #expect(throws: BasaltError.self) { try model.fullLogits(ids, attentionMask: numeric) }
    }
}
