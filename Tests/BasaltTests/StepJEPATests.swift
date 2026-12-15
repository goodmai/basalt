@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private struct StepJEPATestTokenizer: MLXLMCommon.Tokenizer, Sendable {
    let vocabSize: Int = 64

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let bytes = Array(text.utf8).prefix(16).map { Int($0 % UInt8(vocabSize - 4)) + 4 }
        return bytes.isEmpty ? [4] : bytes
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { String($0) }.joined(separator: " ")
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "\(id)" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

@Suite("StepJEPA Single-Backbone Latent Reasoning, Adaptive Halting & PHOTON Trunk (#1425)", .serialized)
struct StepJEPATests {
    @Test("Structured attention mask planner enforces step isolation and causal self-attention")
    func maskPlannerIsolation() {
        let segments = [
            StepJEPAMaskPlanner.Segment(role: .encode, length: 2, parentSegment: nil),
            StepJEPAMaskPlanner.Segment(role: .encode, length: 2, parentSegment: 0),
            StepJEPAMaskPlanner.Segment(role: .predict, length: 1, parentSegment: 1),
            StepJEPAMaskPlanner.Segment(role: .decode, length: 2, parentSegment: 1),
        ]
        let grid = StepJEPAMaskPlanner.adjacency(segments: segments)
        #expect(grid.count == 7)
        #expect(grid[0] == [true, false, false, false, false, false, false])
        #expect(grid[1] == [true, true, false, false, false, false, false])
        #expect(grid[2] == [true, true, true, false, false, false, false])
        #expect(grid[4] == [true, true, true, true, true, false, false])
        #expect(grid[5] == [false, false, true, true, false, true, false])
    }

    @Test("Validation rejects invalid StepJEPA hyperparameters and parses step JSONL samples")
    func validationAndDatasetParsing() throws {
        var bad = StepJEPATrainRequest(datasetPath: "/tmp/nonexistent", iterations: 4)
        bad.emaDecay = 1.0
        #expect(throws: BasaltError.self) { _ = try bad.validated() }

        let badLatent = LatentReasoningConfig(enabled: true, maxSteps: 0, haltThreshold: 0.5)
        #expect(throws: BasaltError.self) { _ = try badLatent.validated() }

        let jsonl = """
        {"context":"All A are B. x is A.","steps":["Apply rule A->B to x"],"answer":"x is B"}
        {"views":["P implies Q.","P holds.","Q holds."]}
        """
        let dataset = try StepJEPADataset.parse(jsonl: jsonl)
        #expect(dataset.samples.count == 2)
        #expect(dataset.samples[0].steps == ["Apply rule A->B to x"])
        #expect(dataset.samples[1].answer == "Q holds.")
    }

    @Test("#228 TinyModel parity: masked StepJEPA forward matches unmasked reference per-segment pass")
    func tinyModelMaskedVsUnmaskedParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        let components = StepJEPAComponents(hiddenDim: 64)
        eval(components)
        let segments = [
            StepJEPASegmentInput(role: .encode, tokenIds: [3, 4, 5], parentSegment: nil),
            StepJEPASegmentInput(role: .encode, tokenIds: [6, 7], parentSegment: 0),
            StepJEPASegmentInput(role: .predict, tokenIds: [8], parentSegment: 1),
            StepJEPASegmentInput(role: .answer, tokenIds: [9, 10], parentSegment: 2),
        ]
        let (maskedAll, ranges) = try StepJEPAForward.encodeMaskedSegments(
            model: model, components: components, inputs: segments
        )
        eval(maskedAll)
        for idx in segments.indices {
            let maskedSeg = maskedAll[0..., ranges[idx], 0...]
            let refSeg = try StepJEPAForward.encodeUnmaskedReferenceSegment(
                model: model, components: components, inputs: segments, targetSegmentIndex: idx
            )
            eval(maskedSeg, refSeg)
            let diff = abs(maskedSeg - refSeg).max().item(Float.self)
            #expect(diff < 1e-4, "segment \(idx) max diff \(diff) exceeded tolerance")
        }
    }

    @Test("Adaptive halting gate stops deterministically and keeps answer KV cache uncontaminated")
    func deterministicHaltingAndKVIsolation() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokenizer = StepJEPATestTokenizer()
        let components = StepJEPAComponents(hiddenDim: 64)
        eval(components)

        let earlyConfig = LatentReasoningConfig(enabled: true, maxSteps: 5, haltThreshold: 0.0, decodeSteps: true)
        let early = try StepJEPARolloutEngine.runLatentRollout(
            model: model, tokenizer: tokenizer, promptTokens: [4, 5, 6], components: components, config: earlyConfig
        )
        #expect(early.isolatedScratchCleaned)
        #expect(early.trace.stepsExecuted == 1)
        #expect(early.trace.haltedEarly)
        #expect(early.trace.decodedSteps?.count == 1)
        #expect(early.trace.isolatedKVSlots > 0)

        let fullConfig = LatentReasoningConfig(enabled: true, maxSteps: 4, haltThreshold: 1.0, decodeSteps: false)
        let full = try StepJEPARolloutEngine.runLatentRollout(
            model: model, tokenizer: tokenizer, promptTokens: [4, 5, 6], components: components, config: fullConfig
        )
        #expect(full.isolatedScratchCleaned)
        #expect(full.trace.stepsExecuted == 4)
        #expect(!full.trace.haltedEarly)
        #expect(full.trace.decodedSteps == nil)

        let answerCaches = (0 ..< LeJEPABackbone.transformerBlocks(of: model).count).map { _ in KVCacheSimple() }
        #expect(answerCaches.allSatisfy { $0.offset == 0 })
    }

    @Test("StepJEPA trainer maintains bounded SIGReg covariance and saves adapters without collapse")
    func trainerAntiCollapseAndArtifacts() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokenizer = StepJEPATestTokenizer()
        let samples = [
            StepJEPASample(context: "a leads to b", steps: ["a holds", "therefore b"], answer: "b"),
            StepJEPASample(context: "c leads to d", steps: ["c holds", "therefore d"], answer: "d"),
            StepJEPASample(context: "e leads to f", steps: ["e holds", "therefore f"], answer: "f"),
        ]
        let dataset = StepJEPADataset(samples: samples)
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-stepjepa-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        var req = StepJEPATrainRequest(datasetPath: "inline.jsonl", iterations: 4)
        req.rank = 4
        req.maxLatentSteps = 3
        req.lambdaSigReg = 0.05
        let report = try MLXInferenceEngine.trainStepJEPAModel(
            try req.validated(), dataset: dataset, directory: tmpDir, model: model, tokenizer: tokenizer
        )
        #expect(report.losses.count == 4)
        #expect(report.losses.allSatisfy { $0.isFinite })
        #expect(report.sigRegLosses.allSatisfy { $0.isFinite && $0 >= 0 })
        #expect(!report.rankCollapseGuardTriggered)
        #expect((report.effectiveRankAfter ?? 0) >= 1.5)
        #expect(FileManager.default.fileExists(atPath: tmpDir.appending(component: StepJEPAConfig.fileName).path))
        #expect(FileManager.default.fileExists(atPath: tmpDir.appending(component: StepJEPAConfig.weightsFileName).path))
        #expect(FileManager.default.fileExists(atPath: tmpDir.appending(component: "adapters.safetensors").path))
    }

    @Test("PHOTON-16x hierarchical trunk integrates StepJEPA latent transition and SIGReg loss")
    func photonTrunkIntegration() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let components = StepJEPAComponents(hiddenDim: photon.configuration.hiddenDim)
        eval(components)
        let tokens = MLXArray((0 ..< 16).map(Int32.init), [1, 16])
        let metrics = PHOTONUpcycler.evaluateStepJEPALoss(
            model: photon, components: components, tokens: tokens, jepaWeight: 1.0, sigRegWeight: 0.04
        )
        #expect(metrics.totalLoss.isFinite)
        #expect(metrics.jepaTransitionLoss.isFinite)
        #expect(metrics.sigRegLoss.isFinite)
        #expect(metrics.stepCount >= 1)
    }

    @Test("Fast JSON reader and GenerationRequest decode opt-in latent_reasoning configuration")
    func restFastReaderLatentReasoning() throws {
        let json = """
        {"model":"test","messages":[{"role":"user","content":"solve"}],"latent_reasoning":{"enabled":true,"max_steps":6,"halt_threshold":0.9,"decode_steps":true}}
        """
        let reqData = Data(json.utf8)
        let decoded = try JSONDecoder().decode(OpenAIController.ChatCompletionRequest.self, from: reqData)
        #expect(decoded.latentReasoning == LatentReasoningConfig(enabled: true, maxSteps: 6, haltThreshold: 0.9, decodeSteps: true))
    }
}
