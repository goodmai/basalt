@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltSpeech
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private actor FailingDuplexExecutor: DuplexToolCallExecutor {
    private let error: BasaltError
    private let blockUntilReleased: Bool
    private var enteredContinuation: CheckedContinuation<Void, Never>?
    private var releaseContinuation: CheckedContinuation<Void, Never>?
    private var entered = false

    init(error: BasaltError, blockUntilReleased: Bool = false) {
        self.error = error
        self.blockUntilReleased = blockUntilReleased
    }

    func execute(_ call: DuplexToolInvocation) async throws(BasaltError) -> DuplexToolResult {
        entered = true
        enteredContinuation?.resume()
        enteredContinuation = nil
        if blockUntilReleased {
            await withCheckedContinuation { continuation in
                releaseContinuation = continuation
            }
        }
        throw error
    }

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { continuation in
            enteredContinuation = continuation
        }
    }

    func release() {
        releaseContinuation?.resume()
        releaseContinuation = nil
    }
}

private final class EmptyVerifyTarget: DFlashTargetModel {
    let vocabSize: Int
    let hiddenSize: Int
    private var calls = 0

    init(vocabSize: Int, hiddenSize: Int) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
    }

    func newCache() throws -> [any KVCache] { [] }

    func forwardWithHidden(tokens: MLXArray, cache: [any KVCache]?) -> (logits: MLXArray, hiddenStates: MLXArray) {
        calls += 1
        let seqLen = tokens.dim(-1)
        if calls == 1 {
            let logits = MLXArray.ones([1, seqLen, vocabSize], dtype: .float32)
            let hidden = MLXArray.zeros([1, seqLen, hiddenSize], dtype: .float32)
            return (logits, hidden)
        }
        let emptyLogits = MLXArray.zeros([1, 0, vocabSize], dtype: .float32)
        let hidden = MLXArray.zeros([1, seqLen, hiddenSize], dtype: .float32)
        return (emptyLogits, hidden)
    }

    func trimCache(_ cache: [any KVCache], count: Int) {}
}

private struct AuditFix2Tokenizer: MLXLMCommon.Tokenizer, Sendable {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let bytes = Array(text.utf8).prefix(8).map { Int($0 % 20) + 4 }
        return bytes.isEmpty ? [4] : bytes
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: " ")
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "\(id)" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

private struct AuditFix2InputProcessor: UserInputProcessor, Sendable {
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([Int32(1), Int32(2)], [1, 2]))
    }
}

private final class PartialRoPEAttention: Module {
    let numHeads = 4
    let numKeyValueHeads = 2
    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    let rope: RoPE

    init(hiddenSize: Int = 64, headDim: Int = 32, ropeDims: Int = 16) {
        self._wq.wrappedValue = Linear(hiddenSize, 4 * headDim, bias: false)
        self._wk.wrappedValue = Linear(hiddenSize, 2 * headDim, bias: false)
        self._wv.wrappedValue = Linear(hiddenSize, 2 * headDim, bias: false)
        self._wo.wrappedValue = Linear(4 * headDim, hiddenSize, bias: false)
        self.rope = RoPE(dimensions: ropeDims, traditional: false, base: 10_000.0)
    }
}

private final class PartialRoPEBlock: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttnNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: PartialRoPEAttention
    @ModuleInfo(key: "mlp") var mlp: Linear

    init(hiddenSize: Int = 64, headDim: Int = 32, ropeDims: Int = 16) {
        self._inputNorm.wrappedValue = RMSNorm(dimensions: hiddenSize)
        self._postAttnNorm.wrappedValue = RMSNorm(dimensions: hiddenSize)
        self._selfAttn.wrappedValue = PartialRoPEAttention(hiddenSize: hiddenSize, headDim: headDim, ropeDims: ropeDims)
        self._mlp.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
    }
}

private final class PartialRoPEBackbone: Module, KVCacheDimensionProvider {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [PartialRoPEBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    var kvHeads: [Int] { [2] }

    init(vocabSize: Int = 64, hiddenSize: Int = 64, headDim: Int = 32, ropeDims: Int = 16) {
        self._embedTokens.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: hiddenSize)
        self._layers.wrappedValue = [PartialRoPEBlock(hiddenSize: hiddenSize, headDim: headDim, ropeDims: ropeDims)]
        self._norm.wrappedValue = RMSNorm(dimensions: hiddenSize)
    }
}

private final class EmptyBackboneModule: Module {}

@Suite("Audit Fix Wave 2: Speech Duplex, DFlash, StepJEPA, SpectralInit, Observatory, AppModel", .serialized)
struct AuditFix2RuntimeAndXrayTests {
    @Test("MoshiPersonaDuplexCoordinator recovers from throwing tool execution without wedging in awaitingToolCall")
    func duplexCoordinatorRecoversOnToolFailure() async throws {
        let executor = FailingDuplexExecutor(error: .inferenceError("tool timeout"))
        let coordinator = MoshiPersonaDuplexCoordinator(
            state: MoshiPersonaDuplexState(numAgentCodebooks: 4, numUserCodebooks: 4),
            toolExecutor: executor
        )
        await #expect(throws: BasaltError.self) {
            _ = try await coordinator.invokeTool(callID: "tc-err", toolName: "lookup", argumentsJSON: "{}")
        }
        let snap = await coordinator.snapshot
        #expect(snap.phase == .speaking)
        #expect(snap.completedToolCalls == ["tc-err"])
        let eff = try await coordinator.process(.modelTokens(textToken: 7, rawAgentCodes: [1, 2, 3, 4]))
        guard case .emitAgentFrame(_, _, let suppressed) = eff else {
            Issue.record("expected emitAgentFrame")
            return
        }
        #expect(!suppressed)
    }

    @Test("MoshiPersonaDuplexCoordinator preserves interrupted phase when barge-in occurs before failing tool throws")
    func duplexCoordinatorPreservesBargeInOnToolError() async throws {
        let executor = FailingDuplexExecutor(error: .cancelled, blockUntilReleased: true)
        let coordinator = MoshiPersonaDuplexCoordinator(
            state: MoshiPersonaDuplexState(numAgentCodebooks: 4, numUserCodebooks: 4, backchannelThresholdFrames: 1, bargeInThresholdFrames: 2),
            toolExecutor: executor
        )
        let toolTask = Task {
            try await coordinator.invokeTool(callID: "tc-barge", toolName: "lookup", argumentsJSON: "{}")
        }
        await executor.waitUntilEntered()
        _ = try await coordinator.process(.audioFrame(userCodes: [1, 1, 1, 1], vadProbability: 0.9, semanticEOT: 0.1, frameDurationSeconds: 0.08))
        _ = try await coordinator.process(.audioFrame(userCodes: [1, 1, 1, 1], vadProbability: 0.9, semanticEOT: 0.1, frameDurationSeconds: 0.08))
        await executor.release()
        await #expect(throws: BasaltError.self) {
            _ = try await toolTask.value
        }
        let snap = await coordinator.snapshot
        #expect(snap.interruptionCount == 1)
        if case .interrupted = snap.phase {
            #expect(true)
        } else {
            Issue.record("expected interrupted phase, got \(snap.phase)")
        }
    }

    @Test("DFlashBlockDrafter terminates cleanly when verification yields empty emitted tokens")
    func dflashRunDraftRoundHandlesEmptyEmitted() throws {
        let drafter = DFlashDraftModel(DFlashConfig(hiddenSize: 16, vocabularySize: 32, numHiddenLayers: 1, numAttentionHeads: 2, blockSize: 4))
        eval(drafter)
        let target = EmptyVerifyTarget(vocabSize: 32, hiddenSize: 16)
        let result = try DFlashBlockDrafter.generateGreedy(
            target: target,
            drafter: drafter,
            promptTokens: [1, 2, 3],
            maxNewTokens: 6
        )
        #expect(result.generatedTokens.count == 1)
    }

    @Test("StepJEPARolloutEngine validates config and empty tokens upfront and loads stepjepa_weights.safetensors from disk")
    func stepJEPARolloutValidationAndDiskWeights() throws {
        let model = try TinyModel.make(.qwen3Small)
        let tokenizer = AuditFix2Tokenizer()
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-sj-rollout-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let comps = StepJEPAComponents(hiddenDim: 64)
        let highBias = MLXArray([Float(40.0)])
        comps.update(parameters: ModuleParameters.unflattened(["halt_head.bias": highBias]))
        eval(comps)
        try MLX.save(
            arrays: Dictionary(uniqueKeysWithValues: comps.parameters().flattened()),
            url: tmpDir.appending(component: StepJEPAConfig.weightsFileName)
        )

        let context = ModelContext(
            configuration: ModelConfiguration(directory: tmpDir),
            model: model,
            processor: AuditFix2InputProcessor(),
            tokenizer: tokenizer
        )
        var options = LaunchOptions(params: GenerateParameters())
        options.promptTokens = [4, 5, 6]
        let input = LMInput(tokens: MLXArray([Int32(4), Int32(5), Int32(6)], [1, 3]))

        let badConfig = LatentReasoningConfig(enabled: true, maxSteps: 0, haltThreshold: 0.5)
        #expect(throws: BasaltError.self) {
            _ = try StepJEPARolloutEngine.executeRolloutIfEnabled(input: input, options: options, context: context, config: badConfig)
        }

        let emptyInput = LMInput(tokens: MLXArray.zeros([0, 2], dtype: .int32))
        let goodConfig = LatentReasoningConfig(enabled: true, maxSteps: 4, haltThreshold: 0.99, decodeSteps: false)
        #expect(throws: BasaltError.self) {
            _ = try StepJEPARolloutEngine.executeRolloutIfEnabled(input: emptyInput, options: options, context: context, config: goodConfig)
        }

        options.latentReasoning = goodConfig
        let trace = try #require(StepJEPARolloutEngine.rolloutTraceIfEnabled(input: input, options: options, context: context))
        #expect(trace.stepsExecuted == 1)
        #expect(trace.haltedEarly)

        try Data("corrupt-safetensors".utf8).write(to: tmpDir.appending(component: StepJEPAConfig.weightsFileName))
        #expect(throws: BasaltError.self) {
            _ = try StepJEPARolloutEngine.executeRolloutIfEnabled(input: input, options: options, context: context, config: goodConfig)
        }
    }

    @Test("StepJEPAForward.resolveHeadDim does not use partial-RoPE dims as headDim and handles partial-RoPE layers")
    func stepJEPAForwardPartialRoPEHeadDim() throws {
        let attn = PartialRoPEAttention(hiddenSize: 64, headDim: 32, ropeDims: 16)
        #expect(StepJEPAForward.resolveHeadDim(attn: attn, qNorm: nil, kNorm: nil, qOutDim: 128, kOutDim: 64, kvHeadsHint: 2) == 32)
        #expect(StepJEPAForward.resolveHeadDim(attn: attn, qNorm: nil, kNorm: nil, qOutDim: 128, kOutDim: 64, kvHeadsHint: nil) == 32)
        let qNorm = RMSNorm(dimensions: 48)
        #expect(StepJEPAForward.resolveHeadDim(attn: attn, qNorm: qNorm, kNorm: nil, qOutDim: 128, kOutDim: 64, kvHeadsHint: 2) == 48)

        let backbone = PartialRoPEBackbone(vocabSize: 64, hiddenSize: 64, headDim: 32, ropeDims: 16)
        let comps = StepJEPAComponents(hiddenDim: 64)
        eval(backbone, comps)
        let segments = [
            StepJEPASegmentInput(role: .encode, tokenIds: [3, 4], parentSegment: nil),
            StepJEPASegmentInput(role: .answer, tokenIds: [5, 6], parentSegment: 0),
        ]
        let (hidden, ranges) = try StepJEPAForward.encodeMaskedSegments(model: backbone, components: comps, inputs: segments)
        eval(hidden)
        #expect(hidden.shape == [1, 4, 64])
        #expect(ranges == [0 ..< 2, 2 ..< 4])
    }

    @Test("StepJEPATrainer validates backbone upfront and returns NaN losses when encodeMaskedSegments fails")
    func stepJEPATrainerFailsClosedOnInvalidBackbone() throws {
        let invalid = EmptyBackboneModule()
        let tokenizer = AuditFix2Tokenizer()
        let dataset = StepJEPADataset(samples: [StepJEPASample(context: "a", steps: ["b"], answer: "c")])
        let req = try StepJEPATrainRequest(datasetPath: "inline.jsonl", iterations: 1).validated()
        let tmpDir = FileManager.default.temporaryDirectory.appending(component: "basalt-sj-train-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        #expect(throws: BasaltError.self) {
            _ = try MLXInferenceEngine.trainStepJEPAModel(req, dataset: dataset, directory: tmpDir, model: invalid, tokenizer: tokenizer)
        }

        let comps = StepJEPAComponents(hiddenDim: 16)
        eval(comps)
        let joint = StepJEPAJointModule(backbone: invalid, components: comps)
        let ema = StepJEPAEMAState(components: comps, decay: 0.99)
        let built = StepJEPATrainSupport.buildSegments(sample: dataset.samples[0], tokenizer: tokenizer, maxSteps: 2, maxSeqLen: 16)
        let losses = StepJEPATrainSupport.computeLosses(mod: joint, built: built, request: req, ema: ema, seed: 7)
        eval(losses)
        #expect(losses[0].item(Float.self).isNaN)
    }
}

@Suite("Audit Fix Wave 2: SpectralInit, Observatory, and AppModel", .serialized)
struct AuditFix2XrayAndAppTests {
    @Test("SpectralInitMath.evaSpectrum guards zero rank and empty covariance or sample matrices")
    func evaSpectrumEmptyAndZeroRankGuards() {
        let emptyCov = SpectralInitMath.evaSpectrum(
            stats: .covariance(MLXArray.zeros([0, 0], dtype: .float32), tokenCount: 0),
            maxRank: 4
        )
        #expect(emptyCov.rightVectors.shape == [0, 0])
        #expect(emptyCov.explainedVariances.isEmpty)

        let zeroRankCov = SpectralInitMath.evaSpectrum(
            stats: .covariance(MLXArray.eye(4, dtype: .float32), tokenCount: 4),
            maxRank: 0
        )
        #expect(zeroRankCov.rightVectors.shape == [4, 0])
        #expect(zeroRankCov.explainedVariances.isEmpty)

        let emptySamples = SpectralInitMath.evaSpectrum(
            stats: .samples(MLXArray.zeros([0, 4], dtype: .float32), tokenCount: 0),
            maxRank: 4
        )
        #expect(emptySamples.rightVectors.shape == [4, 0])
        #expect(emptySamples.explainedVariances.isEmpty)

        let negRankSamples = SpectralInitMath.evaSpectrum(
            stats: .samples(MLXArray.eye(4, dtype: .float32), tokenCount: 4),
            maxRank: -2
        )
        #expect(negRankSamples.rightVectors.shape == [4, 0])
        #expect(negRankSamples.explainedVariances.isEmpty)
    }

    @Test("Trajectory3DRequest.validated and WeightObservatoryEngine reject invalid checkpoints, labels, and kNeighbors")
    func observatoryTrajectory3DValidation() async throws {
        let invalidRequests: [Trajectory3DRequest] = [
            Trajectory3DRequest(checkpoints: [], method: .mphate, kNeighbors: 2),
            Trajectory3DRequest(checkpoints: [[]], method: .mphate, kNeighbors: 2),
            Trajectory3DRequest(checkpoints: [[1.0, 2.0, 3.0], [1.0, 2.0]], method: .mphate, kNeighbors: 1),
            Trajectory3DRequest(checkpoints: [[1.0, .nan], [2.0, 3.0]], method: .pca3d, kNeighbors: 1),
            Trajectory3DRequest(checkpoints: [[1.0, .infinity], [2.0, 3.0]], method: .pca3d, kNeighbors: 1),
            Trajectory3DRequest(checkpoints: [[1.0, 2.0], [3.0, 4.0]], method: .mphate, kNeighbors: 1, epochLabels: [0]),
            Trajectory3DRequest(checkpoints: [[1.0, 2.0], [3.0, 4.0]], method: .mphate, kNeighbors: 0),
        ]
        for req in invalidRequests {
            #expect(throws: BasaltError.self) {
                _ = try req.validated()
            }
        }

        let engine = try await TinyModel.engine(.qwen3Small)
        for req in invalidRequests {
            await #expect(throws: BasaltError.self) {
                _ = try await engine.runTrajectory3D(req)
            }
        }

        let valid = Trajectory3DRequest(
            checkpoints: [[1.0, 0.0, 0.5], [0.5, 1.0, 0.5], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]],
            method: .mphate,
            kNeighbors: 2,
            epochLabels: [10, 20, 30, 40]
        )
        let response = try await engine.runTrajectory3D(valid)
        #expect(response.points.count == 4)
        #expect(response.points.map(\.label) == ["E10", "E20", "E30", "E40"])
        #expect(response.points.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite })
    }

    @MainActor
    @Test("AppModel.askTalkViewModel syncs model changes and promoteAskTalkOverlay preserves screenCapture attachment")
    func appModelProSyncAndScreenCapturePromotion() async throws {
        let appModel = try AppModel(
            launch: HelperLaunch(executable: URL(fileURLWithPath: "/usr/bin/false"), arguments: []),
            model: "org/model-one",
            storeURL: nil,
            drafts: DraftStore(load: { _ in "" }, save: { _, _ in })
        )
        let initialVM = appModel.askTalkViewModel
        #expect(initialVM.modelID == "org/model-one")
        #expect(initialVM.placeholderContext.activeModel == "org/model-one")

        appModel.configuredModel = "org/model-two"
        let syncedVM = appModel.askTalkViewModel
        #expect(syncedVM === initialVM)
        #expect(syncedVM.modelID == "org/model-two")
        #expect(syncedVM.placeholderContext.activeModel == "org/model-two")

        syncedVM.draft = "Inspect {{model}}"
        syncedVM.reply = "Looks clean"
        syncedVM.screenCaptureBytes = Data([0x89, 0x50, 0x4E, 0x47])
        await appModel.promoteAskTalkOverlay()

        let promotedID = try #require(appModel.selection)
        let store = try #require(appModel.chats[promotedID])
        #expect(store.state.conversation.model == "org/model-two")
        #expect(store.state.conversation.messages.count == 2)
        let expectedAttachment = AttachmentPart(
            name: "screen-capture.png",
            kind: "image/png",
            perceived: "Screen capture PNG (4 bytes) attached."
        )
        #expect(store.state.conversation.messages[0].parts == [.text("Inspect org/model-two"), .attachment(expectedAttachment)])
        #expect(store.state.conversation.messages[1].parts == [.text("Looks clean")])
    }
}
