import ArgumentParser
import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltInference

@Suite("Default speculative policy, DFlash/Uzu speculators, and anti-miss optimizations (#228)", .serialized)
struct SpeculativeEverywhereAndMissFixesTests {
    @Test("ServeCommand and ChatCommand default to --speculative auto while bare EngineConfiguration stays off")
    func serveAndChatDefaultPolicyAndYields() throws {
        #expect(EngineConfiguration.standard.speculativePolicy == .off)
        #expect(EngineConfiguration.served.speculativePolicy == .auto)

        let serveDefaults = try ServeCommand.parse([])
        #expect(serveDefaults.speculative.speculative == .auto)
        var serveCfg = EngineConfiguration.standard
        serveDefaults.speculative.configure(&serveCfg, dflash: serveDefaults.experimental.dflash)
        #expect(serveCfg.speculativePolicy == .auto)
        #expect(serveCfg.allowsAutoMTP)
        #expect(serveCfg.effectiveSpeculativeRecycling)

        let dflashCmd = try ServeCommand.parse(["--experimental-dflash"])
        var dflashCfg = EngineConfiguration.standard
        dflashCmd.speculative.configure(&dflashCfg, dflash: dflashCmd.experimental.dflash)
        #expect(dflashCfg.dflash && dflashCfg.mtp)

        let chatDefaults = try ChatCommand.parse([])
        #expect(chatDefaults.speculative.speculative == .auto)
        let chatNoSpec = try ChatCommand.parse(["--no-speculative"])
        var chatNoSpecCfg = EngineConfiguration.standard
        chatNoSpec.speculative.configure(&chatNoSpecCfg)
        #expect(chatNoSpecCfg.speculativePolicy == .off && !chatNoSpecCfg.allowsAutoSpeculative)

        #expect(throws: Never.self) { _ = try ServeCommand.parse(["--experimental-kv-shared-row"]) }
        #expect(throws: Never.self) { _ = try ServeCommand.parse(["--experimental-paged-kv"]) }
        #expect(throws: Never.self) { _ = try ServeCommand.parse(["--experimental-ring-attention", "2"]) }
        for bad in [["--no-speculative", "--mtp"], ["--no-mtp", "--mtp"], ["--no-speculative-lookup", "--speculative-lookup"], ["--speculative", "off", "--mtp"]] {
            #expect(throws: (any Error).self) { _ = try ServeCommand.parse(bad) }
        }
    }

    @Test("GenerationPlan prefers MTP/DFlash over lookup in auto mode and falls back to lookup when plain")
    func generationPlanAutoPriorityAndFallbacks() {
        let caps = ModelCapabilities.of(modelType: "qwen3_5")!
        let settings = GenerationPlan.Settings(autoSpeculative: true, capabilities: caps)

        let withDrafter = GenerationPlan.make(
            GenerationRequest(prompt: "hi"), settings,
            GenerationPlan.Facts(promptTokens: 32, hasMTPDrafter: true))
        #expect(withDrafter.drafts && !withDrafter.speculativeLookup)

        let withoutDrafter = GenerationPlan.make(
            GenerationRequest(prompt: "hi"), settings,
            GenerationPlan.Facts(promptTokens: 32, hasMTPDrafter: false))
        #expect(!withoutDrafter.drafts && withoutDrafter.speculativeLookup)

        let optedOut = GenerationPlan.make(
            GenerationRequest(prompt: "hi").withSpeculativeLookup(false), settings,
            GenerationPlan.Facts(promptTokens: 32, hasMTPDrafter: false))
        #expect(!optedOut.drafts && !optedOut.speculativeLookup)

        let latent = GenerationPlan.make(
            GenerationRequest(prompt: "hi"), settings,
            GenerationPlan.Facts(promptTokens: 32, hasMTPDrafter: true, latentReasoning: true))
        #expect(!latent.drafts && !latent.speculativeLookup)
    }

    @Test("Qwen4 and Inkling2 load dflash_draft/ and Uzu speculator/ sidecars with greedy parity (#228)")
    func qwen4AndInkling2DFlashAndUzuSpeculatorParity() async throws {
        try await verifyDFlashSidecarParity(family: .qwen4, subdir: "dflash_draft", includeConfidenceHead: false)
        try await verifyDFlashSidecarParity(family: .qwen4, subdir: "speculator", includeConfidenceHead: true)
        try await verifyDFlashSidecarParity(family: .inkling2Loop, subdir: "speculator", includeConfidenceHead: true)
    }

    @Test("DraftBackoff circuit breaker jumps to longestPause after 3 consecutive zero hits at low EMA")
    func draftBackoffLowAcceptanceBreaker() {
        var backoff = DraftBackoff()
        for _ in 0 ..< 3 {
            backoff.record(acceptedDrafts: 0, drafted: 6)
        }
        #expect(backoff.consecutiveZeroRounds == 3)
        #expect(backoff.acceptanceEMA.value < 0.40)
        #expect(backoff.pause == DraftBackoff.longestPause)
        #expect(backoff.draftLimit == DraftBackoff.minDraftLimit)

        backoff.record(acceptedDrafts: 4, drafted: 6)
        #expect(backoff.consecutiveZeroRounds == 0)
        #expect(backoff.pause == 0)
    }

    @Test("ExpertStore defaults to S3-FIFO depth 2, skips already-resident prefetches, and cools down repeated misses")
    func expertStoreDefaultsAndAntiMissBrake() throws {
        let streaming = ExpertStreaming()
        #expect(streaming.evictionPolicy == .s3fifo)
        #expect(streaming.routingSteering.prefetchDepth == 1)
        #expect(try ExpertStreamingOptions.parse(["--experimental-expert-streaming"]).setting == streaming)

        let dir = FileManager.default.temporaryDirectory.appending(component: "expert-miss-brake-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appending(component: "experts.bin")
        try Data(repeating: 0, count: 4 * 64).write(to: url)
        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
        let layout = ExpertLayout(path: "model.layers.0.mlp.up_proj", numExperts: 4, weight: tensor)
        let store = try ExpertStore(files: [url], layouts: [layout], capacity: ByteCount(128))
        #expect(store.evictionPolicy == .s3fifo)

        _ = store.slots(module: 0, [0, 1])
        let prefetchesBefore = store.stats.prefetched
        store.startPrefetch(group: 0, predicted: [0, 1])
        #expect(store.stats.prefetched == prefetchesBefore)

        store.startPrefetch(group: 0, predicted: [2])
        store.observePrediction(on: store.groups[0], actual: [0, 1])
        store.startPrefetch(group: 0, predicted: [2])
        store.observePrediction(on: store.groups[0], actual: [0, 1])
        store.startPrefetch(group: 0, predicted: [2])
        store.observePrediction(on: store.groups[0], actual: [0, 1])
        #expect(store.groups[0].speculativeMissStreak == 3)
        #expect(store.groups[0].speculativeCooldown > 0)

        let beforeCooldown = store.stats.prefetched
        store.startPrefetch(group: 0, predicted: [3])
        #expect(store.stats.prefetched == beforeCooldown)
    }

    private func verifyDFlashSidecarParity(
        family: TinyModel.Family,
        subdir: String,
        includeConfidenceHead: Bool
    ) async throws {
        let target = try TinyModel.make(family)
        let dir = FileManager.default.temporaryDirectory.appending(component: "dflash-\(subdir)-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try saveDFlashFixture(for: target, subdir: subdir, includeConfidenceHead: includeConfidenceHead, in: dir)

        let autoEngine = MLXInferenceEngine(EngineConfiguration(speculativePolicy: .auto))
        let offEngine = MLXInferenceEngine(EngineConfiguration(speculativePolicy: .off))
        #expect(await autoEngine.mtpRequestedForTests == true)
        #expect(await offEngine.mtpRequestedForTests == false)

        let loaded = try #require(try MTPSidecar.loadWithSource(directory: dir, target: target))
        let prompt = [1, 7, 13, 29]
        let maxTokens = 8

        let cacheSolo = try target.newCache(parameters: nil)
        var logits = target(MLXArray(prompt.map(Int32.init))[.newAxis], cache: cacheSolo)[0, -1].asType(.float32)
        eval(logits)
        var soloTokens: [Int] = []
        for step in 0 ..< maxTokens {
            let next = Int(argMax(logits, axis: -1).item(Int32.self))
            soloTokens.append(next)
            if step == maxTokens - 1 { break }
            logits = target(MLXArray([Int32(next)])[.newAxis], cache: cacheSolo)[0, -1].asType(.float32)
            eval(logits)
        }

        let params = GenerateParameters(maxTokens: maxTokens, temperature: 0)
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            mainModel: target,
            drafter: loaded.drafter,
            parameters: params,
            blockSize: 4
        )
        var specTokens: [Int] = []
        while let tok = iterator.next() { specTokens.append(tok) }
        #expect(specTokens == soloTokens)
    }

    private func saveDFlashFixture(
        for target: any LanguageModel,
        subdir: String,
        includeConfidenceHead: Bool,
        in dir: URL
    ) throws {
        let subDir = dir.appending(component: subdir)
        try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
        let (hiddenSize, layerIds, numLayers): (Int, [Int], Int) = if let q4 = target as? Qwen4Model {
            (q4.configuration.hiddenSize, [0, 1], q4.configuration.numKeyValueHeads)
        } else if let ink = target as? Inkling2Model {
            (ink.config.hiddenSize, [1, 2], 2)
        } else {
            (64, [0], 2)
        }
        var dflashCfg = DFlash2Config(
            hiddenSize: hiddenSize, numHiddenLayers: 1, numAttentionHeads: max(2, numLayers),
            blockSize: 4, maskTokenId: 0, targetLayerIds: layerIds)
        dflashCfg.targetHiddenSize = hiddenSize
        let draft = DFlash2DraftModel(dflashCfg)
        var tensors: [String: MLXArray] = [:]
        for (key, value) in draft.parameters().flattened() {
            tensors["draft_model.\(key)"] = value
        }
        var json: [String: Any] = [
            "draft_config": [
                "model_dim": hiddenSize,
                "target_hidden_size": hiddenSize,
                "hidden_dim": dflashCfg.intermediateSize,
                "num_hidden_layers": 1,
                "num_attention_heads": dflashCfg.numAttentionHeads,
                "num_key_value_heads": dflashCfg.numKeyValueHeads,
                "block_size": 4,
                "mask_token_id": 0,
                "target_layer_ids": layerIds,
            ]
        ]
        if includeConfidenceHead {
            let confCfg = UzuConfidenceHeadConfig(modelDim: hiddenSize, vocabSize: 64)
            let confHead = UzuConfidenceHead.makeRandom(config: confCfg)
            tensors["confidence_head.entry.weight"] = confHead.entryWeights
            tensors["confidence_head.entry.bias"] = confHead.entryBiases
            tensors["confidence_head.readout.weight"] = confHead.readoutWeights
            tensors["confidence_head.readout.bias"] = confHead.readoutBias
            json["confidence_head_config"] = [
                "model_dim": confCfg.modelDim,
                "pool_hidden_dim": confCfg.poolHiddenDim,
                "edge_hidden_dim": confCfg.edgeHiddenDim,
                "candidates": confCfg.candidates,
                "children": confCfg.children,
                "vocab_size": confCfg.vocabSize,
                "logit_cap": confCfg.logitCap,
                "epsilon": confCfg.epsilon,
            ]
        }
        let cfgData = try JSONSerialization.data(withJSONObject: json)
        try cfgData.write(to: subDir.appending(component: "config.json"))
        try save(arrays: tensors, url: subDir.appending(component: "model.safetensors"))
    }
}

private extension MLXInferenceEngine {
    var mtpRequestedForTests: Bool { configuration.mtpRequested }
}
