import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("AliceAI-Foundation-80B-A3B (alice_ai) P4: rewindable KDA cache and MTP speculative decode parity (#982)", .serialized)
struct AliceAIMTPTests {
    static let promptTokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21]

    static func makeTinyTargetAndDrafter() throws -> (AliceAIModel, AliceAIMTPDraftModel) {
        let target = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let drafter = withRandomState(MLXRandom.RandomState(seed: 9824)) {
            AliceAIMTPDraftModel(target.configuration)
        }
        eval(target.parameters(), drafter.parameters())
        return (target, drafter)
    }

    static func greedyPlain(_ model: AliceAIModel, prompt: [Int32], steps: Int) throws -> [Int] {
        let caches = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: caches)
        var out: [Int] = []
        for _ in 0 ..< steps {
            let next = argMax(logits[0, -1, 0...], axis: -1)
            eval(next)
            let token = Int(next.item(Int32.self))
            out.append(token)
            logits = model(MLXArray([Int32(token)])[.newAxis], cache: caches)
        }
        return out
    }

    @Test("AliceAIKDACache rewinds conv and KDA recurrent state bitwise after a rejected speculative block")
    func kdaCacheRewindParity() throws {
        let (model, _) = try Self.makeTinyTargetAndDrafter()
        let prefix = Array(Self.promptTokens.prefix(5))
        let accepted = Array(Self.promptTokens[5 ..< 7])
        let extra: [Int32] = [101, 102, 103]
        let probe: [Int32] = [200]

        let refCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prefix)[.newAxis], cache: refCache)
        _ = model(MLXArray(accepted)[.newAxis], cache: refCache)
        let refLogits = model(MLXArray(probe)[.newAxis], cache: refCache).asType(.float32)

        let specCache = try model.newCache(parameters: nil)
        _ = model(MLXArray(prefix)[.newAxis], cache: specCache)
        _ = model(MLXArray(accepted + extra)[.newAxis], cache: specCache)
        for layer in specCache {
            #expect(layer.trim(extra.count) == extra.count)
        }
        let specLogits = model(MLXArray(probe)[.newAxis], cache: specCache).asType(.float32)

        eval(refLogits, specLogits)
        #expect(refLogits.asArray(Float.self) == specLogits.asArray(Float.self))
        for idx in 0 ..< 3 {
            let refLayer = try #require(refCache[idx] as? AliceAIKDACache)
            let specLayer = try #require(specCache[idx] as? AliceAIKDACache)
            #expect(refLayer.offset == specLayer.offset)
            for slot in 0 ..< 4 {
                let r = try #require(refLayer[slot]).asType(.float32)
                let s = try #require(specLayer[slot]).asType(.float32)
                eval(r, s)
                #expect(r.asArray(Float.self) == s.asArray(Float.self))
            }
        }
    }

    @Test("MTPSidecar loads AliceAI in-shard bare HF and Q4 quantized MTP weights strictly")
    func sidecarLoadsBareHFAndQuantizedMTP() throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        let hfDir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-mtp-hf-\(UUID().uuidString)")
        let q4Dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-mtp-q4-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: hfDir)
            try? FileManager.default.removeItem(at: q4Dir)
        }
        try FileManager.default.createDirectory(at: hfDir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.aliceAI.config.utf8).write(to: hfDir.appendingPathComponent("config.json"))

        var combined: [String: MLXArray] = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        for (key, value) in drafter.parameters().flattened() {
            if key.hasSuffix(".mlp.experts.gate_up_proj.weight") || key.hasSuffix(".mlp.experts.down_proj.weight") {
                combined[String(key.dropLast(".weight".count))] = value
            } else {
                combined[key] = value
            }
        }
        try save(arrays: combined, url: hfDir.appendingPathComponent("model.safetensors"))

        let loadedHF = try #require(try MTPSidecar.load(directory: hfDir, target: target))
        #expect(loadedHF is GreedyDraftingMTPDrafter)

        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: hfDir, output: q4Dir)
        let loadedQ4 = try #require(try MTPSidecar.load(directory: q4Dir, target: target))
        #expect(loadedQ4 is GreedyDraftingMTPDrafter)
        #expect(ModelCapabilities.of(modelType: "alice_ai")?.allows(.mtp) == true)
    }

    @Test("MTPSpeculativeTokenIterator produces exact greedy token parity with plain AliceAIModel decode",
          arguments: [2, 4])
    func speculativeDecodeMatchesPlainGreedy(blockSize: Int) throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        let expected = try Self.greedyPlain(target, prompt: Self.promptTokens, steps: 16)
        let params = GenerateParameters(maxTokens: 16, temperature: 0)
        let input = LMInput(tokens: MLXArray(Self.promptTokens))
        var iterator = try MTPSpeculativeTokenIterator(
            input: input,
            mainModel: target,
            drafter: GreedyDraftingMTPDrafter(drafter),
            parameters: params,
            blockSize: blockSize
        )
        var actual: [Int] = []
        while let token = iterator.next() {
            actual.append(token)
        }
        #expect(actual == expected)
    }

    @Test("AliceAI engine reuses prompt cache and MTP prefix across turns and supports draft-expert pruning (#982)")
    func engineTwoTurnPromptCacheReuseWithMTPAndPruning() async throws {
        let (target, drafter) = try Self.makeTinyTargetAndDrafter()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("alice-mtp-prune-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.aliceAI.config.utf8).write(to: dir.appendingPathComponent("config.json"))
        var mtpWeights: [String: MLXArray] = [:]
        for (key, value) in drafter.parameters().flattened() {
            if key.hasSuffix(".mlp.experts.gate_up_proj.weight") || key.hasSuffix(".mlp.experts.down_proj.weight") {
                mtpWeights[String(key.dropLast(".weight".count))] = value
            } else {
                mtpWeights[key] = value
            }
        }
        try save(arrays: mtpWeights, url: dir.appendingPathComponent("mtp.safetensors"))
        let pruned = try #require(try MTPSidecar.load(directory: dir, target: target, draftExperts: 1) as? GreedyDraftingMTPDrafter)
        let inner = try #require(pruned.inner as? AliceAIMTPDraftModel)
        #expect(inner.mtp.layers[0].mlp.gate.topK == 1)

        let aliceConfig = target.configuration
        func makeEngine() async throws -> MLXInferenceEngine {
            let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 30, mtp: true))
            let container = try TinyModel.container(.aliceAI)
            await engine.attach(container, profile: AliceAIProfile())
            await engine.useMTPDrafter(in: container) { _ in
                withRandomState(MLXRandom.RandomState(seed: 9824)) {
                    GreedyDraftingMTPDrafter(AliceAIMTPDraftModel(aliceConfig))
                }
            }
            return engine
        }
        let warm = try await makeEngine()
        let first = try await warm.generate(request: greedy(Conversation.firstTurn, key: "alice-mtp", maxTokens: 16))
        let reused = try await warm.generate(request: greedy(Conversation.afterToolCall, key: "alice-mtp", maxTokens: 16))
        let cold = try await makeEngine().generate(request: greedy(Conversation.afterToolCall, key: nil, maxTokens: 16))
        #expect(first.cachedPromptTokens == 0)
        #expect(reused.cachedPromptTokens > 0)
        #expect((reused.draftTokens ?? 0) > 0)
        #expect(reused.generatedText == cold.generatedText)
        #expect(reused.acceptedDraftTokens == cold.acceptedDraftTokens)
    }
}
