@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("DFlash PR #1491 review regressions", .serialized)
struct DFlashReviewRegressionTests {
    @Test("DFlashSidecarAdapter preserves fp16RowLog across A -> B -> A lineage restore")
    func sidecarLineageRestoreMatchesFreshReplay() throws {
        let target = try TinyModel.make(.qwen35)
        let hidden = Self.inferredHidden(target)
        var cfg = DFlash2Config(
            hiddenSize: hidden,
            numHiddenLayers: 1,
            numAttentionHeads: 2,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 1
        cfg.intermediateSize = hidden * 2
        cfg.targetHiddenSize = hidden
        let draft = DFlash2DraftModel(cfg)
        let adapter = DFlashSidecarAdapter(draftModel: draft, targetHiddenSize: hidden)
        let tokensA = [2, 3, 4, 5, 6]
        let tokensB = [7, 8, 9, 10]
        let auxA = MLXRandom.normal([1, tokensA.count, hidden * 2], key: MLXRandom.key(11)).asType(.bfloat16)
        let auxB = MLXRandom.normal([1, tokensB.count, hidden * 2], key: MLXRandom.key(22)).asType(.bfloat16)
        let anchor = MLXArray([Int32(6)]).reshaped(1)
        let lastH = auxA[0..., (-1)..., 0...]
        let draftIn = MTPDraftInput(lastToken: anchor, lastHidden: lastH, sharedKV: [:], queryOffset: tokensA.count, blockSize: 4)
        let sampler = ArgMaxSampler()

        var freshState = adapter.makeState(parameters: nil)
        adapter.prepareDrafterState(
            target: target,
            input: MTPPrefillInput(promptTokens: MLXArray(tokensA.map(Int32.init)).reshaped(1, -1), targetHidden: auxA, firstBonus: nil),
            state: &freshState,
            sampler: sampler
        )
        let freshRing = try #require(freshState.cache.first as? DFlashRingKVCache)
        let freshDraft = adapter.draftBlock(target: target, input: draftIn, state: &freshState, sampler: sampler)
        eval(freshRing.keysRing[0], freshRing.valuesRing[0], freshDraft)

        let stash = DFlash2LineageStash(stashMax: 4)
        var state = adapter.makeState(parameters: nil)
        stash.noteTokens(tokensA, startPos: 0)
        adapter.prepareDrafterState(
            target: target,
            input: MTPPrefillInput(promptTokens: MLXArray(tokensA.map(Int32.init)).reshaped(1, -1), targetHidden: auxA, firstBonus: nil),
            state: &state,
            sampler: sampler
        )
        stash.noteContextUpdated(throughPos: tokensA.count)

        _ = adapter.beginRequest(tokenIDs: tokensB, resume: 0, state: &state, stash: stash)
        adapter.prepareDrafterState(
            target: target,
            input: MTPPrefillInput(promptTokens: MLXArray(tokensB.map(Int32.init)).reshaped(1, -1), targetHidden: auxB, firstBonus: nil),
            state: &state,
            sampler: sampler
        )
        stash.noteContextUpdated(throughPos: tokensB.count)

        let outcome = try #require(adapter.beginRequest(tokenIDs: tokensA, resume: tokensA.count, state: &state, stash: stash))
        try #require(outcome.restoredFromStash)
        #expect(outcome.rebuiltRows == tokensA.count)
        let restoredRing = try #require(state.cache.first as? DFlashRingKVCache)
        let restoredDraft = adapter.draftBlock(target: target, input: draftIn, state: &state, sampler: sampler)
        let freshK = freshRing.state[0]
        let freshV = freshRing.state[freshRing.layerCount]
        let restoredK = restoredRing.state[0]
        let restoredV = restoredRing.state[restoredRing.layerCount]
        eval(freshK, freshV, restoredK, restoredV, restoredDraft)
        let kDiff = abs(
            restoredK[..<tokensA.count, 0..., 0...].asType(.float32)
                - freshK[..<tokensA.count, 0..., 0...].asType(.float32)
        ).max().item(Float.self)
        let vDiff = abs(
            restoredV[..<tokensA.count, 0..., 0...].asType(.float32)
                - freshV[..<tokensA.count, 0..., 0...].asType(.float32)
        ).max().item(Float.self)
        #expect(kDiff <= 2e-2)
        #expect(vDiff <= 2e-2)
        #expect(restoredDraft.asArray(Int.self) == freshDraft.asArray(Int.self))
    }

    @Test("DFlashAuxTargetModel omits aux hidden state when a requested target layer is missing")
    func auxTargetOmitsHiddenOnMissingLayer() throws {
        let model = try TinyModel.make(.qwen35)
        var cfg = DFlash2Config(
            hiddenSize: Self.inferredHidden(model),
            numHiddenLayers: 1,
            numAttentionHeads: 2,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 99]
        )
        cfg.targetHiddenSize = Self.inferredHidden(model)
        let wrapped = DFlashAuxTargetModel(inner: model, config: cfg)
        let cache = try wrapped.newCache(parameters: nil)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let output = wrapped(LMInput.Text(tokens: MLXArray([Int32(2), 3, 4]).reshaped(1, 3)), cache: cache, state: state)
        #expect(output.state?[mtpLastHiddenStatesKey] == nil)
    }

    @Test("resolveCachedHFRepo prefers complete refs/main snapshot and skips partial snapshots")
    func resolveCachedHFRepoRequiresCompleteSnapshot() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "dflash-hf-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelRoot = root.appending(path: "models--acme--draft")
        let goodSnap = modelRoot.appending(path: "snapshots/aaa111")
        let newerConfigOnly = modelRoot.appending(path: "snapshots/bbb222")
        let partialIndexed = modelRoot.appending(path: "snapshots/ccc333")
        for dir in [goodSnap, newerConfigOnly, partialIndexed, modelRoot.appending(path: "refs")] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try Data("{}".utf8).write(to: goodSnap.appending(component: "config.json"))
        try Data([0]).write(to: goodSnap.appending(component: "model.safetensors"))
        try Data("{}".utf8).write(to: newerConfigOnly.appending(component: "config.json"))
        try Data("{}".utf8).write(to: partialIndexed.appending(component: "config.json"))
        let indexJSON = #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
        try Data(indexJSON.utf8).write(to: partialIndexed.appending(component: "model.safetensors.index.json"))
        try Data([0]).write(to: partialIndexed.appending(component: "model-00001-of-00002.safetensors"))

        try Data("aaa111\n".utf8).write(to: modelRoot.appending(path: "refs/main"))
        let chosenMain = DFlash2PackLoader.resolveCachedHFRepo("acme/draft", cacheRoot: root)
        #expect(chosenMain?.lastPathComponent == "aaa111")

        try Data("ccc333\n".utf8).write(to: modelRoot.appending(path: "refs/main"))
        let fallback = DFlash2PackLoader.resolveCachedHFRepo("acme/draft", cacheRoot: root)
        #expect(fallback?.lastPathComponent == "aaa111")

        try FileManager.default.removeItem(at: goodSnap)
        #expect(DFlash2PackLoader.resolveCachedHFRepo("acme/draft", cacheRoot: root) == nil)
    }

    @Test("loadFromDirectory honors SmallM opt-out and opt-in flags")
    func loadFromDirectoryHonorsSmallMFlag() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dflash-sm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let target = try TinyModel.make(.qwen35)
        let hidden = Self.inferredHidden(target)
        var cfg = DFlash2Config(
            hiddenSize: max(64, hidden),
            numHiddenLayers: 1,
            numAttentionHeads: 2,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 1
        cfg.intermediateSize = max(128, hidden * 2)
        cfg.targetHiddenSize = hidden
        let refDraft = DFlash2DraftModel(cfg)
        let flat = Dictionary(uniqueKeysWithValues: refDraft.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) })
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        let json: [String: Any] = [
            "hidden_size": cfg.hiddenSize,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": cfg.intermediateSize,
            "dflash_config": ["block_size": 4, "mask_token_id": 1, "target_layer_ids": [0, 1]],
        ]
        try JSONSerialization.data(withJSONObject: json).write(to: dir.appending(component: "config.json"))

        let optOut = try #require(try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: false))
        let optOutAdapter = try #require(DFlashAuxTargetModel.extractAdapter(from: optOut.drafter))
        #expect(!optOutAdapter.draftModel.leafModules().flattened().contains { $0.1 is SmallMQuantizedLinear })

        let optIn = try #require(try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: true))
        let optInAdapter = try #require(DFlashAuxTargetModel.extractAdapter(from: optIn.drafter))
        #expect(optInAdapter.draftModel.leafModules().flattened().contains { $0.1 is SmallMQuantizedLinear })
    }

    @Test("SmallMQuantizedEmbedding.asLinear matches stock logits and greedy IDs", arguments: [5, 8, 16])
    func smallMEmbeddingAsLinearParity(rows: Int) {
        let raw = QuantizedEmbedding(embeddingCount: 256, dimensions: 128, groupSize: 64, bits: 4)
        let base = QuantizedEmbedding(
            weight: raw.weight,
            scales: raw.scales.asType(.bfloat16),
            biases: raw.biases?.asType(.bfloat16),
            groupSize: raw.groupSize,
            bits: raw.bits,
            mode: raw.mode
        )
        let wrapped = SmallMQuantizedEmbedding(replacing: base)
        let x = MLXRandom.normal([1, rows, 128], key: MLXRandom.key(UInt64(rows))).asType(.bfloat16)
        let ref = base.asLinear(x)
        let act = wrapped.asLinear(x)
        eval(ref, act)
        let maxDiff = abs(act.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(maxDiff <= 0.1)
        #expect(argMax(act, axis: -1).asArray(Int.self) == argMax(ref, axis: -1).asArray(Int.self))
    }

    private static func inferredHidden(_ model: any LanguageModel) -> Int {
        for (name, module) in model.namedModules() where name.hasSuffix("embed_tokens") {
            if let emb = module as? Embedding { return emb.weight.dim(-1) }
        }
        return 64
    }
}
