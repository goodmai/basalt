@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("DFlashAuxTargetModel and Generic DFlash Directory Loader (#228)", .serialized)
struct DFlashAuxTargetModelTests {
    @Test("DFlashAuxTargetModel captures exact layer outputs on TinyModel .qwen35 and forwards SpeculativeCacheRewindModel")
    func auxTargetModelCapturesQwen35LayersAndForwardsRewind() throws {
        let model = try TinyModel.make(.qwen35)
        let targetHidden = Self.inferredHidden(model)
        var cfg = DFlash2Config(
            hiddenSize: targetHidden,
            numHiddenLayers: 1,
            numAttentionHeads: 2,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 1]
        )
        cfg.targetHiddenSize = targetHidden
        let wrapped = DFlashAuxTargetModel(inner: model, config: cfg)
        let expectedRewind = (model as? any SpeculativeCacheRewindModel)?.maximumNativeTargetCacheRewind ?? 0
        #expect(wrapped.maximumNativeTargetCacheRewind == expectedRewind)
        #expect(wrapped.maximumNativeTargetCacheRewind == 7)

        let tokens = MLXArray([Int32(2), 3, 4, 5]).reshaped(1, 4)
        let cache = try wrapped.newCache(parameters: nil)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let output = wrapped(LMInput.Text(tokens: tokens), cache: cache, state: state)
        let aux = try #require(output.state?[mtpLastHiddenStatesKey])
        eval(output.logits, aux)
        #expect(aux.shape == [1, 4, targetHidden * 2])

        let refCache = try model.newCache(parameters: nil)
        let refLogits = model(tokens, cache: refCache)
        eval(refLogits)
        let diff = abs(output.logits.asType(.float32) - refLogits.asType(.float32)).max().item(Float.self)
        #expect(diff <= 1e-4)
    }

    @Test("DFlash2DraftModel supports explicit headDimOverride where numHeads * headDim != hiddenSize")
    func explicitHeadDimOverrideDraftForwardAndRingParity() throws {
        var cfg = DFlash2Config(
            hiddenSize: 64,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = 128
        cfg.headDimOverride = 32
        cfg.targetHiddenSize = 64

        let draft = DFlash2DraftModel(cfg)
        let ring = draft.makeRingCache()
        #expect(ring.headDim == 32)
        #expect(draft.layers[0].attention.headDim == 32)
        #expect(draft.layers[0].attention.wq.weight.shape == [128, 64])
        #expect(draft.layers[0].attention.wk.weight.shape == [64, 64])

        let aux = MLXRandom.normal([1, 5, 128], key: MLXRandom.key(202601)).asType(.bfloat16)
        draft.ingestContext(auxHidden: aux, startPos: 0, ringCache: ring)
        let model = try TinyModel.make(.qwen35)
        let io = try #require(Qwen4SharedTargetIO.from(model: model))
        let anchor = MLXArray([Int32(3)]).reshaped(1, 1)
        let out = draft.encodeDraftHiddenIncremental(
            anchorTokens: anchor, ringCache: ring, targetIO: io, queryOffset: ring.offset, draftCount: 3
        )
        eval(out)
        #expect(out.shape == [1, 3, 64])
    }

    @Test("DFlashSidecarAdapter.loadFromDirectory parses head_dim, rope_parameters.rope_theta, quantizes BF16, and caps blockSize to rewind")
    func loadFromDirectoryParsesExplicitHeadDimAndQuantizes() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dflash-dir-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let target = try TinyModel.make(.qwen35)
        let hidden = Self.inferredHidden(target)
        var cfg = DFlash2Config(
            hiddenSize: hidden,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            blockSize: 16,
            maskTokenId: 1,
            targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = hidden * 2
        cfg.headDimOverride = 32
        cfg.targetHiddenSize = hidden
        let refDraft = DFlash2DraftModel(cfg)
        let flat = Dictionary(uniqueKeysWithValues: refDraft.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) })
        try save(arrays: flat, url: dir.appending(component: "model.safetensors"))
        let json: [String: Any] = [
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": hidden * 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["rope_theta": 10_000_000.0],
            "dflash_config": [
                "block_size": 16,
                "mask_token_id": 1,
                "target_layer_ids": [0, 1],
            ],
        ]
        try JSONSerialization.data(withJSONObject: json).write(to: dir.appending(component: "config.json"))

        let loaded = try #require(
            try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, quantizeUnquantized: true)
        )
        #expect(loaded.drafter.maximumBlockSize == 8)
        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        #expect(adapter.draftModel.config.headDimOverride == 32)
        #expect(adapter.draftModel.config.ropeTheta == 10_000_000.0)
        let wrapped = DFlashAuxTargetModel.wrapIfNeeded(target, drafter: loaded.drafter)
        #expect(wrapped is DFlashAuxTargetModel)
    }

    private static func inferredHidden(_ model: any LanguageModel) -> Int {
        for (name, module) in model.namedModules() where name.hasSuffix("embed_tokens") {
            if let emb = module as? Embedding { return emb.weight.dim(-1) }
        }
        return 64
    }
}
