import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("DFlash2 PV-MACaQ native loading and fail-closed validation (#1685)")
struct DFlashMACaQTests {
    static let quantizedPaths: [String] = [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.gate_proj",
        "layers.0.mlp.up_proj",
        "layers.0.mlp.down_proj",
    ]

    @Test("4-bit PV-MACaQ DFlash2 installs native MACaQQuantizedLinear, keeps dense modules intact, and matches reference at M=1 and M=8")
    func loads4BitPVMACaQPreservesDenseAndMatchesReferenceWithSmallM() throws {
        let target = try TinyModel.make(.qwen35)
        let dir = try Self.makeFixture(target: target, bits: 4, includeManifest: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let loaded = try #require(
            try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: true)
        )
        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        let draft = adapter.draftModel
        try Self.verifyInstalledDraft(draft, expectedBits: 4, expectedSmallM: true)
        let qProj = try #require(Self.module(at: "layers.0.self_attn.q_proj", in: draft) as? MACaQQuantizedLinear)
        Self.verifyReferenceParity(layer: qProj, rows: 1, seed: 11, tolerance: 0.15)
        Self.verifyReferenceParity(layer: qProj, rows: 8, seed: 18, tolerance: 0.15)
    }

    @Test("8-bit PV-MACaQ DFlash2 leaves SmallM disabled, keeps dense modules intact, and matches reference at M=1 and M=8")
    func loads8BitPVMACaQLeavesSmallMDisabledAndMatchesReference() throws {
        let target = try TinyModel.make(.qwen35)
        let dir = try Self.makeFixture(target: target, bits: 8, includeManifest: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let loaded = try #require(
            try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: true)
        )
        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        let draft = adapter.draftModel
        try Self.verifyInstalledDraft(draft, expectedBits: 8, expectedSmallM: false)
        let qProj = try #require(Self.module(at: "layers.0.self_attn.q_proj", in: draft) as? MACaQQuantizedLinear)
        Self.verifyReferenceParity(layer: qProj, rows: 1, seed: 21, tolerance: 0.05)
        Self.verifyReferenceParity(layer: qProj, rows: 8, seed: 28, tolerance: 0.05)
    }

    @Test("DFlash2 loader fails closed when .pre_scale weights appear without a macaq_quantization manifest")
    func rejectsPreScaleWeightsWithoutMACaQManifest() throws {
        let target = try TinyModel.make(.qwen35)
        let dir = try Self.makeFixture(target: target, bits: 4, includeManifest: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        let error = #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: true)
        }
        #expect(error?.errorDescription?.contains(".pre_scale") == true)
    }

    @Test("DFlash2 loader fails closed when macaq_quantization manifest and .pre_scale weights disagree")
    func rejectsManifestMismatchWithPreScaleWeights() throws {
        let target = try TinyModel.make(.qwen35)
        let missingTensorDir = try Self.makeFixture(
            target: target, bits: 4, includeManifest: true, omitPreScaleFor: "layers.0.self_attn.q_proj"
        )
        defer { try? FileManager.default.removeItem(at: missingTensorDir) }
        let missingTensorError = #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.loadFromDirectory(missingTensorDir, rootDir: missingTensorDir, target: target, useSmallM: true)
        }
        #expect(missingTensorError?.errorDescription?.contains("mismatch") == true)

        let missingEntryDir = try Self.makeFixture(
            target: target, bits: 4, includeManifest: true, omitManifestFor: "layers.0.mlp.down_proj"
        )
        defer { try? FileManager.default.removeItem(at: missingEntryDir) }
        let missingEntryError = #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.loadFromDirectory(missingEntryDir, rootDir: missingEntryDir, target: target, useSmallM: true)
        }
        #expect(missingEntryError?.errorDescription?.contains("mismatch") == true)
    }
}

extension DFlashMACaQTests {
    static func verifyInstalledDraft(
        _ draft: DFlash2DraftModel,
        expectedBits: Int,
        expectedSmallM: Bool
    ) throws {
        let leaves = Dictionary(uniqueKeysWithValues: draft.leafModules().flattened())
        for path in quantizedPaths {
            let mod = try #require(leaves[path])
            #expect(type(of: mod) == MACaQQuantizedLinear.self)
            let macaq = try #require(mod as? MACaQQuantizedLinear)
            #expect(macaq.bits == expectedBits)
            #expect(macaq.hadamardBlock == 64)
            #expect(macaq.useSmallMKernel == expectedSmallM)
        }
        #expect(!(draft.fc is any Quantized))
        let selector = try #require(draft.candidateSelector)
        #expect(selector.vocabSize == 128)
        #expect(selector.rank == 32)
        #expect(selector.topK == 8)
        for path in [
            "layers.0.attention_conv.kernel_projection",
            "layers.0.mlp_conv.kernel_projection",
            "candidate_selector.hidden_projection",
        ] {
            let dense = try #require(leaves[path])
            #expect(type(of: dense) == Linear.self)
        }
    }

    static func module(at path: String, in draft: DFlash2DraftModel) -> Module? {
        draft.leafModules().flattened().first(where: { $0.0 == path })?.1
    }

    static func verifyReferenceParity(
        layer: MACaQQuantizedLinear,
        rows: Int,
        seed: UInt64,
        tolerance: Float
    ) {
        let x = MLXRandom.normal([1, rows, 64], key: MLXRandom.key(seed)).asType(.bfloat16)
        let actual = layer(x).asType(.float32)
        let reference = matmul(x.asType(.float32), layer.unrotatedDenseWeight().transposed())
        eval(actual, reference)
        let maxDiff = abs(actual - reference).max().item(Float.self)
        #expect(maxDiff <= tolerance)
    }

    static func inferredHidden(_ model: any LanguageModel) -> Int {
        for (name, module) in model.namedModules() where name.hasSuffix("embed_tokens") {
            if let emb = module as? Embedding { return emb.weight.dim(-1) }
        }
        return 64
    }

    static func makeDraftConfig(target: any LanguageModel) -> DFlash2Config {
        var cfg = DFlash2Config(
            hiddenSize: 64,
            numHiddenLayers: 1,
            numAttentionHeads: 2,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = 64
        cfg.targetHiddenSize = inferredHidden(target)
        cfg.useDynamicConv = true
        cfg.convGroupSize = 16
        cfg.useCandidateSelector = true
        cfg.selectorRank = 32
        cfg.selectorTopK = 8
        cfg.selectorVocabSize = 128
        return cfg
    }
}

extension DFlashMACaQTests {
    static func makeFixture(
        target: any LanguageModel,
        bits: Int,
        includeManifest: Bool,
        omitPreScaleFor: String? = nil,
        omitManifestFor: String? = nil
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "dflash-macaq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let refDraft = DFlash2DraftModel(makeDraftConfig(target: target))
        var weights: [String: MLXArray] = [:]
        var modulesManifest: [String: [String: Any]] = [:]
        let quantizedSet = Set(quantizedPaths)
        for (key, value) in refDraft.parameters().flattened() {
            if key.hasSuffix(".weight") {
                let modulePath = String(key.dropLast(".weight".count))
                if quantizedSet.contains(modulePath) {
                    packPVMACaQ(
                        path: modulePath,
                        dense: value,
                        bits: bits,
                        includePreScale: modulePath != omitPreScaleFor,
                        into: &weights
                    )
                    if modulePath != omitManifestFor {
                        modulesManifest[modulePath] = [
                            "bits": bits,
                            "group_size": 64,
                            "mode": "affine",
                            "hadamard_block": 64,
                        ]
                    }
                    continue
                }
            }
            weights[key] = value.asType(.bfloat16)
        }
        try save(arrays: weights, url: dir.appending(component: "model.safetensors"))
        let configData = try JSONSerialization.data(
            withJSONObject: makeConfigJSON(includeManifest: includeManifest, modulesManifest: modulesManifest)
        )
        try configData.write(to: dir.appending(component: "config.json"))
        return dir
    }

    static func makeConfigJSON(includeManifest: Bool, modulesManifest: [String: [String: Any]]) -> [String: Any] {
        var json: [String: Any] = [
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "intermediate_size": 64,
            "draft_vocab_size": 128,
            "dflash_config": [
                "block_size": 4,
                "mask_token_id": 1,
                "target_layer_ids": [0, 1],
                "use_dynamic_conv": true,
                "conv_group_size": 16,
                "selector_rank": 32,
                "selector_top_k": 8,
            ],
        ]
        if includeManifest {
            json["macaq_quantization"] = [
                "version": 1,
                "alpha": 0.75,
                "modules": modulesManifest,
            ]
        }
        return json
    }

    static func packPVMACaQ(
        path: String,
        dense: MLXArray,
        bits: Int,
        includePreScale: Bool,
        into weights: inout [String: MLXArray]
    ) {
        let preScale = MLXArray.linspace(Float(0.75), Float(1.25), count: dense.dim(-1)).asType(.bfloat16)
        let scaled = dense.asType(.float32) / preScale.asType(.float32).expandedDimensions(axis: 0)
        let rotated = MACaQMath.rotateBlocks(scaled, blockSize: 64)
        let (wq, scales, biases) = MLX.quantized(rotated, groupSize: 64, bits: bits, mode: .affine)
        weights["\(path).weight"] = wq
        weights["\(path).scales"] = scales.asType(.bfloat16)
        if let biases {
            weights["\(path).biases"] = biases.asType(.bfloat16)
        }
        if includePreScale {
            weights["\(path).pre_scale"] = preScale
        }
    }
}

extension DFlashMACaQTests {
    @Test("DFlash2 loader rejects duplicate raw keys across shards and duplicate canonical keys after prefix stripping")
    func rejectsDuplicateCanonicalAndShardKeys() throws {
        let target = try TinyModel.make(.qwen35)
        let dir = try Self.makeFixture(target: target, bits: 4, includeManifest: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        try save(arrays: ["norm.weight": MLXArray.ones([64], dtype: .bfloat16)], url: dir.appending(component: "model-00002.safetensors"))
        let shardDupError = #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: true)
        }
        #expect(shardDupError?.errorDescription?.contains("Duplicate raw") == true)

        try? FileManager.default.removeItem(at: dir.appending(component: "model-00002.safetensors"))
        let adapter = DFlashSidecarAdapter(draftModel: DFlash2DraftModel(Self.makeDraftConfig(target: target)), targetHiddenSize: 64)
        let aliasError = #expect(throws: MTPSidecarError.self) {
            try adapter.sanitizeChecked(weights: [
                "layers.0.self_attn.q_proj.pre_scale": MLXArray.ones([64], dtype: .bfloat16),
                "model.layers.0.self_attn.q_proj.pre_scale": MLXArray.ones([64], dtype: .bfloat16),
            ])
        }
        #expect(aliasError?.errorDescription?.contains("Duplicate canonical") == true)
    }

    @Test("DFlash2 MACaQ loader rejects invalid pre_scale/scales/biases dtypes and unknown quantization modes")
    func rejectsInvalidMACaQDTypesAndUnknownMode() throws {
        let baseWeights = try Self.makePackedLayerWeights(bits: 4)
        let qPath = "layers.0.self_attn.q_proj"

        var uint8Pre = baseWeights
        uint8Pre["\(qPath).pre_scale"] = MLXArray.ones([64], dtype: .uint8)
        let affineSpec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.validateMACaQSpecAndDTypes(path: qPath, spec: affineSpec, weights: uint8Pre)
        }

        var badModeSpec = affineSpec
        badModeSpec.mode = "bogus"
        #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.validateMACaQSpecAndDTypes(path: qPath, spec: badModeSpec, weights: baseWeights)
        }

        var uint8Scales = baseWeights
        uint8Scales["\(qPath).scales"] = MLXArray.ones([64, 1], dtype: .uint8)
        #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.validateMACaQSpecAndDTypes(path: qPath, spec: affineSpec, weights: uint8Scales)
        }

        var int32Biases = baseWeights
        int32Biases["\(qPath).biases"] = MLXArray.zeros([64, 1], dtype: .int32)
        #expect(throws: MTPSidecarError.self) {
            try DFlashSidecarAdapter.validateMACaQSpecAndDTypes(path: qPath, spec: affineSpec, weights: int32Biases)
        }
    }

    @Test("DFlash2 candidate_selector validator accepts real 256x131072 topK=16 and rejects invalid or overflowing metadata before Module allocation")
    func validatesCandidateSelectorBoundsBeforeModuleAllocation() throws {
        try DFlash2CandidateSelector.validateSpec(rank: 256, vocabSize: 131_072, topK: 16, hiddenSize: 2_688)
        let badSpecs: [(Int, Int, Int, Int)] = [
            (250, 128, 8, 64),
            (Int.max, 128, 8, 64),
            (4096, 128, 8, 64),
            (2048, 524_288, 16, 2_688),
            (256, 600_000, 16, 64),
            (256, 128, 0, 64),
            (256, 128, 17, 64),
            (256, 4, 8, 64),
        ]
        for (rank, vocab, topK, hidden) in badSpecs {
            #expect(throws: MTPSidecarError.self) {
                try DFlash2CandidateSelector.validateSpec(rank: rank, vocabSize: vocab, topK: topK, hiddenSize: hidden)
            }
        }
        let target = try TinyModel.make(.qwen35)
        let badConfigs: [(Any, Int)] = [
            (true, 128),
            (256.5, 128),
            (33, 128),
            (2048, 524_288),
        ]
        for (rawRank, vocab) in badConfigs {
            let dir = FileManager.default.temporaryDirectory.appending(path: "dflash-sel-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }
            try save(arrays: ["norm.weight": MLXArray.ones([64], dtype: .bfloat16)], url: dir.appending(component: "model.safetensors"))
            let json: [String: Any] = [
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 64,
                "draft_vocab_size": vocab,
                "dflash_config": ["block_size": 4, "mask_token_id": 1, "target_layer_ids": [0, 1], "selector_rank": rawRank, "selector_top_k": 8],
            ]
            try JSONSerialization.data(withJSONObject: json).write(to: dir.appending(component: "config.json"))
            #expect(throws: MTPSidecarError.self) {
                try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: target, useSmallM: false)
            }
        }
    }

    private static func makePackedLayerWeights(bits: Int) throws -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        packPVMACaQ(
            path: "layers.0.self_attn.q_proj",
            dense: MLXRandom.normal([64, 64], key: MLXRandom.key(7)),
            bits: bits,
            includePreScale: true,
            into: &weights
        )
        return weights
    }
}

extension DFlashMACaQTests {
    @Test("Explicit empty, missing, or uncached --dflash-pack returns .stop without falling back to default pack")
    func explicitMissingDFlashPackStopsWithoutDefaultFallback() throws {
        let target = try TinyModel.make(.qwen35)
        let logger = BasaltLogger(module: "DFlashMACaQTests")
        for badPack in ["", "   ", "/nonexistent/basalt-dflash-missing", "goodmai/nonexistent-dflash2-pack-test"] {
            var spec = EngineConfiguration.standard
            spec.dflash = true
            spec.dflashPackPath = badPack
            let result = DFlash2PackLoader.resolveAndLoadPackDrafter(spec: spec, target: target, logger: logger)
            guard case .stop = result else {
                Issue.record("Expected .stop for explicit missing --dflash-pack '\(badPack)'")
                return
            }
        }
        var disabledSpec = EngineConfiguration.standard
        disabledSpec.dflash = false
        disabledSpec.dflashPackPath = nil
        let disabledResult = DFlash2PackLoader.resolveAndLoadPackDrafter(spec: disabledSpec, target: target, logger: logger)
        guard case .fallback = disabledResult else {
            Issue.record("Expected .fallback when dflash is disabled and no pack is specified")
            return
        }
    }
}
