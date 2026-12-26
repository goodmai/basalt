import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private final class RecordingMoEProbe: ForwardProbe {
    var lastIndices: MLXArray?
    var lastGates: MLXArray?

    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer _: Int, _ weights: MLXArray) {}
    func wantsAttention(layer _: Int) -> Bool { false }
    func headMask(layer _: Int) -> MLXArray? { nil }
    func routerLogits(layer _: Int, _ logits: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { nil }
    func routerTopK(layer _: Int, indices: MLXArray, gates: MLXArray) {
        lastIndices = indices
        lastGates = gates
    }
}

private final class SparseMaskMoEProbe: ForwardProbe {
    let mask: MLXArray
    var lastIndices: MLXArray?
    var lastGates: MLXArray?

    init(mask: MLXArray) { self.mask = mask }
    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer _: Int, _ weights: MLXArray) {}
    func wantsAttention(layer _: Int) -> Bool { false }
    func headMask(layer _: Int) -> MLXArray? { nil }
    func routerLogits(layer _: Int, _ logits: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { mask }
    func routerTopK(layer _: Int, indices: MLXArray, gates: MLXArray) {
        lastIndices = indices
        lastGates = gates
    }
}

@Suite("Wave 28 R1 review hardening: Titans coverage, LLaDA2 routing, alias collisions, and H-Net detection (#1594)", .serialized)
struct Frontier2027ReviewR1Tests {
    private static let titansWrapperJSON = """
    {
      "model_type": "llama",
      "architectures": ["InferenceMemoryWrapper"],
      "hidden_size": 32,
      "intermediate_size": 64,
      "num_hidden_layers": 1,
      "num_attention_heads": 2,
      "num_key_value_heads": 2,
      "vocab_size": 64,
      "rms_norm_eps": 1e-5,
      "rope_theta": 10000.0,
      "tie_word_embeddings": true,
      "window_size": 8,
      "mac_segment_len": 4,
      "memory_depth": 1,
      "num_persistent_tokens": 2,
      "surprise_lr": 0.01
    }
    """

    @Test("Titans wrapper accepts complete weights, rejects partial missing w1_init, and gives two-seed identical logits for backbone-only")
    func titansWrapperCompletePartialAndTwoSeedBackboneOnly() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r1-titans-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }
        let data = Data(Self.titansWrapperJSON.utf8)

        let completeTemplate = try withRandomState(MLXRandom.RandomState(seed: 111)) {
            try TitansModel(wrapperConfigurationData: data)
        }
        eval(completeTemplate)
        let fullWeights = Dictionary(uniqueKeysWithValues: completeTemplate.parameters().flattened())
        let partialWeights = fullWeights.filter { !$0.key.hasSuffix(".memory.w1_init") }
        let backboneWeights = fullWeights.filter { key, _ in
            !key.contains(".memory.") && !key.contains(".mac_ctx_proj.") && !key.hasSuffix(".self_attn.persistent_tokens")
        }

        let completeDir = tmp.appending(component: "complete")
        let partialDir = tmp.appending(component: "partial")
        let backboneDir = tmp.appending(component: "backbone")
        for d in [completeDir, partialDir, backboneDir] {
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
            try data.write(to: d.appending(component: "config.json"))
        }
        try MLX.save(arrays: fullWeights, url: completeDir.appending(component: "model.safetensors"))
        try MLX.save(arrays: partialWeights, url: partialDir.appending(component: "model.safetensors"))
        try MLX.save(arrays: backboneWeights, url: backboneDir.appending(component: "model.safetensors"))

        let completeContainer = try #require(
            try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: completeDir, tokenizerLoader: ByteTokenizerLoader())
        )
        let completeBackboneFlag = await completeContainer.perform { ($0.model as? TitansModel)?.usesDeterministicBackboneOnlyWrapper }
        #expect(completeBackboneFlag == false)

        await #expect(throws: BasaltError.self) {
            _ = try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: partialDir, tokenizerLoader: ByteTokenizerLoader())
        }

        let probeToks = MLXArray([Int32(2), 5, 9]).reshaped(1, 3)
        let modelA = try withRandomState(MLXRandom.RandomState(seed: 101)) { try TitansModel(wrapperConfigurationData: data) }
        let modelB = try withRandomState(MLXRandom.RandomState(seed: 999)) { try TitansModel(wrapperConfigurationData: data) }
        try modelA.update(parameters: ModuleParameters.unflattened(modelA.sanitize(weights: backboneWeights)), verify: [.all])
        try modelB.update(parameters: ModuleParameters.unflattened(modelB.sanitize(weights: backboneWeights)), verify: [.all])
        #expect(modelA.usesDeterministicBackboneOnlyWrapper && modelB.usesDeterministicBackboneOnlyWrapper)
        let logitsA = modelA(probeToks, cache: nil).asType(.float32)
        let logitsB = modelB(probeToks, cache: nil).asType(.float32)
        eval(logitsA, logitsB)
        #expect(MLX.abs(logitsA - logitsB).max().item(Float.self) == 0)
    }

    @Test("LLaDA2SparseMoE rejects impossible topK/group capacity and reports exact IDs and zeroed invalid gates on positive and sparse masks")
    func llada2GroupCapacityAndSparseMaskExactRouting() throws {
        let badJSON = """
        {
          "model_type": "llada2_moe", "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
          "moe_intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 2, "head_dim": 16, "num_experts": 8, "num_experts_per_tok": 3,
          "n_group": 4, "topk_group": 1, "first_k_dense_replace": 1, "mask_token_id": 127, "block_length": 4
        }
        """
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(LLaDA2MoEConfiguration.self, from: Data(badJSON.utf8))
        }

        let cfg = LLaDA2MoEConfiguration {
            $0.vocabSize = 128; $0.hiddenSize = 8; $0.intermediateSize = 16; $0.moeIntermediateSize = 8
            $0.numHiddenLayers = 2; $0.numAttentionHeads = 2; $0.numKeyValueHeads = 2; $0.headDim = 4
            $0.numExperts = 8; $0.numExpertsPerTok = 2; $0.numSharedExperts = 0
            $0.nGroup = 4; $0.topkGroup = 1; $0.scoreFunction = "sigmoid"; $0.normTopkProb = true
            $0.routedScalingFactor = 1.0; $0.maskTokenId = 127; $0.blockLength = 4
        }
        let moe = LLaDA2SparseMoE(cfg, layerIdx: 1)
        var gateRows = Array(repeating: Array(repeating: Float(-10.0), count: 8), count: 8)
        gateRows[0][0] = 3.0; gateRows[1][0] = -10.0
        gateRows[2][0] = 2.0; gateRows[3][0] = 1.0
        try moe.update(
            parameters: ModuleParameters.unflattened([
                ("gate.weight", MLXArray(gateRows.flatMap { $0 }, [8, 8])),
                ("expert_bias", MLXArray.zeros([8], dtype: .float32)),
                ("switch_mlp.gate_proj.weight", MLXArray.ones([8, 8, 8], dtype: .float32)),
                ("switch_mlp.up_proj.weight", MLXArray.ones([8, 8, 8], dtype: .float32)),
                ("switch_mlp.down_proj.weight", MLXArray.ones([8, 8, 8], dtype: .float32)),
            ]),
            verify: [.all]
        )
        var xVals = Array(repeating: Float(0), count: 8); xVals[0] = 1.0
        let x = MLXArray(xVals, [1, 1, 8])

        let posProbe = RecordingMoEProbe()
        _ = moe(x, probe: posProbe)
        let posIds = try #require(posProbe.lastIndices)
        let posGates = try #require(posProbe.lastGates)
        eval(posIds, posGates)
        #expect(posIds.asArray(Int32.self) == [2, 3])
        let s2 = Float(1.0 / (1.0 + exp(-2.0)))
        let s3 = Float(1.0 / (1.0 + exp(-1.0)))
        let expectedG = [s2 / (s2 + s3), s3 / (s2 + s3)]
        let gotPos = posGates.asArray(Float.self)
        try #require(gotPos.count == 2)
        #expect(abs(gotPos[0] - expectedG[0]) < 1e-5 && abs(gotPos[1] - expectedG[1]) < 1e-5)

        let sparseMask = MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 0], [8])
        let sparseProbe = SparseMaskMoEProbe(mask: sparseMask)
        _ = moe(x, probe: sparseProbe)
        let spIds = try #require(sparseProbe.lastIndices)
        let spGates = try #require(sparseProbe.lastGates)
        eval(spIds, spGates)
        let spIdList = spIds.asArray(Int32.self)
        try #require(spIdList.count == 2)
        #expect(spIdList[0] == 0)
        let gotSp = spGates.asArray(Float.self)
        try #require(gotSp.count == 2)
        #expect(abs(gotSp[0] - 1.0) < 1e-5 && gotSp[1] == 0.0)
    }

    @Test("MatFormer and LLaDA2MoE reject conflicting alias tensors in both orders while passing canonical-only controls")
    func aliasCollisionsRejectedBothOrders() throws {
        let matCfg = MatFormerConfiguration {
            $0.vocabSize = 64; $0.hiddenSize = 32; $0.intermediateSize = 64
            $0.numHiddenLayers = 1; $0.numAttentionHeads = 2; $0.numKeyValueHeads = 2
            $0.tieWordEmbeddings = true
        }
        let matModel = MatFormerModel(matCfg)
        eval(matModel)
        let matCanon = Dictionary(uniqueKeysWithValues: matModel.parameters().flattened())
        try matModel.update(parameters: ModuleParameters.unflattened(matModel.sanitize(weights: matCanon)), verify: [.all])

        var matConflictA = matCanon
        matConflictA["layers.0.q_proj.weight"] = MLXArray.zeros([32, 32])
        #expect(throws: Error.self) {
            try matModel.update(parameters: ModuleParameters.unflattened(matModel.sanitize(weights: matConflictA)), verify: [.all])
        }
        var matConflictB: [String: MLXArray] = ["layers.0.q_proj.weight": MLXArray.zeros([32, 32])]
        for (k, v) in matCanon { matConflictB[k] = v }
        #expect(throws: Error.self) {
            try matModel.update(parameters: ModuleParameters.unflattened(matModel.sanitize(weights: matConflictB)), verify: [.all])
        }

        let lladaCfg = LLaDA2MoEConfiguration {
            $0.vocabSize = 64; $0.hiddenSize = 32; $0.intermediateSize = 64; $0.moeIntermediateSize = 32
            $0.numHiddenLayers = 1; $0.numAttentionHeads = 2; $0.numKeyValueHeads = 2; $0.headDim = 16
            $0.numExperts = 0; $0.numSharedExperts = 0; $0.firstKDenseReplace = 1
            $0.useQKNorm = false; $0.maskTokenId = 63; $0.blockLength = 4
        }
        let lladaModel = LLaDA2MoEModel(lladaCfg)
        eval(lladaModel)
        let lladaCanon = Dictionary(uniqueKeysWithValues: lladaModel.parameters().flattened())
        try lladaModel.update(parameters: ModuleParameters.unflattened(lladaModel.sanitize(weights: lladaCanon)), verify: [.all])

        var qkConflict = lladaCanon
        qkConflict["model.layers.0.self_attn.query_layernorm.weight"] = MLXArray.ones([16])
        qkConflict["model.layers.0.self_attn.q_norm.weight"] = MLXArray.zeros([16])
        let freshForQK = LLaDA2MoEModel(lladaCfg)
        #expect(throws: Error.self) {
            try freshForQK.update(parameters: ModuleParameters.unflattened(freshForQK.sanitize(weights: qkConflict)), verify: [.all])
        }
        #expect(freshForQK.model.layers[0].selfAttn.qNorm == nil)

        var qkvConflict = lladaCanon
        qkvConflict["model.layers.0.self_attn.query_key_value.scales"] = MLXArray.ones([96, 1])
        qkvConflict["model.layers.0.self_attn.q_proj.scales"] = MLXArray.zeros([32, 1])
        #expect(throws: Error.self) {
            try lladaModel.update(parameters: ModuleParameters.unflattened(lladaModel.sanitize(weights: qkvConflict)), verify: [.all])
        }
    }

    @Test("H-Net directory detection does not override unrelated Llama config and separates raw conversion-only checkpoints")
    func hnetUnrelatedConfigAndRawSeparation() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r1-hnet-m2-\(UUID().uuidString)")
        let llamaWithSidecar = tmp.appending(component: "llama-with-pt")
        let rawOnly = tmp.appending(component: "raw-only")
        let realHNet = tmp.appending(component: "real-hnet")
        for d in [llamaWithSidecar, rawOnly, realHNet] {
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
        }
        defer { try? fm.removeItem(at: tmp) }

        let llamaJSON: [String: Any] = ["model_type": "llama", "architectures": ["LlamaForCausalLM"]]
        try JSONSerialization.data(withJSONObject: llamaJSON).write(to: llamaWithSidecar.appending(component: "config.json"))
        try Data([0x50, 0x4B, 0x03, 0x04]).write(to: llamaWithSidecar.appending(component: "hnet_sidecar.pt"))
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: llamaWithSidecar, configJSON: llamaJSON) == nil)
        #expect(MLXInferenceEngine.resolveCheckpointLayout(at: llamaWithSidecar).modelType == "llama")
        #expect(try UniversalSourceReader.detect(at: llamaWithSidecar).format == "dense:bf16")

        try Data([0x50, 0x4B, 0x03, 0x04]).write(to: rawOnly.appending(component: "hnet_1stage_L.pt"))
        let rawLayout = MLXInferenceEngine.resolveCheckpointLayout(at: rawOnly)
        #expect(!rawLayout.hasConfig && rawLayout.modelType == nil)
        #expect(MLXInferenceEngine.detectRawHNetConversionDirectory(at: rawOnly))
        let rawDet = try UniversalSourceReader.detect(at: rawOnly)
        #expect(rawDet.format == "hnet-pt" && rawDet.totalBytes == 4)

        let hnetJSON: [String: Any] = ["model_type": "hnet", "architectures": ["HNetForCausalLM"], "d_model": [64, 128]]
        try JSONSerialization.data(withJSONObject: hnetJSON).write(to: realHNet.appending(component: "config.json"))
        let hnetWeightsURL = realHNet.appending(component: "model.safetensors")
        try MLX.save(arrays: ["model.embed_tokens.weight": MLXArray.zeros([8, 8])], url: hnetWeightsURL)
        try Data(repeating: 0xAA, count: 123).write(to: realHNet.appending(component: "optimizer.pt"))
        let expectedModelBytes = (try fm.attributesOfItem(atPath: hnetWeightsURL.path)[.size] as? Int64) ?? 0
        let realLayout = MLXInferenceEngine.resolveCheckpointLayout(at: realHNet)
        #expect(realLayout.hasConfig && realLayout.modelType == "hnet")
        #expect(!MLXInferenceEngine.detectRawHNetConversionDirectory(at: realHNet))
        let realDet = try UniversalSourceReader.detect(at: realHNet)
        #expect(realDet.format == "hnet:dense:bf16" && realDet.totalBytes == expectedModelBytes)
    }
}

extension Frontier2027ReviewR1Tests {
    @Test("LLaDA2MoE rejects conflicting MoE expert aliases, fused gate_up, and per-expert sets in both orders while passing controls")
    func llada2MoEExpertProducerCollisionsBothOrders() throws {
        let cfg = LLaDA2MoEConfiguration {
            $0.vocabSize = 64; $0.hiddenSize = 16; $0.intermediateSize = 32; $0.moeIntermediateSize = 8
            $0.numHiddenLayers = 1; $0.numAttentionHeads = 2; $0.numKeyValueHeads = 2; $0.headDim = 8
            $0.numExperts = 2; $0.numExpertsPerTok = 1; $0.numSharedExperts = 0; $0.firstKDenseReplace = 0
            $0.nGroup = 1; $0.topkGroup = 1; $0.useQKNorm = false; $0.maskTokenId = 63; $0.blockLength = 4
        }
        let baseModel = LLaDA2MoEModel(cfg)
        eval(baseModel)
        let canon = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        try baseModel.update(parameters: ModuleParameters.unflattened(baseModel.sanitize(weights: canon)), verify: [.all])

        var perExpertOnly = canon
        perExpertOnly.removeValue(forKey: "model.layers.0.mlp.switch_mlp.down_proj.weight")
        perExpertOnly["model.layers.0.mlp.experts.0.down_proj.weight"] = MLXArray.ones([16, 8])
        perExpertOnly["model.layers.0.mlp.experts.1.down_proj.weight"] = MLXArray.ones([16, 8])
        let perExpertModel = LLaDA2MoEModel(cfg)
        try perExpertModel.update(parameters: ModuleParameters.unflattened(perExpertModel.sanitize(weights: perExpertOnly)), verify: [.all])

        let conflicts: [[(String, MLXArray)]] = [
            [("model.layers.0.mlp.experts.down_proj.weight", MLXArray.zeros([2, 16, 8]))],
            [("model.layers.0.mlp.experts.gate_up_proj.weight", MLXArray.zeros([2, 16, 16]))],
            [
                ("model.layers.0.mlp.experts.0.down_proj.weight", MLXArray.zeros([16, 8])),
                ("model.layers.0.mlp.experts.1.down_proj.weight", MLXArray.zeros([16, 8])),
            ],
        ]
        for extra in conflicts {
            var orderA = canon
            for (k, v) in extra { orderA[k] = v }
            var orderB: [String: MLXArray] = Dictionary(uniqueKeysWithValues: extra)
            for (k, v) in canon { orderB[k] = v }
            for dict in [orderA, orderB] {
                #expect(throws: BasaltError.self) {
                    try LLaDA2MoECheckpoint.validateNoAliasCollisions(in: dict.keys, config: cfg)
                }
                let fresh = LLaDA2MoEModel(cfg)
                #expect(throws: Error.self) {
                    try fresh.update(parameters: ModuleParameters.unflattened(fresh.sanitize(weights: dict)), verify: [.all])
                }
            }
        }
    }

    @Test("Titans wrapper rejects conflicting memory and backbone aliases in both orders across same and separate shards while passing controls")
    func titansWrapperAliasCollisionsSameAndCrossShard() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r2-titans-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }
        let data = Data(Self.titansWrapperJSON.utf8)
        let template = try withRandomState(MLXRandom.RandomState(seed: 221)) { try TitansModel(wrapperConfigurationData: data) }
        eval(template)
        let canon = Dictionary(uniqueKeysWithValues: template.parameters().flattened())
        let w1Shape = try #require(canon["model.layers.0.memory.w1_init"]).shape
        let qShape = try #require(canon["model.layers.0.self_attn.q_proj.weight"]).shape

        let extraPairs: [(String, MLXArray)] = [
            ("memory_modules.0.w1_init", MLXArray.zeros(w1Shape)),
            ("base_model.model.layers.0.self_attn.q_proj.weight", MLXArray.zeros(qShape)),
        ]
        for (idx, (aliasKey, aliasVal)) in extraPairs.enumerated() {
            var orderA = canon; orderA[aliasKey] = aliasVal
            var orderB: [String: MLXArray] = [aliasKey: aliasVal]
            for (k, v) in canon { orderB[k] = v }
            for dict in [orderA, orderB] {
                let model = try TitansModel(wrapperConfigurationData: data)
                #expect(throws: Error.self) {
                    try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: dict)), verify: [.all])
                }
            }
            let sameDir = tmp.appending(component: "same-\(idx)")
            let splitDir = tmp.appending(component: "split-\(idx)")
            for d in [sameDir, splitDir] {
                try fm.createDirectory(at: d, withIntermediateDirectories: true)
                try data.write(to: d.appending(component: "config.json"))
            }
            try MLX.save(arrays: orderA, url: sameDir.appending(component: "model.safetensors"))
            try MLX.save(arrays: canon, url: splitDir.appending(component: "model-00001.safetensors"))
            try MLX.save(arrays: [aliasKey: aliasVal], url: splitDir.appending(component: "model-00002.safetensors"))
            await #expect(throws: BasaltError.self) {
                _ = try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: sameDir, tokenizerLoader: ByteTokenizerLoader())
            }
            await #expect(throws: BasaltError.self) {
                _ = try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: splitDir, tokenizerLoader: ByteTokenizerLoader())
            }
        }
    }

    @Test("Preflight ignores unindexed backup.safetensors on override and native loaders while rejecting duplicate keys across model shards")
    func preflightMatchesShardSelectionOnOverrideAndNativePaths() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r2-shards-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let titansData = Data(Self.titansWrapperJSON.utf8)
        let titansTemplate = try withRandomState(MLXRandom.RandomState(seed: 222)) { try TitansModel(wrapperConfigurationData: titansData) }
        eval(titansTemplate)
        let titansWeights = Dictionary(uniqueKeysWithValues: titansTemplate.parameters().flattened())
        let ovBackup = tmp.appending(component: "override-backup")
        try fm.createDirectory(at: ovBackup, withIntermediateDirectories: true)
        try titansData.write(to: ovBackup.appending(component: "config.json"))
        try MLX.save(arrays: titansWeights, url: ovBackup.appending(component: "model.safetensors"))
        try MLX.save(arrays: titansWeights, url: ovBackup.appending(component: "backup.safetensors"))
        _ = try #require(try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: ovBackup, tokenizerLoader: ByteTokenizerLoader()))

        let matJSON = """
        {"model_type":"matformer","architectures":["MatFormerForCausalLM"],"vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"tie_word_embeddings":true}
        """
        let matData = Data(matJSON.utf8)
        let matModel = try MatFormerModel(configurationData: matData)
        eval(matModel)
        let matWeights = Dictionary(uniqueKeysWithValues: matModel.parameters().flattened())
        let natBackup = tmp.appending(component: "native-backup")
        let natDup = tmp.appending(component: "native-dup")
        for d in [natBackup, natDup] {
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
            try matData.write(to: d.appending(component: "config.json"))
        }
        try MLX.save(arrays: matWeights, url: natBackup.appending(component: "model.safetensors"))
        try MLX.save(arrays: matWeights, url: natBackup.appending(component: "backup.safetensors"))
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: natBackup, tokenizerLoader: ByteTokenizerLoader())

        try MLX.save(arrays: matWeights, url: natDup.appending(component: "model-00001.safetensors"))
        let dupKey = try #require(matWeights.keys.sorted().first)
        try MLX.save(arrays: [dupKey: try #require(matWeights[dupKey])], url: natDup.appending(component: "model-00002.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await ModelContainerLoadRequest.loadResidentContainer(from: natDup, tokenizerLoader: ByteTokenizerLoader())
        }
    }
}

extension Frontier2027ReviewR1Tests {
    private static let nativeMatFormerJSON = """
    {"model_type":"matformer","architectures":["MatFormerForCausalLM"],"vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"tie_word_embeddings":true}
    """

    private static func saveBlob(_ arrays: [String: MLXArray], to url: URL) throws {
        let staged = url.appendingPathExtension("safetensors")
        try MLX.save(arrays: arrays, url: staged)
        try FileManager.default.moveItem(at: staged, to: url)
    }

    @Test("Nested index shards and unreadable selected headers enforce Frontier 2027 preflight with specific errors")
    func nestedIndexAndUnreadableHeadersPreflight() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r3-preflight-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let matData = Data(Self.nativeMatFormerJSON.utf8)
        let matModel = try MatFormerModel(configurationData: matData)
        eval(matModel)
        let matWeights = Dictionary(uniqueKeysWithValues: matModel.parameters().flattened())
        let dupKey = try #require(matWeights.keys.sorted().first)
        let dupTensor = try #require(matWeights[dupKey])
        let matKeys = matWeights.keys.sorted()
        let splitAt = max(1, matKeys.count / 2)
        let partA = Dictionary(uniqueKeysWithValues: matKeys.prefix(splitAt).compactMap { k in matWeights[k].map { (k, $0) } })
        let partB = Dictionary(uniqueKeysWithValues: matKeys.dropFirst(splitAt).compactMap { k in matWeights[k].map { (k, $0) } })

        let nestedOk = tmp.appending(component: "nested-native-ok")
        let nestedDup = tmp.appending(component: "nested-native-dup")
        let unreadableDir = tmp.appending(component: "unreadable-shard")
        for d in [nestedOk, nestedDup, unreadableDir] {
            try fm.createDirectory(at: d.appending(component: "shards"), withIntermediateDirectories: true)
            try matData.write(to: d.appending(component: "config.json"))
        }
        var wm: [String: String] = [:]
        for k in partA.keys { wm[k] = "shards/a.safetensors" }
        for k in partB.keys { wm[k] = "shards/b.safetensors" }
        let idxData = try JSONSerialization.data(withJSONObject: ["weight_map": wm])
        try idxData.write(to: nestedOk.appending(component: "model.safetensors.index.json"))
        try MLX.save(arrays: partA, url: nestedOk.appending(path: "shards/a.safetensors"))
        try MLX.save(arrays: partB, url: nestedOk.appending(path: "shards/b.safetensors"))
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: nestedOk, tokenizerLoader: ByteTokenizerLoader())

        try idxData.write(to: nestedDup.appending(component: "model.safetensors.index.json"))
        try MLX.save(arrays: partA, url: nestedDup.appending(path: "shards/a.safetensors"))
        var partBDup = partB
        partBDup[dupKey] = MLXArray.zeros(dupTensor.shape, dtype: dupTensor.dtype)
        try MLX.save(arrays: partBDup, url: nestedDup.appending(path: "shards/b.safetensors"))
        do {
            _ = try await ModelContainerLoadRequest.loadResidentContainer(from: nestedDup, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected nested native collision error")
        } catch let err as BasaltError {
            #expect(err.localizedDescription.contains("Conflicting canonical weight keys"))
        }

        try Data("not-a-safetensors".utf8).write(to: unreadableDir.appending(component: "model.safetensors"))
        do {
            _ = try await ModelContainerLoadRequest.loadResidentContainer(from: unreadableDir, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected unreadable shard header error")
        } catch let err as BasaltError {
            #expect(err.localizedDescription.contains("Unreadable safetensors header"))
        }
    }

    @Test("Override nested shards and InjectedBiasLoader enforce Frontier 2027 collision preflight with valid control")
    func overrideNestedAndInjectedBiasPreflight() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r3-bias-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let titansData = Data(Self.titansWrapperJSON.utf8)
        let titansTemplate = try withRandomState(MLXRandom.RandomState(seed: 223)) { try TitansModel(wrapperConfigurationData: titansData) }
        eval(titansTemplate)
        let titansW = Dictionary(uniqueKeysWithValues: titansTemplate.parameters().flattened())
        let ovNested = tmp.appending(component: "nested-override-dup")
        try fm.createDirectory(at: ovNested.appending(component: "shards"), withIntermediateDirectories: true)
        try titansData.write(to: ovNested.appending(component: "config.json"))
        let tKey = try #require(titansW.keys.sorted().first)
        var tWm: [String: String] = [:]
        for k in titansW.keys { tWm[k] = "shards/a.safetensors" }
        tWm["__extra__"] = "shards/b.safetensors"
        try JSONSerialization.data(withJSONObject: ["weight_map": tWm]).write(to: ovNested.appending(component: "model.safetensors.index.json"))
        try MLX.save(arrays: titansW, url: ovNested.appending(path: "shards/a.safetensors"))
        try MLX.save(arrays: [tKey: try #require(titansW[tKey])], url: ovNested.appending(path: "shards/b.safetensors"))
        do {
            _ = try await MLXInferenceEngine.loadFrontier2027OverrideContainer(from: ovNested, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected nested override collision error")
        } catch let err as BasaltError {
            #expect(err.localizedDescription.contains("Conflicting canonical weight keys"))
        }

        let matModel = try MatFormerModel(configurationData: Data(Self.nativeMatFormerJSON.utf8))
        eval(matModel)
        let matWeights = Dictionary(uniqueKeysWithValues: matModel.parameters().flattened())
        let dupKey = try #require(matWeights.keys.sorted().first)
        let dupTensor = try #require(matWeights[dupKey])
        let biasJSON = Self.nativeMatFormerJSON.replacingOccurrences(of: "\"vocab_size\":64", with: "\"basalt_injected_biases\":true,\"vocab_size\":64")
        let biasData = Data(biasJSON.utf8)
        let (biasOk, biasDup) = (tmp.appending(component: "bias-ok"), tmp.appending(component: "bias-dup"))
        for d in [biasOk, biasDup] {
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
            try biasData.write(to: d.appending(component: "config.json"))
        }
        try MLX.save(arrays: matWeights, url: biasOk.appending(component: "model.safetensors"))
        _ = try #require(try await InjectedBiasLoader.loadContainer(from: biasOk, tokenizerLoader: ByteTokenizerLoader()))

        try MLX.save(arrays: matWeights, url: biasDup.appending(component: "model-00001.safetensors"))
        try MLX.save(arrays: [dupKey: MLXArray.zeros(dupTensor.shape, dtype: dupTensor.dtype)], url: biasDup.appending(component: "model-00002.safetensors"))
        do {
            _ = try await InjectedBiasLoader.loadContainer(from: biasDup, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected collision rejection in InjectedBiasLoader")
        } catch let err as BasaltError {
            #expect(err.localizedDescription.contains("Conflicting canonical weight keys"))
        }
    }
}

extension Frontier2027ReviewR1Tests {
    @Test("Indexed HF snapshot repo/shared blob symlinks pass while external symlinks fail closed and missing indexed shard falls back")
    func indexedHubBlobSymlinksAndExternalRejection() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "r4-hub-\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let matData = Data(Self.nativeMatFormerJSON.utf8)
        let matModel = try MatFormerModel(configurationData: matData)
        eval(matModel)
        let matWeights = Dictionary(uniqueKeysWithValues: matModel.parameters().flattened())
        let matKeys = matWeights.keys.sorted()
        let splitAt = max(1, matKeys.count / 2)
        let partA = Dictionary(uniqueKeysWithValues: matKeys.prefix(splitAt).compactMap { k in matWeights[k].map { (k, $0) } })
        let partB = Dictionary(uniqueKeysWithValues: matKeys.dropFirst(splitAt).compactMap { k in matWeights[k].map { (k, $0) } })
        var wm: [String: String] = [:]
        for k in partA.keys { wm[k] = "model-01.safetensors" }
        for k in partB.keys { wm[k] = "model-02.safetensors" }
        let idxData = try JSONSerialization.data(withJSONObject: ["weight_map": wm])

        let hubRoot = tmp.appending(component: "hub")
        let sharedBlobs = hubRoot.appending(component: "blobs")
        let repoRoot = hubRoot.appending(component: "models--foo--bar")
        let repoBlobs = repoRoot.appending(component: "blobs")
        let snapDir = repoRoot.appending(path: "snapshots/abc")
        for d in [sharedBlobs, repoBlobs, snapDir] {
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
        }
        try Self.saveBlob(partA, to: repoBlobs.appending(component: "blobA"))
        try Self.saveBlob(partB, to: sharedBlobs.appending(component: "blobB"))
        try matData.write(to: snapDir.appending(component: "config.json"))
        try idxData.write(to: snapDir.appending(component: "model.safetensors.index.json"))
        try fm.createSymbolicLink(atPath: snapDir.appending(component: "model-01.safetensors").path, withDestinationPath: "../../blobs/blobA")
        try fm.createSymbolicLink(atPath: snapDir.appending(component: "model-02.safetensors").path, withDestinationPath: "../../../blobs/blobB")
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: snapDir, tokenizerLoader: ByteTokenizerLoader())

        let outsideBlob = tmp.appending(component: "outside.safetensors")
        try MLX.save(arrays: matWeights, url: outsideBlob)
        let evilDir = tmp.appending(component: "evil-symlink")
        try fm.createDirectory(at: evilDir, withIntermediateDirectories: true)
        try matData.write(to: evilDir.appending(component: "config.json"))
        var evilWm: [String: String] = [:]
        for k in matWeights.keys { evilWm[k] = "model-01.safetensors" }
        try JSONSerialization.data(withJSONObject: ["weight_map": evilWm]).write(to: evilDir.appending(component: "model.safetensors.index.json"))
        try fm.createSymbolicLink(atPath: evilDir.appending(component: "model-01.safetensors").path, withDestinationPath: outsideBlob.path)
        do {
            _ = try await ModelContainerLoadRequest.loadResidentContainer(from: evilDir, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected unsafe external symlink rejection")
        } catch let err as BasaltError {
            #expect(err.localizedDescription.contains("Unsafe indexed shard path"))
        }

        let missingFallback = tmp.appending(component: "missing-index-fallback")
        try fm.createDirectory(at: missingFallback, withIntermediateDirectories: true)
        try matData.write(to: missingFallback.appending(component: "config.json"))
        try JSONSerialization.data(withJSONObject: ["weight_map": ["a": "missing.safetensors"]]).write(to: missingFallback.appending(component: "model.safetensors.index.json"))
        try MLX.save(arrays: matWeights, url: missingFallback.appending(component: "model.safetensors"))
        _ = try await ModelContainerLoadRequest.loadResidentContainer(from: missingFallback, tokenizerLoader: ByteTokenizerLoader())
    }
}
