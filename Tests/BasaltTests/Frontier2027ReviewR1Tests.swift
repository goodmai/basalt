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
        #expect(abs(gotPos[0] - expectedG[0]) < 1e-5 && abs(gotPos[1] - expectedG[1]) < 1e-5)

        let sparseMask = MLXArray([Float(1), 0, 0, 0, 0, 0, 0, 0], [8])
        let sparseProbe = SparseMaskMoEProbe(mask: sparseMask)
        _ = moe(x, probe: sparseProbe)
        let spIds = try #require(sparseProbe.lastIndices)
        let spGates = try #require(sparseProbe.lastGates)
        eval(spIds, spGates)
        #expect(spIds.asArray(Int32.self)[0] == 0)
        let gotSp = spGates.asArray(Float.self)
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

        try Data([0x50, 0x4B, 0x03, 0x04]).write(to: rawOnly.appending(component: "hnet_1stage_L.pt"))
        let rawLayout = MLXInferenceEngine.resolveCheckpointLayout(at: rawOnly)
        #expect(!rawLayout.hasConfig && rawLayout.modelType == nil)
        #expect(MLXInferenceEngine.detectRawHNetConversionDirectory(at: rawOnly))

        let hnetJSON: [String: Any] = ["model_type": "hnet", "architectures": ["HNetForCausalLM"], "d_model": [64, 128]]
        try JSONSerialization.data(withJSONObject: hnetJSON).write(to: realHNet.appending(component: "config.json"))
        let realLayout = MLXInferenceEngine.resolveCheckpointLayout(at: realHNet)
        #expect(realLayout.hasConfig && realLayout.modelType == "hnet")
        #expect(!MLXInferenceEngine.detectRawHNetConversionDirectory(at: realHNet))
    }
}
