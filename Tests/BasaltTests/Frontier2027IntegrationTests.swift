import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("2027 Frontier Wave Registry, Detection, Converter & TinyModel Integration (#1594, #1592, #228)")
struct Frontier2027IntegrationTests {
    @Test("All 4 new TinyModel.Family cases construct and run finite forward passes (#228)")
    func tinyModelFrontier2027FamiliesForward() throws {
        let families: [TinyModel.Family] = [.matformer, .hnet, .llada2Moe, .gatedDeltaNet]
        let tokens = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        for family in families {
            let model = try TinyModel.make(family)
            let cache = try model.newCache(parameters: nil)
            let out = model(LMInput.Text(tokens: tokens), cache: cache, state: nil)
            eval(out.logits)
            #expect(out.logits.shape == [1, 4, 256], "Unexpected logits shape for \(family)")
            let isAllFinite = out.logits.asArray(Float.self).allSatisfy(\.isFinite)
            #expect(isAllFinite, "Non-finite logits for \(family)")
        }
    }

    @Test("MLXInferenceEngine registers all 2027 Frontier model types and auto-detects HF checkpoints")
    func registryAndAutoDetection() async throws {
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: [
            "matformer", "elastic", "matryoshka", "hourglass_matryoshka",
            "hnet", "cartesia_hnet", "llada2_moe", "llada2", "gated_deltanet", "gated_delta_net",
        ])
        #expect(loadable.count == 10)

        let tmp = FileManager.default.temporaryDirectory.appending(component: "frontier2027-detect-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let matJSON: [String: Any] = ["model_type": "llama", "architectures": ["MatFormerForCausalLM"]]
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: tmp, configJSON: matJSON) == "matformer")

        let titansJSON: [String: Any] = ["model_type": "llama", "architectures": ["InferenceMemoryWrapper"]]
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: tmp, configJSON: titansJSON) == "titans_mac")

        let lladaJSON: [String: Any] = ["model_type": "llada2_moe", "architectures": ["LLaDA2MoeModelLM"]]
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: tmp, configJSON: lladaJSON) == "llada2_moe")

        let gdnJSON: [String: Any] = ["model_type": "gated_deltanet", "architectures": ["GatedDeltaNetForCausalLM"]]
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: tmp, configJSON: gdnJSON) == "gated_deltanet")

        let hnetDir = tmp.appending(component: "hnet_2stage_L")
        try FileManager.default.createDirectory(at: hnetDir, withIntermediateDirectories: true)
        try Data([0x50, 0x4B, 0x03, 0x04]).write(to: hnetDir.appending(component: "hnet_2stage_L.pt"))
        #expect(MLXInferenceEngine.detectFrontier2027ModelType(at: hnetDir, configJSON: [:]) == "hnet")
    }

    @Test("UniversalSourceReader detects 2027 Frontier checkpoints and MACaQRefiner protects sensitive weights")
    func sourceDetectionAndQuantizationProtection() throws {
        let tmp = FileManager.default.temporaryDirectory.appending(component: "frontier2027-src-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let matDir = tmp.appending(component: "matformer")
        try FileManager.default.createDirectory(at: matDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama","architectures":["MatFormerForCausalLM"],"torch_dtype":"bfloat16"}"#.utf8)
            .write(to: matDir.appending(component: "config.json"))
        let detMat = try UniversalSourceReader.detect(at: matDir)
        #expect(detMat.format.hasPrefix("matformer:"))

        let protectedKeys = [
            "stage0.routing_module.q_proj_layer.weight",
            "stage0.routing_module.k_proj_layer.weight",
            "stage0.residual_proj.weight",
            "model.layers.0.attn.q_conv1d.weight",
            "model.layers.0.attn.a_proj.weight",
            "model.layers.0.mlp.gate.expert_bias",
        ]
        for key in protectedKeys {
            #expect(MACaQRefiner.isExcludedTargetPath(key), "Expected MACaQ protection for \(key)")
        }
    }

    @Test("UniversalModelConverter.extractMatryoshkaSubmodel writes standalone submodel matching sliced parent")
    func extractMatryoshkaSubmodelEndToEnd() throws {
        let tmp = FileManager.default.temporaryDirectory.appending(component: "frontier2027-mat-export-\(UUID().uuidString)")
        let srcDir = tmp.appending(component: "parent")
        let dstDir = tmp.appending(component: "child_small")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let parent = try #require(try TinyModel.make(.matformer) as? MatFormerModel)
        let configData = Data(TinyModel.Family.matformer.config.utf8)
        try configData.write(to: srcDir.appending(component: "config.json"))
        let weights = Dictionary(uniqueKeysWithValues: parent.parameters().flattened())
        try MLX.save(arrays: weights, url: srcDir.appending(component: "model.safetensors"))

        let subConfig = try UniversalModelConverter.extractMatryoshkaSubmodel(
            from: srcDir, to: dstDir, granularityRaw: "small"
        )
        #expect(subConfig.hiddenSize < parent.configuration.hiddenSize)
        let loadedWeights = try MLX.loadArrays(url: dstDir.appending(component: "model.safetensors"))
        let child = MatFormerModel(subConfig)
        try child.update(parameters: ModuleParameters.unflattened(loadedWeights), verify: .noUnusedKeys)

        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)
        let parentSliced = try parent.forward(prompt, granularity: .small, cache: nil)
        let childFull = try child.forward(prompt, granularity: .extraLarge, cache: nil)
        eval(parentSliced, childFull)
        let maxDiff = abs(parentSliced - childFull).max().item(Float.self)
        #expect(maxDiff < 1e-4)
    }
}
