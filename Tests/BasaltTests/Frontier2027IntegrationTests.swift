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
            "sparse_copy_bypass.q_proj.weight",
            "levels.0.l0_bridge.proj.weight",
            "model.encoder_engram_0.weight",
            "model.loop_adaln.proj.weight",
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

extension Frontier2027IntegrationTests {
    @Test("extractMatryoshkaSubmodel guards parent/existing destinations and cleans staging on copy failure")
    func extractMatryoshkaDestinationGuardsAndAtomicRollback() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "frontier2027-mat-guards-\(UUID().uuidString)")
        let srcDir = tmp.appending(component: "parent")
        let aliasDir = tmp.appending(component: "parent_alias")
        let populatedDir = tmp.appending(component: "existing_child")
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: populatedDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let parent = try #require(try TinyModel.make(.matformer) as? MatFormerModel)
        let configData = Data(TinyModel.Family.matformer.config.utf8)
        let configURL = srcDir.appending(component: "config.json")
        let weightsURL = srcDir.appending(component: "model.safetensors")
        try configData.write(to: configURL)
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: parent.parameters().flattened()), url: weightsURL)
        try fm.createSymbolicLink(at: aliasDir, withDestinationURL: srcDir)
        let origConfigBytes = try Data(contentsOf: configURL)
        let origWeightsBytes = try Data(contentsOf: weightsURL)

        #expect(throws: BasaltError.self) {
            _ = try UniversalModelConverter.extractMatryoshkaSubmodel(from: srcDir, to: srcDir, granularityRaw: "small")
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalModelConverter.extractMatryoshkaSubmodel(from: srcDir, to: aliasDir, granularityRaw: "small")
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalModelConverter.extractMatryoshkaSubmodel(from: srcDir, to: populatedDir, granularityRaw: "small")
        }

        let unreadableSidecar = srcDir.appending(component: "tokenizer.json")
        try Data("{}".utf8).write(to: unreadableSidecar)
        try fm.setAttributes([.posixPermissions: 0o000], ofItemAtPath: unreadableSidecar.path)
        defer { try? fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: unreadableSidecar.path) }
        let failedChild = tmp.appending(component: "failed_child")
        #expect(throws: BasaltError.self) {
            _ = try UniversalModelConverter.extractMatryoshkaSubmodel(from: srcDir, to: failedChild, granularityRaw: "small")
        }
        #expect(!fm.fileExists(atPath: failedChild.path))
        let leftovers = try fm.contentsOfDirectory(atPath: tmp.path).filter { $0.contains(".staging-") }
        #expect(leftovers.isEmpty)
        #expect(try Data(contentsOf: configURL) == origConfigBytes)
        #expect(try Data(contentsOf: weightsURL) == origWeightsBytes)
    }

    @Test("extractMatryoshkaSubmodel preserves 4-bit affine quantization with layer overrides and reloads through normal loader")
    func extractQuantizedMatryoshkaSubmodelAndReload() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "frontier2027-mat-quant-\(UUID().uuidString)")
        let srcDir = tmp.appending(component: "parent_q4")
        let dstDir = tmp.appending(component: "child_q4_small")
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let (parent, rawJSON) = try Self.writeQuantizedMatFormerFixture(to: srcDir)
        let subConfig = try UniversalModelConverter.extractMatryoshkaSubmodel(
            from: srcDir, to: dstDir, granularityRaw: "custom:0.5,0.5,0.5"
        )
        #expect(subConfig.hiddenSize == 32)
        #expect(subConfig.numHiddenLayers == 1)

        let childConfigData = try Data(contentsOf: dstDir.appending(component: "config.json"))
        let childRaw = try #require(JSONSerialization.jsonObject(with: childConfigData) as? [String: Any])
        let childQuant = try #require(childRaw["quantization"] as? [String: Any])
        #expect(childQuant["bits"] as? Int == 4)
        #expect(childQuant["group_size"] as? Int == 32)
        #expect(childQuant["model.layers.0.mlp.gate_proj"] != nil)
        #expect(childQuant["model.layers.1.mlp.gate_proj"] == nil)

        let baseConfig = try JSONDecoder.json5().decode(BaseConfiguration.self, from: childConfigData)
        let perLayer = try #require(baseConfig.perLayerQuantization)
        let child = try MatFormerModel(configurationData: childConfigData)
        try loadWeights(modelDirectory: dstDir, model: child, perLayerQuantization: perLayer)

        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        let parentSliced = try parent.forward(prompt, granularity: .custom(widthRatio: 0.5, ffnRatio: 0.5, depthRatio: 0.5), cache: nil)
        let childFull = try child.forward(prompt, granularity: .extraLarge, cache: nil)
        eval(parentSliced, childFull)
        #expect(abs(parentSliced - childFull).max().item(Float.self) < 1e-4)
        #expect(MLX.argMax(parentSliced, axis: -1).asArray(Int32.self) == MLX.argMax(childFull, axis: -1).asArray(Int32.self))

        let badDir = tmp.appending(component: "parent_nf4")
        try fm.createDirectory(at: badDir, withIntermediateDirectories: true)
        var badJSON = rawJSON
        badJSON["quantization"] = ["bits": 4, "group_size": 32, "mode": "nf4"]
        try JSONSerialization.data(withJSONObject: badJSON).write(to: badDir.appending(component: "config.json"))
        let badDst = tmp.appending(component: "child_nf4")
        #expect(throws: BasaltError.self) {
            _ = try UniversalModelConverter.extractMatryoshkaSubmodel(from: badDir, to: badDst, granularityRaw: "small")
        }
        #expect(!fm.fileExists(atPath: badDst.path))
    }

    private static func writeQuantizedMatFormerFixture(to srcDir: URL) throws -> (MatFormerModel, [String: Any]) {
        let parentCfg = MatFormerConfiguration {
            $0.hiddenSize = 64
            $0.numHiddenLayers = 2
            $0.intermediateSize = 128
            $0.numAttentionHeads = 4
            $0.numKeyValueHeads = 2
            $0.headDim = 16
            $0.vocabSize = 128
            $0.matformerFactors = [1.0, 0.5]
        }
        let parent = MatFormerModel(parentCfg)
        eval(parent)
        quantize(model: parent) { path, module in
            guard module is Linear else { return nil }
            if path.hasSuffix(".mlp.gate_proj") { return (groupSize: 32, bits: 8, mode: .affine) }
            return (groupSize: 32, bits: 4, mode: .affine)
        }
        eval(parent)
        var rawJSON = try #require(JSONSerialization.jsonObject(with: try JSONEncoder().encode(parentCfg)) as? [String: Any])
        rawJSON["quantization"] = [
            "bits": 4, "group_size": 32, "mode": "affine",
            "model.layers.0.mlp.gate_proj": ["bits": 8, "group_size": 32, "mode": "affine"],
            "model.layers.1.mlp.gate_proj": ["bits": 8, "group_size": 32, "mode": "affine"],
        ] as [String: Any]
        try JSONSerialization.data(withJSONObject: rawJSON, options: [.prettyPrinted, .sortedKeys])
            .write(to: srcDir.appending(component: "config.json"))
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: parent.parameters().flattened()), url: srcDir.appending(component: "model.safetensors"))
        return (parent, rawJSON)
    }
}
