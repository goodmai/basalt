import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum HYV4FlashParityQuantMode: String, CaseIterable, Sendable {
    case affine4G64 = "affine:4:64"
    case mxfp4 = "mxfp4"
    case nvfp4 = "nvfp4"

    var quantMode: QuantizationMode {
        switch self {
        case .affine4G64: .affine
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        }
    }

    var groupSize: Int {
        switch self {
        case .affine4G64: 64
        case .mxfp4: 32
        case .nvfp4: 16
        }
    }

    var requiredInCols: Int {
        switch self {
        case .affine4G64: 64
        case .mxfp4, .nvfp4: 32
        }
    }
}

private enum HYV4FlashParitySupport {
    static let samplePrompt: [Int32] = [3, 17, 42, 9, 61, 25, 88, 12]

    static func quantizeAndBuildReference(
        quantizedModel: Module,
        referenceModel: Module,
        mode: HYV4FlashParityQuantMode
    ) -> Int {
        var qUpdates: [(String, Module)] = []
        var refUpdates: [(String, Module)] = []
        for (path, module) in quantizedModel.namedModules() where !path.isEmpty {
            guard !MACaQRefiner.isExcludedTargetPath(path),
                  !HYV4FlashConverterPolicyCore.isProtectedWeightKey(path) else { continue }
            if let pair = quantizeLinearPair(module, path: path, mode: mode) {
                qUpdates.append((path, pair.quantized))
                refUpdates.append((path, pair.reference))
            } else if let pair = quantizeSwitchPair(module, mode: mode) {
                qUpdates.append((path, pair.quantized))
                refUpdates.append((path, pair.reference))
            }
        }
        PHMAdapterApplicator.updateLeafModules(in: quantizedModel, updates: qUpdates)
        PHMAdapterApplicator.updateLeafModules(in: referenceModel, updates: refUpdates)
        MLXInferenceEngine.settle(quantizedModel)
        MLXInferenceEngine.settle(referenceModel)
        return qUpdates.count
    }

    private static func quantizeLinearPair(
        _ module: Module,
        path: String,
        mode: HYV4FlashParityQuantMode
    ) -> (quantized: Module, reference: Module)? {
        guard ObjectIdentifier(type(of: module)) == ObjectIdentifier(Linear.self),
              let linear = module as? Linear,
              WeightConverter.isLinearPath(path + ".weight", rank: 2, allowBareExperts: true),
              linear.weight.dim(1).isMultiple(of: mode.requiredInCols) else { return nil }
        let (wq, scales, biases, globalScale) = encodeWeight(linear.weight, mode: mode)
        let qMod = QuantizedLinear(
            weight: wq, bias: linear.bias, scales: scales, biases: biases,
            groupSize: mode.groupSize, bits: 4, mode: mode.quantMode, globalScale: globalScale
        )
        let spec = BaseConfiguration.Quantization(groupSize: mode.groupSize, bits: 4, mode: mode.quantMode)
        let deq = UniversalSourceReader.dequantizeWithGlobalScale(
            wq, scales: scales, biases: biases, globalScale: globalScale, quantization: spec, dtype: linear.weight.dtype
        )
        return (qMod, Linear(weight: deq, bias: linear.bias))
    }

    private static func quantizeSwitchPair(
        _ module: Module,
        mode: HYV4FlashParityQuantMode
    ) -> (quantized: Module, reference: Module)? {
        guard ObjectIdentifier(type(of: module)) == ObjectIdentifier(SwitchLinear.self),
              let sw = module as? SwitchLinear else { return nil }
        let params = Dictionary(uniqueKeysWithValues: sw.parameters().flattened())
        guard let weight = params["weight"], weight.ndim == 3,
              weight.dim(2).isMultiple(of: mode.requiredInCols) else { return nil }
        let bias = params["bias"]
        let (wq, scales, biases, globalScale) = encodeWeight(weight, mode: mode)
        let qMod = QuantizedSwitchLinear(
            weight: wq, scales: scales, biases: biases, bias: bias,
            inputDims: weight.dim(2), outputDims: weight.dim(1), numExperts: weight.dim(0),
            groupSize: mode.groupSize, bits: 4, mode: mode.quantMode, globalScale: globalScale
        )
        let spec = BaseConfiguration.Quantization(groupSize: mode.groupSize, bits: 4, mode: mode.quantMode)
        let deq = UniversalSourceReader.dequantizeWithGlobalScale(
            wq, scales: scales, biases: biases, globalScale: globalScale, quantization: spec, dtype: weight.dtype
        )
        let refMod = SwitchLinear(
            inputDims: weight.dim(2), outputDims: weight.dim(1), numExperts: weight.dim(0),
            weight: deq, bias: bias
        )
        return (qMod, refMod)
    }

    private static func encodeWeight(
        _ weight: MLXArray,
        mode: HYV4FlashParityQuantMode
    ) -> (wq: MLXArray, scales: MLXArray, biases: MLXArray?, globalScale: MLXArray?) {
        if mode == .nvfp4 {
            let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(weight)
            return (wq, scales, nil, globalScale)
        }
        let (wq, scales, biases) = MLX.quantized(weight, groupSize: mode.groupSize, bits: 4, mode: mode.quantMode)
        return (wq, scales, biases, nil)
    }

    static func stepByStepLogits(_ model: any LanguageModel, tokens: MLXArray) throws -> MLXArray {
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        var slices: [MLXArray] = []
        slices.reserveCapacity(tokens.dim(1))
        for idx in 0 ..< tokens.dim(1) {
            let step = model(LMInput.Text(tokens: tokens[0..., idx ..< (idx + 1)]), cache: cache, state: state)
            slices.append(step.logits)
            state = step.state
        }
        return concatenated(slices, axis: 1)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func relativeL2Error(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = lhs.asType(.float32) - rhs.asType(.float32)
        let num = sqrt(sum(diff * diff))
        let den = sqrt(sum(rhs.asType(.float32) * rhs.asType(.float32))) + Float(1e-6)
        let rel = num / den
        eval(rel)
        return rel.item(Float.self)
    }
}

@Suite("W45HYV4FlashRegistryAndParityTests", .serialized)
struct W45HYV4FlashRegistryAndParityTests {
    @Test("TinyModel.make(.hyV4Flash) builds cleanly with all 6 subsystems, decodes deterministically, and passes dense parity (#228)")
    func tinyFixtureBuildsDecodesAndMatchesDenseParity() throws {
        #expect(TinyModel.Family.hyV4Flash.decodesTokenByToken)
        let model = try TinyModel.make(.hyV4Flash)
        model.train(false)
        let hyV4 = try #require(model as? HYV4FlashModel)
        #expect(hyV4.model.layers[0].selfAttn.compressedIndexer != nil)
        #expect(hyV4.model.layers[0].selfAttn.numHeads == 4 && hyV4.model.layers[1].selfAttn.numHeads == 8)
        #expect(hyV4.model.layers[0].hcAttnLayer != nil && hyV4.model.hcHead != nil)
        #expect((hyV4.model.layers[1].mlp as? HYV4FlashLatentMoE)?.swigluLimit == 10.0)
        #expect(hyV4.model.layers[0].engramLayer == nil && hyV4.model.layers[1].engramLayer != nil)
        #expect(hyV4.vit != nil && hyV4.dfly != nil)

        let prompt = TinyModel.tokens("hy4.1 flash")
        let decodedA = try LookupFixture.baseline(model, prompt: prompt, maxTokens: 6)
        let decodedB = try LookupFixture.baseline(try TinyModel.make(.hyV4Flash), prompt: prompt, maxTokens: 6)
        #expect(decodedA.count == 6 && decodedA == decodedB)

        let ids = MLXArray(HYV4FlashParitySupport.samplePrompt)[.newAxis]
        let fullA = model(LMInput.Text(tokens: ids), cache: nil, state: nil).logits
        let steppedA = try HYV4FlashParitySupport.stepByStepLogits(model, tokens: ids)
        eval(fullA, steppedA)
        #expect(fullA.shape == [1, HYV4FlashParitySupport.samplePrompt.count, 256])
        #expect(all(isFinite(fullA)).item(Bool.self) && all(isFinite(steppedA)).item(Bool.self))

        var statelessCfg = hyV4.config
        statelessCfg.engram = nil
        statelessCfg.slidingWindow = 16
        let stateless = withRandomState(MLXRandom.RandomState(seed: 18210)) { HYV4FlashModel(statelessCfg) }
        stateless.train(false)
        let denseFull = stateless(LMInput.Text(tokens: ids), cache: nil, state: nil).logits
        let denseStepped = try HYV4FlashParitySupport.stepByStepLogits(stateless, tokens: ids)
        eval(denseFull, denseStepped)
        #expect(HYV4FlashParitySupport.greedyTokens(denseFull) == HYV4FlashParitySupport.greedyTokens(denseStepped))
        #expect(HYV4FlashParitySupport.maxAbsDiff(denseFull, denseStepped) <= 2e-3)
    }

    @Test(
        "TinyModel.make(.hyV4Flash) passes #228 quantized-vs-dequantized parity across affine:4:64, mxfp4, and nvfp4",
        arguments: HYV4FlashParityQuantMode.allCases
    )
    func tinyFixturePassesQuantizedParity(mode: HYV4FlashParityQuantMode) throws {
        let qModel = try TinyModel.make(.hyV4Flash)
        let refModel = try TinyModel.make(.hyV4Flash)
        qModel.train(false)
        refModel.train(false)

        let replaced = HYV4FlashParitySupport.quantizeAndBuildReference(
            quantizedModel: qModel,
            referenceModel: refModel,
            mode: mode
        )
        #expect(replaced > 0, "expected quantizable projections on .hyV4Flash for \(mode.rawValue)")

        let ids = MLXArray(HYV4FlashParitySupport.samplePrompt)[.newAxis]
        let qFull = qModel(LMInput.Text(tokens: ids), cache: nil, state: nil).logits
        let refFull = refModel(LMInput.Text(tokens: ids), cache: nil, state: nil).logits
        let qStepped = try HYV4FlashParitySupport.stepByStepLogits(qModel, tokens: ids)
        let refStepped = try HYV4FlashParitySupport.stepByStepLogits(refModel, tokens: ids)
        eval(qFull, refFull, qStepped, refStepped)

        for (label, actual, expected) in [("full", qFull, refFull), ("stepped", qStepped, refStepped)] {
            #expect(all(isFinite(actual)).item(Bool.self) && all(isFinite(expected)).item(Bool.self))
            #expect(
                HYV4FlashParitySupport.greedyTokens(actual) == HYV4FlashParitySupport.greedyTokens(expected),
                "\(mode.rawValue) \(label): quantized vs dequantized token mismatch"
            )
            let relErr = HYV4FlashParitySupport.relativeL2Error(actual, expected)
            let maxDiff = HYV4FlashParitySupport.maxAbsDiff(actual, expected)
            #expect(relErr.isFinite && relErr <= 2e-2, "\(mode.rawValue) \(label): relErr \(relErr) > 2e-2")
            #expect(maxDiff.isFinite && maxDiff <= 5e-2, "\(mode.rawValue) \(label): maxDiff \(maxDiff) > 5e-2")
        }
    }

    @Test(
        "All Hy4.1-Flash aliases require native KV and advertise only verified decoder paths",
        arguments: HYV4FlashModel.supportedModelTypes
    )
    func modelCapabilitiesAndAliasesSupportHYV4Flash(alias: String) throws {
        let caps = try #require(ModelCapabilities.of(modelType: alias))
        #expect(!caps.allows(.mtp))
        #expect(caps.allows(.promptCacheReuse))
        #expect(caps.allows(.grammarJumpForward))
        #expect(!caps.allows(.kvQuantization))
        #expect(!caps.allows(.kvZones))
        #expect(ModelFamilyAliases.llmModelTypes.contains(alias))
        #expect(ModelFamilyAliases.vlmModelTypes.contains(alias))
        do {
            try ModelCapabilities.refuseUnverifiedKVBits(.q8, modelType: alias, path: "hy41-config.json")
            Issue.record("Accepted an unverified quantized KV cache")
        } catch BasaltError.modelConfigurationInvalid(_, let reason) {
            #expect(reason.contains(alias))
            #expect(reason.contains("no verified quantized KV cache"))
        }
    }

    @Test("All configuration aliases are loadable through both model registries")
    func inferenceEngineRegistersHYV4FlashAliases() async {
        await MLXInferenceEngine.registerAliases()
        let aliases = HYV4FlashModel.supportedModelTypes
        #expect(Set(aliases) == HYV4FlashConfiguration.supportedModelTypes)
        #expect(aliases.count == 5)
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: aliases)
        #expect(loadable == aliases)
        for alias in aliases {
            #expect(await VLMTypeRegistry.shared.contains(alias))
        }
    }

    @Test(
        "KVCacheGeometry uses the expanded per-tier shapes retained by HYV4FlashAttention",
        arguments: HYV4FlashModel.supportedModelTypes
    )
    func kvCacheGeometryMatchesExpandedDimensions(alias: String) throws {
        let config: [String: Any] = [
            "model_type": alias,
            "num_hidden_layers": 42,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "hidden_size": 3072,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
        ]
        let geom = try #require(KVCacheGeometry(config: config))
        #expect(geom.keyElementsPerToken == Double(12 * 32 * 256))
        #expect(geom.elementsPerToken == Double(12 * 32 * 512))
        #expect(geom.bytes(tokens: TokenCount(1)).rawValue == (12 * 32 + 30 * 64) * 512 * 2)

        let hybridWrapper: [String: Any] = [
            "model_type": alias,
            "text_config": [
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "hidden_size": 128,
                "kv_lora_rank": 64,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 16,
                "swa_num_attention_heads": 8,
                "use_compressed_indexer": true,
                "index_topk": 8,
                "index_head_dim": 16,
                "sliding_window": 8,
                "layer_types": ["deepseek_sparse_attention", "sliding_attention", "deepseek_sparse_attention", "sliding_attention"],
            ],
        ]
        let hybridGeom = try #require(KVCacheGeometry(config: hybridWrapper))
        #expect(hybridGeom.keyElementsPerToken == Double(2 * 4 * 32))
        #expect(hybridGeom.elementsPerToken == Double(2 * (4 * 48 + 16 + 6)))
        #expect(hybridGeom.windowedElementsPerToken == Double(2 * 8 * 48))
        let bytes = hybridGeom.bytes(tokens: TokenCount(19))
        #expect(bytes.rawValue == 2 * (19 * 428 + 8 * 768))
        #expect(hybridGeom.maxTokens(fitting: bytes, kvPrecision: .q4).rawValue == 19)
        #expect(hybridGeom.conversionPeakBytes(tokens: TokenCount(19), kvPrecision: .q4) == bytes)
        #expect(hybridGeom.window == 8)
    }

    @Test("MACaQRefiner.isExcludedTargetPath protects HYV4Flash iHC, learnable sink, Engram, ViT, and lm_head weights")
    func macaqRefinerProtectsHYV4FlashSensitiveWeights() {
        let protectedPaths = [
            "hc_attn_layer.hc_pre.hc_base",
            "model.layers.0.hc_attn_layer.hc_pre.hc_base",
            "learnable_sink_param",
            "model.layers.0.self_attn.learnable_sink_param",
            "engram_layer.multi_head_embedding",
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            "vit.blocks.0.attn.qkv",
            "vit.blocks.0.attn.qkv.weight",
            "lm_head",
            "lm_head.weight",
        ]
        for path in protectedPaths {
            #expect(MACaQRefiner.isExcludedTargetPath(path), "\(path) must be protected by MACaQRefiner")
        }
        let quantizablePaths = [
            "model.layers.0.self_attn.q_a_proj.weight",
            "model.layers.1.mlp.routed_expert_down_proj.weight",
            "model.layers.1.mlp.experts.gate_up_proj",
        ]
        for path in quantizablePaths {
            #expect(!MACaQRefiner.isExcludedTargetPath(path), "\(path) must remain quantizable")
        }
    }

    @Test("WeightConverter recognizes bare stacked HYV4Flash experts and SourceLayout enables allowsBareStackedExperts")
    func weightConverterRecognizesBareStackedHYV4FlashExperts() throws {
        #expect(WeightConverter.isLinearPath("model.layers.1.mlp.experts.gate_up_proj", allowBareExperts: true))
        #expect(WeightConverter.isLinearPath("model.layers.1.mlp.experts.gate_up_proj", rank: 3, allowBareExperts: true))
        #expect(WeightConverter.isLinearPath("model.layers.1.mlp.experts.down_proj", rank: 3, allowBareExperts: true))
        #expect(!WeightConverter.isLinearPath("model.layers.1.mlp.experts.gate_up_proj", allowBareExperts: false))

        let root = FileManager.default.temporaryDirectory.appendingPathComponent("hy41-layout-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for alias in HYV4FlashModel.supportedModelTypes {
            let dir = root.appendingPathComponent(alias)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let rawConfig: [String: Any] = ["model_type": alias]
            let configData = try JSONSerialization.data(withJSONObject: rawConfig)
            try configData.write(to: dir.appendingPathComponent("config.json"))
            try save(
                arrays: ["model.layers.1.mlp.experts.gate_up_proj": MLXArray.zeros([2, 16, 8], dtype: .float32)],
                url: dir.appendingPathComponent("model.safetensors")
            )
            let layout = try SourceLayout(directory: dir, config: rawConfig, configData: configData)
            #expect(layout.allowsBareStackedExperts, "SourceLayout must allow bare stacked experts for \(alias)")
        }
    }
}

extension W45HYV4FlashRegistryAndParityTests {
    @Test("HF catalog recognizes all Hy4.1-Flash aliases without pipeline tags", arguments: HYV4FlashModel.supportedModelTypes)
    func catalogReadinessAndModality(alias: String) {
        let entry = HFRepoSnapshotEntry(id: "local/test", metadata: HFRepoMetadata(modelType: alias.uppercased()))
        #expect(entry.modality == .imageTextToText)
        #expect(HFReadinessClassifier.knownGoTypes.contains(alias))
        #expect(HFReadinessClassifier.isSupportedFamily(entry: entry))
        #expect(HFReadinessClassifier.classify(entry: entry) == .go)
    }
}
