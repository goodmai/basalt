import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Synchronization
import Testing
@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Muse Glimmer MACaQ shared WHT support, converter admission matrix and opt-in --text-only (#1780)", .serialized)
struct MuseGlimmerMACaQTests {
    private struct LayerConfig {
        var outDim: Int = 32
        var inDim: Int = 64
        var bits: Int = 4
        var groupSize: Int = 64
        var mode: QuantizationMode = .affine
        var hadamardBlock: Int = 64
        var seed: Int = 1
    }

    private static func makeMACaQLayer(
        _ cfg: LayerConfig = LayerConfig(),
        preScale: MLXArray,
        bias: MLXArray? = nil,
        rowScale: MLXArray? = nil
    ) -> MACaQQuantizedLinear {
        let count = cfg.outDim * cfg.inDim
        let raw = MLXArray((0 ..< count).map { Float((($0 * 7 + cfg.seed * 13) % 29) - 14) * 0.04 }, [cfg.outDim, cfg.inDim]).asType(.bfloat16)
        let effectiveGroup = cfg.mode == .mxfp4 ? 32 : cfg.groupSize
        let packed: MACaQPackedWeights
        if cfg.mode == .mxfp4 {
            let q = MACaQMath.mxfp4RTNSignedIndex(weight: raw.asType(.float32), exponentOffset: 0)
            let pk = MACaQMath.packMXFP4(sidx: q.sidx, e8m0: q.e8m0)
            packed = MACaQPackedWeights(weight: pk.weight, scales: pk.scales)
        } else {
            let (wq, sc, bi) = MLX.quantized(raw, groupSize: effectiveGroup, bits: cfg.bits, mode: .affine)
            packed = MACaQPackedWeights(weight: wq, scales: sc, biases: bi)
        }
        var spec = MACaQLayerSpec(bits: cfg.bits, groupSize: effectiveGroup, mode: cfg.mode, hadamardBlock: cfg.hadamardBlock)
        spec.hasBias = bias != nil
        spec.scaleDType = cfg.mode == .mxfp4 ? "uint8" : "\(packed.scales.dtype)"
        let layer = MACaQQuantizedLinear(
            packed: packed, bias: bias, preScale: preScale, spec: spec, rowScale: rowScale, activationMode: .fp16)
        layer.train(false)
        eval(layer)
        return layer
    }

    @Test("MuseGlimmerMACaQSupport shares WHT across compatible layers and applies distinct bias and rowScale once")
    func sharedWHTPositiveAndBiasedParity() throws {
        let preValues = (0 ..< 64).map { Float(0.6 + Double($0 % 11) * 0.09) }
        let preA = MLXArray(preValues, [64]).asType(.bfloat16)
        let preB = MLXArray(preValues, [64]).asType(.bfloat16)
        let biasA = MLXArray((0 ..< 32).map { Float($0) * 0.03 - 0.4 }, [32]).asType(.bfloat16)
        let biasB = MLXArray((0 ..< 32).map { Float($0) * -0.02 + 0.25 }, [32]).asType(.bfloat16)
        let rowScale = MLXArray((0 ..< 32).map { Float(0.85 + Double($0 % 7) * 0.05) }, [32]).asType(.bfloat16)

        let layerA = Self.makeMACaQLayer(LayerConfig(bits: 4, seed: 3), preScale: preA, bias: biasA)
        let layerB = Self.makeMACaQLayer(LayerConfig(bits: 4, seed: 5), preScale: preB, bias: biasB)
        let layerSameHandle = Self.makeMACaQLayer(LayerConfig(bits: 3, seed: 7), preScale: preA)
        let layerMXFP4 = Self.makeMACaQLayer(LayerConfig(bits: 4, groupSize: 32, mode: .mxfp4, seed: 9), preScale: preB, bias: biasA, rowScale: rowScale)

        #expect(MuseGlimmerMACaQSupport.canShareWHT(layerA, layerB))
        #expect(MuseGlimmerMACaQSupport.canShareWHT(layerA, layerSameHandle))
        #expect(MuseGlimmerMACaQSupport.canShareWHT(layerA, layerMXFP4))

        let xF32 = MLXArray((0 ..< 128).map { Float(($0 % 23) - 11) * 0.07 }, [1, 2, 64])
        let x2 = xF32.asType(.bfloat16)
        let x9 = MLXArray((0 ..< (9 * 64)).map { Float(($0 % 23) - 11) * 0.07 }, [1, 9, 64]).asType(.bfloat16)
        let sharedF32 = try #require(MuseGlimmerMACaQSupport.sharedWHTInput(xF32, like: layerA))
        let shared2 = try #require(MuseGlimmerMACaQSupport.sharedWHTInput(x2, like: layerA))
        let shared9 = try #require(MuseGlimmerMACaQSupport.sharedWHTInput(x9, like: layerA))
        for (candidate, t2Tol) in [(layerA, Float(5e-3)), (layerB, 5e-3), (layerSameHandle, 5e-3), (layerMXFP4, 2e-2)] {
            let driftF32 = abs(candidate(xF32) - MuseGlimmerMACaQSupport.projectRotated(sharedF32, using: candidate)).max().item(Float.self)
            #expect(driftF32 < 1e-3, "shared WHT T=2 FP32 drift \(driftF32) exceeded tolerance")
            let drift9 = abs(candidate(x9).asType(.float32) - MuseGlimmerMACaQSupport.projectRotated(shared9, using: candidate).asType(.float32)).max().item(Float.self)
            #expect(drift9 < 5e-3, "shared WHT T=9 BF16 drift \(drift9) exceeded tolerance")
            let drift2 = abs(candidate(x2).asType(.float32) - MuseGlimmerMACaQSupport.projectRotated(shared2, using: candidate).asType(.float32)).max().item(Float.self)
            #expect(drift2 < t2Tol, "shared WHT T=2 BF16 drift \(drift2) exceeded tolerance \(t2Tol)")
        }
        let noRowScaleMXFP4 = Self.makeMACaQLayer(LayerConfig(bits: 4, groupSize: 32, mode: .mxfp4, seed: 9), preScale: preB, bias: biasA)
        #expect(abs(MuseGlimmerMACaQSupport.projectRotated(shared9, using: layerMXFP4).asType(.float32) - MuseGlimmerMACaQSupport.projectRotated(shared9, using: noRowScaleMXFP4).asType(.float32)).max().item(Float.self) > 0.05)
    }

    @Test("MuseGlimmerMACaQSupport rejects mismatched preScale, block size, subclass mixes, GGUFLinear inputOrder, and non-fp16 activations")
    func sharedWHTNegativeControls() {
        let preA = MLXArray((0 ..< 64).map { Float(0.75 + Double($0 % 5) * 0.1) }, [64]).asType(.bfloat16)
        let preDiff = MLXArray((0 ..< 64).map { Float(1.15 + Double($0 % 5) * 0.1) }, [64]).asType(.bfloat16)
        let preNaN1 = MLXArray([Float.nan] + Array(repeating: Float(1.0), count: 63), [64]).asType(.float32)
        let preNaN2 = MLXArray([Float.nan] + Array(repeating: Float(1.0), count: 63), [64]).asType(.float32)

        let base = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 64, seed: 1), preScale: preA)
        let diffPre = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 64, seed: 2), preScale: preDiff)
        let diffBlock = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 32, seed: 3), preScale: preA)
        let nanPreA = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 64, seed: 4), preScale: preNaN1)
        let nanPreB = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 64, seed: 5), preScale: preNaN2)
        let w4a8Layer = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 64, seed: 6), preScale: preA)
        w4a8Layer.activationMode = .w4a8
        let trainLayer = Self.makeMACaQLayer(LayerConfig(hadamardBlock: 64, seed: 7), preScale: preA)
        trainLayer.train(true)

        let denseLinear = Linear(64, 32, bias: true)
        let stdQuant = QuantizedLinear(64, 32, bias: true, groupSize: 64, bits: 4, mode: .affine)
        let ggufPermuted = GGUFLinear(type: .q8_0, outputs: 32, inputs: 64, permutedInput: true, hadamardBlock: 64, hasPreScale: true)
        let ggufPlain = GGUFLinear(type: .q8_0, outputs: 32, inputs: 64, permutedInput: false, hadamardBlock: 64, hasPreScale: true)

        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, diffPre))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, diffBlock))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(nanPreA, nanPreB))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, w4a8Layer))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(w4a8Layer, w4a8Layer))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, trainLayer))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, denseLinear))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, stdQuant))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(base, ggufPermuted))
        #expect(!MuseGlimmerMACaQSupport.canShareWHT(ggufPermuted, ggufPlain))

        let x = MLXArray.ones([1, 1, 64], dtype: .bfloat16)
        #expect(MuseGlimmerMACaQSupport.sharedWHTInput(x, like: denseLinear) == nil)
        #expect(MuseGlimmerMACaQSupport.sharedWHTInput(x, like: stdQuant) == nil)
        #expect(MuseGlimmerMACaQSupport.sharedWHTInput(x, like: ggufPermuted) == nil)
        #expect(MuseGlimmerMACaQSupport.sharedWHTInput(x, like: w4a8Layer) == nil)
    }

    @Test("ModelConversionRequest legacy JSON decode, CLI --text-only, ConversionDraft, REST /v1/models/convert and UI wiring (#546)")
    func textOnlyContractCLIRESTAndUIWiring() async throws {
        let legacyJSON = #"{"source":"meta-models/Muse-Glimmer-1.5-30B","output_id":"local/glimmer-4bit","target":"macaq:affine:4:64"}"#
        let legacyReq = try JSONDecoder().decode(ModelConversionRequest.self, from: Data(legacyJSON.utf8))
        #expect(!legacyReq.textOnly)

        let optInJSON = #"{"source":"meta-models/Muse-Glimmer-1.5-30B","output_id":"local/glimmer-text","target":"macaq:affine:3:64","text_only":true,"stream":false}"#
        let optInReq = try JSONDecoder().decode(ModelConversionRequest.self, from: Data(optInJSON.utf8))
        #expect(optInReq.textOnly)
        let roundTrip = try JSONDecoder().decode(ModelConversionRequest.self, from: try JSONEncoder().encode(optInReq))
        #expect(roundTrip.textOnly)

        let cliDefault = try ConvertSubcommand.parse(["org/model", "--to", "macaq:affine:4:64", "--out", "/tmp/out"])
        #expect(!cliDefault.textOnly)
        let cliTextOnly = try ConvertSubcommand.parse(["org/model", "--to", "macaq:affine:4:64", "--out", "/tmp/out", "--text-only"])
        #expect(cliTextOnly.textOnly)
        #expect(throws: (any Error).self) {
            _ = try ConvertSubcommand.parse(["org/model", "--quantize", "affine:4:64", "--out", "/tmp/out", "--text-only"])
        }

        var draft = ConversionDraft(sourceId: "meta-models/Muse-Glimmer-1.5-30B", sourceBytes: 60_000_000_000)
        #expect(!draft.textOnly && !draft.toRequest().textOnly)
        draft.textOnly = true
        draft.refreshSuggestedOutputId()
        #expect(draft.outputId.contains("-text-only"))
        #expect(draft.toRequest().textOnly)

        try await verifyRESTTextOnlySurface()
        try await verifyConvertModelSheetTextOnlyRender(draft: draft)
    }
}

extension MuseGlimmerMACaQTests {
    private final class CaptureConversionService: ModelConversionService {
        let capturedTextOnly = Mutex<Bool?>(nil)

        func plan(source: String, target: QuantizationTarget, budgetGB: Double?, pvTune: Bool, qatRefine: Bool, cacheRoot: URL) async throws -> ModelConversionPlan {
            ModelConversionPlan(sourceId: source, sourceFormat: "dense:bf16", target: target.specString, supportsPVTune: target.supportsPVTune)
        }

        func convert(_ request: ModelConversionRequest, cacheRoot: URL, onProgress: @escaping @Sendable (BasaltCore::ModelConversionProgress) -> Void) async throws -> BasaltCore::ModelConversionResult {
            capturedTextOnly.withLock { $0 = request.textOnly }
            return BasaltCore::ModelConversionResult(outputId: request.outputId, bytesBefore: 1024, bytesAfter: 512, shards: 1)
        }
    }

    private func verifyRESTTextOnlySurface() async throws {
        let service = CaptureConversionService()
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine)
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: service) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock")).withModelHub(hub)
        let app = Application(router: server.makeRouter())

        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/models/convert/plan?source=meta-models/Muse-Glimmer-1.5-30B&target=macaq:affine:4:64&text_only=true",
                method: .get
            ) { res in
                #expect(res.status == .ok)
                let plan = try JSONDecoder().decode(ModelConversionPlan.self, from: Data(res.body.readableBytesView))
                #expect(plan.warnings.contains { $0.localizedCaseInsensitiveContains("text-only") })
            }
            try await client.execute(
                uri: "/v1/models/convert/plan?source=meta-models/Muse-Glimmer-1.5-30B&target=macaq:affine:4:64&text_only=invalid",
                method: .get
            ) { res in
                #expect(res.status == .badRequest)
            }
            for query in ["budget_gb=1e300", "budget_gb=nan", "budget_gb=-1", "budget_gb=1&budget_gb=2",
                          "text_only=true&text_only=false", "pv_tune=bad", "qat_refine=bad",
                          "target=affine:8:64&text_only=1"] {
                try await client.execute(uri: "/v1/models/convert/plan?source=meta-models/Muse-Glimmer-1.5-30B&\(query)", method: .get) { res in
                    #expect(res.status == .badRequest)
                }
            }
            var req = ModelConversionRequest(
                source: "meta-models/Muse-Glimmer-1.5-30B",
                outputId: "local/glimmer-text",
                target: .macaqAffine(bits: 4, groupSize: 64),
                stream: false)
            req.textOnly = true
            let body = try JSONEncoder().encode(req)
            try await client.execute(
                uri: "/v1/models/convert",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(bytes: body)
            ) { res in
                #expect(res.status == .ok)
            }
        }
        #expect(service.capturedTextOnly.withLock { $0 } == true)
    }

    static func writeTinyGlimmerCheckpoint(
        family: TinyModel.Family,
        to dir: URL,
        extraConfig: [String: Any] = [:],
        extraWeights: [String: MLXArray] = [:]
    ) throws -> [String: MLXArray] {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var cfg = try #require(JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        for (k, v) in extraConfig { cfg[k] = v }
        let cfgData = try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys])
        try cfgData.write(to: dir.appending(component: "config.json"))
        try Data(#"{"eos_token":"<|eot|>"}"#.utf8).write(to: dir.appending(component: "tokenizer_config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: dir.appending(component: "tokenizer.json"))
        let model = try family.model(cfgData)
        try model.prepare()
        eval(model)
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) })
        for (k, v) in extraWeights { weights[k] = v }
        try MLX.save(arrays: weights, url: dir.appending(component: "model.safetensors"))
        return weights
    }

    private func loadAllSafetensors(in dir: URL) throws -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for file in try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) where file.pathExtension == "safetensors" {
            for (k, v) in try loadArrays(url: file) { out[k] = v }
        }
        return out
    }
}

extension MuseGlimmerMACaQTests {
    @Test("UniversalModelConverter preserves VLM on textOnly=false, strips vision & reloads text-only via LLMTypeRegistry on textOnly=true")
    func glimmerVLMAndTextOnlyConversionMatrix() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "glimmer-conv-\(UUID().uuidString)")
        let srcDir = root.appending(component: "src-vlm")
        let vlmOut = root.appending(component: "out-vlm-macaq4")
        let textOut = root.appending(component: "out-text-macaq3")
        let mxfp4Out = root.appending(component: "out-text-mxfp4")
        let affineOut = root.appending(component: "out-text-affine4")
        defer { try? FileManager.default.removeItem(at: root) }

        _ = try Self.writeTinyGlimmerCheckpoint(family: .museGlimmer, to: srcDir)

        let vlmReq = ModelConversionRequest(
            source: srcDir.path, outputId: "local/glimmer-vlm-macaq4",
            target: .macaqAffine(bits: 4, groupSize: 64), stream: false)
        let vlmRes = try await UniversalModelConverter.convertToDirectory(request: vlmReq, sourceURL: srcDir, outputURL: vlmOut) { _ in }
        #expect(vlmRes.shards >= 1 && vlmRes.bytesAfter > 0)
        try await verifyPreservedVLMOutput(at: vlmOut)

        for (target, outDir) in [
            (QuantizationTarget.macaqAffine(bits: 3, groupSize: 64), textOut),
            (QuantizationTarget.macaqMXFP4, mxfp4Out),
            (QuantizationTarget.affine(bits: 4, groupSize: 64), affineOut),
        ] {
            var req = ModelConversionRequest(source: srcDir.path, outputId: "local/glimmer-text", target: target, stream: false)
            req.textOnly = true
            _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: outDir) { _ in }
            try await verifyTextOnlyReload(at: outDir, isMACaQ: target != .affine(bits: 4, groupSize: 64))
        }

        let affineToMACaQ = ModelConversionRequest(
            source: affineOut.path, outputId: "local/glimmer-repacked",
            target: .macaqMXFP4, stream: false)
        let repackedDir = root.appending(component: "out-from-affine")
        _ = try await UniversalModelConverter.convertToDirectory(request: affineToMACaQ, sourceURL: affineOut, outputURL: repackedDir) { _ in }
        try await verifyTextOnlyReload(at: repackedDir, isMACaQ: true)

        let badTargetReq = ModelConversionRequest(source: srcDir.path, outputId: "local/bad", target: .qtip(bpw: 2.5), stream: false)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: badTargetReq, sourceURL: srcDir, outputURL: root.appending(component: "bad-out")) { _ in }
        }
    }

    private func verifyPreservedVLMOutput(at dir: URL) async throws {
        let cfgData = try Data(contentsOf: dir.appending(component: "config.json"))
        let cfgJSON = try #require(JSONSerialization.jsonObject(with: cfgData) as? [String: Any])
        #expect(cfgJSON["model_type"] as? String == MuseGlimmerTextModel.multimodalModelType)
        #expect(cfgJSON["vision_config"] != nil && cfgJSON["text_config"] != nil)
        #expect(FileManager.default.fileExists(atPath: dir.appending(component: "tokenizer.json").path))

        let weights = try loadAllSafetensors(in: dir)
        #expect(weights.keys.contains { $0.hasPrefix("vision_tower.") })
        #expect(weights.keys.contains { $0.hasPrefix("vision_adapter.") })
        #expect(weights.keys.contains { $0.hasPrefix("vision_projection.") })

        let manifest = try #require(try MACaQNativeLoader.manifest(in: dir))
        await MLXInferenceEngine.registerAliases()
        let created = try await VLMTypeRegistry.shared.createModel(configuration: cfgData, modelType: MuseGlimmerTextModel.multimodalModelType)
        let vlm = try #require(created as? MuseGlimmerVLM)
        try MACaQNativeLoader.install(manifest.modules, in: vlm)
        try GlimmerVocabularyQuantizationTests.installAffine(in: vlm, from: dir)
        try vlm.update(parameters: ModuleParameters.unflattened(vlm.sanitize(weights: weights)), verify: [.all])
        try vlm.prepare()
        eval(vlm)
        try GlimmerVocabularyQuantizationTests.verify(vlm.languageModel, weights: weights, prefix: "language_model.")
        let attn0 = vlm.languageModel.model.layers[0].selfAttention
        let mlp0 = vlm.languageModel.model.layers[0].mlp
        #expect(MuseGlimmerMACaQSupport.canShareWHT(attn0.queryProj, attn0.keyProj))
        #expect(MuseGlimmerMACaQSupport.canShareWHT(attn0.queryProj, attn0.valueProj))
        #expect(MuseGlimmerMACaQSupport.canShareWHT(attn0.queryProj, attn0.gateProj))
        #expect(MuseGlimmerMACaQSupport.canShareWHT(mlp0.gateProj, mlp0.upProj))
    }

    private func verifyTextOnlyReload(at dir: URL, isMACaQ: Bool) async throws {
        let cfgData = try Data(contentsOf: dir.appending(component: "config.json"))
        let cfgJSON = try #require(JSONSerialization.jsonObject(with: cfgData) as? [String: Any])
        #expect(cfgJSON["model_type"] as? String == MuseGlimmerTextModel.modelType)
        #expect(cfgJSON["vision_config"] == nil && cfgJSON["text_config"] == nil)
        #expect(FileManager.default.fileExists(atPath: dir.appending(component: "tokenizer.json").path))
        #expect(FileManager.default.fileExists(atPath: dir.appending(component: "tokenizer_config.json").path))

        let decodedCfg = try MuseGlimmerTextConfiguration.decodeFlexible(from: cfgData)
        #expect(decodedCfg.layerTypes == ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"])
        #expect(decodedCfg.layerRopeTheta == [500_000.0, 500_000.0, 500_000.0, 0.0])
        #expect(abs(decodedCfg.qkScaleFactor - 3.87) < 1e-4)
        #expect(abs(decodedCfg.outputMultiplier - 0.19611613) < 1e-5)
        #expect(abs(decodedCfg.finalLogitSoftcapping - 20.0) < 1e-4)

        let weights = try loadAllSafetensors(in: dir)
        #expect(weights.keys.allSatisfy { !$0.contains("vision") })
        #expect(weights["model.layers.0.input_layernorm.weight"] != nil)

        await MLXInferenceEngine.registerAliases()
        #expect(!(await VLMTypeRegistry.shared.contains(MuseGlimmerTextModel.modelType)))
        let raw = try await LLMTypeRegistry.shared.createModel(configuration: cfgData, modelType: MuseGlimmerTextModel.modelType)
        let model = try #require(raw as? MuseGlimmerTextModel)
        if isMACaQ {
            let manifest = try #require(try MACaQNativeLoader.manifest(in: dir))
            try MACaQNativeLoader.install(manifest.modules, in: model)
        }
        try GlimmerVocabularyQuantizationTests.installAffine(in: model, from: dir)
        try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: weights)), verify: [.all])
        if isMACaQ { try GlimmerVocabularyQuantizationTests.verify(model, weights: weights, prefix: "") }
        try model.prepare()
        eval(model)
        let logits = model(LMInput.Text(tokens: MLXArray([Int32(3), 17, 42]).reshaped(1, 3)), cache: nil, state: nil).logits
        #expect(isFinite(logits.asType(.float32)).all().item(Bool.self))
    }
}

extension MuseGlimmerMACaQTests {
    @Test("UniversalModelConverter preserves bias != nil, globalScale and refuses --text-only on non-Glimmer sources")
    func preservesBiasGlobalScaleAndRefusesNonGlimmerTextOnly() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "glimmer-bias-\(UUID().uuidString)")
        let srcDir = root.appending(component: "src-bias")
        let affineDir = root.appending(component: "mid-affine")
        let unscaledOut = root.appending(component: "out-mxfp4-unscaled")
        let scaledOut = root.appending(component: "out-mxfp4-scaled")
        defer { try? FileManager.default.removeItem(at: root) }

        let extraBias = MLXArray((0 ..< 64).map { Float($0) * 0.01 - 0.3 }, [64]).asType(.bfloat16)
        _ = try Self.writeTinyGlimmerCheckpoint(
            family: .museGlimmerText, to: srcDir,
            extraConfig: ["attention_bias": true],
            extraWeights: ["model.layers.0.self_attn.q_proj.bias": extraBias])

        let toAffine = ModelConversionRequest(source: srcDir.path, outputId: "local/mid-affine", target: .affine(bits: 4, groupSize: 64), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: toAffine, sourceURL: srcDir, outputURL: affineDir) { _ in }

        let unscaledReq = ModelConversionRequest(source: affineDir.path, outputId: "local/unscaled", target: .macaqMXFP4, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: unscaledReq, sourceURL: affineDir, outputURL: unscaledOut) { _ in }

        var affWeights = try loadAllSafetensors(in: affineDir)
        affWeights["model.layers.0.self_attn.q_proj.global_scale"] = MLXArray(Float(2.0))
        try MLX.save(arrays: affWeights, url: affineDir.appending(component: "model.safetensors"))

        let req = ModelConversionRequest(source: affineDir.path, outputId: "local/bias-mxfp4", target: .macaqMXFP4, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: affineDir, outputURL: scaledOut) { _ in }
        let manifest = try #require(try MACaQNativeLoader.manifest(in: scaledOut))
        #expect(manifest.modules["model.layers.0.self_attn.q_proj"]?.hasBias == true)
        let scaledW = try loadAllSafetensors(in: scaledOut)
        let savedBias = try #require(scaledW["model.layers.0.self_attn.q_proj.bias"])
        #expect(abs(savedBias.asType(.float32) - extraBias.asType(.float32)).max().item(Float.self) < 1e-2)
        let unscaledW = try loadAllSafetensors(in: unscaledOut)
        let scale0 = try #require(unscaledW["model.layers.0.self_attn.q_proj.scales"]).asType(.float32).mean().item(Float.self)
        let scale1 = try #require(scaledW["model.layers.0.self_attn.q_proj.scales"]).asType(.float32).mean().item(Float.self)
        #expect(scale1 > scale0)

        let qwenDir = root.appending(component: "qwen-src")
        try FileManager.default.createDirectory(at: qwenDir, withIntermediateDirectories: true)
        let qwen = try TinyModel.make(.qwen3Small)
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: qwen.parameters().flattened()), url: qwenDir.appending(component: "model.safetensors"))
        var qCfg = try #require(JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        qCfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: qCfg).write(to: qwenDir.appending(component: "config.json"))
        var nonGlimmerReq = ModelConversionRequest(source: qwenDir.path, outputId: "local/qwen-text", target: .affine(bits: 4, groupSize: 64), stream: false)
        nonGlimmerReq.textOnly = true
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: nonGlimmerReq, sourceURL: qwenDir, outputURL: root.appending(component: "out-qwen")) { _ in }
        }
    }

    @Test("UniversalModelConverter converts Glimmer GGUF Q8_0 using GGUFGlimmerRowPermutation.inverseInterleavedQKRows and rejects unsupported GGUF types")
    func ggufQ8SourceUninterleavesQKAndRejectsUnsupportedTypes() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "glimmer-gguf-\(UUID().uuidString)")
        let srcDir = root.appending(component: "src-gguf")
        let outDir = root.appending(component: "out-gguf-macaq4")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        try Data(TinyModel.Family.museGlimmerText.config.utf8).write(to: srcDir.appending(component: "config.json"))
        try Data(#"{"eos_token":"<|eot|>"}"#.utf8).write(to: srcDir.appending(component: "tokenizer_config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: srcDir.appending(component: "tokenizer.json"))

        let ref = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let ggufURL = srcDir.appending(component: "model.gguf")
        try writeTinyGlimmerGGUF(from: ref, to: ggufURL, quantType: .q8_0)

        let req = ModelConversionRequest(source: ggufURL.path, outputId: "local/gguf-macaq4", target: .macaqAffine(bits: 4, groupSize: 64), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: ggufURL, outputURL: outDir) { _ in }
        try await verifyTextOnlyReload(at: outDir, isMACaQ: true)

        let badGGUF = srcDir.appending(component: "bad.gguf")
        try writeTinyGlimmerGGUF(from: ref, to: badGGUF, quantType: .q2K)
        let badReq = ModelConversionRequest(source: badGGUF.path, outputId: "local/bad-gguf", target: .macaqAffine(bits: 4, groupSize: 64), stream: false)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: badReq, sourceURL: badGGUF, outputURL: root.appending(component: "bad-out")) { _ in }
        }
    }
}

extension MuseGlimmerMACaQTests {
    @Test("UniversalModelConverter rejects duplicate, aliased, missing, non-finite, and escaping symlink Glimmer inputs and allows contained Hub snapshots")
    func admissionGuardsRejectMaliciousInputsAndAcceptHubBlobs() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "glimmer-guard-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let dupDir = root.appending(component: "dup")
        let baseWeights = try Self.writeTinyGlimmerCheckpoint(family: .museGlimmerText, to: dupDir)
        try MLX.save(arrays: ["model.norm.weight": baseWeights["model.norm.weight"]!], url: dupDir.appending(component: "extra.safetensors"))
        try await expectGlimmerRejected(src: dupDir, out: root.appending(component: "out-dup"))

        let aliasDir = root.appending(component: "alias")
        _ = try Self.writeTinyGlimmerCheckpoint(
            family: .museGlimmerText, to: aliasDir,
            extraWeights: ["language_model.model.norm.weight": baseWeights["model.norm.weight"]!])
        try await expectGlimmerRejected(src: aliasDir, out: root.appending(component: "out-alias"))

        let missingDir = root.appending(component: "missing")
        var truncated = baseWeights
        truncated.removeValue(forKey: "model.layers.0.self_attn.q_proj.weight")
        try FileManager.default.createDirectory(at: missingDir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.museGlimmerText.config.utf8).write(to: missingDir.appending(component: "config.json"))
        try MLX.save(arrays: truncated, url: missingDir.appending(component: "model.safetensors"))
        try await expectGlimmerRejected(src: missingDir, out: root.appending(component: "out-missing"))

        let nanDir = root.appending(component: "nan")
        _ = try Self.writeTinyGlimmerCheckpoint(
            family: .museGlimmerText, to: nanDir,
            extraWeights: ["model.norm.weight": MLXArray([Float.nan] + Array(repeating: Float(0.0), count: 63), [64])])
        try await expectGlimmerRejected(src: nanDir, out: root.appending(component: "out-nan"))

        let badMetaDir = root.appending(component: "bad-meta")
        try FileManager.default.createDirectory(at: badMetaDir, withIntermediateDirectories: true)
        var badCfg = try #require(JSONSerialization.jsonObject(with: Data(TinyModel.Family.museGlimmerText.config.utf8)) as? [String: Any])
        badCfg["qk_scale_factor"] = -1.0
        try JSONSerialization.data(withJSONObject: badCfg, options: [.sortedKeys]).write(to: badMetaDir.appending(component: "config.json"))
        try MLX.save(arrays: baseWeights, url: badMetaDir.appending(component: "model.safetensors"))
        try await expectGlimmerRejected(src: badMetaDir, out: root.appending(component: "out-bad-meta"))

        let escDir = root.appending(component: "escape")
        let outside = root.appending(component: "outside.safetensors")
        try FileManager.default.createDirectory(at: escDir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.museGlimmerText.config.utf8).write(to: escDir.appending(component: "config.json"))
        try MLX.save(arrays: baseWeights, url: outside)
        try FileManager.default.createSymbolicLink(at: escDir.appending(component: "model.safetensors"), withDestinationURL: outside)
        try await expectGlimmerRejected(src: escDir, out: root.appending(component: "out-escape"))

        try await verifyContainedHubSnapshotAccepted(root: root, baseWeights: baseWeights)
    }

    private func expectGlimmerRejected(src: URL, out: URL) async throws {
        let req = ModelConversionRequest(source: src.path, outputId: "local/reject", target: .macaqAffine(bits: 4, groupSize: 64), stream: false)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: out) { _ in }
        }
        #expect(!FileManager.default.fileExists(atPath: out.path))
    }

    private func verifyContainedHubSnapshotAccepted(root: URL, baseWeights: [String: MLXArray]) async throws {
        let repo = root.appending(component: "models--meta-models--tiny-glimmer")
        let blobs = repo.appending(component: "blobs")
        let snap = repo.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        let stagedBlob = blobs.appending(component: "sha256-weights.safetensors")
        let weightBlob = blobs.appending(component: "sha256-weights")
        let cfgBlob = blobs.appending(component: "sha256-config")
        try MLX.save(arrays: baseWeights, url: stagedBlob)
        try FileManager.default.moveItem(at: stagedBlob, to: weightBlob)
        try Data(TinyModel.Family.museGlimmerText.config.utf8).write(to: cfgBlob)
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/sha256-weights")
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "config.json").path, withDestinationPath: "../../blobs/sha256-config")

        let out = root.appending(component: "out-hub")
        let req = ModelConversionRequest(source: snap.path, outputId: "local/hub-ok", target: .macaqAffine(bits: 4, groupSize: 64), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: snap, outputURL: out) { _ in }
        #expect(FileManager.default.fileExists(atPath: out.appending(component: "config.json").path))
        var st = Darwin.stat()
        #expect(Darwin.lstat(out.path, &st) == 0 && (st.st_mode & 0o777) == 0o700)
        let siblings = try FileManager.default.contentsOfDirectory(atPath: root.path)
        #expect(siblings.allSatisfy { !$0.hasPrefix(".basalt-glimmer-stage-") })
    }

    private func writeTinyGlimmerGGUF(from model: MuseGlimmerTextModel, to url: URL, quantType: GGMLType) throws {
        let map = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let cfg = model.configuration
        var tensors: [GGUFImportTests.Tensor] = [
            .init(name: "token_embd.weight", type: .f32, dims: [64, 256], bytes: GGUFImportTests.floats(map["model.embed_tokens.weight"]!.asType(.float32).asArray(Float.self))),
            .init(name: "output_norm.weight", type: .f32, dims: [64], bytes: GGUFImportTests.floats(map["model.norm.weight"]!.asType(.float32).asArray(Float.self))),
            .init(name: "output.weight", type: .f32, dims: [64, 256], bytes: GGUFImportTests.floats(map["lm_head.weight"]!.asType(.float32).asArray(Float.self))),
        ]
        let blockPairs: [(String, String, Bool, Int?)] = [
            ("attn_norm.weight", "input_layernorm.weight", true, nil),
            ("post_attention_norm.weight", "post_attention_layernorm.weight", true, nil),
            ("ffn_norm.weight", "pre_feedforward_layernorm.weight", true, nil),
            ("post_ffw_norm.weight", "post_feedforward_layernorm.weight", true, nil),
            ("attn_q.weight", "self_attn.q_proj.weight", false, cfg.attentionHeads),
            ("attn_k.weight", "self_attn.k_proj.weight", false, cfg.kvHeads),
            ("attn_v.weight", "self_attn.v_proj.weight", false, nil),
            ("attn_output.weight", "self_attn.o_proj.weight", false, nil),
            ("attn_gate.weight", "self_attn.gate_proj.weight", false, nil),
            ("ffn_gate.weight", "mlp.gate_proj.weight", false, nil),
            ("ffn_up.weight", "mlp.up_proj.weight", false, nil),
            ("ffn_down.weight", "mlp.down_proj.weight", false, nil),
        ]
        for layer in 0 ..< cfg.hiddenLayers {
            let usesRoPE = cfg.layerRopeTheta[layer] > 0
            for (ggufName, suffix, centered, qkHeads) in blockPairs {
                var arr = try #require(map["model.layers.\(layer).\(suffix)"]).asType(.float32)
                if let heads = qkHeads, usesRoPE {
                    let cols = arr.dim(1)
                    arr = arr.reshaped(heads, 2, cfg.headDimensions / 2, cols).transposed(0, 2, 1, 3).reshaped(heads * cfg.headDimensions, cols)
                }
                var vals = arr.asArray(Float.self)
                if centered { vals = vals.map { $0 + 1.0 } }
                let dims = arr.ndim == 1 ? [arr.dim(0)] : [arr.dim(1), arr.dim(0)]
                if arr.ndim == 2, quantType == .q8_0 {
                    let encoded = try GGUFKQuantEncoderCore.encode(vals, as: .q8_0)
                    tensors.append(.init(name: "blk.\(layer).\(ggufName)", type: .q8_0, dims: dims, bytes: Array(encoded)))
                } else if arr.ndim == 2, quantType == .q2K {
                    let zeros = [UInt8](repeating: 0, count: (arr.size / 256) * GGMLType.q2K.block.bytes)
                    tensors.append(.init(name: "blk.\(layer).\(ggufName)", type: .q2K, dims: dims, bytes: zeros))
                } else {
                    tensors.append(.init(name: "blk.\(layer).\(ggufName)", type: .f32, dims: dims, bytes: GGUFImportTests.floats(vals)))
                }
            }
        }
        try GGUFImportTests.gguf(tensors).write(to: url)
    }
}
