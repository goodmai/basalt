import BasaltCore
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference
@testable import BasaltServer

@Suite("Flux3KleinRealTextEncoderAndVAE", .serialized)
struct Flux3KleinRealTextEncoderAndVAETests {
    @Test("Nested BFL/mflux config decoding and BFL key mapping")
    func bflConfigAndKeyMapping() throws {
        let mfluxJSON = Flux3RealTestFixtures.sampleMFluxConfigJSON
        let cfg = try JSONDecoder().decode(Flux3KleinConfiguration.self, from: mfluxJSON).validated()
        #expect(cfg.innerDim == 3072 && cfg.numAttentionHeads == 24 && cfg.attentionHeadDim == 128)
        #expect(cfg.numLayers == 5 && cfg.numSingleLayers == 28 && cfg.jointAttentionDim == 20480)
        #expect(cfg.imageRopeScale == 0.5 && cfg.flowMap == true && abs(cfg.flowAlpha - 6.93) < 1e-5)
        #expect(cfg.textEncoderLayers == [4, 8, 12, 16, 20, 24, 28, 32] && cfg.textPadMultiple == 80 && cfg.textMaxTokens == 8192)
        #expect(Flux3KleinSanitizer.mapTransformerKey("emb_in.image.weight") == "x_embedders.image.weight")
        #expect(Flux3KleinSanitizer.mapTransformerKey("txt_in.scales") == "context_embedder.scales")
        #expect(Flux3KleinSanitizer.mapTransformerKey("time_in.in_layer.weight") == "timestep_embedder.linear_1.weight")
        #expect(Flux3KleinSanitizer.mapTransformerKey("ref_time_in.out_layer.weight") == "target_timestep_embedder.linear_2.weight")
        #expect(Flux3KleinSanitizer.mapTransformerKey("early_stream_modulations.txt.lin.weight") == "early_stream_modulations.txt.linear.weight")
        #expect(Flux3KleinSanitizer.mapTransformerKey("content_mode_blocks.image.0.norm.query_norm.scale") == "mode_blocks.image.0.attn.norm_q.weight")
        #expect(Flux3KleinSanitizer.mapTransformerKey("single_blocks.3.mlp_in.biases") == "single_transformer_blocks.3.ff.linear_in.biases")
        #expect(Flux3KleinSanitizer.mapTransformerKey("final_layer.image.adaLN_modulation.1.weight") == "norm_out.linear.weight")
        #expect(Flux3KleinSanitizer.mapTransformerKey("final_layer.image.linear.weight") == "proj_out.weight")
        #expect(Flux3KleinSanitizer.mapQuantizationModulePath("single_blocks.0.q_proj") == "single_transformer_blocks.0.attn.to_q")
    }

    @Test("HF Hub snapshots-to-blobs symlinks load while escaping symlinks fail closed")
    func hfHubSymlinkContainment() throws {
        let mfluxJSON = Flux3RealTestFixtures.sampleMFluxConfigJSON
        let hubRoot = FileManager.default.temporaryDirectory.appending(component: "flux3-hub-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: hubRoot) }
        let blobsDir = hubRoot.appending(component: "blobs")
        let snapDir = hubRoot.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)
        try mfluxJSON.write(to: blobsDir.appending(component: "abc123"))
        try FileManager.default.createSymbolicLink(atPath: snapDir.appending(component: "config.json").path, withDestinationPath: "../../blobs/abc123")
        #expect(Flux3KleinConfiguration.isContainedOrHubBlob(snapDir.appending(component: "config.json"), under: snapDir))
        #expect(try Flux3KleinConfiguration.load(from: snapDir).innerDim == 3072)
        #expect(Flux3KleinLoader.isRealFlux3Directory(snapDir))

        let outside = FileManager.default.temporaryDirectory.appending(component: "flux3-outside-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: outside) }
        try mfluxJSON.write(to: outside)
        let escapeDir = FileManager.default.temporaryDirectory.appending(component: "flux3-escape-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: escapeDir) }
        try FileManager.default.createDirectory(at: escapeDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: escapeDir.appending(component: "config.json").path, withDestinationPath: outside.path)
        #expect(!Flux3KleinConfiguration.isContainedOrHubBlob(escapeDir.appending(component: "config.json"), under: escapeDir))
        #expect(throws: BasaltError.self) { _ = try Flux3KleinConfiguration.load(from: escapeDir) }
    }

    @Test("Flux3NormOut shift-before-scale order and scaled RoPE IDs")
    func normOutAndScaledRoPE() throws {
        let normOut = Flux3NormOut(dim: 4)
        var wArr = [Float](repeating: 0, count: 32)
        for i in 0 ..< 4 { wArr[i * 4 + i] = 1.0 }
        for i in 0 ..< 4 { wArr[(4 + i) * 4 + i] = 2.0 }
        try normOut.update(parameters: ModuleParameters.unflattened([("linear.weight", MLXArray(wArr, [8, 4]))]), verify: .all)
        let x = MLXArray([Float(1), Float(2), Float(3), Float(4)], [1, 1, 4])
        let cond = MLXArray([Float(1), Float(1), Float(1), Float(1)], [1, 4])
        let actual = normOut(x, conditioning: cond)
        let sVal = Float(1.0 / (1.0 + exp(-1.0)))
        let expected = [Float(1), Float(2), Float(3), Float(4)].map { v in
            ((v - Float(2.5)) / sqrt(Float(1.25) + 1e-6)) * (1.0 + 2.0 * sVal) + sVal
        }
        eval(actual)
        let got = actual.reshaped(-1).asArray(Float.self)
        let maxErr = zip(got, expected).map { abs($0 - $1) }.max() ?? 1.0
        #expect(maxErr < 1e-4)

        let ids = Flux3PosEmbed.buildImageIDs(height: 2, width: 2, ropeScale: 0.5, streamIndex: 0, referenceAxis: -2)
        eval(ids)
        #expect(ids.asArray(Float.self) == [0, 0, 0, -2, 0, 0, 0.5, -2, 0, 0.5, 0, -2, 0, 0.5, 0.5, -2])
    }

    @Test("Inferred 4-bit mflux DiT loads strictly and matches reference forward")
    func inferred4BitDiTParity() throws {
        let (dir, refModel, cfg) = try Flux3RealTestFixtures.writeMFlux4BitDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(Flux3KleinLoader.isRealFlux3Directory(dir))
        let loadedCfg = try Flux3KleinConfiguration.load(from: dir)
        let (loadedModel, report) = try Flux3KleinLoader.loadTransformer(directory: dir, config: loadedCfg)
        #expect(report.zeroRandomParameters)
        let lat = MLXRandom.normal([1, 4, cfg.inChannels], dtype: .float32, key: MLXRandom.key(77))
        let txt = MLXRandom.normal([1, 2, cfg.jointAttentionDim], dtype: .float32, key: MLXRandom.key(78))
        let cond = Flux3ForwardRequest.Conditioning(targetTimestep: MLXArray([Float(0.25)]))
        let req = Flux3ForwardRequest(
            hiddenStates: lat,
            imgIDs: Flux3PosEmbed.buildImageIDs(height: 2, width: 2, ropeScale: 0.5),
            encoderHiddenStates: txt,
            txtIDs: Flux3PosEmbed.buildTextIDs(length: 2),
            timestep: MLXArray([Float(0.5)]),
            conditioning: cond
        )
        let outLoaded = loadedModel.predictVelocity(req).asType(.float32)
        let outRef = refModel.predictVelocity(req).asType(.float32)
        eval(outLoaded, outRef)
        #expect(outLoaded.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(Float(max(abs(outLoaded - outRef)).item(Float.self)) < 1e-4)
    }

    @Test("Qwen3-VL text encoder padding mask isolation, block-concatenated taps, and 4-bit load parity")
    func textEncoderMaskTapsAnd4BitLoad() throws {
        #expect(Flux3KleinTextEncoderLoader.formatChatMLPrompt("red car") == "<|im_start|>user\nred car<|im_end|>\n<|im_start|>assistant\n")
        let (rootDir, refEnc, teCfg) = try Flux3RealTestFixtures.write4BitTextEncoderDirectory()
        defer { try? FileManager.default.removeItem(at: rootDir) }

        let loadedEnc = try #require(try Flux3KleinTextEncoderLoader.loadIfPresent(in: rootDir))
        let tokensA: [Int32] = [3, 9, 14]
        let tokensB: [Int32] = [7, 19, 22]

        let (featNoPad, _) = loadedEnc.extractFeatures(
            tokenIDs: tokensA, tapLayers: [1, 2], padMultiple: 1, maxTokens: 32, expectedFeatureDim: teCfg.hiddenSize * 2
        )
        let (featPad8, _) = loadedEnc.extractFeatures(
            tokenIDs: tokensA, tapLayers: [1, 2], padMultiple: 8, maxTokens: 32, expectedFeatureDim: teCfg.hiddenSize * 2
        )
        #expect(featNoPad.shape == [1, 3, teCfg.hiddenSize * 2])
        #expect(featPad8.shape == [1, 8, teCfg.hiddenSize * 2])
        let realSliceDiff = Float(max(abs(featPad8[0..., ..<3, 0...] - featNoPad)).item(Float.self))
        #expect(realSliceDiff < 1e-4)

        let (refFeat, _) = refEnc.extractFeatures(
            tokenIDs: tokensA, tapLayers: [1, 2], padMultiple: 8, maxTokens: 32, expectedFeatureDim: teCfg.hiddenSize * 2
        )
        let parityDiff = Float(max(abs(featPad8 - refFeat)).item(Float.self))
        #expect(parityDiff < 1e-4)

        let (featB, _) = loadedEnc.extractFeatures(
            tokenIDs: tokensB, tapLayers: [1, 2], padMultiple: 8, maxTokens: 32, expectedFeatureDim: teCfg.hiddenSize * 2
        )
        let promptDiff = Float(max(abs(featPad8 - featB)).item(Float.self))
        #expect(promptDiff > 1e-3)

        let (h1Only, _) = loadedEnc.extractFeatures(
            tokenIDs: tokensA, tapLayers: [1], padMultiple: 1, maxTokens: 32, expectedFeatureDim: teCfg.hiddenSize
        )
        let (h2Only, _) = loadedEnc.extractFeatures(
            tokenIDs: tokensA, tapLayers: [2], padMultiple: 1, maxTokens: 32, expectedFeatureDim: teCfg.hiddenSize
        )
        let blockDiff1 = Float(max(abs(featNoPad[0..., 0..., ..<teCfg.hiddenSize] - h1Only)).item(Float.self))
        let blockDiff2 = Float(max(abs(featNoPad[0..., 0..., teCfg.hiddenSize...] - h2Only)).item(Float.self))
        #expect(blockDiff1 < 1e-5 && blockDiff2 < 1e-5)
    }
}

extension Flux3KleinRealTextEncoderAndVAETests {
    @Test("Flux3KleinVAELoader handles OHWI mflux, OIHW BFL ae.safetensors, ambiguous [O,3,3,3] Conv2d, 1x1 mid-attn, and bn norm")
    func vaeOHWIAndBFLNativeOIHWParity() throws {
        let modelCfg = Flux3RealTestFixtures.tinyMFluxConfig()
        let (ohwiDir, refVAE, refMean, refVar) = try Flux3RealTestFixtures.writeFlux3VAEDirectory(asBFLNativeOIHW: false)
        defer { try? FileManager.default.removeItem(at: ohwiDir) }
        let (loadedOHWI, normOHWI, isRealOHWI) = try Flux3KleinVAELoader.loadVAEIfPresent(
            directory: ohwiDir, externalDecoderDirectory: nil, modelConfig: modelCfg
        )
        #expect(isRealOHWI)
        let unwrappedNorm = try #require(normOHWI)
        let sampleImg = MLXRandom.uniform(0.0 ..< 1.0, [1, 16, 16, 3], key: MLXRandom.key(91))
        let encRef = refVAE.encode(sampleImg)
        let encOHWI = loadedOHWI.encode(sampleImg)
        eval(encRef, encOHWI, unwrappedNorm.mean, unwrappedNorm.std)
        #expect(Float(max(abs(encRef - encOHWI)).item(Float.self)) < 1e-4)
        #expect(Float(max(abs(unwrappedNorm.mean.reshaped(-1) - refMean)).item(Float.self)) < 1e-5)
        let expectedStd = sqrt(refVar + Float(1e-4))
        #expect(Float(max(abs(unwrappedNorm.std.reshaped(-1) - expectedStd)).item(Float.self)) < 1e-5)

        let (oihwDir, _, _, _) = try Flux3RealTestFixtures.writeFlux3VAEDirectory(asBFLNativeOIHW: true)
        defer { try? FileManager.default.removeItem(at: oihwDir) }
        let (loadedOIHW, normOIHW, isRealOIHW) = try Flux3KleinVAELoader.loadVAEIfPresent(
            directory: oihwDir, externalDecoderDirectory: nil, modelConfig: modelCfg
        )
        #expect(isRealOIHW && normOIHW != nil)
        let encOIHW = loadedOIHW.encode(sampleImg)
        let decRef = refVAE.decode(encRef, includeAlpha: false, tileLatentSize: Int.max)
        let decOIHW = loadedOIHW.decode(encOIHW, includeAlpha: false, tileLatentSize: Int.max)
        eval(encOIHW, decRef, decOIHW)
        #expect(Float(max(abs(encRef - encOIHW)).item(Float.self)) < 1e-4)
        #expect(Float(max(abs(decRef - decOIHW)).item(Float.self)) < 1e-4)

        let mixedEntries: [(key: String, tensor: MLXArray)] = [
            ("dec_conv_in.weight", MLXArray.zeros([16, 3, 3, 4])),
            ("dec_conv_out.weight", MLXArray.zeros([3, 16, 3, 3])),
        ]
        let expected: [String: MLXArray] = [
            "dec_conv_in.weight": MLXArray.zeros([16, 3, 3, 4]),
            "dec_conv_out.weight": MLXArray.zeros([3, 3, 3, 16]),
        ]
        #expect(throws: BasaltError.self) {
            _ = try Flux3KleinVAELoader.inferConv2dTranspose(entries: mixedEntries, expected: expected, path: "mixed")
        }
    }

    @Test("Flux3KleinSynthesizer full real-component E2E (text encoder + 4-bit DiT + Flux2 VAE) and ImagesController")
    func fullSynthesizerAndControllerE2E() async throws {
        let dir = try Flux3RealTestFixtures.writeFullPipelineDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let synth = try await ImageSynthesizerLoader.load(identifier: "black-forest-labs/flux-3-image-klein", directory: dir)
        let flux3 = try #require(synth as? Flux3KleinSynthesizer)
        #expect(await flux3.hasLoadedTextEncoder)
        #expect(flux3.loadedRealVAE)
        let probe = try await ImageSynthesizerLoader.probeImageSynthesizer(synth)
        #expect(!probe.imageData.isEmpty)

        let controller = ImagesController(synthesizer: synth)
        let router = Router()
        controller.add(to: router.group("/v1"))
        let app = Application(router: router)
        try await app.test(.router) { client in
            let genBody = #"{"model":"black-forest-labs/flux-3-image-klein","prompt":"ceramic mug on oak table","size":"64x64","steps":2}"#
            let genRes = try await client.execute(
                uri: "/v1/images/generations",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: genBody)
            )
            #expect(genRes.status == .ok)
            let editPayload = try JSONSerialization.data(withJSONObject: [
                "model": "black-forest-labs/flux-3-image-klein",
                "prompt": "change mug color to cobalt blue",
                "size": "64x64",
                "steps": 2,
                "image": probe.imageData.base64EncodedString(),
            ])
            let editRes = try await client.execute(
                uri: "/v1/images/edits",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(data: editPayload)
            )
            #expect(editRes.status == .ok)
        }
        await flux3.unload()
    }

    @Test(
        "Real FLUX.3-Klein 4-bit Metal generation writes visually verifiable PNG",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_E2E"] == "1"
            && (ProcessInfo.processInfo.environment["BASALT_E2E_FLUX3_KLEIN_PATH"] ?? "").isEmpty == false)
    )
    func realFlux3KleinMetalGeneration() async throws {
        let env = ProcessInfo.processInfo.environment
        let modelPath = try #require(env["BASALT_E2E_FLUX3_KLEIN_PATH"])
        let outPath = env["BASALT_E2E_FLUX3_OUT_PNG"] ?? "/tmp/flux3_klein_real_task.png"
        let prompt = env["BASALT_E2E_FLUX3_PROMPT"]
            ?? "A photorealistic close-up photograph of a red ceramic coffee mug resting on a sunlit rustic oak wooden table beside a brass pocket watch, soft warm morning window light, shallow depth of field, sharp focus."
        let size = Int(env["BASALT_E2E_FLUX3_SIZE"] ?? "512") ?? 512
        let steps = Int(env["BASALT_E2E_FLUX3_STEPS"] ?? "16") ?? 16

        let t0 = ContinuousClock.now
        let synth = try await ImageSynthesizerLoader.load(
            identifier: "black-forest-labs/flux-3-image-klein",
            directory: URL(fileURLWithPath: modelPath)
        )
        let flux3 = try #require(synth as? Flux3KleinSynthesizer)
        let loadElapsed = ContinuousClock.now - t0
        #expect(await flux3.hasLoadedTextEncoder)
        #expect(flux3.loadedRealVAE)
        #expect(flux3.strictLoadReport?.zeroRandomParameters == true)

        var genCfg = ImageGenerationConfig(guidanceScale: 1.0, seed: 42)
        genCfg.previewEverySteps = 0
        let request = try ImageGenerationRequest(
            model: "black-forest-labs/flux-3-image-klein",
            prompt: prompt,
            dimensions: ImageDimensions(width: size, height: size),
            steps: steps,
            outputFormat: .png,
            config: genCfg
        )
        let tGen = ContinuousClock.now
        let stream = try await flux3.generate(request)
        var artifact: ImageCompletedArtifact?
        for try await event in stream {
            if case .completed(let done) = event {
                artifact = done
            }
        }
        let genElapsed = ContinuousClock.now - tGen
        let finalArtifact = try #require(artifact)
        try finalArtifact.imageData.write(to: URL(fileURLWithPath: outPath), options: .atomic)
        let decoded = try ImagePNGCodec.decode(finalArtifact.imageData, targetWidth: size, targetHeight: size)
        let rgb = decoded[0..., 0..., 0 ..< 3].asType(.float32).asArray(Float.self)
        #expect(rgb.allSatisfy { $0.isFinite })
        let meanVal = rgb.reduce(0, +) / Float(max(1, rgb.count))
        let stdVal = (rgb.reduce(0) { $0 + ($1 - meanVal) * ($1 - meanVal) } / Float(max(1, rgb.count))).squareRoot()
        print("REAL_FLUX3_KLEIN load=\(loadElapsed) gen=\(genElapsed) size=\(size)x\(size) steps=\(steps) png_bytes=\(finalArtifact.imageData.count) rgb_mean=\(meanVal) rgb_std=\(stdVal) out=\(outPath)")
        #expect(stdVal > 0.05 && meanVal > 0.02 && meanVal < 0.98)
        await flux3.unload()
    }
}

private enum Flux3RealTestFixtures {
    static let sampleMFluxConfigJSON = Data("""
        {
          "format_version": 1,
          "model": "flux-3-image-klein",
          "quantization": null,
          "torch_dtype": "bfloat16",
          "dit": {
            "hidden": 3072,
            "heads": 24,
            "depth": 5,
            "depth_single": 28,
            "mlp_ratio": 3.0,
            "axes_dim": [32, 32, 32, 32],
            "theta": 10000,
            "in_channels": {"image": 128, "image_cond": 128, "text": 20480},
            "image_rope_scale": 0.5,
            "flow_map": true
          },
          "text_encoder": {"layers": [4, 8, 12, 16, 20, 24, 28, 32], "pad_multiple": 80, "max_tokens": 8192},
          "sampler": {"steps": 16, "guidance": null, "alpha": 6.93}
        }
        """.utf8)

    static func tinyMFluxConfig() -> Flux3KleinConfiguration {
        Flux3KleinConfiguration {
            $0.inChannels = 32
            $0.condInChannels = 32
            $0.numLayers = 1
            $0.numSingleLayers = 1
            $0.attentionHeadDim = 32
            $0.numAttentionHeads = 2
            $0.jointAttentionDim = 64
            $0.timestepChannels = 32
            $0.mlpRatio = 1.0
            $0.axesDimsRope = [8, 8, 8, 8]
            $0.ropeTheta = 10_000.0
            $0.imageRopeScale = 0.5
            $0.flowMap = true
            $0.textEncoderLayers = [1, 2]
            $0.textPadMultiple = 4
            $0.textMaxTokens = 64
        }
    }

    static func tinyTextEncoderConfig() -> Flux3KleinTextEncoderConfig {
        var cfg = Flux3KleinTextEncoderConfig()
        cfg.vocabSize = 64
        cfg.hiddenSize = 32
        cfg.intermediateSize = 64
        cfg.numHiddenLayers = 2
        cfg.numAttentionHeads = 2
        cfg.numKeyValueHeads = 1
        cfg.headDim = 16
        cfg.padTokenID = 0
        return cfg
    }

    static func writeMFlux4BitDirectory() throws -> (URL, Flux3KleinModel, Flux3KleinConfiguration) {
        let root = FileManager.default.temporaryDirectory.appending(component: "flux3-mflux4-\(UUID().uuidString)")
        let tfDir = root.appending(component: "transformer")
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        let cfg = tinyMFluxConfig()
        let rootCfg: [String: Any] = [
            "format_version": 1,
            "model": "flux-3-image-klein",
            "quantization": NSNull(),
            "timestep_channels": cfg.timestepChannels,
            "dit": [
                "hidden": cfg.innerDim,
                "heads": cfg.numAttentionHeads,
                "depth": cfg.numLayers,
                "depth_single": cfg.numSingleLayers,
                "mlp_ratio": cfg.mlpRatio,
                "axes_dim": cfg.axesDimsRope,
                "theta": cfg.ropeTheta,
                "in_channels": ["image": cfg.inChannels, "image_cond": cfg.condInChannels, "text": cfg.jointAttentionDim],
                "image_rope_scale": cfg.imageRopeScale,
                "flow_map": cfg.flowMap,
            ],
            "text_encoder": ["layers": cfg.textEncoderLayers, "pad_multiple": cfg.textPadMultiple, "max_tokens": cfg.textMaxTokens],
            "sampler": ["steps": 4, "alpha": cfg.flowAlpha],
        ]
        try JSONSerialization.data(withJSONObject: rootCfg, options: [.sortedKeys]).write(to: root.appending(component: "config.json"))
        let model = withRandomState(MLXRandom.RandomState(seed: 12594)) { Flux3KleinModel(cfg) }
        quantize(model: model, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            guard let lin = mod as? Linear else { return false }
            return lin.weight.dim(1).isMultiple(of: 32)
        }
        eval(model)
        var arrays: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() {
            arrays[toBFLKey(k)] = v
        }
        try MLX.save(arrays: arrays, url: tfDir.appending(component: "0.safetensors"))
        return (root, model, cfg)
    }

    static func write4BitTextEncoderDirectory() throws -> (URL, Flux3KleinQwen3TextEncoder, Flux3KleinTextEncoderConfig) {
        let root = FileManager.default.temporaryDirectory.appending(component: "flux3-te4-\(UUID().uuidString)")
        let teDir = root.appending(component: "text_encoder")
        try FileManager.default.createDirectory(at: teDir, withIntermediateDirectories: true)
        let teCfg = tinyTextEncoderConfig()
        let teJSON: [String: Any] = [
            "model_type": "qwen3_vl",
            "text_config": [
                "vocab_size": teCfg.vocabSize,
                "hidden_size": teCfg.hiddenSize,
                "intermediate_size": teCfg.intermediateSize,
                "num_hidden_layers": teCfg.numHiddenLayers,
                "num_attention_heads": teCfg.numAttentionHeads,
                "num_key_value_heads": teCfg.numKeyValueHeads,
                "head_dim": teCfg.headDim,
                "rms_norm_eps": teCfg.rmsNormEps,
                "rope_theta": teCfg.ropeTheta,
                "pad_token_id": Int(teCfg.padTokenID),
            ],
        ]
        try JSONSerialization.data(withJSONObject: teJSON, options: [.sortedKeys]).write(to: teDir.appending(component: "config.json"))
        let enc = withRandomState(MLXRandom.RandomState(seed: 12595)) { Flux3KleinQwen3TextEncoder(teCfg) }
        quantize(model: enc, groupSize: 32, bits: 4, mode: .affine) { _, mod in
            guard let lin = mod as? Linear else { return false }
            return lin.weight.dim(1).isMultiple(of: 32)
        }
        eval(enc)
        var arrays: [String: MLXArray] = ["rotary_emb.inv_freq": MLXArray.ones([teCfg.headDim / 2])]
        for (k, v) in enc.parameters().flattened() {
            arrays[k] = v
        }
        try MLX.save(arrays: arrays, url: teDir.appending(component: "0.safetensors"))
        return (root, enc, teCfg)
    }

    static func writeFlux3VAEDirectory(asBFLNativeOIHW: Bool) throws -> (URL, DiffusionAutoencoderKL, MLXArray, MLXArray) {
        let root = FileManager.default.temporaryDirectory.appending(component: "flux3-vae-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var vaeCfg = DiffusionVAEConfig(
            inChannels: 3, outChannels: 3, latentChannels: 8,
            blockOutChannels: [8, 8, 16, 16], layersPerBlock: 1, normNumGroups: 8
        )
        vaeCfg.doubleZ = true
        vaeCfg.decoderLayersPerBlock = 2
        vaeCfg.scalingFactor = 1.0
        vaeCfg.shiftFactor = 0.0
        vaeCfg.useQuantConv = true
        vaeCfg.usePostQuantConv = true
        vaeCfg.asymmetricDownsamplePadding = true
        let refVAE = withRandomState(MLXRandom.RandomState(seed: 12596)) { DiffusionAutoencoderKL(vaeCfg) }
        eval(refVAE)
        let meanArr = MLXArray((0 ..< 32).map { Float($0) * 0.02 - 0.3 })
        let varArr = MLXArray((0 ..< 32).map { Float(0.5) + Float($0) * 0.01 })
        var arrays: [String: MLXArray] = ["bn.running_mean": meanArr, "bn.running_var": varArr]
        for (k, v) in refVAE.parameters().flattened() {
            let outKey = asBFLNativeOIHW ? toBFLVAEKey(k, numLevels: 4) : toDiffusersVAEKey(k)
            if k.hasSuffix(".weight"), v.ndim == 4, asBFLNativeOIHW {
                arrays[outKey] = v.transposed(0, 3, 1, 2)
            } else if k.contains("_mid_attn.to_"), k.hasSuffix(".weight"), v.ndim == 2 {
                arrays[outKey] = v.reshaped(v.dim(0), v.dim(1), 1, 1)
            } else {
                arrays[outKey] = v
            }
        }
        if asBFLNativeOIHW {
            try MLX.save(arrays: arrays, url: root.appending(component: "ae.safetensors"))
        } else {
            let vaeDir = root.appending(component: "vae")
            try FileManager.default.createDirectory(at: vaeDir, withIntermediateDirectories: true)
            try MLX.save(arrays: arrays, url: vaeDir.appending(component: "0.safetensors"))
        }
        return (root, refVAE, meanArr, varArr)
    }

    static func writeFullPipelineDirectory() throws -> URL {
        let (root, _, _) = try writeMFlux4BitDirectory()
        let (teTmp, _, _) = try write4BitTextEncoderDirectory()
        defer { try? FileManager.default.removeItem(at: teTmp) }
        try FileManager.default.copyItem(at: teTmp.appending(component: "text_encoder"), to: root.appending(component: "text_encoder"))
        let (vaeTmp, _, _, _) = try writeFlux3VAEDirectory(asBFLNativeOIHW: false)
        defer { try? FileManager.default.removeItem(at: vaeTmp) }
        try FileManager.default.copyItem(at: vaeTmp.appending(component: "vae"), to: root.appending(component: "vae"))
        return root
    }
}

extension Flux3RealTestFixtures {
    private static func toBFLKey(_ key: String) -> String {
        var k = key
        let prefixRules: [(String, String)] = [
            ("x_embedders.", "emb_in."),
            ("context_embedder.", "txt_in."),
            ("timestep_embedder.linear_1.", "time_in.in_layer."),
            ("timestep_embedder.linear_2.", "time_in.out_layer."),
            ("target_timestep_embedder.linear_1.", "ref_time_in.in_layer."),
            ("target_timestep_embedder.linear_2.", "ref_time_in.out_layer."),
            ("norm_out.linear.", "final_layer.image.adaLN_modulation.1."),
            ("proj_out.", "final_layer.image.linear."),
            ("mode_blocks.", "content_mode_blocks."),
            ("single_transformer_blocks.", "single_blocks."),
        ]
        for (src, dst) in prefixRules where k.hasPrefix(src) {
            k = dst + k.dropFirst(src.count)
            break
        }
        if k.hasPrefix("early_stream_modulations.") || k.hasPrefix("single_stream_modulations.") {
            k = k.replacingOccurrences(of: ".linear.", with: ".lin.")
        }
        let subRules: [(String, String)] = [
            (".attn.to_q.", ".q_proj."),
            (".attn.to_k.", ".k_proj."),
            (".attn.to_v.", ".v_proj."),
            (".attn.to_out.", ".attn_out."),
            (".attn.norm_q.weight", ".norm.query_norm.scale"),
            (".attn.norm_k.weight", ".norm.key_norm.scale"),
            (".ff.linear_in.", ".mlp_in."),
            (".ff.linear_out.", ".mlp_out."),
        ]
        for (src, dst) in subRules {
            k = k.replacingOccurrences(of: src, with: dst)
        }
        return k
    }

    private static func toDiffusersVAEKey(_ key: String) -> String {
        let prefixRules: [(String, String)] = [
            ("enc_conv_in.", "encoder.conv_in."),
            ("down_blocks.", "encoder.down_blocks."),
            ("enc_mid_res1.", "encoder.mid_block.resnets.0."),
            ("enc_mid_res2.", "encoder.mid_block.resnets.1."),
            ("enc_mid_attn.", "encoder.mid_block.attentions.0."),
            ("enc_norm_out.", "encoder.conv_norm_out."),
            ("enc_conv_out.", "encoder.conv_out."),
            ("dec_conv_in.", "decoder.conv_in."),
            ("dec_mid_res1.", "decoder.mid_block.resnets.0."),
            ("dec_mid_res2.", "decoder.mid_block.resnets.1."),
            ("dec_mid_attn.", "decoder.mid_block.attentions.0."),
            ("up_blocks.", "decoder.up_blocks."),
            ("dec_norm_out.", "decoder.conv_norm_out."),
            ("dec_conv_out.", "decoder.conv_out."),
        ]
        var out = key
        for (src, dst) in prefixRules where out.hasPrefix(src) {
            out = dst + out.dropFirst(src.count)
            break
        }
        out = out.replacingOccurrences(of: ".downsample.", with: ".downsamplers.0.conv.")
        out = out.replacingOccurrences(of: ".upsample.", with: ".upsamplers.0.conv.")
        return out
    }

    private static func toBFLVAEKey(_ key: String, numLevels: Int) -> String {
        let prefixRules: [(String, String)] = [
            ("quant_conv.", "encoder.quant_conv."),
            ("post_quant_conv.", "decoder.post_quant_conv."),
            ("enc_conv_in.", "encoder.conv_in."),
            ("enc_norm_out.", "encoder.norm_out."),
            ("enc_conv_out.", "encoder.conv_out."),
            ("enc_mid_res1.", "encoder.mid.block_1."),
            ("enc_mid_res2.", "encoder.mid.block_2."),
            ("enc_mid_attn.", "encoder.mid.attn_1."),
            ("dec_conv_in.", "decoder.conv_in."),
            ("dec_norm_out.", "decoder.norm_out."),
            ("dec_conv_out.", "decoder.conv_out."),
            ("dec_mid_res1.", "decoder.mid.block_1."),
            ("dec_mid_res2.", "decoder.mid.block_2."),
            ("dec_mid_attn.", "decoder.mid.attn_1."),
        ]
        var out = key
        for (src, dst) in prefixRules where out.hasPrefix(src) {
            out = dst + out.dropFirst(src.count)
            return applyBFLVAESubrules(out)
        }
        if out.hasPrefix("down_blocks.") {
            let tail = String(out.dropFirst("down_blocks.".count))
            return applyBFLVAESubrules("encoder.down." + tail)
        }
        if out.hasPrefix("up_blocks.") {
            let tail = String(out.dropFirst("up_blocks.".count))
            let parts = tail.split(separator: ".", maxSplits: 1)
            if parts.count == 2, let idx = Int(parts[0]) {
                return applyBFLVAESubrules("decoder.up.\((numLevels - 1) - idx).\(parts[1])")
            }
        }
        return applyBFLVAESubrules(out)
    }

    private static func applyBFLVAESubrules(_ key: String) -> String {
        var out = key
            .replacingOccurrences(of: ".resnets.", with: ".block.")
            .replacingOccurrences(of: ".downsample.", with: ".downsample.conv.")
            .replacingOccurrences(of: ".upsample.", with: ".upsample.conv.")
            .replacingOccurrences(of: ".conv_shortcut.", with: ".nin_shortcut.")
        if out.contains(".attn_1.") {
            out = out
                .replacingOccurrences(of: ".group_norm.", with: ".norm.")
                .replacingOccurrences(of: ".to_q.", with: ".q.")
                .replacingOccurrences(of: ".to_k.", with: ".k.")
                .replacingOccurrences(of: ".to_v.", with: ".v.")
                .replacingOccurrences(of: ".to_out.", with: ".proj_out.")
        }
        return out
    }
}
