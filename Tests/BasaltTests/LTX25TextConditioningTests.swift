import Foundation
import MLX
@_spi(GemmaEncoder) import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("LTX-2.5 Gemma 4 Text Encoder & LTX2TextConnectors Conditioning (#1254)", .serialized)
struct LTX25TextConditioningTests {
    @Test("LTX25TextConnectorsConfig parses LTX-2.5 and LTX-2.0 schemas and rejects invalid bounds")
    func connectorsConfigParsingAndValidation() throws {
        let v25JSON: [String: Any] = [
            "_class_name": "LTX2TextConnectors",
            "caption_channels": 3840,
            "text_proj_in_factor": 49,
            "video_connector_num_attention_heads": 32,
            "video_connector_attention_head_dim": 128,
            "video_connector_num_layers": 8,
            "video_connector_num_learnable_registers": 128,
            "video_gated_attn": true,
            "audio_connector_num_attention_heads": 32,
            "audio_connector_attention_head_dim": 64,
            "audio_connector_num_layers": 8,
            "audio_connector_num_learnable_registers": 128,
            "audio_gated_attn": true,
            "connector_rope_base_seq_len": 4096,
            "rope_theta": 10_000.0,
            "rope_double_precision": true,
            "rope_type": "split",
            "per_modality_projections": true,
            "video_hidden_dim": 4096,
            "audio_hidden_dim": 2048,
            "proj_bias": true,
        ]
        let v25 = try LTX25TextConnectorsConfig.parse(v25JSON)
        #expect(v25.perModalityProjections && v25.projBias && v25.videoGatedAttn && v25.audioGatedAttn)
        #expect(v25.textEncoderDim == 188_160 && v25.videoHiddenDim == 4096 && v25.audioHiddenDim == 2048)
        #expect(v25.requiredSequenceMultiple == 128)

        let v20JSON: [String: Any] = [
            "caption_channels": 3840,
            "text_proj_in_factor": 49,
            "video_connector_num_attention_heads": 30,
            "video_connector_attention_head_dim": 128,
            "video_connector_num_layers": 2,
            "video_connector_num_learnable_registers": NSNull(),
            "audio_connector_num_attention_heads": 30,
            "audio_connector_attention_head_dim": 128,
            "audio_connector_num_layers": 2,
            "audio_connector_num_learnable_registers": NSNull(),
            "rope_type": "interleaved",
        ]
        let v20 = try LTX25TextConnectorsConfig.parse(v20JSON)
        #expect(!v20.perModalityProjections && !v20.projBias && !v20.videoGatedAttn)
        #expect(v20.videoConnectorNumLearnableRegisters == nil && v20.requiredSequenceMultiple == 1)
        #expect(v20.videoStreamConfig.isInterleavedRoPE)

        #expect(throws: BasaltError.self) {
            _ = try LTX25TextConnectorsConfig.parse(["caption_channels": 2])
        }
        #expect(throws: BasaltError.self) {
            _ = try LTX25TextConnectorsConfig.parse(["rope_type": "unknown"])
        }
        #expect(throws: BasaltError.self) {
            _ = try LTX25TextConnectorsConfig.parse(["video_connector_num_layers": 99])
        }
    }

    @Test("LTX25ConnectorKeySanitizer maps Diffusers and native ComfyUI/Lightricks LTX-2.5 keys canonically")
    func connectorKeySanitization() {
        #expect(LTX25ConnectorKeySanitizer.isConnectorKey("model.diffusion_model.video_embeddings_connector.learnable_registers"))
        #expect(!LTX25ConnectorKeySanitizer.isConnectorKey("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight"))
        #expect(
            LTX25ConnectorKeySanitizer.sanitizeKey(
                "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.7.attn1.q_norm.weight"
            ) == "video_connector.transformer_blocks.7.attn1.norm_q.weight"
        )
        #expect(
            LTX25ConnectorKeySanitizer.sanitizeKey(
                "model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.k_norm.weight"
            ) == "audio_connector.transformer_blocks.0.attn1.norm_k.weight"
        )
        #expect(
            LTX25ConnectorKeySanitizer.sanitizeKey("text_embedding_projection.video_aggregate_embed.weight")
                == "video_text_proj_in.weight"
        )
        #expect(
            LTX25ConnectorKeySanitizer.sanitizeKey("text_embedding_projection.audio_aggregate_embed.bias")
                == "audio_text_proj_in.bias"
        )
        #expect(
            LTX25ConnectorKeySanitizer.sanitizeKey("connectors.text_embedding_projection.aggregate_embed.weight")
                == "text_proj_in.weight"
        )
    }

    @Test("Feature normalizations match CPU Double reference (#228)")
    func featureNormCPUParity() {
        let values: [Float] = [
            1.0, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5,
            2.0, 0.0, -1.0, 4.0, 1.0, -1.0, 3.0, -3.0,
        ]
        let states = MLXArray(values, [1, 2, 4, 2])
        let rmsOut = LTX25TextFeatureNorm.perTokenRMSNorm(states, eps: 1e-6)
        eval(rmsOut)
        let rmsArr = rmsOut.asArray(Float.self)
        for token in 0 ..< 2 {
            for layer in 0 ..< 2 {
                var sumSq = 0.0
                for d in 0 ..< 4 {
                    let v = Double(values[token * 8 + d * 2 + layer])
                    sumSq += v * v
                }
                let inv = 1.0 / sqrt(sumSq / 4.0 + 1e-6)
                for d in 0 ..< 4 {
                    let idx = token * 8 + d * 2 + layer
                    let expected = Float(Double(values[idx]) * inv)
                    #expect(abs(rmsArr[idx] - expected) < 1e-5)
                }
            }
        }

        let mask = MLXArray([Int32(0), Int32(1)], [1, 2])
        let meanNorm = LTX25TextFeatureNorm.perLayerMaskedMeanNorm(states, attentionMask: mask, scaleFactor: 8.0, eps: 1e-6)
        eval(meanNorm)
        let meanArr = meanNorm.asArray(Float.self)
        for d in 0 ..< 8 {
            #expect(abs(meanArr[d]) < 1e-6)
        }
        #expect(meanArr[8 ..< 16].contains { abs($0) > 1.0 })
    }

    @Test("1D connector RoPE and learnable register front-alignment match CPU Double reference (#228)")
    func connectorRoPEAndRegisterCPUParity() throws {
        let (cosArr, sinArr) = LTX25TextFeatureNorm.connectorRoPE1D(
            length: 4, dim: 8, baseSeqLen: 16, theta: 10_000.0, doublePrecision: true
        )
        eval(cosArr, sinArr)
        let cFlat = cosArr.asArray(Float.self)
        let sFlat = sinArr.asArray(Float.self)
        for t in 0 ..< 4 {
            let pos = (Double(t) / 16.0) * 2.0 - 1.0
            for i in 0 ..< 4 {
                let freq = pow(10_000.0, Double(i) / 3.0) * Double.pi * 0.5
                let angle = pos * freq
                #expect(abs(cFlat[t * 4 + i] - Float(cos(angle))) < 1e-4)
                #expect(abs(sFlat[t * 4 + i] - Float(sin(angle))) < 1e-4)
            }
        }

        let hidden = MLXArray((0 ..< 16).map { Float($0 + 1) }, [1, 8, 2])
        let leftMask = MLXArray([Int32(0), 0, 0, 1, 1, 1, 1, 1], [1, 8])
        let regs = MLXArray([Float(100), 101, 200, 201, 300, 301, 400, 401], [4, 2])
        let replaced = try LTX25TextFeatureNorm.replacePaddedWithRegisters(hidden, binaryMask: leftMask, registers: regs)
        eval(replaced)
        let rFlat = replaced.asArray(Float.self)
        #expect(rFlat[0] == 7.0 && rFlat[1] == 8.0 && rFlat[8] == 15.0 && rFlat[9] == 16.0)
        #expect(rFlat[10] == 200.0 && rFlat[11] == 201.0 && rFlat[14] == 400.0 && rFlat[15] == 401.0)

        #expect(throws: BasaltError.self) {
            let badHidden = MLXArray.zeros([1, 6, 2], dtype: .float32)
            let badMask = MLXArray.ones([1, 6], dtype: .int32)
            _ = try LTX25TextFeatureNorm.replacePaddedWithRegisters(badHidden, binaryMask: badMask, registers: regs)
        }
    }
}

@Suite("LTX-2.5 Connectors Strict Load, 4-bit Quant & Path Validation (#1254)", .serialized)
struct LTX25TextConnectorsStrictLoadTests {
    @Test("LTX25TextConnectors loads strictly from ComfyUI keys, isolates ParameterInfo (DJ-17), and separates prompts")
    func connectorsV25StrictLoadAndPromptDelta() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-conn-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let v25Dir = root.appending(component: "conn_v25")
        try FileManager.default.createDirectory(at: v25Dir, withIntermediateDirectories: true)
        let cfg25 = LTX25TextConnectorsConfig.tiny(perModality: true, registers: 8, captionChannels: 32, factor: 3)
        let ref25 = withRandomState(MLXRandom.RandomState(seed: 12570)) { LTX25TextConnectors(cfg25) }
        eval(ref25)
        try LTX25ConditioningTestFixtures.writeConnectorsJSON(cfg25, to: v25Dir.appending(component: "config.json"))
        try MLX.save(
            arrays: LTX25ConditioningTestFixtures.toComfyConnectorTensors(ref25),
            url: v25Dir.appending(component: "diffusion_pytorch_model.safetensors")
        )

        let loaded25 = try LTX25TextConnectorsLoader.load(from: v25Dir)
        let x1 = MLXRandom.normal([1, 8, 32, 3], dtype: .float32, key: MLXRandom.key(12571))
        let x2 = MLXRandom.normal([1, 8, 32, 3], dtype: .float32, key: MLXRandom.key(12572))
        let m = MLXArray([Int32(1), 1, 1, 1, 1, 0, 0, 0], [1, 8])
        let outRef = try ref25(x1, attentionMask: m)
        let outLoad = try loaded25(x1, attentionMask: m)
        let outOther = try loaded25(x2, attentionMask: m)
        eval(outRef.video, outRef.audio, outLoad.video, outLoad.audio, outOther.video)
        let vDiff = max(abs(outRef.video.asType(.float32) - outLoad.video.asType(.float32))).item(Float.self)
        let aDiff = max(abs(outRef.audio.asType(.float32) - outLoad.audio.asType(.float32))).item(Float.self)
        let promptDelta = max(abs(outLoad.video.asType(.float32) - outOther.video.asType(.float32))).item(Float.self)
        #expect(vDiff < 1e-4 && aDiff < 1e-4 && promptDelta > 1e-3)
        #expect(outLoad.video.shape == [1, 8, cfg25.videoHiddenDim] && outLoad.audio.shape == [1, 8, cfg25.audioHiddenDim])

        let origAudioReg = try #require(loaded25.audioConnector.learnableRegisters).asType(.float32) + Float(0.0)
        eval(origAudioReg)
        let bumpedVideoReg = try #require(loaded25.videoConnector.learnableRegisters) + Float(5.0)
        try loaded25.update(parameters: ModuleParameters.unflattened([("video_connector.learnable_registers", bumpedVideoReg)]), verify: .none)
        let afterAudioReg = try #require(loaded25.audioConnector.learnableRegisters).asType(.float32)
        eval(afterAudioReg)
        #expect(max(abs(origAudioReg - afterAudioReg)).item(Float.self) < 1e-6)
    }

    @Test("LTX25TextConnectors supports LTX-2.0 interleaved RoPE masked mode and 4-bit affine quantized checkpoints")
    func connectorsV20InterleavedAndQuantized4Bit() throws {
        let x = MLXRandom.normal([1, 8, 32, 3], dtype: .float32, key: MLXRandom.key(12574))
        let m = MLXArray([Int32(1), 1, 1, 1, 1, 0, 0, 0], [1, 8])
        var cfg20 = LTX25TextConnectorsConfig.tiny(perModality: false, registers: nil, captionChannels: 32, factor: 3)
        cfg20.ropeType = "interleaved"
        let mod20 = withRandomState(MLXRandom.RandomState(seed: 12573)) { LTX25TextConnectors(cfg20) }
        let out20 = try mod20(x, attentionMask: m)
        eval(out20.video, out20.audio, out20.binaryMask)
        #expect(out20.video.shape == [1, 8, 32] && out20.audio.shape == [1, 8, 32])
        let tailZero = max(abs(out20.video[0, 5..., 0...].asType(.float32))).item(Float.self)
        #expect(tailZero < 1e-6)

        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-qconn-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let qCfg = LTX25TextConnectorsConfig.tiny(perModality: true, registers: 8, captionChannels: 64, factor: 2)
        let qModel = withRandomState(MLXRandom.RandomState(seed: 12575)) { LTX25TextConnectors(qCfg) }
        var qUpdates: [(String, Module)] = []
        for (path, leaf) in qModel.leafModules().flattened() {
            if let lin = leaf as? Linear, lin.weight.dim(-1).isMultiple(of: 32) {
                qUpdates.append((path, QuantizedLinear(lin, groupSize: 32, bits: 4, mode: .affine)))
            }
        }
        try FlintModel.applyLeafModuleUpdatesChecked(qUpdates, in: qModel)
        eval(qModel)
        try LTX25ConditioningTestFixtures.writeConnectorsJSON(
            qCfg,
            extra: ["quantization": ["bits": 4, "group_size": 32, "mode": "affine"]],
            to: root.appending(component: "config.json")
        )
        try MLX.save(
            arrays: Dictionary(uniqueKeysWithValues: qModel.parameters().flattened()),
            url: root.appending(component: "diffusion_pytorch_model.safetensors")
        )
        let reloaded = try LTX25TextConnectorsLoader.load(from: root)
        let qx = MLXRandom.normal([1, 8, 64, 2], dtype: .float32, key: MLXRandom.key(12576))
        let qRef = try qModel(qx, attentionMask: m)
        let qLoad = try reloaded(qx, attentionMask: m)
        eval(qRef.video, qLoad.video)
        #expect(max(abs(qRef.video.asType(.float32) - qLoad.video.asType(.float32))).item(Float.self) < 1e-4)
    }

    @Test("LTX25PathValidator allows contained HF snapshot-to-blob symlinks and blocks escapes (DJ-17)")
    func pathValidatorContainmentAndLocator() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-path-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let repo = root.appending(component: "models--goodmai--ltx25-test")
        let blobs = repo.appending(component: "blobs")
        let snap = repo.appending(path: "snapshots/abc123")
        let outside = root.appending(component: "outside")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap.appending(component: "text_encoders"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)

        let blobFile = blobs.appending(component: "deadbeef001122")
        try Data("{}".utf8).write(to: blobFile)
        let linkedCfg = snap.appending(component: "config.json")
        try FileManager.default.createSymbolicLink(atPath: linkedCfg.path, withDestinationPath: "../../blobs/deadbeef001122")
        #expect(LTX25PathValidator.isContainedRegularFile(linkedCfg, under: snap))

        let linkedSafe = snap.appending(path: "text_encoders/gemma4.safetensors")
        try FileManager.default.createSymbolicLink(atPath: linkedSafe.path, withDestinationPath: "../../../blobs/deadbeef001122")
        let foundSafe = LTX25PathValidator.logicalSafetensorsFiles(in: snap.appending(component: "text_encoders"), under: snap)
        #expect(foundSafe.count == 1 && foundSafe[0].lastPathComponent == "gemma4.safetensors")

        let secretFile = outside.appending(component: "escape.json")
        try Data("{}".utf8).write(to: secretFile)
        let escapeLink = snap.appending(component: "escape.json")
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: secretFile)
        #expect(!LTX25PathValidator.isContainedRegularFile(escapeLink, under: snap))
        #expect(throws: BasaltError.self) {
            _ = try LTX25PathValidator.readContainedData(at: escapeLink, under: snap)
        }

        let emptyDir = root.appending(component: "empty_ltx")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        let emptyPlan = LTX25ConditioningLocator.discover(in: emptyDir, environment: [:], allowHFCacheDiscovery: true)
        #expect(emptyPlan.textEncoder == nil && emptyPlan.connectorsDirectory == nil)
    }
}

@Suite("LTX-2.5 Gemma 4 Text Encoder & Phased Runner E2E (#1254)", .serialized)
struct LTX25Gemma4AndPhasedRunnerTests {
    @Test("LTX25Gemma4TextEncoder enforces causal and sliding-window masks, strict loads, and rejects PLE/KV-shared")
    func gemma4TextEncoderStrictLoadAndMaskParity() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-gemma4-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let teDir = root.appending(component: "text_encoder")
        try FileManager.default.createDirectory(at: teDir, withIntermediateDirectories: true)

        let gemmaJSON = LTX25ConditioningTestFixtures.tinyGemma4JSON(hiddenSize: 32, numLayers: 2, slidingWindow: 3)
        let cfgData = try JSONSerialization.data(withJSONObject: gemmaJSON, options: [.sortedKeys])
        try cfgData.write(to: teDir.appending(component: "config.json"))
        let refModel = try withRandomState(MLXRandom.RandomState(seed: 12580)) {
            Gemma4Model(try JSONDecoder().decode(Gemma4Configuration.self, from: cfgData))
        }
        eval(refModel)
        var rawHF: [String: MLXArray] = [:]
        for (k, v) in refModel.parameters().flattened() {
            let hfKey = k.replacingOccurrences(of: "language_model.model.", with: "model.language_model.")
            rawHF[hfKey] = v
        }
        rawHF["model.vision_tower.dummy.weight"] = MLXArray.zeros([2, 2], dtype: .bfloat16)
        try MLX.save(arrays: rawHF, url: teDir.appending(component: "model.safetensors"))

        let loaded = try LTX25Gemma4TextEncoderLoader.load(from: .directory(teDir))
        #expect(loaded.metadata.hiddenSize == 32 && loaded.metadata.factor == 3)

        let statesA = loaded.extractAllHiddenStates(tokenIDs: [2, 10, 20, 30, 40, 50])
        let statesB = loaded.extractAllHiddenStates(tokenIDs: [2, 10, 20, 30, 40, 99])
        let statesC = loaded.extractAllHiddenStates(tokenIDs: [2, 77, 20, 30, 40, 50])
        eval(statesA, statesB, statesC)
        #expect(statesA.shape == [1, 6, 32, 3])
        let causalLeak = max(abs(statesA[0, 0 ..< 5, 0..., 0...].asType(.float32) - statesB[0, 0 ..< 5, 0..., 0...].asType(.float32))).item(Float.self)
        let lastDiff = max(abs(statesA[0, 5, 0..., 2].asType(.float32) - statesB[0, 5, 0..., 2].asType(.float32))).item(Float.self)
        #expect(causalLeak < 1e-5 && lastDiff > 1e-4)

        let slidingLayerOutA = statesA[0, 5, 0..., 1].asType(.float32)
        let slidingLayerOutC = statesC[0, 5, 0..., 1].asType(.float32)
        let windowLeak = max(abs(slidingLayerOutA - slidingLayerOutC)).item(Float.self)
        #expect(windowLeak < 1e-5)

        var badPLE = gemmaJSON
        var badText = try #require(badPLE["text_config"] as? [String: Any])
        badText["hidden_size_per_layer_input"] = 16
        badPLE["text_config"] = badText
        #expect(throws: BasaltError.self) {
            _ = try LTX25Gemma4Metadata.parse(badPLE, path: "bad_ple.json")
        }

        let comfyFile = root.appending(component: "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors")
        var comfyWeights: [String: MLXArray] = [:]
        for (k, v) in refModel.parameters().flattened() {
            comfyWeights[k.replacingOccurrences(of: "language_model.", with: "")] = v
        }
        comfyWeights["text_embedding_projection.video_aggregate_embed.weight"] = MLXRandom.normal([64, 96], dtype: .float32, key: MLXRandom.key(12581))
        comfyWeights["text_embedding_projection.video_aggregate_embed.bias"] = MLXArray.zeros([64], dtype: .float32)
        comfyWeights["text_embedding_projection.audio_aggregate_embed.weight"] = MLXRandom.normal([32, 96], dtype: .float32, key: MLXRandom.key(12582))
        comfyWeights["text_embedding_projection.audio_aggregate_embed.bias"] = MLXArray.zeros([32], dtype: .float32)
        let metaStr = String(decoding: cfgData, as: UTF8.self)
        try MLX.save(arrays: comfyWeights, metadata: ["gemma_config": metaStr], url: comfyFile)
        let comfyLoaded = try LTX25Gemma4TextEncoderLoader.load(from: .singleFile(comfyFile, root: root))
        let agg = try #require(comfyLoaded.aggregateProjection)
        let aggOut = agg.project(statesA, attentionMask: MLXArray.ones([1, 6], dtype: .int32))
        eval(aggOut.video, aggOut.audio)
        #expect(aggOut.video.shape == [1, 6, 64] && aggOut.audio.shape == [1, 6, 32])
    }

    @Test("PhasedVideoRunnerActor runs real Gemma 4 + LTX2TextConnectors + CFG with phased teardown and prompt sensitivity")
    func phasedRunnerRealTextConditioningAndPromptSensitivity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "ltx25-e2e-cond-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try LTX25ConditioningTestFixtures.writeFullTinyLTX25Pack(in: root, includeTextEncoder: true, includeConnectors: true)

        let runner = try PhasedVideoRunnerActor(identifier: "Lightricks/LTX-2.5", options: PhasedVideoRunnerActor.Options(directory: root))
        let resA = try await LTX25ConditioningTestFixtures.runVideo(runner: runner, prompt: "red ceramic coffee mug on wood table", guidanceScale: 2.5, negativePrompt: "blurry")
        let events = await runner.recordedPhaseEvents
        let unloadIdx = try #require(events.firstIndex(of: .unloaded(.textConditioning)))
        let cacheIdx = try #require(events.firstIndex(of: .cacheCleared(after: .textConditioning)))
        let ditIdx = try #require(events.firstIndex(of: .loaded(.denoising)))
        #expect(unloadIdx < ditIdx && cacheIdx < ditIdx)
        #expect(resA.progressMessages.contains { $0.contains("LTX2TextConnectors") })

        let resB = try await LTX25ConditioningTestFixtures.runVideo(runner: runner, prompt: "blue ocean waves crashing at sunset", guidanceScale: 2.5, negativePrompt: "blurry")
        #expect(!resA.result.videoData.isEmpty && !resB.result.videoData.isEmpty)
        #expect(resA.result.videoData != resB.result.videoData)

        let missingTextRoot = FileManager.default.temporaryDirectory.appending(path: "ltx25-missing-te-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: missingTextRoot) }
        try LTX25ConditioningTestFixtures.writeFullTinyLTX25Pack(in: missingTextRoot, includeTextEncoder: false, includeConnectors: true)
        let failRunner = try PhasedVideoRunnerActor(identifier: "Lightricks/LTX-2.5", options: PhasedVideoRunnerActor.Options(directory: missingTextRoot))
        await #expect(throws: BasaltError.self) {
            _ = try await LTX25ConditioningTestFixtures.runVideo(runner: failRunner, prompt: "test fail closed", guidanceScale: 1.0, negativePrompt: nil)
        }

        let rmsRoot = FileManager.default.temporaryDirectory.appending(path: "ltx25-rms-only-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rmsRoot) }
        try LTX25ConditioningTestFixtures.writeFullTinyLTX25Pack(in: rmsRoot, includeTextEncoder: true, includeConnectors: false)
        let rmsRunner = try PhasedVideoRunnerActor(identifier: "Lightricks/LTX-2.5", options: PhasedVideoRunnerActor.Options(directory: rmsRoot))
        let rmsRes = try await LTX25ConditioningTestFixtures.runVideo(runner: rmsRunner, prompt: "golden sunrise over alpine lake", guidanceScale: 1.0, negativePrompt: nil)
        #expect(!rmsRes.result.videoData.isEmpty && rmsRes.progressMessages.contains { $0.contains("RMS adapter") })
    }
}

@Suite("LTX-2.5 Denoising, 3D RoPE, VAE Padding & Scheduler Parity (#1254)", .serialized)
struct LTX25DenoisingParityTests {
    @Test("LTX25RoPE.video3D interleaves (t, h, w) per frequency and uses midpoint coordinates with fps scaling (#228)")
    func video3DRoPEInterleavedAndMidpointsCPUParity() {
        var cfg = LTX25RealConfig.tiny()
        cfg.numAttentionHeads = 2
        cfg.attentionHeadDim = 16
        cfg.vaeScaleFactors = [8, 32, 32]
        cfg.posEmbedMaxPos = 20
        cfg.baseHeight = 2048
        cfg.baseWidth = 2048
        cfg.causalOffset = 1
        cfg.ropeTheta = 10_000.0
        cfg.ropeDoublePrecision = true

        let (cosArr, sinArr) = LTX25RoPE.video3D(frames: 2, height: 2, width: 2, fps: 24.0, config: cfg)
        eval(cosArr, sinArr)
        #expect(cosArr.shape == [8, 16] && sinArr.shape == [8, 16])
        let cFlat = cosArr.asArray(Float.self)
        let sFlat = sinArr.asArray(Float.self)

        let perAxis = 32 / 6
        let padSize = 16 - perAxis * 3
        #expect(padSize == 1)
        let freqs = (0 ..< perAxis).map { i in
            Float(pow(10_000.0, Double(i) / Double(perAxis - 1)) * Double.pi * 0.5)
        }
        var tok = 0
        for f in 0 ..< 2 {
            let tStart = max(0.0, Double(f * 8 + 1 - 8)) / 24.0
            let tEnd = max(0.0, Double((f + 1) * 8 + 1 - 8)) / 24.0
            let tNorm = Float(2.0 * (0.5 * (tStart + tEnd) / 20.0) - 1.0)
            for r in 0 ..< 2 {
                let hNorm = Float(2.0 * ((Double(r) + 0.5) * 32.0 / 2048.0) - 1.0)
                for c in 0 ..< 2 {
                    let wNorm = Float(2.0 * ((Double(c) + 0.5) * 32.0 / 2048.0) - 1.0)
                    let row = tok * 16
                    #expect(abs(cFlat[row] - 1.0) < 1e-6 && abs(sFlat[row]) < 1e-6)
                    for i in 0 ..< perAxis {
                        let base = row + padSize + i * 3
                        #expect(abs(cFlat[base] - cos(tNorm * freqs[i])) < 1e-4)
                        #expect(abs(cFlat[base + 1] - cos(hNorm * freqs[i])) < 1e-4)
                        #expect(abs(cFlat[base + 2] - cos(wNorm * freqs[i])) < 1e-4)
                        #expect(abs(sFlat[base + 2] - sin(wNorm * freqs[i])) < 1e-4)
                    }
                    tok += 1
                }
            }
        }
    }

    @Test("LTX25RoPE.videoCrossAttn1D shares temporal seconds per frame and audio1D scales by hop/sampleRate (#228)")
    func crossAttnAndAudioRoPETimestampParity() {
        let cfg = LTX25RealConfig.tiny()
        let (vCos, vSin) = LTX25RoPE.videoCrossAttn1D(frames: 2, height: 2, width: 3, fps: 24.0, config: cfg)
        let (aCos, aSin) = LTX25RoPE.audio1D(length: 4, dim: cfg.audioDim, config: cfg, maxPos: cfg.audioPosEmbedMaxPos)
        eval(vCos, vSin, aCos, aSin)
        #expect(vCos.shape == [12, cfg.audioCrossAttentionDim / 2])
        #expect(aCos.shape == [4, cfg.audioDim / 2])

        let frame0Diff = max(abs(vCos[0] - vCos[5])).item(Float.self)
        let frameDelta = max(abs(vCos[0] - vCos[6])).item(Float.self)
        #expect(frame0Diff < 1e-6 && frameDelta > 1e-4)

        let aFlat = aCos.asArray(Float.self)
        let halfA = cfg.audioDim / 2
        let f0Freq = Float(Double.pi * 0.5)
        let midSec0 = 0.5 * (0.0 + 1.0) * 160.0 / 16_000.0
        let expectedA0 = cos(Float(2.0 * (midSec0 / 20.0) - 1.0) * f0Freq)
        let midSec1 = 0.5 * (1.0 + 5.0) * 160.0 / 16_000.0
        let expectedA1 = cos(Float(2.0 * (midSec1 / 20.0) - 1.0) * f0Freq)
        #expect(abs(aFlat[0] - expectedA0) < 1e-4)
        #expect(abs(aFlat[halfA] - expectedA1) < 1e-4)
    }

    @Test("LTX25RealTransformer finalizeStream applies LayerNorm (invariant to constant DC channel shift)")
    func finalLayerNormDCShiftInvariance() throws {
        let model = try Self.makeZeroedIdentitySingleBlockModel()
        let vBase = MLXRandom.normal([1, 4, 16], dtype: .float32, key: MLXRandom.key(12595))
        let vShifted = vBase + Float(10.0)
        let aLat = MLXArray.zeros([1, 2, 16], dtype: .float32)
        let vCtx = MLXArray.zeros([1, 2, model.config.crossAttentionDim], dtype: .float32)
        let aCtx = MLXArray.zeros([1, 2, model.config.audioCrossAttentionDim], dtype: .float32)
        let outBase = model.predictVelocity(videoLatents: vBase, audioLatents: aLat, videoContext: vCtx, audioContext: aCtx, timestep: 0.5, grid: (1, 2, 2))
        let outShifted = model.predictVelocity(videoLatents: vShifted, audioLatents: aLat, videoContext: vCtx, audioContext: aCtx, timestep: 0.5, grid: (1, 2, 2))
        eval(outBase.video, outShifted.video)
        let dcShiftDelta = max(abs(outBase.video.asType(.float32) - outShifted.video.asType(.float32))).item(Float.self)
        #expect(dcShiftDelta < 0.05)
    }

    @Test("LTX25RealBlock applyAVCrossAttention uses [a2v_scale, a2v_shift, v2a_scale, v2a_shift] slot order")
    func blockAVCrossAttentionScaleShiftSlotOrder() throws {
        let model = try Self.makeZeroedIdentitySingleBlockModel()
        let eye16 = MLXArray.eye(16, dtype: .bfloat16)
        let gateOneVideo = MLXArray(
            Array(repeating: Float(0.0), count: 64) + Array(repeating: Float(1.0), count: 16),
            [5, 16]
        ).asType(.bfloat16)
        let shiftRampAudio = MLXArray(
            Array(repeating: Float(0.0), count: 16)
                + (0 ..< 16).map { Float($0) - 7.5 }
                + Array(repeating: Float(0.0), count: 48),
            [5, 16]
        ).asType(.bfloat16)
        try model.update(
            parameters: ModuleParameters.unflattened([
                ("transformer_blocks.0.audio_a2v_cross_attn_scale_shift_table", shiftRampAudio),
                ("transformer_blocks.0.video_a2v_cross_attn_scale_shift_table", gateOneVideo),
                ("transformer_blocks.0.audio_to_video_attn.to_v.weight", eye16),
                ("transformer_blocks.0.audio_to_video_attn.to_out.0.weight", eye16),
            ]),
            verify: .none
        )
        let zeroV = MLXArray.zeros([1, 4, 16], dtype: .float32)
        let aLat = MLXArray.zeros([1, 2, 16], dtype: .float32)
        let vCtx = MLXArray.zeros([1, 2, model.config.crossAttentionDim], dtype: .float32)
        let aCtx = MLXArray.zeros([1, 2, model.config.audioCrossAttentionDim], dtype: .float32)
        let a2vRampOut = model.predictVelocity(videoLatents: zeroV, audioLatents: aLat, videoContext: vCtx, audioContext: aCtx, timestep: 0.5, grid: (1, 2, 2))
        eval(a2vRampOut.video)
        #expect(max(abs(a2vRampOut.video.asType(.float32))).item(Float.self) > 1.0)
    }

    private static func makeZeroedIdentitySingleBlockModel() throws -> LTX25RealTransformer {
        var cfg = LTX25RealConfig.tiny()
        cfg.numLayers = 1
        cfg.numAttentionHeads = 1
        cfg.attentionHeadDim = 16
        cfg.inChannels = 16
        cfg.outChannels = 16
        cfg.crossAttentionDim = 16
        cfg.audioNumAttentionHeads = 1
        cfg.audioAttentionHeadDim = 16
        cfg.audioInChannels = 16
        cfg.audioOutChannels = 16
        cfg.audioCrossAttentionDim = 16
        let model = LTX25RealTransformer(cfg)
        var updates: [(String, MLXArray)] = []
        for (k, v) in model.parameters().flattened() {
            updates.append((k, MLXArray.zeros(v.shape, dtype: v.dtype)))
        }
        try model.update(parameters: ModuleParameters.unflattened(updates), verify: .none)
        let eye16 = MLXArray.eye(16, dtype: .bfloat16)
        try model.update(
            parameters: ModuleParameters.unflattened([
                ("proj_in.weight", eye16),
                ("proj_out.weight", eye16),
            ]),
            verify: .none
        )
        return model
    }

    @Test("LTX25RealVideoVAE uses temporal edge-replicate padding and LTX25SchedulerConfig distinguishes distilled vs dynamic shift")
    func vaeTemporalEdgePaddingAndSchedulerParity() throws {
        let leaf = LTX25Conv3dLeaf(inChannels: 2, outChannels: 2)
        let kernel = MLXArray.zeros([2, 3, 3, 3, 2], dtype: .float32)
        kernel[0, 0, 1, 1, 0] = MLXArray(Float(1.0))
        kernel[0, 1, 1, 1, 0] = MLXArray(Float(1.0))
        kernel[0, 2, 1, 1, 0] = MLXArray(Float(1.0))
        try leaf.update(
            parameters: ModuleParameters.unflattened([
                ("conv.weight", kernel),
                ("conv.bias", MLXArray.zeros([2], dtype: .float32)),
            ]),
            verify: .none
        )
        let x = MLXArray.ones([1, 2, 2, 2, 2], dtype: .float32)
        let nonCausal = leaf(x, causal: false)
        let causal = leaf(x, causal: true)
        eval(nonCausal, causal)
        #expect(abs(nonCausal[0, 0, 0, 0, 0].item(Float.self) - 3.0) < 1e-5)
        #expect(abs(causal[0, 0, 0, 0, 0].item(Float.self) - 3.0) < 1e-5)

        let distilled = LTX25SchedulerConfig.parse([
            "use_dynamic_shifting": false,
            "shift": 1.0,
            "shift_terminal": NSNull(),
            "base_image_seq_len": 1024,
            "max_image_seq_len": 4096,
        ])
        #expect(distilled.isDistilled)
        let sig8 = distilled.buildSigmas(steps: 8, imageSeqLen: 288)
        #expect(sig8 == LTX25SchedulerConfig.distilledSigmaValues + [0.0])
        let sig12 = distilled.buildSigmas(steps: 12, imageSeqLen: 288)
        #expect(sig12.count == 13 && sig12.first == 1.0 && sig12.last == 0.0)

        let dynamic = LTX25SchedulerConfig.parse([
            "use_dynamic_shifting": true,
            "base_image_seq_len": 1024,
            "max_image_seq_len": 4096,
            "base_shift": 0.95,
            "max_shift": 2.05,
            "shift_terminal": 0.1,
        ])
        #expect(!dynamic.isDistilled)
        let sigDyn = dynamic.buildSigmas(steps: 10, imageSeqLen: 1024)
        #expect(sigDyn.count == 11 && abs(sigDyn[9] - 0.1) < 1e-4 && sigDyn[10] == 0.0)

        let states = MLXArray.ones([1, 17, 4, 2], dtype: .float32)
        let (padded, mask) = LTX25Gemma4TextEncoder.padHiddenStatesToMultiple(states, multiple: 128, minLength: 1024)
        eval(padded, mask)
        #expect(padded.shape == [1, 1024, 4, 2] && mask.shape == [1, 1024])
    }
}

enum LTX25ConditioningTestFixtures {
    static func runVideo(
        runner: PhasedVideoRunnerActor,
        prompt: String,
        guidanceScale: Double,
        negativePrompt: String?
    ) async throws -> (result: VideoGenerationResult, progressMessages: [String]) {
        var req = try VideoGenerationRequest(
            model: "Lightricks/LTX-2.5",
            prompt: prompt,
            dimensions: VideoDimensions(width: 64, height: 64),
            temporal: VideoTemporalSpec(frames: 1, fps: 24, steps: 2),
            containerFormat: .mp4,
            config: VideoGenerationConfig(guidanceScale: guidanceScale, seed: 42, codec: .h264, includeAudio: false)
        )
        req.negativePrompt = negativePrompt
        var finished: VideoGenerationResult?
        var messages: [String] = []
        for try await event in try await runner.generate(req) {
            switch event {
            case .progress(let p): messages.append(p.message)
            case .completed(let r): finished = r
            }
        }
        return (try #require(finished), messages)
    }

    static func writeFullTinyLTX25Pack(
        in root: URL,
        includeTextEncoder: Bool,
        includeConnectors: Bool
    ) throws {
        try FileManager.default.createDirectory(at: root.appending(component: "vae"), withIntermediateDirectories: true)
        let tfCfg = LTX25RealConfig.tiny()
        let tfJSON: [String: Any] = [
            "_class_name": "LTX2VideoTransformer3DModel",
            "num_layers": tfCfg.numLayers, "num_attention_heads": tfCfg.numAttentionHeads,
            "attention_head_dim": tfCfg.attentionHeadDim, "in_channels": tfCfg.inChannels,
            "out_channels": tfCfg.outChannels, "cross_attention_dim": tfCfg.crossAttentionDim,
            "ff_bias": tfCfg.ffBias, "audio_num_attention_heads": tfCfg.audioNumAttentionHeads,
            "audio_attention_head_dim": tfCfg.audioAttentionHeadDim, "audio_in_channels": tfCfg.audioInChannels,
            "audio_out_channels": tfCfg.audioOutChannels, "audio_cross_attention_dim": tfCfg.audioCrossAttentionDim,
            "audio_ff_bias": tfCfg.audioFFBias, "cross_attn_mod": true, "gated_attn": true, "audio_gated_attn": true,
        ]
        try JSONSerialization.data(withJSONObject: tfJSON).write(to: root.appending(component: "config.json"))
        let refTF = withRandomState(MLXRandom.RandomState(seed: 12590)) { LTX25RealTransformer(tfCfg) }
        eval(refTF)
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: refTF.parameters().flattened()), url: root.appending(component: "model.safetensors"))

        let vaeCfg = LTX25RealVideoVAEConfig.tiny()
        let vaeJSON: [String: Any] = [
            "_class_name": "AutoencoderKLLTX2Video",
            "latent_channels": vaeCfg.latentChannels, "out_channels": vaeCfg.outChannels,
            "patch_size": vaeCfg.patchSize, "decoder_block_out_channels": vaeCfg.decoderBlockOutChannels,
            "decoder_layers_per_block": vaeCfg.decoderLayersPerBlock, "upsample_type": vaeCfg.upsampleTypes,
        ]
        try JSONSerialization.data(withJSONObject: vaeJSON).write(to: root.appending(path: "vae/config.json"))
        let refVAE = withRandomState(MLXRandom.RandomState(seed: 12591)) { LTX25RealVideoVAEDecoder(vaeCfg) }
        eval(refVAE)
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: refVAE.parameters().flattened()), url: root.appending(path: "vae/diffusion_pytorch_model.safetensors"))

        if includeTextEncoder {
            let teDir = root.appending(component: "text_encoder")
            try FileManager.default.createDirectory(at: teDir, withIntermediateDirectories: true)
            let gemmaData = try JSONSerialization.data(withJSONObject: tinyGemma4JSON(hiddenSize: 32, numLayers: 2, slidingWindow: 16))
            try gemmaData.write(to: teDir.appending(component: "config.json"))
            let refTE = try withRandomState(MLXRandom.RandomState(seed: 12592)) {
                Gemma4Model(try JSONDecoder().decode(Gemma4Configuration.self, from: gemmaData))
            }
            eval(refTE)
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: refTE.parameters().flattened()), url: teDir.appending(component: "model.safetensors"))
        }

        if includeConnectors {
            let connDir = root.appending(component: "connectors")
            try FileManager.default.createDirectory(at: connDir, withIntermediateDirectories: true)
            let connCfg = LTX25TextConnectorsConfig.tiny(perModality: true, registers: 8, captionChannels: 32, factor: 3)
            try writeConnectorsJSON(connCfg, to: connDir.appending(component: "config.json"))
            let refConn = withRandomState(MLXRandom.RandomState(seed: 12593)) { LTX25TextConnectors(connCfg) }
            eval(refConn)
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: refConn.parameters().flattened()), url: connDir.appending(component: "diffusion_pytorch_model.safetensors"))
        }
    }

    static func toComfyConnectorTensors(_ model: LTX25TextConnectors) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() {
            let mapped = k
                .replacingOccurrences(of: "video_connector.transformer_blocks.", with: "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.")
                .replacingOccurrences(of: "audio_connector.transformer_blocks.", with: "model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.")
                .replacingOccurrences(of: "video_connector.learnable_registers", with: "model.diffusion_model.video_embeddings_connector.learnable_registers")
                .replacingOccurrences(of: "audio_connector.learnable_registers", with: "model.diffusion_model.audio_embeddings_connector.learnable_registers")
                .replacingOccurrences(of: "video_text_proj_in.", with: "text_embedding_projection.video_aggregate_embed.")
                .replacingOccurrences(of: "audio_text_proj_in.", with: "text_embedding_projection.audio_aggregate_embed.")
                .replacingOccurrences(of: ".norm_q.", with: ".q_norm.")
                .replacingOccurrences(of: ".norm_k.", with: ".k_norm.")
            out[mapped] = v
        }
        return out
    }

    static func writeConnectorsJSON(
        _ c: LTX25TextConnectorsConfig,
        extra: [String: Any] = [:],
        to url: URL
    ) throws {
        var json: [String: Any] = [
            "_class_name": "LTX2TextConnectors",
            "caption_channels": c.captionChannels,
            "text_proj_in_factor": c.textProjInFactor,
            "video_connector_num_attention_heads": c.videoConnectorNumAttentionHeads,
            "video_connector_attention_head_dim": c.videoConnectorAttentionHeadDim,
            "video_connector_num_layers": c.videoConnectorNumLayers,
            "video_connector_num_learnable_registers": c.videoConnectorNumLearnableRegisters as Any,
            "video_gated_attn": c.videoGatedAttn,
            "audio_connector_num_attention_heads": c.audioConnectorNumAttentionHeads,
            "audio_connector_attention_head_dim": c.audioConnectorAttentionHeadDim,
            "audio_connector_num_layers": c.audioConnectorNumLayers,
            "audio_connector_num_learnable_registers": c.audioConnectorNumLearnableRegisters as Any,
            "audio_gated_attn": c.audioGatedAttn,
            "connector_rope_base_seq_len": c.connectorRoPEBaseSeqLen,
            "rope_theta": c.ropeTheta,
            "rope_double_precision": c.ropeDoublePrecision,
            "rope_type": c.ropeType,
            "per_modality_projections": c.perModalityProjections,
            "video_hidden_dim": c.videoHiddenDim,
            "audio_hidden_dim": c.audioHiddenDim,
            "proj_bias": c.projBias,
        ]
        for (k, v) in extra { json[k] = v }
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: url)
    }

    static func tinyGemma4JSON(hiddenSize: Int, numLayers: Int, slidingWindow: Int) -> [String: Any] {
        [
            "model_type": "gemma4_unified",
            "vocab_size": 256,
            "text_config": [
                "model_type": "gemma4_text",
                "hidden_size": hiddenSize,
                "num_hidden_layers": numLayers,
                "intermediate_size": hiddenSize * 2,
                "num_attention_heads": 4,
                "head_dim": 16,
                "global_head_dim": 32,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 1,
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
                "enable_moe_block": false,
                "use_double_wide_mlp": false,
                "vocab_size": 256,
                "rms_norm_eps": 1e-6,
                "sliding_window": slidingWindow,
                "layer_types": (0 ..< numLayers).map { $0 == numLayers - 1 ? "full_attention" : "sliding_attention" },
                "attention_k_eq_v": true,
                "bos_token_id": 2,
                "pad_token_id": 0,
                "max_position_embeddings": 512,
                "tie_word_embeddings": true,
            ],
        ]
    }
}
