import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum SAM3DBodyTestSupport {
    static let upstreamYAML = """
    TRAIN:
      USE_FP16: true
      FP16_TYPE: bfloat16

    MODEL:
      IMAGE_SIZE:
        - 512
        - 512
      IMAGE_MEAN:
        - 0.485
        - 0.456
        - 0.406
      IMAGE_STD:
        - 0.229
        - 0.224
        - 0.225

      BACKBONE:
        TYPE: dinov3_vith16plus
        DROP_PATH_RATE: 0.1

      DECODER:
        TYPE: sam
        DIM: 1024
        DEPTH: 6
        HEADS: 8
        MLP_DIM: 1024
        DIM_HEAD: 64
        ENABLE_TWOWAY: false
        REPEAT_PE: true
        CONDITION_TYPE: cliff
        DO_INTERM_PREDS: true
        DO_KEYPOINT_TOKENS: true
        DO_HAND_DETECT_TOKENS: true

      MASK_EMBED_TYPE: v2

      PERSON_HEAD:
        POSE_TYPE: mhr
    """

    static func makeTempDirectory(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func referenceLayerNorm(_ x: MLXArray, weight: MLXArray, bias: MLXArray, eps: Float = 1e-6) -> MLXArray {
        let f32 = x.asType(.float32)
        let m = mean(f32, axis: -1, keepDims: true)
        let diff = f32 - m
        let v = mean(diff * diff, axis: -1, keepDims: true)
        return ((diff * rsqrt(v + eps)) * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }

    static func referenceFFN(_ ffn: SAM3DBodyFFN, x: MLXArray) -> MLXArray {
        var h = x
        for (idx, layer) in ffn.layers.enumerated() {
            h = idx < ffn.layers.count - 1 ? gelu(layer(h)) : layer(h)
        }
        return h
    }
}

@Suite("SAM-3D-Body DINOv3 model (facebook/sam-3d-body-dinov3) config, sanitizer, parity, introspector, and converter (#1260)", .serialized)
struct SAM3DBodyDINOv3ModelTests {
    @Test("SAM3DBodyConfiguration parses upstream model_config.yaml, JSON configs, and rejects invalid shapes")
    func configurationYAMLAndValidation() throws {
        let yamlCfg = try SAM3DBodyConfiguration.fromModelConfigYAML(SAM3DBodyTestSupport.upstreamYAML)
        #expect(yamlCfg.modelType == "sam3d_body_dinov3")
        #expect(yamlCfg.imageSize == [512, 512])
        #expect(yamlCfg.backboneConfig.type == "dinov3_vith16plus")
        #expect(yamlCfg.backboneConfig.hiddenSize == 1280)
        #expect(yamlCfg.backboneConfig.numHiddenLayers == 32)
        #expect(yamlCfg.backboneConfig.numAttentionHeads == 20)
        #expect(yamlCfg.decoderConfig.dim == 1024)
        #expect(yamlCfg.decoderConfig.depth == 6)
        #expect(yamlCfg.headConfig.poseType == "mhr")
        #expect(yamlCfg.headConfig.numPoseParams == 519)
        #expect(yamlCfg.torchDType == "bfloat16")

        let badSize = TinyModel.Family.sam3DBody.config.replacingOccurrences(of: "[32,32]", with: "[32,16]")
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(SAM3DBodyConfiguration.self, from: Data(badSize.utf8)).validated()
        }
        let badPatch = TinyModel.Family.sam3DBody.config.replacingOccurrences(of: #""patch_size":8"#, with: #""patch_size":7"#)
        #expect(throws: BasaltError.self) {
            _ = try JSONDecoder.json5().decode(SAM3DBodyConfiguration.self, from: Data(badPatch.utf8)).validated()
        }
    }

    @Test("SAM3DBodyCheckpoint maps PyTorch DINOv3, decoder, fused QKV, and NCHW conv weights to MLX")
    func checkpointSanitization() throws {
        let model = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let rawWeights: [String: MLXArray] = [
            "model.backbone.encoder.patch_embed.proj.weight": MLXArray.zeros([32, 3, 8, 8], dtype: .float32),
            "model.backbone.encoder.storage_tokens": MLXArray.zeros([1, 2, 32], dtype: .float32),
            "model.backbone.encoder.blocks.0.ls1.gamma": MLXArray.ones([32], dtype: .float32),
            "model.backbone.encoder.blocks.0.attn.qkv.weight": MLXArray.ones([96, 32], dtype: .float32),
            "model.backbone.encoder.blocks.0.mlp.w12.weight": MLXArray.zeros([64, 32], dtype: .float32),
            "model.backbone.encoder.blocks.0.mlp.w3.weight": MLXArray.zeros([32, 64], dtype: .float32),
            "model.decoder.layers.0.ffn.layers.0.0.weight": MLXArray.zeros([64, 32], dtype: .float32),
            "model.head_pose.proj.layers.0.0.weight": MLXArray.zeros([8, 32], dtype: .float32),
            "model.ray_cond_emb.conv.weight": MLXArray.zeros([32, 131, 1, 1], dtype: .float32),
            "model.backbone.encoder.rope_embeddings.periods": MLXArray.zeros([8], dtype: .float32),
            "model.head_pose.hand_pose_comps": MLXArray.eye(54),
        ]
        let sanitized = model.sanitize(weights: rawWeights)
        #expect(sanitized["backbone.encoder.embeddings.patch_embeddings.weight"]?.shape == [32, 8, 8, 3])
        #expect(sanitized["backbone.encoder.embeddings.register_tokens"]?.shape == [1, 2, 32])
        #expect(sanitized["backbone.encoder.layer.0.layer_scale1.lambda1"]?.shape == [32])
        #expect(sanitized["backbone.encoder.layer.0.attention.q_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["backbone.encoder.layer.0.attention.k_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["backbone.encoder.layer.0.attention.v_proj.weight"]?.shape == [32, 32])
        #expect(sanitized["backbone.encoder.layer.0.mlp.gate_proj.weight"]?.shape == [64, 32])
        #expect(sanitized["backbone.encoder.layer.0.mlp.down_proj.weight"]?.shape == [32, 64])
        #expect(sanitized["decoder.layers.0.ffn.layers.0.weight"]?.shape == [64, 32])
        #expect(sanitized["head_pose.proj.layers.0.weight"]?.shape == [8, 32])
        #expect(sanitized["ray_cond_emb.conv.weight"]?.shape == [32, 1, 1, 131])
        #expect(!sanitized.keys.contains { $0.contains("rope_embeddings") || $0.contains("hand_pose_comps") })
    }

    @Test("#228 TinyModel.make(.sam3DBody) predicts 519D MHR params, 3D vertices/joints, camera params, and matches reference math")
    func tinyModelParityAndMeshPrediction() throws {
        let model = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let modelCopy = try #require(try TinyModel.make(.sam3DBody) as? SAM3DBodyDINOv3Model)
        let keys = MLXRandom.split(key: MLXRandom.key(12602), into: 4)
        let pixels = MLXRandom.normal([1, 32, 32, 3], dtype: .float32, key: keys[0])
        let rays = MLXRandom.normal([1, 32, 32, 2], dtype: .float32, key: keys[1])
        let mask = MLXRandom.uniform(low: 0.0, high: 1.0, [1, 32, 32, 1], dtype: .float32, key: keys[2])
        let kpts = MLXArray([Float(16), Float(16), Float(8), Float(24)], [1, 2, 2])
        let kptLabels = MLXArray([Int32(0), Int32(5)], [1, 2])

        let predA = model.predict3DBody(pixelValues: pixels, camRays: rays, keypoints: kpts, keypointLabels: kptLabels, maskPrompt: mask)
        let predB = modelCopy.predict3DBody(pixelValues: pixels, camRays: rays, keypoints: kpts, keypointLabels: kptLabels, maskPrompt: mask)
        #expect(predA.poseParams.shape == [1, 519])
        #expect(predA.globalRot6D.shape == [1, 6])
        #expect(predA.bodyPose.shape == [1, 260])
        #expect(predA.shapeParams.shape == [1, 45])
        #expect(predA.scaleParams.shape == [1, 28])
        #expect(predA.handPose.shape == [1, 108])
        #expect(predA.faceExpr.shape == [1, 72])
        #expect(predA.cameraParams.shape == [1, 3])
        #expect(predA.vertices3D.shape == [1, 24, 3])
        #expect(predA.joints3D.shape == [1, 10, 3])
        #expect(predA.intermediatePoseParams.count == 1)
        #expect(predA.handClassLogits?.shape == [1, 2, 2])
        #expect(predA.handBBoxes?.shape == [1, 2, 4])
        eval(predA.poseParams, predB.poseParams, predA.vertices3D, predA.joints3D)
        let seedDiff = abs(predA.poseParams - predB.poseParams).max().item(Float.self)
        #expect(seedDiff < 1e-6)

        let tokIn = MLXRandom.normal([1, 32], dtype: .float32, key: keys[3])
        let refPose = SAM3DBodyTestSupport.referenceFFN(model.headPose.proj, x: tokIn)
        let gotPose = model.headPose(tokIn)
        eval(refPose, gotPose)
        #expect(abs(refPose - gotPose).max().item(Float.self) < 1e-5)

        let refVerts = matmul(predA.poseParams, model.headPose.vertexBasis).reshaped(1, 24, 3)
        eval(refVerts)
        #expect(abs(refVerts - predA.vertices3D).max().item(Float.self) < 1e-5)
    }

    @Test("ArchitectureIntrospector, ModelCapabilities, and UniversalSourceReader support model_config.yaml SAM-3D-Body directories")
    func introspectorCapabilitiesAndYAMLConverter() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains("sam-3d-body"))
        #expect(await VLMTypeRegistry.shared.contains("sam3d_body_dinov3"))
        #expect(ModelCapabilities.of(modelType: "sam-3d-body")?.verified == [])
        #expect(ModelCapabilities.of(modelType: "sam3d_body_dinov3")?.verified == [])
        #expect(HFReadinessClassifier.knownGoTypes.contains("sam3d_body_dinov3"))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: "sam3d_body_dinov3", path: "sam3d")
        }

        let dir = try SAM3DBodyTestSupport.makeTempDirectory(prefix: "sam3d-yaml")
        let outDir = try SAM3DBodyTestSupport.makeTempDirectory(prefix: "sam3d-yaml-out")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outDir)
        }
        let tinyYAML = """
        TRAIN:
          USE_FP16: true
          FP16_TYPE: bfloat16
        MODEL:
          IMAGE_SIZE:
            - 32
            - 32
          BACKBONE:
            TYPE: dinov3_vith16plus
            HIDDEN_SIZE: 32
            INTERMEDIATE_SIZE: 64
            NUM_HIDDEN_LAYERS: 2
            NUM_ATTENTION_HEADS: 4
            PATCH_SIZE: 8
          DECODER:
            TYPE: sam
            DIM: 32
            DEPTH: 2
            HEADS: 4
            MLP_DIM: 64
            DIM_HEAD: 8
            DO_INTERM_PREDS: true
            DO_KEYPOINT_TOKENS: true
            DO_HAND_DETECT_TOKENS: true
          MASK_EMBED_TYPE: v2
          PERSON_HEAD:
            POSE_TYPE: mhr
        """
        try Data(tinyYAML.utf8).write(to: dir.appending(component: "model_config.yaml"))
        let cfg = try SAM3DBodyConfiguration.fromModelConfigYAML(tinyYAML)
        let model = SAM3DBodyDINOv3Model(cfg)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))

        let topology = try TensorTopologyScanner().scan(directory: dir)
        let spec = try ArchitectureIntrospector().validateFailClosed(topology)
        #expect(spec.unmappedTensors.isEmpty)
        #expect(spec.outcome.confidence == 1.0)
        #expect(spec.outcome.resolvedExecutionPath == .composedNative)
        #expect(spec.multimodalTowers.contains { $0.modality == .vision })

        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "dense:bf16")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: dir, to: outDir, dtype: .bfloat16)
        #expect(summary.outputTensors == flat.count)
        #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "config.json").path))
        #expect(try UniversalSourceReader.detect(at: outDir).format == "dense:bf16")
    }
}
