import Testing
import Foundation
import MLX
import Hummingbird
import HummingbirdTesting
import NIOCore
import HTTPTypes
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct DINOv2ParityFixture {
    let hiddenSize = 16
    let numLayers = 2
    let numHeads = 2
    let imageSize = 8
    let patchSize = 4
    let mlpHidden: Int
    let numRegisterTokens: Int
    let useSwiGLU: Bool
    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]
    let raw: [String: [Float]]

    static func create(at dir: URL, numRegisterTokens: Int, useSwiGLU: Bool) throws -> DINOv2ParityFixture {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let mlpRatio = useSwiGLU ? 4 : 2
        let mlpHidden = useSwiGLU ? (((Int(Double(16 * mlpRatio) * 2.0 / 3.0) + 7) / 8) * 8) : (16 * mlpRatio)
        try writeConfig(at: dir, numRegisterTokens: numRegisterTokens, useSwiGLU: useSwiGLU, mlpRatio: mlpRatio)
        var raw: [String: [Float]] = [:]
        var arrays: [String: MLXArray] = [:]
        var seed = 600
        func add(_ key: String, _ shape: [Int], ones: Bool = false) {
            seed += 1
            let values = ones
                ? [Float](repeating: 1.0, count: shape.reduce(1, *))
                : VisionParityReference.deterministicArray(shape, seed: seed, scale: 0.2)
            raw[key] = values
            arrays[key] = MLXArray(values, shape)
        }
        add("embeddings.cls_token", [1, 1, 16])
        add("embeddings.position_embeddings", [1, 5, 16])
        if numRegisterTokens > 0 { add("embeddings.register_tokens", [1, numRegisterTokens, 16]) }
        add("embeddings.patch_embeddings.projection.weight", [16, 3, 4, 4])
        add("embeddings.patch_embeddings.projection.bias", [16])
        arrays["embeddings.mask_token"] = zeros([1, 16])
        for i in 0 ..< 2 {
            let p = "encoder.layer.\(i)"
            add("\(p).norm1.weight", [16], ones: true)
            add("\(p).norm1.bias", [16])
            add("\(p).attention.attention.query.weight", [16, 16])
            add("\(p).attention.attention.query.bias", [16])
            add("\(p).attention.attention.key.weight", [16, 16])
            add("\(p).attention.attention.key.bias", [16])
            add("\(p).attention.attention.value.weight", [16, 16])
            add("\(p).attention.attention.value.bias", [16])
            add("\(p).attention.output.dense.weight", [16, 16])
            add("\(p).attention.output.dense.bias", [16])
            add("\(p).layer_scale1.lambda1", [16])
            add("\(p).norm2.weight", [16], ones: true)
            add("\(p).norm2.bias", [16])
            if useSwiGLU {
                add("\(p).mlp.weights_in.weight", [2 * mlpHidden, 16])
                add("\(p).mlp.weights_in.bias", [2 * mlpHidden])
                add("\(p).mlp.weights_out.weight", [16, mlpHidden])
                add("\(p).mlp.weights_out.bias", [16])
            } else {
                add("\(p).mlp.fc1.weight", [mlpHidden, 16])
                add("\(p).mlp.fc1.bias", [mlpHidden])
                add("\(p).mlp.fc2.weight", [16, mlpHidden])
                add("\(p).mlp.fc2.bias", [16])
            }
            add("\(p).layer_scale2.lambda1", [16])
        }
        add("layernorm.weight", [16], ones: true)
        add("layernorm.bias", [16])
        try MLX.save(arrays: arrays, url: dir.appending(component: "model.safetensors"))
        return DINOv2ParityFixture(mlpHidden: mlpHidden, numRegisterTokens: numRegisterTokens, useSwiGLU: useSwiGLU, raw: raw)
    }

    private static func writeConfig(at dir: URL, numRegisterTokens: Int, useSwiGLU: Bool, mlpRatio: Int) throws {
        let cfg: [String: Any] = [
            "model_type": numRegisterTokens > 0 ? "dinov2_with_registers" : "dinov2",
            "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "mlp_ratio": mlpRatio,
            "hidden_act": "gelu", "layer_norm_eps": 1e-6, "layerscale_value": 0.25,
            "image_size": 8, "patch_size": 4, "num_channels": 3, "qkv_bias": true,
            "use_swiglu_ffn": useSwiGLU, "num_register_tokens": numRegisterTokens,
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        let preproc: [String: Any] = [
            "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
            "size": ["height": 8, "width": 8], "do_rescale": true, "do_normalize": true, "resample": 3,
        ]
        try JSONSerialization.data(withJSONObject: preproc).write(to: dir.appending(component: "preprocessor_config.json"))
    }

    func referenceTokens(imageData: Data) throws -> (clsNormalized: [Float], registers: [[Float]], patches: [[Float]]) {
        let decoded = try ImagePNGCodec.decodePixels(imageData)
        let patchVecs = convPatches(decoded: decoded)
        let cls = raw["embeddings.cls_token"] ?? []
        let pos = raw["embeddings.position_embeddings"] ?? []
        var clsAndPatches = [cls] + patchVecs
        for i in clsAndPatches.indices {
            let base = i * hiddenSize
            clsAndPatches[i] = (0 ..< hiddenSize).map { clsAndPatches[i][$0] + pos[base + $0] }
        }
        var tokens: [[Float]] = [clsAndPatches[0]]
        if numRegisterTokens > 0 {
            let regs = raw["embeddings.register_tokens"] ?? []
            for r in 0 ..< numRegisterTokens {
                tokens.append(Array(regs[r * hiddenSize ..< (r + 1) * hiddenSize]))
            }
        }
        tokens.append(contentsOf: clsAndPatches.dropFirst())
        for i in 0 ..< numLayers {
            tokens = forwardLayer(i, tokens: tokens)
        }
        let normed = tokens.map {
            VisionParityReference.layerNorm($0, weight: raw["layernorm.weight"] ?? [], bias: raw["layernorm.bias"] ?? [], eps: 1e-6)
        }
        let regsOut = numRegisterTokens > 0 ? Array(normed[1 ..< (1 + numRegisterTokens)]) : []
        let patchesOut = Array(normed[(1 + numRegisterTokens)...])
        return (EmbeddingMath.l2Normalized(normed[0]), regsOut, patchesOut)
    }

    private func convPatches(decoded: DecodedImageBuffer) -> [[Float]] {
        let w = raw["embeddings.patch_embeddings.projection.weight"] ?? []
        let b = raw["embeddings.patch_embeddings.projection.bias"] ?? []
        var out: [[Float]] = []
        for py in 0 ..< 2 {
            for px in 0 ..< 2 {
                let vec = (0 ..< hiddenSize).map { oc -> Float in
                    var acc = Double(b[oc])
                    for c in 0 ..< 3 {
                        for dy in 0 ..< patchSize {
                            for dx in 0 ..< patchSize {
                                let pxVal = decoded.pixels[((py * patchSize + dy) * decoded.width + (px * patchSize + dx)) * decoded.channels + c]
                                let normed = (pxVal - mean[c]) / std[c]
                                let wIdx = ((oc * 3 + c) * patchSize + dy) * patchSize + dx
                                acc += Double(w[wIdx]) * Double(normed)
                            }
                        }
                    }
                    return Float(acc)
                }
                out.append(vec)
            }
        }
        return out
    }

    private func forwardLayer(_ idx: Int, tokens: [[Float]]) -> [[Float]] {
        let p = "encoder.layer.\(idx)"
        let n1 = tokens.map { VisionParityReference.layerNorm($0, weight: raw["\(p).norm1.weight"] ?? [], bias: raw["\(p).norm1.bias"] ?? [], eps: 1e-6) }
        let q = n1.map { VisionParityReference.linear($0, weight: raw["\(p).attention.attention.query.weight"] ?? [], bias: raw["\(p).attention.attention.query.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let k = n1.map { VisionParityReference.linear($0, weight: raw["\(p).attention.attention.key.weight"] ?? [], bias: raw["\(p).attention.attention.key.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let v = n1.map { VisionParityReference.linear($0, weight: raw["\(p).attention.attention.value.weight"] ?? [], bias: raw["\(p).attention.attention.value.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let attn = VisionParityReference.attention(queries: q, keys: k, values: v, numHeads: numHeads, keyMask: nil)
        let proj = attn.map { VisionParityReference.linear($0, weight: raw["\(p).attention.output.dense.weight"] ?? [], bias: raw["\(p).attention.output.dense.bias"], inDim: hiddenSize, outDim: hiddenSize) }
        let ls1 = raw["\(p).layer_scale1.lambda1"] ?? []
        let mid = tokens.indices.map { t in (0 ..< hiddenSize).map { tokens[t][$0] + proj[t][$0] * ls1[$0] } }
        let n2 = mid.map { VisionParityReference.layerNorm($0, weight: raw["\(p).norm2.weight"] ?? [], bias: raw["\(p).norm2.bias"] ?? [], eps: 1e-6) }
        let ls2 = raw["\(p).layer_scale2.lambda1"] ?? []
        return mid.indices.map { t in
            let mlpOut: [Float]
            if useSwiGLU {
                let fused = VisionParityReference.linear(n2[t], weight: raw["\(p).mlp.weights_in.weight"] ?? [], bias: raw["\(p).mlp.weights_in.bias"], inDim: hiddenSize, outDim: 2 * mlpHidden)
                let gated = (0 ..< mlpHidden).map { i in (fused[i] / (1.0 + exp(-fused[i]))) * fused[mlpHidden + i] }
                mlpOut = VisionParityReference.linear(gated, weight: raw["\(p).mlp.weights_out.weight"] ?? [], bias: raw["\(p).mlp.weights_out.bias"], inDim: mlpHidden, outDim: hiddenSize)
            } else {
                let h1 = VisionParityReference.linear(n2[t], weight: raw["\(p).mlp.fc1.weight"] ?? [], bias: raw["\(p).mlp.fc1.bias"], inDim: hiddenSize, outDim: mlpHidden).map(VisionParityReference.gelu)
                mlpOut = VisionParityReference.linear(h1, weight: raw["\(p).mlp.fc2.weight"] ?? [], bias: raw["\(p).mlp.fc2.bias"], inDim: mlpHidden, outDim: hiddenSize)
            }
            return (0 ..< hiddenSize).map { mid[t][$0] + mlpOut[$0] * ls2[$0] }
        }
    }
}

@Suite("Standalone DINOv2, DINOv3 token extraction, and SigLIP 2 text encoder (#1292)")
struct DINOv2AndSigLIP2EncoderTests {
    @Test("DINOv2 and DINOv2-with-registers forward, SwiGLU FFN, and CLS/register/patch extraction match scalar reference",
          arguments: [(0, false), (2, true)])
    func dinov2ParityAndFeatureExtraction(numRegisterTokens: Int, useSwiGLU: Bool) async throws {
        let dir = try Self.makeTempDir("dinov2-\(numRegisterTokens)-\(useSwiGLU)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try DINOv2ParityFixture.create(at: dir, numRegisterTokens: numRegisterTokens, useSwiGLU: useSwiGLU)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/dinov2", directory: dir), rerankModel: nil)

        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.15, 0.10))
        let redInput = try ImageInput(url: red.url)
        let emb = try await service.embed([.image(redInput)], dimensions: nil, yieldingTo: nil)
        let ref = try fixture.referenceTokens(imageData: red.data)
        #expect(emb.vectors.count == 1 && emb.promptTokens == 4)
        #expect(Self.maxAbsDiff(emb.vectors[0], ref.clsNormalized) < 1e-4)

        let extracted = try await service.extractVisionFeatures([redInput])
        #expect(extracted.count == 1)
        #expect(extracted[0].gridHeight == 2 && extracted[0].gridWidth == 2)
        #expect(extracted[0].registerVectors.count == numRegisterTokens)
        #expect(extracted[0].patchVectors.count == 4)
        #expect(Self.maxAbsDiff(extracted[0].clsVector, ref.clsNormalized) < 1e-4)
        for idx in 0 ..< numRegisterTokens {
            #expect(Self.maxAbsDiff(extracted[0].registerVectors[idx], ref.registers[idx]) < 1e-4)
        }
        for idx in 0 ..< 4 {
            #expect(Self.maxAbsDiff(extracted[0].patchVectors[idx], ref.patches[idx]) < 1e-4)
        }
    }

    @Test("DINOv2 bicubic position interpolation supports arbitrary grids, DINOv3 exposes register+patch features, and invalid DINOv2 configs fail")
    func dinov2BicubicInterpolationAndDINOv3Features() async throws {
        let model = try #require(try TinyModel.makeEncoder(.dinov2WithRegisters) as? DINOv2ViTModel)
        let pixels12 = MLXRandom.normal([1, 12, 12, 3], key: MLXRandom.key(42))
        let feat = model.forwardFeatures(pixels12)
        eval(feat.lastHiddenState, feat.clsToken, feat.patchTokens, feat.patchGrid)
        #expect(feat.lastHiddenState.shape == [1, 1 + 2 + 9, 16])
        #expect(feat.clsToken.shape == [1, 16])
        #expect(feat.registerTokens?.shape == [1, 2, 16])
        #expect(feat.patchTokens.shape == [1, 9, 16])
        #expect(feat.patchGrid.shape == [1, 3, 3, 16])
        #expect(feat.lastHiddenState.asArray(Float.self).allSatisfy { $0.isFinite })

        let dino3Dir = try Self.makeTempDir("dinov3-features")
        defer { try? FileManager.default.removeItem(at: dino3Dir) }
        _ = try DINOv3ParityFixture.create(at: dino3Dir, numRegisterTokens: 2, useGatedMlp: false)
        let dino3Service = try await EmbeddingService(embeddingModel: (id: "tiny/dinov3", directory: dino3Dir), rerankModel: nil)
        let img = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.2, 0.7, 0.4))
        let dino3Feat = try await dino3Service.extractVisionFeatures([try ImageInput(url: img.url)])
        #expect(dino3Feat[0].registerVectors.count == 2 && dino3Feat[0].patchVectors.count == 4)
        #expect(dino3Feat[0].clsVector.allSatisfy { $0.isFinite })

        for bad in [
            #"{"model_type":"dinov2","hidden_size":15,"num_attention_heads":2,"image_size":8,"patch_size":4}"#,
            #"{"model_type":"dinov2","hidden_size":16,"num_attention_heads":2,"image_size":10,"patch_size":4}"#,
            #"{"model_type":"dinov2","hidden_size":16,"num_attention_heads":2,"num_channels":4,"image_size":8,"patch_size":4}"#,
            #"{"model_type":"dinov2","hidden_size":16,"num_attention_heads":2,"num_register_tokens":-1,"image_size":8,"patch_size":4}"#,
        ] {
            #expect(throws: BasaltError.self) {
                _ = try DINOv2ViTConfiguration.decode(from: Data(bad.utf8), path: "bad-dinov2")
            }
        }
    }

    @Test("Standalone siglip2_text_model loads unprefixed and dual-stripped checkpoints, matches reference, and refuses images")
    func standaloneSigLIP2TextModelParityAndRefusals() async throws {
        let dualStrippedDir = try Self.makeTempDir("siglip2-text-dual")
        let unprefixedDir = try Self.makeTempDir("siglip2-text-unprefixed")
        defer {
            try? FileManager.default.removeItem(at: dualStrippedDir)
            try? FileManager.default.removeItem(at: unprefixedDir)
        }
        let fixture = try SigLIP2ParityFixture.create(at: dualStrippedDir, naFlex: true)
        let textOnlyCfg: [String: Any] = [
            "model_type": "siglip2_text_model",
            "vocab_size": 16, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "max_position_embeddings": 8,
            "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6, "projection_size": 16,
            "pad_token_id": 0, "eos_token_id": 1,
        ]
        try JSONSerialization.data(withJSONObject: textOnlyCfg).write(to: dualStrippedDir.appending(component: "config.json"))
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2-text", directory: dualStrippedDir), rerankModel: nil)
        let out = try await service.embed([.tokens([2, 1]), .tokens([3, 1])], dimensions: nil, yieldingTo: nil)
        #expect(Self.maxAbsDiff(out.vectors[0], fixture.referenceTextEmbedding(tokens: [2, 1])) < 1e-4)
        #expect(Self.maxAbsDiff(out.vectors[1], fixture.referenceTextEmbedding(tokens: [3, 1])) < 1e-4)

        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.8, 0.2, 0.2))
        let redInput = try ImageInput(url: red.url)
        await Self.expectInvalidRequest { _ = try await service.embed([.image(redInput)], dimensions: nil, yieldingTo: nil) }
        await Self.expectInvalidRequest { _ = try await service.similarity(images: [redInput], texts: ["a"]) }
        await Self.expectInvalidRequest { _ = try await service.extractVisionFeatures([redInput]) }

        try FileManager.default.createDirectory(at: unprefixedDir, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: textOnlyCfg).write(to: unprefixedDir.appending(component: "config.json"))
        let allWeights = try MLX.loadArrays(url: dualStrippedDir.appending(component: "model.safetensors"), stream: .cpu)
        var unprefixedWeights: [String: MLXArray] = [:]
        for (k, v) in allWeights where k.hasPrefix("text_model.") {
            unprefixedWeights[String(k.dropFirst("text_model.".count))] = v
        }
        try MLX.save(arrays: unprefixedWeights, url: unprefixedDir.appending(component: "model.safetensors"))
        let unprefixedService = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2-text-bare", directory: unprefixedDir), rerankModel: nil)
        let bareOut = try await unprefixedService.embed([.tokens([2, 1])], dimensions: nil, yieldingTo: nil)
        #expect(Self.maxAbsDiff(bareOut.vectors[0], fixture.referenceTextEmbedding(tokens: [2, 1])) < 1e-4)

        let oihwPatch = MLXArray(VisionParityReference.deterministicArray([16, 3, 4, 4], seed: 91), [16, 3, 4, 4])
        let sanitizedMLX = SigLIP2Sanitizer.sanitize(
            ["vision_model.embeddings.patch_embedding.weight": oihwPatch],
            metadata: ["format": "mlx"],
            visionOnly: true)
        let expectedFlat = oihwPatch.transposed(0, 2, 3, 1).reshaped(16, -1)
        eval(expectedFlat)
        #expect(Self.maxAbsDiff(sanitizedMLX["vision_model.embeddings.patch_embedding.weight"]?.asArray(Float.self) ?? [], expectedFlat.asArray(Float.self)) < 1e-6)
    }

    @Test("TinyModel.EncoderFamily fixtures are deterministic across all 7 encoder families and registered in HF coverage catalog")
    func tinyEncoderFamilyDeterminismAndHFCatalog() throws {
        for family in TinyModel.EncoderFamily.allCases {
            let a = try TinyModel.makeEncoder(family)
            let b = try TinyModel.makeEncoder(family)
            let flatA = a.parameters().flattened()
            let flatB = b.parameters().flattened()
            #expect(flatA.count == flatB.count && !flatA.isEmpty, "\(family.rawValue)")
            if let firstA = flatA.first?.1, let firstB = flatB.first?.1 {
                #expect(Self.maxAbsDiff(firstA.asArray(Float.self), firstB.asArray(Float.self)) < 1e-6, "\(family.rawValue)")
            }
        }
        for modelType in ["modernbert", "dinov2", "dinov2_with_registers", "dinov3_vit", "siglip2", "siglip2_vision_model", "siglip2_text_model", "siglip_text_model"] {
            #expect(HFSupportedModalities.inferFromModelType(modelType) == .featureExtraction, "\(modelType)")
            let entry = HFRepoSnapshotEntry(
                id: "org/\(modelType)",
                downloads: 100,
                metadata: HFRepoMetadata(pipelineTag: "feature-extraction", modelType: modelType, tags: ["safetensors"]),
                readiness: .blocked(reason: "pending"))
            #expect(HFReadinessClassifier.classify(entry: entry) == .go, "\(modelType)")
        }
    }
}

private extension DINOv2AndSigLIP2EncoderTests {
    static func makeTempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-dino2-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    static func expectInvalidRequest(_ op: () async throws -> Void) async {
        do {
            try await op()
            Issue.record("expected invalidRequestStructure")
        } catch let error as BasaltError {
            guard case .invalidRequestStructure = error else {
                Issue.record("expected invalidRequestStructure, got \(error)")
                return
            }
        } catch {
            Issue.record("expected BasaltError, got \(error)")
        }
    }
}
