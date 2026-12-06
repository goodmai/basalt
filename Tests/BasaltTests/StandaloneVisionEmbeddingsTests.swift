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

@Suite("Standalone DINOv3 and SigLIP 2 image embeddings (#827)")
struct StandaloneVisionEmbeddingsTests {
    @Test("Model detection accepts DINOv3 and SigLIP 2 variants and refuses --embedding-adapter",
          arguments: [
            ("dinov3_vit", false, true),
            ("dinov3", false, true),
            ("siglip2", false, true),
            ("siglip", false, true),
            ("siglip2_vision_model", false, true),
            ("siglip_vision_model", false, true),
            ("dinov3_vit", true, false),
            ("siglip2", true, false),
          ])
    func modelDetectionAndAdapterRefusal(modelType: String, hasAdapter: Bool, expectedAccepted: Bool) {
        let refusal = EmbeddingService.embedderRefusal(
            config: ["model_type": modelType],
            sentenceTransformersLayout: false,
            name: "org/vision-ckpt",
            hasAdapter: hasAdapter)
        #expect((refusal == nil) == expectedAccepted)
        if let refusal { #expect(refusal.contains("org/vision-ckpt")) }
    }

    @Test("Invalid DINOv3, SigLIP 2, preprocessor and missing-weights checkpoints raise typed load errors")
    func invalidConfigsAndMissingWeightsFailExplicitly() async throws {
        let cases: [(String, [String: Any], [String: Any]?)] = [
            ("dinov3-bad-head", ["model_type": "dinov3_vit", "hidden_size": 10, "num_attention_heads": 1, "image_size": 8, "patch_size": 4], nil),
            ("dinov3-bad-patch", ["model_type": "dinov3_vit", "hidden_size": 16, "num_attention_heads": 2, "image_size": 10, "patch_size": 4], nil),
            ("siglip2-no-text", ["model_type": "siglip2", "vision_config": ["hidden_size": 16, "num_attention_heads": 4, "image_size": 8, "patch_size": 4]], nil),
            ("siglip2-dim-mismatch", [
                "model_type": "siglip2",
                "vision_config": ["hidden_size": 16, "num_attention_heads": 4, "image_size": 8, "patch_size": 4],
                "text_config": ["hidden_size": 16, "projection_size": 24, "num_attention_heads": 4],
            ], nil),
            ("dinov3-bad-std", ["model_type": "dinov3_vit", "hidden_size": 16, "num_attention_heads": 2, "image_size": 8, "patch_size": 4], ["image_std": [0.2, 0.0, 0.2]]),
        ]
        for (tag, cfg, preproc) in cases {
            let dir = try Self.makeTempDir(tag)
            defer { try? FileManager.default.removeItem(at: dir) }
            try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
            if let preproc {
                try JSONSerialization.data(withJSONObject: preproc).write(to: dir.appending(component: "preprocessor_config.json"))
            }
            do {
                _ = try await EmbeddingService(embeddingModel: (id: tag, directory: dir), rerankModel: nil)
                Issue.record("expected invalid config failure for \(tag)")
            } catch {
                guard case .modelConfigurationInvalid = error else {
                    Issue.record("expected modelConfigurationInvalid for \(tag), got \(error)")
                    return
                }
            }
        }
        let missingWeightsDir = try Self.makeTempDir("dinov3-no-weights")
        defer { try? FileManager.default.removeItem(at: missingWeightsDir) }
        try JSONSerialization.data(withJSONObject: ["model_type": "dinov3_vit", "hidden_size": 16, "num_attention_heads": 2, "image_size": 8, "patch_size": 4])
            .write(to: missingWeightsDir.appending(component: "config.json"))
        do {
            _ = try await EmbeddingService(embeddingModel: (id: "dinov3-no-weights", directory: missingWeightsDir), rerankModel: nil)
            Issue.record("expected missing weights failure")
        } catch {
            guard case .weightsCorrupted = error else {
                Issue.record("expected weightsCorrupted, got \(error)")
                return
            }
        }
    }

    @Test("DINOv3 tiny-fixture forward pass matches scalar reference math, is deterministic, and refuses text inputs",
          arguments: [(2, false), (0, true)])
    func dinov3ParityAndDeterminism(numRegisterTokens: Int, useGatedMlp: Bool) async throws {
        let dir = try Self.makeTempDir("dinov3-\(numRegisterTokens)-\(useGatedMlp)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try DINOv3ParityFixture.create(at: dir, numRegisterTokens: numRegisterTokens, useGatedMlp: useGatedMlp)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/dinov3", directory: dir), rerankModel: nil)

        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.15, 0.10))
        let blue = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.10, 0.20, 0.85))
        let scaled = try VisionParityReference.solidPNG(width: 16, height: 16, rgb: (0.50, 0.60, 0.25))

        let first = try await service.embed([.image(try ImageInput(url: red.url)), .image(try ImageInput(url: blue.url))], dimensions: nil, yieldingTo: nil)
        let repeatRun = try await service.embed([.image(try ImageInput(url: red.url))], dimensions: nil, yieldingTo: nil)
        let resized = try await service.embed([.image(try ImageInput(url: scaled.url))], dimensions: nil, yieldingTo: nil)

        let refRed = try fixture.referenceForward(imageData: red.data)
        let refBlue = try fixture.referenceForward(imageData: blue.data)
        #expect(first.vectors.count == 2)
        #expect(first.promptTokens == 8)
        #expect(abs(Self.l2Norm(first.vectors[0]) - 1.0) < 1e-4)
        #expect(abs(Self.l2Norm(first.vectors[1]) - 1.0) < 1e-4)
        #expect(abs(Self.l2Norm(resized.vectors[0]) - 1.0) < 1e-4)
        #expect(Self.maxAbsDiff(first.vectors[0], refRed) < 1e-4)
        #expect(Self.maxAbsDiff(first.vectors[1], refBlue) < 1e-4)
        #expect(Self.maxAbsDiff(first.vectors[0], repeatRun.vectors[0]) < 1e-6)
        #expect(EmbeddingMath.cosineSimilarity(first.vectors[0], first.vectors[1]) < 0.999)

        do {
            _ = try await service.embed([.text("cat")], dimensions: nil, yieldingTo: nil)
            Issue.record("expected DINOv3 to refuse text input")
        } catch {
            guard case .invalidRequestStructure = error else {
                Issue.record("expected invalidRequestStructure, got \(error)")
                return
            }
        }
    }

    @Test("SigLIP 2 tiny-fixture FixRes and NaFlex image + text parity and calibrated image-text similarity",
          arguments: [false, true])
    func siglip2DualEncoderParityAndSimilarity(naFlex: Bool) async throws {
        let dir = try Self.makeTempDir("siglip2-\(naFlex)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try SigLIP2ParityFixture.create(at: dir, naFlex: naFlex)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2", directory: dir), rerankModel: nil)

        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.10, 0.15))
        let blue = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.10, 0.15, 0.85))
        let redInput = try ImageInput(url: red.url)
        let blueInput = try ImageInput(url: blue.url)

        let mixed = try await service.embed([.image(redInput), .tokens([2, 1]), .image(blueInput), .tokens([3, 1])], dimensions: nil, yieldingTo: nil)
        let refImgRed = try fixture.referenceImageEmbedding(imageData: red.data)
        let refImgBlue = try fixture.referenceImageEmbedding(imageData: blue.data)
        let refTokA = fixture.referenceTextEmbedding(tokens: [2, 1])
        let refTokB = fixture.referenceTextEmbedding(tokens: [3, 1])

        #expect(Self.maxAbsDiff(mixed.vectors[0], refImgRed) < 1e-4)
        #expect(Self.maxAbsDiff(mixed.vectors[1], refTokA) < 1e-4)
        #expect(Self.maxAbsDiff(mixed.vectors[2], refImgBlue) < 1e-4)
        #expect(Self.maxAbsDiff(mixed.vectors[3], refTokB) < 1e-4)

        let similarity = try await service.similarity(images: [redInput, blueInput], texts: ["a", "b"])
        let textOnly = try await service.embed([.text("a"), .text("b")], dimensions: nil, yieldingTo: nil)
        let scale = fixture.raw["logit_scale"]?.first ?? 0
        let bias = fixture.raw["logit_bias"]?.first ?? 0
        for i in 0 ..< 2 {
            let imgVec = i == 0 ? mixed.vectors[0] : mixed.vectors[2]
            for j in 0 ..< 2 {
                let expectedCos = EmbeddingMath.cosineSimilarity(imgVec, textOnly.vectors[j])
                let (expectedLogit, expectedProb) = EmbeddingMath.calibratedSimilarity(cosine: expectedCos, logitScale: scale, logitBias: bias)
                #expect(abs(similarity.cosines[i][j] - expectedCos) < 1e-5)
                #expect(abs(similarity.logits[i][j] - expectedLogit) < 1e-4)
                #expect(abs(similarity.probabilities[i][j] - expectedProb) < 1e-5)
            }
        }
        if naFlex {
            let rect = try VisionParityReference.solidPNG(width: 12, height: 8, rgb: (0.4, 0.7, 0.2))
            let rectInput = try ImageInput(url: rect.url)
            let singleRect = try await service.embed([.image(rectInput)], dimensions: nil, yieldingTo: nil)
            let multiBatch = try await service.embed([.image(redInput), .image(rectInput)], dimensions: nil, yieldingTo: nil)
            #expect(singleRect.promptTokens == 6)
            #expect(Self.maxAbsDiff(singleRect.vectors[0], multiBatch.vectors[1]) < 1e-4)
        }
    }

    @Test("REST /v1/embeddings handles multimodal images, base64 output, cosine similarity and returns 400 on malformed image inputs")
    func restMultimodalEmbeddingsAndValidation() async throws {
        let sigDir = try Self.makeTempDir("rest-siglip2")
        let dinoDir = try Self.makeTempDir("rest-dinov3")
        defer {
            try? FileManager.default.removeItem(at: sigDir)
            try? FileManager.default.removeItem(at: dinoDir)
        }
        _ = try SigLIP2ParityFixture.create(at: sigDir, naFlex: true)
        _ = try DINOv3ParityFixture.create(at: dinoDir, numRegisterTokens: 0, useGatedMlp: false)
        let sigService = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2", directory: sigDir), rerankModel: nil)
        let dinoService = try await EmbeddingService(embeddingModel: (id: "tiny/dinov3", directory: dinoDir), rerankModel: nil)

        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.15, 0.15))
        let redInput = try ImageInput(url: red.url)
        let sim = try await sigService.similarity(images: [redInput], texts: ["a"])

        try await Self.app(embeddingService: sigService).test(.router) { (client) async throws in
            let payload = #"{"input": [{"type": "image_url", "image_url": {"url": "\#(red.url)"}}, "a"]}"#
            let (status, body) = try await Self.post(client, "/v1/embeddings", payload)
            #expect(status == .ok)
            let data = try #require(body["data"] as? [[String: Any]])
            #expect(data.count == 2)
            let imgVec = try #require(data[0]["embedding"] as? [Double]).map(Float.init)
            let txtVec = try #require(data[1]["embedding"] as? [Double]).map(Float.init)
            #expect(abs(EmbeddingMath.cosineSimilarity(imgVec, txtVec) - sim.cosines[0][0]) < 1e-4)

            let b64Req = #"{"input": {"image": "\#(red.url)"}, "encoding_format": "base64"}"#
            let (b64Status, b64Body) = try await Self.post(client, "/v1/embeddings", b64Req)
            #expect(b64Status == .ok)
            let b64Data = try #require(b64Body["data"] as? [[String: Any]])
            let encoded = try #require(b64Data.first?["embedding"] as? String)
            #expect(Self.maxAbsDiff(try Self.decodeBase64Floats(encoded), imgVec) < 1e-5)

            for bad in [
                #"{"input": {"image": "https://example.com/cat.png"}}"#,
                #"{"input": {"image": "data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACwAAAAAAQABAAACAkQBADs="}}"#,
                #"{"input": {"image": "data:image/png;base64,not!valid!base64"}}"#,
                #"{"input": {"image": "data:image/png;base64,bm90LWFuLWltYWdl"}}"#,
                #"{"input": [{"type": "image_url", "image_url": {}}]}"#,
                #"{"input": {"image": "\#(red.url)"}, "dimensions": 4}"#,
            ] {
                let (errStatus, errBody) = try await Self.post(client, "/v1/embeddings", bad)
                #expect(errStatus == .badRequest, "expected 400 for \(bad), got \(errStatus) \(errBody)")
            }
        }

        try await Self.app(embeddingService: dinoService).test(.router) { (client) async throws in
            let (okStatus, _) = try await Self.post(client, "/v1/embeddings", #"{"input": {"image": "\#(red.url)"}}"#)
            #expect(okStatus == .ok)
            let (textRejectStatus, _) = try await Self.post(client, "/v1/embeddings", #"{"input": "cat"}"#)
            #expect(textRejectStatus == .badRequest)
        }
    }
}

extension StandaloneVisionEmbeddingsTests {
    @Test("Vision-only siglip2_vision_model loads safely, strips dual-encoder keys, matches reference and refuses text")
    func siglip2VisionOnlyLoadsAndRefusesText() async throws {
        let dir = try Self.makeTempDir("siglip2-vision-only")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try SigLIP2ParityFixture.create(at: dir, naFlex: true)
        let visionOnlyConfig: [String: Any] = [
            "model_type": "siglip2_vision_model",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_channels": 3,
            "image_size": 8,
            "patch_size": 4,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "num_patches": 4,
        ]
        try JSONSerialization.data(withJSONObject: visionOnlyConfig).write(to: dir.appending(component: "config.json"))
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/siglip2-vision", directory: dir), rerankModel: nil)
        let red = try VisionParityReference.solidPNG(width: 8, height: 8, rgb: (0.85, 0.10, 0.15))
        let result = try await service.embed([.image(try ImageInput(url: red.url))], dimensions: nil, yieldingTo: nil)
        #expect(Self.maxAbsDiff(result.vectors[0], try fixture.referenceImageEmbedding(imageData: red.data)) < 1e-4)
        do {
            _ = try await service.embed([.text("hello")], dimensions: nil, yieldingTo: nil)
            Issue.record("expected siglip2_vision_model to refuse text input")
        } catch {
            guard case .invalidRequestStructure = error else {
                Issue.record("expected invalidRequestStructure, got \(error)")
                return
            }
        }
    }
}

private extension StandaloneVisionEmbeddingsTests {
    static func makeTempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-vision-embed-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func app(embeddingService: EmbeddingService) throws -> Application<RouterResponder<BasicRequestContext>> {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine(), maxTokens: 65536, telemetry: TelemetryTracker())
        let config = try ServerConfig(modelPath: "org/mock-model")
        return Application(router: RESTServer(orchestrator: orch, config: config, embeddings: embeddingService).makeRouter())
    }

    static func post(_ client: some TestClientProtocol, _ uri: String, _ body: String) async throws -> (HTTPResponse.Status, [String: Any]) {
        try await client.execute(uri: uri, method: .post, headers: [.contentType: "application/json"], body: ByteBuffer(string: body)) { res in
            (res.status, (try? JSONSerialization.jsonObject(with: Data(String(buffer: res.body).utf8)) as? [String: Any]) ?? [:])
        }
    }

    static func decodeBase64Floats(_ base64: String) throws -> [Float] {
        let bytes = [UInt8](try #require(Data(base64Encoded: base64)))
        return stride(from: 0, to: bytes.count, by: 4).map { offset in
            Float(bitPattern: (0 ..< 4).reduce(UInt32(0)) { $0 | UInt32(bytes[offset + $1]) << ($1 * 8) })
        }
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    static func l2Norm(_ values: [Float]) -> Float {
        sqrt(values.reduce(Float(0)) { $0 + $1 * $1 })
    }
}
