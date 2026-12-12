import Testing
import Foundation
import MLX
import MLXNN
import Hummingbird
import HummingbirdTesting
import NIOCore
import HTTPTypes
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private struct ModernBERTReferenceFixture {
    let vocabSize = 32
    let hiddenSize = 16
    let intermediateSize = 24
    let numLayers = 4
    let numHeads = 2
    let localAttention = 4
    let globalEveryN = 3
    let globalTheta: Float = 160_000.0
    let localTheta: Float = 10_000.0
    let normEps: Float = 1e-5
    let normBias: Bool
    let includeMLMHead: Bool
    let untiedDecoder: Bool
    let raw: [String: [Float]]

    static func create(
        at dir: URL,
        normBias: Bool = false,
        includeMLMHead: Bool = true,
        untiedDecoder: Bool = false,
        prefixWithModel: Bool = true,
        pooling: String = "mean"
    ) throws -> ModernBERTReferenceFixture {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeConfig(at: dir, normBias: normBias, includeMLMHead: includeMLMHead, untiedDecoder: untiedDecoder, pooling: pooling)
        var seed = 400
        var raw: [String: [Float]] = [:]
        var arrays: [String: MLXArray] = [:]
        func add(_ key: String, _ shape: [Int], ones: Bool = false, isHead: Bool = false) {
            seed += 1
            let vals = ones
                ? [Float](repeating: 1.0, count: shape.reduce(1, *))
                : VisionParityReference.deterministicArray(shape, seed: seed, scale: 0.2)
            raw[key] = vals
            let savedKey = (prefixWithModel && !isHead) ? "model.\(key)" : key
            arrays[savedKey] = MLXArray(vals, shape)
        }
        add("embeddings.tok_embeddings.weight", [32, 16])
        add("embeddings.norm.weight", [16], ones: true)
        if normBias { add("embeddings.norm.bias", [16]) }
        for idx in 0 ..< 4 {
            let p = "layers.\(idx)"
            if idx > 0 {
                add("\(p).attn_norm.weight", [16], ones: true)
                if normBias { add("\(p).attn_norm.bias", [16]) }
            }
            add("\(p).attn.Wqkv.weight", [48, 16])
            add("\(p).attn.Wo.weight", [16, 16])
            add("\(p).mlp_norm.weight", [16], ones: true)
            if normBias { add("\(p).mlp_norm.bias", [16]) }
            add("\(p).mlp.Wi.weight", [48, 16])
            add("\(p).mlp.Wo.weight", [16, 24])
        }
        add("final_norm.weight", [16], ones: true)
        if normBias { add("final_norm.bias", [16]) }
        if includeMLMHead {
            add("head.dense.weight", [16, 16], isHead: true)
            add("head.norm.weight", [16], ones: true, isHead: true)
            if normBias { add("head.norm.bias", [16], isHead: true) }
            add("decoder.bias", [32], isHead: true)
            if untiedDecoder { add("decoder.weight", [32, 16], isHead: true) }
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "model.safetensors"))
        return ModernBERTReferenceFixture(
            normBias: normBias,
            includeMLMHead: includeMLMHead,
            untiedDecoder: untiedDecoder,
            raw: raw)
    }

    private static func writeConfig(
        at dir: URL,
        normBias: Bool,
        includeMLMHead: Bool,
        untiedDecoder: Bool,
        pooling: String
    ) throws {
        var cfg: [String: Any] = [
            "model_type": "modernbert",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "max_position_embeddings": 64,
            "norm_eps": 1e-5,
            "norm_bias": normBias,
            "global_attn_every_n_layers": 3,
            "local_attention": 4,
            "global_rope_theta": 160_000.0,
            "local_rope_theta": 10_000.0,
            "attention_bias": false,
            "mlp_bias": false,
            "classifier_bias": false,
            "classifier_activation": "gelu",
            "classifier_pooling": pooling,
            "decoder_bias": true,
            "tie_word_embeddings": !untiedDecoder,
            "pad_token_id": 0,
            "mask_token_id": 4,
        ]
        cfg["architectures"] = includeMLMHead ? ["ModernBertForMaskedLM"] : ["ModernBertModel"]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
        let vocab = #"{"<pad>":0,"<cls>":1,"<sep>":2,"<unk>":3,"<mask>":4,"cat":5,"dog":6," ":7,"sat":8,"mat":9}"#
        try Data(#"{"model":{"type":"BPE","vocab":\#(vocab),"merges":[],"unk_token":"<unk>"},"added_tokens":[]}"#.utf8)
            .write(to: dir.appending(component: "tokenizer.json"))
    }
}

private extension ModernBERTReferenceFixture {
    func referenceHiddenStates(tokens: [Int]) -> [[Float]] {
        let embW = raw["embeddings.tok_embeddings.weight"] ?? []
        let zeroBias = [Float](repeating: 0, count: hiddenSize)
        var hidden = tokens.map { tok in
            let row = Array(embW[tok * hiddenSize ..< (tok + 1) * hiddenSize])
            return VisionParityReference.layerNorm(
                row,
                weight: raw["embeddings.norm.weight"] ?? [],
                bias: normBias ? (raw["embeddings.norm.bias"] ?? zeroBias) : zeroBias,
                eps: normEps)
        }
        for idx in 0 ..< numLayers {
            hidden = forwardLayer(idx, hidden: hidden, zeroBias: zeroBias)
        }
        return hidden.map {
            VisionParityReference.layerNorm(
                $0,
                weight: raw["final_norm.weight"] ?? [],
                bias: normBias ? (raw["final_norm.bias"] ?? zeroBias) : zeroBias,
                eps: normEps)
        }
    }

    func referencePooledNormalized(tokens: [Int], pooling: String) -> [Float] {
        let hidden = referenceHiddenStates(tokens: tokens)
        let pooled: [Float]
        if pooling == "cls" {
            pooled = hidden[0]
        } else {
            let count = Float(hidden.count)
            pooled = (0 ..< hiddenSize).map { d in
                hidden.reduce(Float(0)) { $0 + $1[d] } / count
            }
        }
        return EmbeddingMath.l2Normalized(pooled)
    }

    func referenceMaskedLogits(tokens: [Int]) -> [[Float]] {
        let hidden = referenceHiddenStates(tokens: tokens)
        let zeroBias = [Float](repeating: 0, count: hiddenSize)
        let denseW = raw["head.dense.weight"] ?? []
        let headNormW = raw["head.norm.weight"] ?? []
        let headNormB = normBias ? (raw["head.norm.bias"] ?? zeroBias) : zeroBias
        let decW = untiedDecoder ? (raw["decoder.weight"] ?? []) : (raw["embeddings.tok_embeddings.weight"] ?? [])
        let decB = raw["decoder.bias"]
        return hidden.map { row in
            let h = VisionParityReference.linear(row, weight: denseW, bias: nil, inDim: hiddenSize, outDim: hiddenSize)
                .map(VisionParityReference.gelu)
            let normed = VisionParityReference.layerNorm(h, weight: headNormW, bias: headNormB, eps: normEps)
            return VisionParityReference.linear(normed, weight: decW, bias: decB, inDim: hiddenSize, outDim: vocabSize)
        }
    }

    private func forwardLayer(_ idx: Int, hidden: [[Float]], zeroBias: [Float]) -> [[Float]] {
        let p = "layers.\(idx)"
        let attnIn: [[Float]] = idx == 0 ? hidden : hidden.map {
            VisionParityReference.layerNorm(
                $0,
                weight: raw["\(p).attn_norm.weight"] ?? [],
                bias: normBias ? (raw["\(p).attn_norm.bias"] ?? zeroBias) : zeroBias,
                eps: normEps)
        }
        let wqkv = raw["\(p).attn.Wqkv.weight"] ?? []
        let wo = raw["\(p).attn.Wo.weight"] ?? []
        let qkv = attnIn.map { VisionParityReference.linear($0, weight: wqkv, bias: nil, inDim: hiddenSize, outDim: 3 * hiddenSize) }
        let q = qkv.map { Array($0[0 ..< hiddenSize]) }
        let k = qkv.map { Array($0[hiddenSize ..< 2 * hiddenSize]) }
        let v = qkv.map { Array($0[2 * hiddenSize ..< 3 * hiddenSize]) }
        let isGlobal = idx % globalEveryN == 0
        let theta = isGlobal ? globalTheta : localTheta
        let attnOut = Self.ropeWindowAttention(
            q: q, k: k, v: v, numHeads: numHeads, theta: theta,
            radius: isGlobal ? nil : (localAttention / 2))
        let proj = attnOut.map { VisionParityReference.linear($0, weight: wo, bias: nil, inDim: hiddenSize, outDim: hiddenSize) }
        let mid = zip(hidden, proj).map { zip($0, $1).map(+) }
        let mlpNormed = mid.map {
            VisionParityReference.layerNorm(
                $0,
                weight: raw["\(p).mlp_norm.weight"] ?? [],
                bias: normBias ? (raw["\(p).mlp_norm.bias"] ?? zeroBias) : zeroBias,
                eps: normEps)
        }
        let wi = raw["\(p).mlp.Wi.weight"] ?? []
        let mlpWo = raw["\(p).mlp.Wo.weight"] ?? []
        return zip(mid, mlpNormed).map { res, x in
            let fused = VisionParityReference.linear(x, weight: wi, bias: nil, inDim: hiddenSize, outDim: 2 * intermediateSize)
            let gated = (0 ..< intermediateSize).map { i in VisionParityReference.gelu(fused[i]) * fused[intermediateSize + i] }
            let down = VisionParityReference.linear(gated, weight: mlpWo, bias: nil, inDim: intermediateSize, outDim: hiddenSize)
            return zip(res, down).map(+)
        }
    }

    private static func ropeWindowAttention(
        q: [[Float]],
        k: [[Float]],
        v: [[Float]],
        numHeads: Int,
        theta: Float,
        radius: Int?
    ) -> [[Float]] {
        let hidden = q[0].count
        let headDim = hidden / numHeads
        let half = headDim / 2
        let scale = 1.0 / sqrt(Double(headDim))
        let invFreq = (0 ..< half).map { pow(Double(theta), -2.0 * Double($0) / Double(headDim)) }
        func rotate(_ vec: [Float], pos: Int) -> [Float] {
            var out = [Float](repeating: 0, count: headDim)
            for i in 0 ..< half {
                let angle = Double(pos) * invFreq[i]
                let c = cos(angle)
                let s = sin(angle)
                out[i] = Float(Double(vec[i]) * c - Double(vec[i + half]) * s)
                out[i + half] = Float(Double(vec[i + half]) * c + Double(vec[i]) * s)
            }
            return out
        }
        var result = Array(repeating: Array(repeating: Float(0), count: hidden), count: q.count)
        for h in 0 ..< numHeads {
            let off = h * headDim
            let qH = q.indices.map { rotate(Array(q[$0][off ..< off + headDim]), pos: $0) }
            let kH = k.indices.map { rotate(Array(k[$0][off ..< off + headDim]), pos: $0) }
            let vH = v.indices.map { Array(v[$0][off ..< off + headDim]) }
            for qi in q.indices {
                let scores = k.indices.map { ki -> Double in
                    if let radius, abs(qi - ki) > radius { return -Double.infinity }
                    return (0 ..< headDim).reduce(0.0) { $0 + Double(qH[qi][$1]) * Double(kH[ki][$1]) } * scale
                }
                let maxS = scores.filter(\.isFinite).max() ?? 0
                let w = scores.map { $0.isFinite ? exp($0 - maxS) : 0.0 }
                let sumW = max(1e-12, w.reduce(0.0, +))
                for d in 0 ..< headDim {
                    result[qi][off + d] = Float(k.indices.reduce(0.0) { $0 + (w[$1] / sumW) * Double(vH[$1][d]) })
                }
            }
        }
        return result
    }
}

@Suite("ModernBERT bidirectional alternating local/global RoPE encoder (#1292)")
struct ModernBERTTests {
    @Test("ModernBERT config validation enforces head divisibility, even head_dim, positive window, and embedder refusal guards")
    func configValidationAndRefusalGuards() throws {
        let validData = Data(TinyModel.EncoderFamily.modernBert.configJSON.utf8)
        let cfg = try ModernBERTConfiguration.decode(from: validData, path: "modernbert")
        #expect(cfg.isGlobalLayer(0))
        #expect(!cfg.isGlobalLayer(1))
        #expect(!cfg.isGlobalLayer(2))
        #expect(cfg.isGlobalLayer(3))
        #expect(cfg.ropeTheta(forLayer: 0) == 160_000.0)
        #expect(cfg.ropeTheta(forLayer: 1) == 10_000.0)
        #expect(cfg.localWindowRadius == 2)

        for bad in [
            #"{"model_type":"modernbert","hidden_size":18,"num_attention_heads":4}"#,
            #"{"model_type":"modernbert","hidden_size":12,"num_attention_heads":4}"#,
            #"{"model_type":"modernbert","hidden_size":16,"num_attention_heads":2,"local_attention":0}"#,
            #"{"model_type":"modernbert","hidden_size":16,"num_attention_heads":2,"global_attn_every_n_layers":0}"#,
            #"{"model_type":"modernbert","hidden_size":16,"num_attention_heads":2,"classifier_activation":"bogus"}"#,
        ] {
            #expect(throws: BasaltError.self) {
                _ = try ModernBERTConfiguration.decode(from: Data(bad.utf8), path: "bad")
            }
        }

        #expect(EmbeddingService.embedderRefusal(config: ["model_type": "modernbert"], sentenceTransformersLayout: false, name: "org/mb") == nil)
        #expect(EmbeddingService.embedderRefusal(
            config: ["model_type": "modernbert", "architectures": ["ModernBertForSequenceClassification"]],
            sentenceTransformersLayout: false, name: "org/mb-rerank") != nil)
        #expect(EmbeddingService.embedderRefusal(
            config: ["model_type": "modernbert"], sentenceTransformersLayout: false, name: "org/mb", hasAdapter: true) != nil)
    }

    @Test("ModernBERT alternating local/global RoPE forward, padded batch vs unpadded parity, and tied/untied MLM match scalar reference",
          arguments: [(false, false, "mean"), (true, true, "cls")])
    func modernBERTForwardPaddedAndMLMParity(normBias: Bool, untiedDecoder: Bool, pooling: String) async throws {
        let dir = try Self.makeTempDir("mb-parity-\(normBias)-\(untiedDecoder)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let fixture = try ModernBERTReferenceFixture.create(
            at: dir,
            normBias: normBias,
            includeMLMHead: true,
            untiedDecoder: untiedDecoder,
            pooling: pooling)
        let service = try await EmbeddingService(embeddingModel: (id: "tiny/modernbert", directory: dir), rerankModel: nil)

        let shortSeq = [1, 5, 2]
        let longSeq = [1, 5, 7, 8, 7, 4, 7, 9, 6, 2]
        let batched = try await service.embed([.tokens(shortSeq), .tokens(longSeq)], dimensions: nil, yieldingTo: nil)
        let singleShort = try await service.embed([.tokens(shortSeq)], dimensions: nil, yieldingTo: nil)
        let singleLong = try await service.embed([.tokens(longSeq)], dimensions: nil, yieldingTo: nil)

        let refShort = fixture.referencePooledNormalized(tokens: shortSeq, pooling: pooling)
        let refLong = fixture.referencePooledNormalized(tokens: longSeq, pooling: pooling)
        #expect(batched.vectors.count == 2)
        #expect(batched.promptTokens == shortSeq.count + longSeq.count)
        #expect(batched.vectors[0].allSatisfy { $0.isFinite } && batched.vectors[1].allSatisfy { $0.isFinite })
        #expect(Self.maxAbsDiff(batched.vectors[0], refShort) < 1e-4)
        #expect(Self.maxAbsDiff(batched.vectors[1], refLong) < 1e-4)
        #expect(Self.maxAbsDiff(batched.vectors[0], singleShort.vectors[0]) < 1e-5)
        #expect(Self.maxAbsDiff(batched.vectors[1], singleLong.vectors[0]) < 1e-5)

        let preds = try await service.predictMasked(tokens: longSeq, maskPosition: 5, topK: 4)
        let refLogits = fixture.referenceMaskedLogits(tokens: longSeq)[5]
        let expectedTop = refLogits.indices.max(by: { refLogits[$0] < refLogits[$1] })
        #expect(preds.count == 4)
        #expect(preds[0].tokenId == expectedTop)
        #expect(abs(preds[0].logit - refLogits[preds[0].tokenId]) < 1e-3)
    }

    @Test("ModernBERT loads encoder-only checkpoints, fuses split gate_proj/up_proj weights, supports 4-bit quantization and REST /v1/embeddings")
    func encoderOnlyQuantizedAndRESTIntegration() async throws {
        let encDir = try Self.makeTempDir("mb-encoder-only")
        let quantDir = try Self.makeTempDir("mb-quant4")
        defer {
            try? FileManager.default.removeItem(at: encDir)
            try? FileManager.default.removeItem(at: quantDir)
        }
        let fixture = try ModernBERTReferenceFixture.create(
            at: encDir, includeMLMHead: false, prefixWithModel: false, pooling: "cls")
        try Data("Matryoshka representation learning".utf8).write(to: encDir.appending(component: "README.md"))
        let poolDir = encDir.appending(component: "1_Pooling")
        try FileManager.default.createDirectory(at: poolDir, withIntermediateDirectories: true)
        try Data(#"{"word_embedding_dimension":16,"pooling_mode_mean_tokens":true}"#.utf8)
            .write(to: poolDir.appending(component: "config.json"))

        let service = try await EmbeddingService(embeddingModel: (id: "tiny/modernbert-mrl", directory: encDir), rerankModel: nil)
        let refMean = fixture.referencePooledNormalized(tokens: [1, 5, 6, 2], pooling: "mean")
        let emb = try await service.embed([.tokens([1, 5, 6, 2])], dimensions: nil, yieldingTo: nil)
        #expect(Self.maxAbsDiff(emb.vectors[0], refMean) < 1e-4)

        try await Self.app(embeddingService: service).test(.router) { client in
            let (status, body) = try await Self.post(client, "/v1/embeddings", #"{"input":"cat dog","dimensions":8}"#)
            #expect(status == .ok)
            let items = try #require(body["data"] as? [[String: Any]])
            let vec = try #require(items.first?["embedding"] as? [Double])
            #expect(vec.count == 8)
            let (badImg, _) = try await Self.post(
                client, "/v1/embeddings",
                #"{"input":{"image":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}}"#)
            #expect(badImg == .badRequest)
        }

        await Self.expectBasaltError {
            _ = try await service.predictMasked(tokens: [1, 4, 2], maskPosition: 1)
        }

        try Self.writeQuantizedModernBERTFixture(at: quantDir)
        let qService = try await EmbeddingService(embeddingModel: (id: "tiny/modernbert-q4", directory: quantDir), rerankModel: nil)
        let qEmb = try await qService.embed([.tokens([1, 5, 4, 6, 2])], dimensions: nil, yieldingTo: nil)
        #expect(qEmb.vectors[0].count == 32 && qEmb.vectors[0].allSatisfy { $0.isFinite })
        let qPreds = try await qService.predictMasked(tokens: [1, 5, 4, 6, 2], maskPosition: 2, topK: 3)
        #expect(qPreds.count == 3 && qPreds.allSatisfy { $0.logit.isFinite && $0.probability.isFinite })
    }

    @Test("ModernBERT sanitizer fuses gate_proj/up_proj, flags collisions, and TinyModel.makeEncoder(.modernBert) is deterministic")
    func sanitizerAndTinyModelDeterminism() throws {
        let fused = ModernBERTSanitizer.sanitize([
            "model.layers.0.mlp.gate_proj.weight": ones([4, 8]),
            "model.layers.0.mlp.up_proj.weight": zeros([4, 8]),
        ], includeMLMHead: false, tiedDecoder: true)
        #expect(fused["layers.0.mlp.Wi.weight"]?.shape == [8, 8])

        let collided = ModernBERTSanitizer.sanitize([
            "final_norm.weight": ones([8]),
            "model.final_norm.weight": zeros([8]),
        ], includeMLMHead: false, tiedDecoder: true)
        #expect(collided.keys.contains { $0.hasPrefix("__collision__.") })

        let m1 = try #require(try TinyModel.makeEncoder(.modernBertMLM) as? ModernBERTModel)
        let m2 = try #require(try TinyModel.makeEncoder(.modernBertMLM) as? ModernBERTModel)
        let ids = MLXArray([Int32(1), 5, 4, 9, 12, 2], [1, 6])
        let pos = MLXArray([Int32(0), 1, 2, 3, 4, 5], [1, 6])
        let h1 = m1.forward(ids, attentionMask: nil, positionIds: nil)
        let h2 = m2.forward(ids, attentionMask: nil, positionIds: pos)
        eval(h1, h2)
        #expect(Self.maxAbsDiff(h1.asArray(Float.self), h2.asArray(Float.self)) < 1e-5)
        let maxPool = m1.pool(h1, attentionMask: nil, strategy: .max)
        let lastPool = m1.pool(h1, attentionMask: nil, strategy: .last)
        eval(maxPool, lastPool)
        #expect(maxPool.shape == [1, 32] && lastPool.shape == [1, 32])
        #expect(MLXInferenceEngine.skipsTeacherForcedProbe(try TinyModel.make(.sam3DBody)))
    }
}

private extension ModernBERTTests {
    static func writeQuantizedModernBERTFixture(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "modernbert", "vocab_size": 32, "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "max_position_embeddings": 32,
            "norm_eps": 1e-5, "norm_bias": false, "global_attn_every_n_layers": 2, "local_attention": 4,
            "global_rope_theta": 160_000.0, "local_rope_theta": 10_000.0, "attention_bias": false,
            "mlp_bias": false, "classifier_bias": false, "decoder_bias": true, "tie_word_embeddings": true,
            "quantization": ["group_size": 32, "bits": 4],
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: cfg)
        try cfgData.write(to: dir.appending(component: "config.json"))
        let model = ModernBERTModel(try ModernBERTConfiguration.decode(from: cfgData, path: "q4"), includeMLMHead: true)
        var arrays: [String: MLXArray] = [:]
        var seed = 800
        for (key, value) in model.parameters().flattened() {
            seed += 1
            let dense = MLXArray(VisionParityReference.deterministicArray(value.shape, seed: seed), value.shape)
            if value.ndim == 2 && value.dim(1) % 32 == 0 && (key.hasSuffix(".weight")) {
                let (wq, scales, biases) = MLX.quantized(dense, groupSize: 32, bits: 4, mode: .affine)
                let prefix = String(key.dropLast(".weight".count))
                arrays[key] = wq
                arrays["\(prefix).scales"] = scales
                if let biases { arrays["\(prefix).biases"] = biases }
            } else {
                arrays[key] = dense
            }
        }
        try MLX.save(arrays: arrays, url: dir.appending(component: "model.safetensors"))
    }

    static func makeTempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-mb-\(tag)-\(UUID().uuidString)")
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

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    static func expectBasaltError(_ op: () async throws -> Void) async {
        do {
            try await op()
            Issue.record("expected BasaltError")
        } catch is BasaltError {
        } catch {
            Issue.record("expected BasaltError, got \(error)")
        }
    }
}
