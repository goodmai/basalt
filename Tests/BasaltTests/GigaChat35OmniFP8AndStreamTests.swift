import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum OmniFP8StreamFixtures {
    static let promptTokens: [Int32] = [5, 17, 41, 9, 73, 14, 62, 23, 8, 35, 99, 12, 48, 27, 81, 19]

    static func configJSON(blockSize: [Int]? = nil, useDSA: Bool = false) -> String {
        var json = GigaChat35OmniModel.tinyConfigJSON
        if let blockSize {
            let blockLiteral = "[\(blockSize[0]),\(blockSize[1])]"
            json = json.replacingOccurrences(
                of: "\"model_type\":\"gigachat3_5_omni\"",
                with: "\"model_type\":\"gigachat3_5_omni\",\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":\(blockLiteral)}"
            )
        }
        if useDSA {
            json = json.replacingOccurrences(
                of: "\"gated_attention\":true",
                with: "\"gated_attention\":true,\"index_topk\":4,\"index_heads\":2,\"index_head_dim\":16,\"index_rope_head_dim\":8"
            )
        }
        return json
    }

    static func makeModel(_ json: String = GigaChat35OmniModel.tinyConfigJSON, seed: UInt64 = 1895) throws -> GigaChat35OmniModel {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try GigaChat35OmniModel(configurationData: Data(json.utf8))
            var updates: [(String, MLXArray)] = []
            for (name, arr) in model.parameters().flattened() {
                if name.hasSuffix(".mlp.gate.weight") {
                    updates.append((name, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.25)))
                } else if name.hasSuffix(".mlp.gate.e_score_correction_bias") {
                    updates.append((name, MLXRandom.uniform(low: -0.25, high: 0.25, arr.shape, dtype: .float32)))
                } else if name.hasSuffix("layernorm.weight") || name.hasSuffix(".norm.weight") {
                    updates.append((name, MLXRandom.uniform(low: -0.1, high: 0.1, arr.shape, dtype: .float32)))
                }
            }
            if !updates.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            }
            try model.prepare()
            eval(model)
            return model
        }
    }

    static func quantizeBlockFP8(
        _ array: MLXArray,
        blockSize: (Int, Int),
        outDType: DType = .float32
    ) -> (weight8: MLXArray, scaleInv: MLXArray, dequantized: MLXArray) {
        let f = array.asType(.float32)
        if f.ndim == 2 {
            let (rows, cols) = (f.dim(0), f.dim(1))
            let (bm, bn) = (blockSize.0, blockSize.1)
            let (rb, cb) = ((rows + bm - 1) / bm, (cols + bn - 1) / bn)
            let (padR, padC) = (rb * bm - rows, cb * bn - cols)
            let paddedArr = (padR > 0 || padC > 0) ? MLX.padded(f, widths: [.init((0, padR)), .init((0, padC))]) : f
            let tiled = paddedArr.reshaped([rb, bm, cb, bn])
            let scale = MLX.maximum(abs(tiled).max(axes: [1, 3]) / Float(448.0), MLXArray(Float(1e-6)))
            let qTiles = MLX.toFP8(tiled / scale.reshaped([rb, 1, cb, 1]))
            let w8 = qTiles.reshaped([rb * bm, cb * bn])[0 ..< rows, 0 ..< cols]
            let dqTiles = MLX.fromFP8(qTiles, dtype: .float32) * scale.reshaped([rb, 1, cb, 1])
            let ref = dqTiles.reshaped([rb * bm, cb * bn])[0 ..< rows, 0 ..< cols].asType(outDType)
            return (w8, scale, ref)
        }
        let slices = (0 ..< f.dim(0)).map { quantizeBlockFP8(f[$0], blockSize: blockSize, outDType: outDType) }
        return (stacked(slices.map(\.weight8), axis: 0), stacked(slices.map(\.scaleInv), axis: 0), stacked(slices.map(\.dequantized), axis: 0))
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyDecode(_ model: any LanguageModel, prompt: [Int32], steps: Int) throws -> ([Int32], [Float]) {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt)[.newAxis], cache: cache)[0, -1].asType(.float32)
        eval(logits)
        var tokens: [Int32] = []
        var lastLogits: [Float] = []
        for step in 0 ..< steps {
            let next = argMax(logits, axis: -1).item(Int32.self)
            tokens.append(next)
            if step == steps - 1 {
                lastLogits = logits.asArray(Float.self)
                break
            }
            logits = model(MLXArray([next])[.newAxis], cache: cache)[0, -1].asType(.float32)
            eval(logits)
        }
        return (tokens, lastLogits)
    }
}

private enum OmniFP8CheckpointBuilder {
    static func buildAllTowersFP8(
        from ref: GigaChat35OmniModel,
        blockSize: (Int, Int)
    ) throws -> (hfFP8: [String: MLXArray], dequantRef: [String: MLXArray]) {
        let raw = Dictionary(uniqueKeysWithValues: ref.parameters().flattened())
        var hfFP8: [String: MLXArray] = [:]
        var dequantRef: [String: MLXArray] = [:]
        for (key, value) in raw {
            if key.contains(".switch_mlp.") || key.contains(".embed_q.") || key.contains(".unembed_out.") { continue }
            if key == "language_model.model.layers.0.linear_attn.in_proj_qkvz.weight"
                || key == "language_model.model.layers.0.linear_attn.in_proj_ba.weight" { continue }
            let rawKey = remapToRawHF(key)
            if shouldQuantizeToFP8(key: key, value: value) {
                let (w8, inv, dq) = OmniFP8StreamFixtures.quantizeBlockFP8(value, blockSize: blockSize)
                hfFP8[rawKey] = w8
                hfFP8[String(rawKey.dropLast(".weight".count)) + ".weight_scale_inv"] = inv
                dequantRef[key] = dq
            } else {
                hfFP8[rawKey] = orientRawConvIfNeeded(rawKey: rawKey, value: value)
                dequantRef[key] = value
            }
        }
        try addSplitGDNLayer0FP8(raw: raw, blockSize: blockSize, hfFP8: &hfFP8, dequantRef: &dequantRef)
        try addUnfusedExpertsFP8(raw: raw, blockSize: blockSize, hfFP8: &hfFP8, dequantRef: &dequantRef)
        try addCombinedMLAFP8(raw: raw, blockSize: blockSize, hfFP8: &hfFP8, dequantRef: &dequantRef)
        hfFP8["mtp.layers.0.mlp.gate_proj.weight"] = MLXArray.zeros([8, 8], dtype: .uint8)
        hfFP8["mtp.layers.0.mlp.gate_proj.weight_scale_inv"] = MLXArray.ones([1, 1], dtype: .float32)
        return (hfFP8, dequantRef)
    }

    private static func remapToRawHF(_ key: String) -> String {
        var k = key
            .replacingOccurrences(of: "vision_tower.projector.norm.", with: "vision_projector.0.")
            .replacingOccurrences(of: "vision_tower.projector.fc1.", with: "vision_projector.1.")
            .replacingOccurrences(of: "vision_tower.projector.fc2.", with: "vision_projector.3.")
            .replacingOccurrences(of: "vision_tower.", with: "vision_model.")
            .replacingOccurrences(of: "audio_tower.projector.", with: "audio_projector.")
            .replacingOccurrences(of: "audio_tower.", with: "audio_encoder.")
            .replacingOccurrences(of: ".self_attn.gate_proj.", with: ".self_attn.attn_gate.")
            .replacingOccurrences(of: ".mlp.shared_experts.", with: ".mlp.shared_expert.")
        if k.hasPrefix("language_model.model.") {
            k = "model." + k.dropFirst("language_model.model.".count)
        }
        return k
    }

    private static let fp8ExcludedMarkers = [
        "embed_tokens", "lm_head", "mlp.gate.weight", "gate_up_projection", "gate_down_projection",
    ]
    private static let fp8IncludedMarkers = [
        "_proj.", ".attn.qkv.", ".attn.proj.", ".mlp.fc1.", ".mlp.fc2.", ".projector.",
        ".linear1.", ".linear2.", ".linear_q.", ".linear_k.", ".linear_v.", ".linear_out.",
    ]

    private static func shouldQuantizeToFP8(key: String, value: MLXArray) -> Bool {
        guard key.hasSuffix(".weight"), value.ndim == 2 else { return false }
        if fp8ExcludedMarkers.contains(where: key.contains) { return false }
        return fp8IncludedMarkers.contains(where: key.contains)
    }

    private static func orientRawConvIfNeeded(rawKey: String, value: MLXArray) -> MLXArray {
        let conv1dSuffixes = [".conv1d.weight", ".depthwise_conv.weight", ".pointwise_conv1.weight", ".pointwise_conv2.weight"]
        if conv1dSuffixes.contains(where: { rawKey.hasSuffix($0) }) || (rawKey.contains(".conv_layers.") && rawKey.hasSuffix(".weight")) {
            return value.swappedAxes(1, 2)
        }
        if rawKey == "vision_model.embeddings.patch_embedding.weight" {
            return value.transposed(0, 3, 1, 2)
        }
        return value
    }

    private static func addSplitGDNLayer0FP8(
        raw: [String: MLXArray],
        blockSize: (Int, Int),
        hfFP8: inout [String: MLXArray],
        dequantRef: inout [String: MLXArray]
    ) throws {
        let canPrefix = "language_model.model.layers.0.linear_attn"
        let rawPrefix = "model.layers.0.self_attn"
        let qkvz = try #require(raw["\(canPrefix).in_proj_qkvz.weight"]).reshaped(2, 48, 32)
        let ba = try #require(raw["\(canPrefix).in_proj_ba.weight"]).reshaped(2, 4, 32)
        let q = qkvz[0..., 0 ..< 8, 0...].reshaped(16, 32)
        let k = qkvz[0..., 8 ..< 16, 0...].reshaped(16, 32)
        let v = qkvz[0..., 16 ..< 32, 0...].reshaped(32, 32)
        let z = qkvz[0..., 32 ..< 48, 0...].reshaped(32, 32)
        let qkv = concatenated([q, k, v], axis: 0)
        let b = ba[0..., 0 ..< 2, 0...].reshaped(4, 32)
        let a = ba[0..., 2 ..< 4, 0...].reshaped(4, 32)
        let (qkv8, qkvS, qkvDQ) = OmniFP8StreamFixtures.quantizeBlockFP8(qkv, blockSize: blockSize)
        let (z8, zS, zDQ) = OmniFP8StreamFixtures.quantizeBlockFP8(z, blockSize: blockSize)
        let (b8, bS, bDQ) = OmniFP8StreamFixtures.quantizeBlockFP8(b, blockSize: blockSize)
        let (a8, aS, aDQ) = OmniFP8StreamFixtures.quantizeBlockFP8(a, blockSize: blockSize)
        hfFP8["\(rawPrefix).in_proj_qkv.weight"] = qkv8; hfFP8["\(rawPrefix).in_proj_qkv.weight_scale_inv"] = qkvS
        hfFP8["\(rawPrefix).in_proj_z.weight"] = z8; hfFP8["\(rawPrefix).in_proj_z.weight_scale_inv"] = zS
        hfFP8["\(rawPrefix).in_proj_b.weight"] = b8; hfFP8["\(rawPrefix).in_proj_b.weight_scale_inv"] = bS
        hfFP8["\(rawPrefix).in_proj_a.weight"] = a8; hfFP8["\(rawPrefix).in_proj_a.weight_scale_inv"] = aS
        let qk = MLX.split(qkvDQ, indices: [16, 32], axis: 0)
        dequantRef["\(canPrefix).in_proj_qkvz.weight"] = concatenated([
            qk[0].reshaped(2, 8, 32), qk[1].reshaped(2, 8, 32), qk[2].reshaped(2, 16, 32), zDQ.reshaped(2, 16, 32),
        ], axis: 1).reshaped(-1, 32)
        dequantRef["\(canPrefix).in_proj_ba.weight"] = concatenated([
            bDQ.reshaped(2, 2, 32), aDQ.reshaped(2, 2, 32),
        ], axis: 1).reshaped(-1, 32)
    }

    private static func addUnfusedExpertsFP8(
        raw: [String: MLXArray],
        blockSize: (Int, Int),
        hfFP8: inout [String: MLXArray],
        dequantRef: inout [String: MLXArray]
    ) throws {
        for layer in [1, 2, 3] {
            let canMLP = "language_model.model.layers.\(layer).mlp"
            let rawMLP = layer == 1 ? "model.layers.\(layer).mlp" : canMLP
            let pairs: [(String, String)] = layer == 2
                ? [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")]
                : [("gate_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj")]
            for (hfName, mlxName) in pairs {
                let bank = try #require(raw["\(canMLP).switch_mlp.\(mlxName).weight"])
                var dqSlices: [MLXArray] = []
                for e in 0 ..< 4 {
                    let (w8, inv, dq) = OmniFP8StreamFixtures.quantizeBlockFP8(bank[e], blockSize: blockSize)
                    hfFP8["\(rawMLP).experts.\(e).\(hfName).weight"] = w8
                    hfFP8["\(rawMLP).experts.\(e).\(hfName).weight_scale_inv"] = inv
                    dqSlices.append(dq)
                }
                dequantRef["\(canMLP).switch_mlp.\(mlxName).weight"] = stacked(dqSlices, axis: 0)
            }
        }
    }

    private static func addCombinedMLAFP8(
        raw: [String: MLXArray],
        blockSize: (Int, Int),
        hfFP8: inout [String: MLXArray],
        dequantRef: inout [String: MLXArray]
    ) throws {
        let canPrefix = "language_model.model.layers.3.self_attn"
        let embedQ = try #require(raw["\(canPrefix).embed_q.weight"]).swappedAxes(-1, -2)
        let unembedOut = try #require(raw["\(canPrefix).unembed_out.weight"])
        let combined = concatenated([embedQ, unembedOut], axis: 1).reshaped(-1, 16)
        let (w8, inv, dq) = OmniFP8StreamFixtures.quantizeBlockFP8(combined, blockSize: blockSize)
        hfFP8["model.layers.3.self_attn.kv_b_proj.weight"] = w8
        hfFP8["model.layers.3.self_attn.kv_b_proj.weight_scale_inv"] = inv
        dequantRef["\(canPrefix).kv_b_proj.weight"] = dq
    }
}

@Suite("GigaChat3.5-Omni FP8, Multimodal, Footprint & Streaming Parity (#895, #228)", .serialized)
struct GigaChat35OmniFP8AndStreamTests {}

extension GigaChat35OmniFP8AndStreamTests {
    @Test("Block-FP8 e4m3 + weight_scale_inv sanitizes cleanly across text dense, GDN split, unfused MoE experts, InternViT vision, and audio towers",
          arguments: [false, true])
    func allTowersFP8SanitizeParity(useCustomBlock16: Bool) throws {
        let blockSize = useCustomBlock16 ? (16, 16) : (128, 128)
        let json = OmniFP8StreamFixtures.configJSON(blockSize: useCustomBlock16 ? [16, 16] : nil)
        let ref = try OmniFP8StreamFixtures.makeModel(json, seed: useCustomBlock16 ? 1902 : 1901)
        let (hfFP8, dequantRef) = try OmniFP8CheckpointBuilder.buildAllTowersFP8(from: ref, blockSize: blockSize)

        let expectedModel = try GigaChat35OmniModel(configurationData: Data(json.utf8))
        expectedModel.languageModel.model.layers[3].selfAttn?.useCombinedProjection()
        try expectedModel.update(parameters: ModuleParameters.unflattened(dequantRef), verify: [.all])
        try expectedModel.prepare()
        eval(expectedModel)

        let loaded = try GigaChat35OmniModel(configurationData: Data(json.utf8))
        let sanitized = loaded.sanitize(weights: hfFP8)
        #expect(!sanitized.keys.contains { $0.hasSuffix(".weight_scale_inv") })
        try loaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try loaded.prepare()
        eval(loaded)

        var preDecoded = hfFP8
        GigaChat35OmniCheckpoint.dequantizeFP8Blocks(&preDecoded, config: loaded.configuration)
        #expect(!preDecoded.keys.contains { $0.hasSuffix(".weight_scale_inv") })
        let loadedPre = try GigaChat35OmniModel(configurationData: Data(json.utf8))
        let sanitizedPre = loadedPre.sanitize(weights: preDecoded)
        try loadedPre.update(parameters: ModuleParameters.unflattened(sanitizedPre), verify: [.all])
        try loadedPre.prepare()
        eval(loadedPre)

        let probe = MLXArray(Array(OmniFP8StreamFixtures.promptTokens.prefix(8)))[.newAxis]
        let img = withRandomState(MLXRandom.RandomState(seed: 1905)) { MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.25) }
        let mel = withRandomState(MLXRandom.RandomState(seed: 1906)) { MLXRandom.normal([20, 8], dtype: .float32) * Float(0.25) }
        let (expText, gotText, preText) = (expectedModel(probe, cache: nil), loaded(probe, cache: nil), loadedPre(probe, cache: nil))
        let (expImg, gotImg, preImg) = (expectedModel.encodeVision(img), loaded.encodeVision(img), loadedPre.encodeVision(img))
        let (expAud, gotAud, preAud) = (expectedModel.encodeAudio(mel), loaded.encodeAudio(mel), loadedPre.encodeAudio(mel))
        eval(expText, gotText, preText, expImg, gotImg, preImg, expAud, gotAud, preAud)

        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotText, expText) <= 1e-4)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(preText, expText) <= 1e-4)
        #expect(argMax(gotText, axis: -1).asArray(Int32.self) == argMax(expText, axis: -1).asArray(Int32.self))
        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotImg, expImg) <= 1e-4)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(preImg, expImg) <= 1e-4)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotAud, expAud) <= 1e-4)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(preAud, expAud) <= 1e-4)
    }

    @Test("Stacked 3D switch_mlp, bare experts.gate_up_proj, scalar FP8 scale_inv, and weight_block_size config decoding behave deterministically")
    func stackedBareAndConfigBlockSizeParity() throws {
        let cfg16 = try JSONDecoder.json5().decode(
            GigaChat35OmniConfiguration.self, from: Data(OmniFP8StreamFixtures.configJSON(blockSize: [16, 16]).utf8)
        ).validated()
        #expect(cfg16.resolvedFP8BlockSize == (16, 16))
        #expect(cfg16.textConfig.weightBlockSize == [16, 16])

        let defaultCfg = try GigaChat35OmniConfiguration().validated()
        #expect(defaultCfg.resolvedFP8BlockSize == (128, 128))
        var badCfg = defaultCfg
        badCfg.weightBlockSize = [0, 128]
        #expect(throws: BasaltError.self) { _ = try badCfg.validated() }

        let (bankGate, bankUp, bankDown) = withRandomState(MLXRandom.RandomState(seed: 1910)) {
            (MLXRandom.normal([4, 32, 32], dtype: .float32) * Float(0.2),
             MLXRandom.normal([4, 32, 32], dtype: .float32) * Float(0.2),
             MLXRandom.normal([4, 32, 32], dtype: .float32) * Float(0.2))
        }
        let fused = concatenated([bankGate, bankUp], axis: -2)
        let (fused8, fusedS, fusedDQ) = OmniFP8StreamFixtures.quantizeBlockFP8(fused, blockSize: (16, 16))
        let (down8, downS, downDQ) = OmniFP8StreamFixtures.quantizeBlockFP8(bankDown, blockSize: (16, 16))
        let barePrefix = "language_model.model.layers.1.mlp.experts"
        var rawStacked: [String: MLXArray] = [
            "language_model.model.embed_tokens.weight": MLXArray.zeros([16, 32], dtype: .float32),
            "\(barePrefix).gate_up_proj": fused8,
            "\(barePrefix).gate_up_proj.weight_scale_inv": fusedS,
            "language_model.model.layers.2.mlp.switch_mlp.down_proj.weight": down8,
            "language_model.model.layers.2.mlp.switch_mlp.down_proj.weight_scale_inv": downS,
        ]
        let sanitized = GigaChat35OmniCheckpoint.sanitize(rawStacked, config: cfg16)
        let gotGate = try #require(sanitized["language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight"])
        let gotUp = try #require(sanitized["language_model.model.layers.1.mlp.switch_mlp.up_proj.weight"])
        let gotDown = try #require(sanitized["language_model.model.layers.2.mlp.switch_mlp.down_proj.weight"])
        #expect(!sanitized.keys.contains { $0.hasSuffix(".weight_scale_inv") })
        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotGate, fusedDQ[.ellipsis, ..<32, 0...]) <= 1e-5)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotUp, fusedDQ[.ellipsis, 32..., 0...]) <= 1e-5)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotDown, downDQ) <= 1e-5)

        let scalarMat = withRandomState(MLXRandom.RandomState(seed: 1911)) { MLXRandom.normal([16, 32], dtype: .float32) * Float(0.3) }
        let scalarScale = MLX.maximum(abs(scalarMat).max() / Float(448.0), MLXArray(Float(1e-6)))
        let scalarW8 = MLX.toFP8(scalarMat / scalarScale)
        let scalarRef = MLX.fromFP8(scalarW8, dtype: .float32) * scalarScale
        rawStacked = [
            "vision_tower.embeddings.class_embedding": MLXArray.zeros([1, 1, 16], dtype: .float32),
            "vision_tower.projector.fc2.weight": scalarW8,
            "vision_projector.3.weight_scale_inv": scalarScale.reshaped([]),
        ]
        GigaChat35OmniCheckpoint.dequantizeFP8Blocks(&rawStacked, config: cfg16)
        let gotScalar = try #require(rawStacked["vision_tower.projector.fc2.weight"])
        #expect(rawStacked["vision_projector.3.weight_scale_inv"] == nil)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(gotScalar, scalarRef) <= 1e-5)
    }
}

extension GigaChat35OmniFP8AndStreamTests {
    private static func makeMultimodalInputs() -> (img: MLXArray, vid: MLXArray, mel: MLXArray) {
        withRandomState(MLXRandom.RandomState(seed: 1921)) {
            let image = MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.25)
            let baseFrame = MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.2)
            let frame1 = baseFrame + MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.45)
            let frame2 = frame1 + MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.01)
            let frame3 = frame2 + MLXRandom.normal([1, 16, 16, 3], dtype: .float32) * Float(0.6)
            let video = concatenated([baseFrame, frame1, frame2, frame3], axis: 0)
            let audio = MLXRandom.normal([20, 8], dtype: .float32) * Float(0.25)
            return (image, video, audio)
        }
    }

    private static func verifyReducedVideoSelection(model: GigaChat35OmniModel, vid: MLXArray, vidReduced: MLXArray) {
        let frameEmbeds = model.encodeVision(vid)
        let diffs = abs(frameEmbeds[1..., 0..., 0...] - frameEmbeds[..<3, 0..., 0...]).mean(axis: -1)
        let firstScores = MLXArray.full([1, 4], values: MLXArray(Float.infinity, dtype: .float32))
        let scores = concatenated([firstScores, diffs.asType(.float32)], axis: 0).reshaped(-1)
        let refOrder = MLX.sorted(argSort(-scores, axis: 0)[..<10], axis: 0)
        let refReduced = frameEmbeds.reshaped(-1, model.configuration.textConfig.hiddenSize).take(refOrder, axis: 0)
        eval(refReduced)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(vidReduced, refReduced) <= 1e-5)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(vidReduced[0 ..< 4, 0...], frameEmbeds[0]) <= 1e-5)
    }

    private static func verifyPostPrepareDecodeParity(
        model: GigaChat35OmniModel,
        spliced: MLXArray,
        initialLogits: MLXArray,
        cache: [any KVCache]
    ) {
        var stepLogits = initialLogits[0, -1].asType(.float32)
        var generated: [Int32] = []
        for step in 0 ..< 4 {
            let nextTok = argMax(stepLogits, axis: -1).item(Int32.self)
            let fullSeq = generated.isEmpty
                ? spliced
                : concatenated([spliced, model.languageModel.model.embedTokens(MLXArray(generated)[.newAxis])], axis: 1)
            let uncachedLogits = model.languageModel.projectLogits(model.languageModel.model.forwardHidden(fullSeq))[0, -1].asType(.float32)
            eval(stepLogits, uncachedLogits)
            #expect(nextTok == argMax(uncachedLogits, axis: -1).item(Int32.self))
            #expect(OmniFP8StreamFixtures.maxAbsDiff(stepLogits, uncachedLogits) <= 1e-4)
            generated.append(nextTok)
            if step < 3 {
                stepLogits = model(MLXArray([nextTok])[.newAxis], cache: cache)[0, -1].asType(.float32)
                eval(stepLogits)
            }
        }
    }

    @Test("Combined image + temporal-diff reduced video + odd-frame audio VLM prepare and post-prepare cached decode match full uncached forward",
          arguments: [4, 64])
    func multimodalPrepareAndCachedDecodeParity(prefillStepSize: Int) throws {
        let model = try OmniFP8StreamFixtures.makeModel(seed: 1920)
        let cfg = model.configuration
        let layout = GigaChat35OmniTokenLayout(configuration: cfg)
        let (img, vid, mel) = Self.makeMultimodalInputs()

        let imgEmb = model.encodeVision(img).reshaped(-1, cfg.textConfig.hiddenSize)
        let vidReduced = model.encodeVideo(vid, grid: THW(4, 16, 16), reduced: true)
        let vidFull = model.encodeVideo(vid, grid: THW(4, 16, 16), reduced: false)
        let audEmb = model.encodeAudio(mel).reshaped(-1, cfg.textConfig.hiddenSize)
        eval(imgEmb, vidReduced, vidFull, audEmb)

        #expect(imgEmb.dim(0) == (try layout.visionTokenCount(cropCount: 1)))
        #expect(vidReduced.dim(0) == (try layout.videoTokenCount(frameCount: 4, mode: .reduced)))
        #expect(vidFull.dim(0) == 16 && vidReduced.dim(0) == 10)
        #expect(audEmb.dim(0) == (try layout.audioTokenCount(melFrames: 20, ceilStacking: true)))
        Self.verifyReducedVideoSelection(model: model, vid: vid, vidReduced: vidReduced)

        let expanded = try layout.expandPlaceholders(
            tokens: [2, 11, cfg.imageTokenId, 5, cfg.videoTokenId, 7, cfg.audioTokenId, 9, 13],
            imageTokenCounts: [imgEmb.dim(0)],
            videoTokenCounts: [vidReduced.dim(0)],
            audioTokenCounts: [audEmb.dim(0)]
        )
        let plan = try layout.planSplice(
            tokens: expanded, imageTokenCount: imgEmb.dim(0), videoTokenCount: vidReduced.dim(0), audioTokenCount: audEmb.dim(0)
        )
        #expect(plan.imagePositions == [2, 3, 4, 5] && plan.videoPositions == Array(7 ..< 17) && plan.audioPositions == [18, 19, 20])

        let ids = MLXArray(expanded.map(Int32.init))[.newAxis]
        let spliced = try model.spliceMultimodalEmbeddings(
            textIds: ids, imageEmbeddings: imgEmb, videoEmbeddings: vidReduced, audioEmbeddings: audEmb
        )
        let refHidden = model.languageModel.model.forwardHidden(spliced)
        let refLastLogits = model.languageModel.projectLogits(refHidden[0..., (refHidden.dim(1) - 1)...]).asType(.float32)

        let lmInput = LMInput(
            text: LMInput.Text(tokens: ids),
            image: LMInput.ProcessedImage(pixels: img),
            video: LMInput.ProcessedVideo(pixels: vid, frames: [THW(4, 16, 16)]),
            audio: LMInput.ProcessedAudio(features: mel)
        )
        let cache = try model.newCache(parameters: nil)
        let prep = try model.prepare(lmInput, cache: cache, state: nil, prefill: PrefillParameters(stepSize: prefillStepSize))
        guard case .logits(let preparedOut) = prep else {
            Issue.record("Expected .logits from multimodal prepare")
            return
        }
        eval(preparedOut.logits, refLastLogits)
        #expect(OmniFP8StreamFixtures.maxAbsDiff(preparedOut.logits, refLastLogits) <= 1e-4)
        Self.verifyPostPrepareDecodeParity(model: model, spliced: spliced, initialLogits: preparedOut.logits, cache: cache)
    }
}

extension GigaChat35OmniFP8AndStreamTests {
    @Test("Parameter accounting matches live GigaChat35OmniModel parameter tensors exactly with and without DSA",
          arguments: [false, true])
    func exactParameterCountParityWithLiveModel(useDSA: Bool) throws {
        let json = OmniFP8StreamFixtures.configJSON(useDSA: useDSA)
        let model = try GigaChat35OmniModel(configurationData: Data(json.utf8))
        var textResActual: Int64 = 0
        var expertActual: Int64 = 0
        var visionActual: Int64 = 0
        var audioActual: Int64 = 0
        for (key, tensor) in model.parameters().flattened() where !key.hasSuffix(".ropeCos") && !key.hasSuffix(".ropeSin") {
            let n = Int64(tensor.size)
            if key.hasPrefix("vision_tower.") { visionActual += n }
            else if key.hasPrefix("audio_tower.") { audioActual += n }
            else if key.contains(".switch_mlp.") { expertActual += n }
            else { textResActual += n }
        }
        let fp = GigaChat35OmniFootprintEstimator.estimate(
            model.configuration, precision: .bf16, contextTokens: 256, host: GigaChat35OmniFootprintEstimator.host(ramGB: 24)
        )
        #expect(fp.textResidentParameters == textResActual)
        #expect(fp.routedExpertParameters == expertActual)
        #expect(fp.visionParameters == visionActual)
        #expect(fp.audioParameters == audioActual)
        #expect(fp.totalParameters == textResActual + expertActual + visionActual + audioActual)
        #expect(fp.fitsResident && !fp.requiresExpertStreaming)
    }

    @Test("432B-A28B FP8 and 4-bit packs account for resident, routed-expert, and encoder bytes accurately across 24-512 GB Macs")
    func full432BPackAccountingAcrossMacTiers() throws {
        let cfg = try GigaChat35OmniConfiguration().validated()
        let fp8On64 = GigaChat35OmniFootprintEstimator.estimate(
            cfg, precision: .fp8Block128, contextTokens: 8_192, host: GigaChat35OmniFootprintEstimator.host(ramGB: 64)
        )
        #expect(fp8On64.totalParameters > 430_000_000_000 && fp8On64.totalParameters < 435_000_000_000)
        #expect(fp8On64.routedExpertParameters > 410_000_000_000)
        #expect(fp8On64.textResidentParameters > 12_000_000_000 && fp8On64.textResidentParameters < 16_000_000_000)
        #expect(fp8On64.activeTextParameters > 25_000_000_000 && fp8On64.activeTextParameters < 29_000_000_000)
        #expect(fp8On64.visionBytes > .zero && fp8On64.audioBytes > .zero)
        #expect(fp8On64.encoderBytes == fp8On64.visionBytes + fp8On64.audioBytes)
        #expect(fp8On64.nonExpertResidentBytes == fp8On64.textResidentBytes + fp8On64.encoderBytes)
        #expect(fp8On64.totalWeightBytes == fp8On64.nonExpertResidentBytes + fp8On64.routedExpertBytes)
        #expect(fp8On64.totalWeightBytes.rawValue > 425_000_000_000 && fp8On64.totalWeightBytes.rawValue < 445_000_000_000)
        #expect(fp8On64.requiresExpertStreaming && !fp8On64.fitsResident && fp8On64.arenaPlan.arenaBytes > .zero)

        let fp8On24 = GigaChat35OmniFootprintEstimator.estimate(
            cfg, precision: .fp8Block128, contextTokens: 8_192, host: GigaChat35OmniFootprintEstimator.host(ramGB: 24)
        )
        #expect(!fp8On24.arenaPlan.fitsBudget)

        let q4On24 = GigaChat35OmniFootprintEstimator.estimate(
            cfg, precision: .q4AffineG64, contextTokens: 8_192, host: GigaChat35OmniFootprintEstimator.host(ramGB: 24)
        )
        #expect(q4On24.routedExpertBytes.rawValue > 225_000_000_000 && q4On24.routedExpertBytes.rawValue < 245_000_000_000)
        #expect(q4On24.nonExpertResidentBytes.rawValue < 13_500_000_000)
        #expect(q4On24.requiresExpertStreaming && !q4On24.fitsResident)

        let q4On512 = GigaChat35OmniFootprintEstimator.estimate(
            cfg, precision: .q4AffineG64, contextTokens: 8_192, host: GigaChat35OmniFootprintEstimator.host(ramGB: 512)
        )
        #expect(q4On512.fitsResident && !q4On512.requiresExpertStreaming)

        let fp8On512 = GigaChat35OmniFootprintEstimator.estimate(
            cfg, precision: .fp8Block128, contextTokens: 8_192, host: GigaChat35OmniFootprintEstimator.host(ramGB: 512)
        )
        #expect(fp8On512.requiresExpertStreaming && fp8On512.arenaPlan.arenaBytes > ByteCount(250 * ExpertArenaPlanner.gib))

        var vit6B = cfg
        vit6B.visionConfig.hiddenSize = 3200
        vit6B.visionConfig.numHiddenLayers = 45
        vit6B.visionConfig.intermediateSize = 12_800
        let fp6B = GigaChat35OmniFootprintEstimator.estimate(
            vit6B, precision: .fp8Block128, contextTokens: 8_192, host: GigaChat35OmniFootprintEstimator.host(ramGB: 128)
        )
        #expect(fp6B.visionParameters > 5_000_000_000 && fp6B.visionBytes > ByteCount(10 * ExpertArenaPlanner.gib))
        #expect(fp6B.requiresExpertStreaming)
    }
}

extension GigaChat35OmniFP8AndStreamTests {
    private static func saveCheckpointDirectory(quantized: Bool, seed: UInt64) throws -> URL {
        let model = try OmniFP8StreamFixtures.makeModel(seed: seed)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("gigachat35-omni-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var configObj = try #require(JSONSerialization.jsonObject(with: Data(GigaChat35OmniModel.tinyConfigJSON.utf8)) as? [String: Any])
        if quantized {
            MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine) { path, module in
                guard !GigaChat35OmniModel.isProtectedFromQuantization(path) else { return false }
                if module is SwitchLinear { return true }
                if let linear = module as? Linear { return linear.weight.dim(-1).isMultiple(of: 32) }
                return false
            }
            eval(model)
            configObj["quantization"] = ["group_size": 32, "bits": 4, "mode": "affine"]
        }
        try JSONSerialization.data(withJSONObject: configObj, options: [.sortedKeys]).write(to: dir.appendingPathComponent("config.json"))
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: arrays, metadata: ["format": "mlx"], url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    private static func runEval(_ container: ModelContainer) async throws -> (logits: [Float], tokens: [Int32]) {
        try await container.perform { context in
            let prompt = OmniFP8StreamFixtures.promptTokens
            let cache = try context.model.newCache(parameters: nil)
            let prefill = context.model(MLXArray(prompt)[.newAxis], cache: cache).asType(.float32)
            eval(prefill)
            let (tokens, _) = try OmniFP8StreamFixtures.greedyDecode(context.model, prompt: Array(prompt.prefix(10)), steps: 10)
            return (prefill.flattened().asArray(Float.self), tokens)
        }
    }

    @Test("Resident vs ExpertStreamingLoader streamed switch_mlp experts match bitwise on greedy tokens and within 1e-5 on logits",
          arguments: [false, true])
    func residentVsStreamedMoEParity(quantized: Bool) async throws {
        await MLXInferenceEngine.registerAliases()
        let dir = try Self.saveCheckpointDirectory(quantized: quantized, seed: quantized ? 1932 : 1931)
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(ExpertStreamingLoader.canStream(dir))
        #expect(ModelFitAnalyzer.isStackedExpertKey("language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight"))
        #expect(!ModelFitAnalyzer.isStackedExpertKey("language_model.model.layers.1.mlp.shared_experts.gate_proj.weight"))

        let loader = ByteTokenizerLoader()
        let resident = try await LLMModelFactory.shared.loadContainer(from: dir, using: loader)
        let residentOut = try await Self.runEval(resident)

        let fullOpt = try await ExpertStreamingLoader.loadContainer(
            from: dir, streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 30)), tokenizerLoader: loader
        )
        let full = try #require(fullOpt)
        let storeMeta = try #require(await full.perform { context -> (ByteCount, [String], [Bool], [[Int]])? in
            guard let store = ExpertStreamingLoader.store(in: context.model) else { return nil }
            let shapes = context.model.parameters().flattened().filter { $0.0.contains(".switch_mlp.") }.map(\.1.shape)
            return (store.expertBytes, store.layouts.map(\.path), store.layouts.map { $0.quantization != nil }, shapes)
        })
        #expect(storeMeta.1.count == 9)
        #expect(storeMeta.1.allSatisfy { $0.hasPrefix("language_model.model.layers.") && $0.contains(".mlp.switch_mlp.") })
        #expect(storeMeta.2.allSatisfy { $0 == quantized })
        #expect(!storeMeta.3.isEmpty && storeMeta.3.allSatisfy { $0 == [1] })

        for budget in [ByteCount(1 << 30), storeMeta.0 / 2, ByteCount(1)] {
            let container: ModelContainer
            if budget == ByteCount(1 << 30) {
                container = full
            } else {
                container = try #require(try await ExpertStreamingLoader.loadContainer(
                    from: dir, streaming: ExpertStreaming(cacheBytes: budget), tokenizerLoader: loader
                ))
            }
            let streamedOut = try await Self.runEval(container)
            #expect(streamedOut.tokens == residentOut.tokens)
            let maxDiff = zip(streamedOut.logits, residentOut.logits).map { abs($0 - $1) }.max() ?? 1
            #expect(maxDiff <= 1e-5)
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
            if budget == ByteCount(1 << 30) {
                #expect(stats.hits > 0 && stats.evictions == 0)
            } else if budget == ByteCount(1) {
                #expect(stats.hits == 0)
            }
        }
    }
}
