import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum W56Qwen4AudioFixtures {
    private static let topLevelGGUFKeys: [String: String] = [
        "conv2d1.weight": "a.conv2d1.weight",
        "conv2d1.bias": "a.conv2d1.bias",
        "conv2d2.weight": "a.conv2d2.weight",
        "conv2d2.bias": "a.conv2d2.bias",
        "conv2d3.weight": "a.conv2d3.weight",
        "conv2d3.bias": "a.conv2d3.bias",
        "conv_out.weight": "a.conv_out.weight",
        "ln_post.weight": "a.post_ln.weight",
        "ln_post.bias": "a.post_ln.bias",
        "projector.linear_1.weight": "a.mm.0.weight",
        "projector.linear_1.bias": "a.mm.0.bias",
        "projector.linear_2.weight": "a.mm.2.weight",
        "projector.linear_2.bias": "a.mm.2.bias",
    ]

    private static let layerMemberGGUFKeys: [String: String] = [
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.q_proj.bias": "attn_q.bias",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.v_proj.bias": "attn_v.bias",
        "self_attn.out_proj.weight": "attn_out.weight",
        "self_attn.out_proj.bias": "attn_out.bias",
        "self_attn_layer_norm.weight": "ln1.weight",
        "self_attn_layer_norm.bias": "ln1.bias",
        "fc1.weight": "ffn_up.weight",
        "fc1.bias": "ffn_up.bias",
        "fc2.weight": "ffn_down.weight",
        "fc2.bias": "ffn_down.bias",
        "final_layer_norm.weight": "ln2.weight",
        "final_layer_norm.bias": "ln2.bias",
    ]

    static func tiny128MelAudioConfig(outputDim: Int = 64) -> Qwen3ASRAudioConfig {
        Qwen3ASRAudioConfig { cfg in
            cfg.modelType = "qwen3_omni_moe_audio_encoder"
            cfg.numMelBins = 128
            cfg.downsampleHiddenSize = 8
            cfg.dModel = 32
            cfg.encoderLayers = 2
            cfg.encoderAttentionHeads = 4
            cfg.encoderFfnDim = 64
            cfg.outputDim = outputDim
            cfg.nWindow = 4
            cfg.nWindowInfer = 16
            cfg.convChunksize = 2
            cfg.maxSourcePositions = 64
            cfg.activationFunction = "gelu"
        }
    }

    static func makeSeededTower(config: Qwen3ASRAudioConfig, seed: UInt64 = 186456) -> Qwen3ASRAudioTower {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            let tower = Qwen3ASRAudioTower(config)
            eval(tower)
            return tower
        }
    }

    static func ggufKey(forLocalKey key: String) -> String {
        if let mapped = topLevelGGUFKeys[key] { return mapped }
        let parts = key.split(separator: ".", maxSplits: 2).map(String.init)
        guard parts.count == 3, parts[0] == "layers" else { return "a." + key }
        let suffix = layerMemberGGUFKeys[parts[2]] ?? parts[2]
        return "a.blk.\(parts[1]).\(suffix)"
    }

    static func exportedOIHWDictionary(from tower: Qwen3ASRAudioTower) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (localKey, rawValue) in tower.parameters().flattened() {
            let exported = Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey)
                ? rawValue.transposed(0, 3, 1, 2)
                : rawValue
            out[ggufKey(forLocalKey: localKey)] = exported
        }
        return out
    }

    static func encodeGGUF(
        tower: Qwen3ASRAudioTower,
        includeVisionTensors: Bool = false,
        includePostNorm: Bool = true,
        quantizeLinearsQ8: Bool = false
    ) throws -> Data {
        let cfg = tower.config
        var metadata: [(key: String, value: GGUFValue)] = [
            ("general.architecture", .string("clip")),
            ("clip.has_audio_encoder", .bool(true)),
            ("clip.has_vision_encoder", .bool(includeVisionTensors)),
            ("clip.projector_type", .string("qwen3a")),
            ("clip.audio.num_mel_bins", .uint(UInt64(cfg.numMelBins))),
            ("clip.audio.embedding_length", .uint(UInt64(cfg.dModel))),
            ("clip.audio.block_count", .uint(UInt64(cfg.encoderLayers))),
            ("clip.audio.attention.head_count", .uint(UInt64(cfg.encoderAttentionHeads))),
            ("clip.audio.feed_forward_length", .uint(UInt64(cfg.encoderFfnDim))),
            ("clip.audio.projection_dim", .uint(UInt64(cfg.outputDim))),
            ("clip.audio.n_window", .uint(UInt64(cfg.nWindow))),
            ("clip.audio.n_window_infer", .uint(UInt64(cfg.nWindowInfer))),
            ("clip.audio.conv_chunksize", .uint(UInt64(cfg.convChunksize))),
            ("clip.audio.attention.layer_norm_epsilon", .float(Double(cfg.layerNormEps))),
        ]
        if includeVisionTensors {
            metadata.append(("clip.vision.projection_dim", .uint(UInt64(cfg.outputDim))))
        }
        var tensors = makeAudioGGUFTensors(
            tower: tower,
            includePostNorm: includePostNorm,
            quantizeLinearsQ8: quantizeLinearsQ8
        )
        if includeVisionTensors {
            tensors.append(f32Tensor(name: "v.blk.0.attn_q.weight", values: Array(repeating: 0.25, count: 16), dims: [4, 4]))
            tensors.append(f32Tensor(name: "mm.0.weight", values: Array(repeating: 0.5, count: 16), dims: [4, 4]))
            tensors.append(f32Tensor(name: "a.position_embd.weight", values: Array(repeating: 0.1, count: 32), dims: [32]))
        }
        return try GGUFWriterCore.encode(metadata: metadata, tensors: tensors)
    }

    private static func makeAudioGGUFTensors(
        tower: Qwen3ASRAudioTower,
        includePostNorm: Bool,
        quantizeLinearsQ8: Bool
    ) -> [GGUFWriterTensor] {
        var tensors: [GGUFWriterTensor] = []
        let params = tower.parameters().flattened().sorted { $0.0 < $1.0 }
        for (localKey, rawValue) in params {
            if !includePostNorm && localKey.hasPrefix("ln_post.") { continue }
            let ggufName = ggufKey(forLocalKey: localKey)
            let exported = Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey)
                ? rawValue.transposed(0, 3, 1, 2)
                : rawValue
            eval(exported)
            let floats = exported.asType(.float32).asArray(Float.self)
            var ggufDims = exported.ndim == 1 ? [exported.size] : Array(exported.shape.reversed())
            if ggufName == "a.conv2d1.bias" { ggufDims = [1, 1, exported.size] }
            if quantizeLinearsQ8, exported.ndim == 2, floats.count.isMultiple(of: 32) {
                tensors.append(q8Tensor(name: ggufName, values: floats, dims: ggufDims))
            } else {
                tensors.append(f32Tensor(name: ggufName, values: floats, dims: ggufDims))
            }
        }
        return tensors
    }

    static func f32Tensor(name: String, values: [Float], dims: [Int]) -> GGUFWriterTensor {
        var payload = Data()
        payload.reserveCapacity(values.count * 4)
        for v in values {
            let bits = v.bitPattern
            payload.append(UInt8(truncatingIfNeeded: bits))
            payload.append(UInt8(truncatingIfNeeded: bits >> 8))
            payload.append(UInt8(truncatingIfNeeded: bits >> 16))
            payload.append(UInt8(truncatingIfNeeded: bits >> 24))
        }
        return GGUFWriterTensor(name: name, type: .f32, dims: dims, payload: payload)
    }

    static func q8Tensor(name: String, values: [Float], dims: [Int]) -> GGUFWriterTensor {
        let blocks = values.count / 32
        var payload = Data()
        payload.reserveCapacity(blocks * 34)
        for b in 0 ..< blocks {
            let base = b * 32
            var maxAbs: Float = 0
            for j in 0 ..< 32 { maxAbs = max(maxAbs, abs(values[base + j])) }
            let halfBits = Float16(maxAbs > 0 ? maxAbs / 127.0 : 0).bitPattern
            payload.append(UInt8(truncatingIfNeeded: halfBits))
            payload.append(UInt8(truncatingIfNeeded: halfBits >> 8))
            let actualScale = Float(Float16(bitPattern: halfBits))
            for j in 0 ..< 32 {
                let q = actualScale > 0
                    ? Int8(max(-127, min(127, Int((values[base + j] / actualScale).rounded()))))
                    : Int8(0)
                payload.append(UInt8(bitPattern: q))
            }
        }
        return GGUFWriterTensor(name: name, type: .q8_0, dims: dims, payload: payload)
    }

    static func writeTempFile(data: Data, suffix: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("w56-qwen4-audio-\(UUID().uuidString).\(suffix)")
        try data.write(to: url)
        return url
    }
}

@Suite("W56Qwen4AudioProjectorTests", .serialized)
struct W56Qwen4AudioProjectorTests {
    @Test(arguments: ["conv2d1", "conv2d2", "conv2d3", "conv2d0", "conv2d4", "conv_out", "a.conv2d1"])
    func localConvolutionNames(_ stem: String) {
        let local = ["conv2d1", "conv2d2", "conv2d3"].contains(stem)
        #expect(Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(stem + ".weight") == local)
        #expect(Qwen4AuTGGUFKeyMapper.isConv2dBiasKey(stem + ".bias") == local)
        #expect(!Qwen4AuTGGUFKeyMapper.isConv2dBiasKey(stem + ".weight"))
        #expect(!Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(stem + ".bias"))
    }

    @Test("Maps AuT and Omni-Input GGUF a.* and audio.* tensor names to Qwen3ASRAudioTower and rejects vision or malformed keys")
    func ggufKeyMappingTable() {
        let expected: [(String, String?)] = [
            ("a.conv2d1.weight", "conv2d1.weight"),
            ("a.conv2d2.bias", "conv2d2.bias"),
            ("audio.conv2d3.weight", "conv2d3.weight"),
            ("a.conv_out.weight", "conv_out.weight"),
            ("a.conv_out.bias", nil),
            ("a.blk.0.attn_q.weight", "layers.0.self_attn.q_proj.weight"),
            ("a.blk.17.attn_k.bias", "layers.17.self_attn.k_proj.bias"),
            ("a.blk.3.attn_v.weight", "layers.3.self_attn.v_proj.weight"),
            ("a.blk.3.attn_out.weight", "layers.3.self_attn.out_proj.weight"),
            ("audio.blk.2.attn_output.bias", "layers.2.self_attn.out_proj.bias"),
            ("a.blk.1.ln1.weight", "layers.1.self_attn_layer_norm.weight"),
            ("a.blk.1.attn_norm.bias", "layers.1.self_attn_layer_norm.bias"),
            ("a.blk.4.ffn_up.weight", "layers.4.fc1.weight"),
            ("a.blk.4.ffn_down.bias", "layers.4.fc2.bias"),
            ("a.blk.4.ln2.weight", "layers.4.final_layer_norm.weight"),
            ("a.post_ln.weight", "ln_post.weight"),
            ("a.mm.0.weight", "projector.linear_1.weight"),
            ("a.mm.2.bias", "projector.linear_2.bias"),
            ("mm.a.mlp.0.weight", "projector.linear_1.weight"),
            ("mm.a.mlp.2.weight", "projector.linear_2.weight"),
            ("v.blk.0.attn_q.weight", nil),
            ("mm.0.weight", nil),
            ("a.position_embd.weight", nil),
            ("a.blk.-1.attn_q.weight", nil),
            ("a.blk.00.attn_q.weight", nil),
            ("a.blk.0.attn_q.scale", nil),
        ]
        for (raw, target) in expected {
            #expect(Qwen4AuTGGUFKeyMapper.mapToQwen3ASRTowerKey(raw) == target, "key \(raw)")
        }
    }

    @Test("Classifies AuT, Omni-Input, and o4_native SVE3 GGUF projectors and infers Qwen4-35B-A3B 2048-dim audio config")
    func ggufKindClassificationAndQwen4ConfigInference() throws {
        #expect(Qwen4AuTGGUFKeyMapper.detectProjectorKind(
            metadata: ["clip.has_audio_encoder": .bool(true)],
            tensorNames: ["a.conv2d1.weight"]
        ) == .autGGUF)
        #expect(Qwen4AuTGGUFKeyMapper.detectProjectorKind(
            metadata: ["clip.has_audio_encoder": .bool(true), "clip.has_vision_encoder": .bool(true)],
            tensorNames: ["a.conv2d1.weight", "v.patch_embd.weight"]
        ) == .omniInputGGUF)
        #expect(Qwen4AuTGGUFKeyMapper.detectProjectorKind(
            metadata: ["general.architecture": .string("o4_native")],
            tensorNames: []
        ) == .o4NativeSVE3)
        #expect(Qwen4AuTGGUFKeyMapper.detectProjectorKind(
            metadata: ["clip.has_audio_encoder": .bool(false), "clip.has_vision_encoder": .bool(true)],
            tensorNames: ["v.patch_embd.weight"]
        ) == nil)

        let qwen4Meta: [String: GGUFValue] = [
            "clip.has_audio_encoder": .bool(true),
            "clip.audio.num_mel_bins": .uint(128),
            "clip.audio.embedding_length": .uint(1280),
            "clip.audio.block_count": .uint(32),
            "clip.audio.attention.head_count": .uint(20),
            "clip.audio.feed_forward_length": .uint(5120),
            "clip.audio.projection_dim": .uint(2048),
        ]
        let inferred = try Qwen4AuTGGUFKeyMapper.inferAudioConfig(
            from: qwen4Meta,
            tensorDims: ["a.conv2d1.weight": [3, 3, 1, 480]]
        )
        #expect(inferred.numMelBins == 128)
        #expect(inferred.downsampleHiddenSize == 480)
        #expect(inferred.outputDim == 2048)
        #expect(inferred.encoderLayers == 32)
        #expect(inferred.convOutInputDim == 7680)
    }

    @Test("Loads Omni-Input F32, Q8_0 GGUF, and in-memory OIHW AuT weights with verify.all parity and optional ln_post")
    func ggufLoadParityAndFailClosedRejections() throws {
        let config = W56Qwen4AudioFixtures.tiny128MelAudioConfig(outputDim: 64)
        let reference = W56Qwen4AudioFixtures.makeSeededTower(config: config)
        let mel = MLXRandom.normal([1, 128, 24], key: MLXRandom.key(186460))
        let refOut = reference(mel)
        eval(refOut)

        let inMemLoaded = try Qwen4AuTProjectorLoader.loadAudioTower(
            weights: W56Qwen4AudioFixtures.exportedOIHWDictionary(from: reference),
            config: config,
            targetHiddenSize: 64
        )
        let inMemOut = try inMemLoaded.encodeMelFeatures(mel)
        eval(inMemOut)
        #expect(MLX.abs(inMemOut - refOut).max().item(Float.self) == 0)

        let omniURL = try W56Qwen4AudioFixtures.writeTempFile(
            data: try W56Qwen4AudioFixtures.encodeGGUF(tower: reference, includeVisionTensors: true),
            suffix: "gguf"
        )
        defer { try? FileManager.default.removeItem(at: omniURL) }
        let loadedOmni = try Qwen4AuTProjectorLoader.loadAudioTower(from: omniURL, targetHiddenSize: 64)
        #expect(loadedOmni.kind == .omniInputGGUF && loadedOmni.dtype == .float32)
        let actualOmni = try loadedOmni.encodeMelFeatures(mel)
        eval(actualOmni)
        #expect(actualOmni.shape == [1, 3, 64] && MLX.abs(actualOmni - refOut).max().item(Float.self) == 0)

        let q8URL = try W56Qwen4AudioFixtures.writeTempFile(
            data: try W56Qwen4AudioFixtures.encodeGGUF(tower: reference, quantizeLinearsQ8: true),
            suffix: "gguf"
        )
        defer { try? FileManager.default.removeItem(at: q8URL) }
        let loadedQ8 = try Qwen4AuTProjectorLoader.loadAudioTower(from: q8URL, targetHiddenSize: 64, dtype: .float32)
        let actualQ8 = try loadedQ8.encodeMelFeatures(mel)
        eval(actualQ8)
        let q8Diff = MLX.abs(actualQ8 - refOut).max().item(Float.self)
        #expect(loadedQ8.kind == .autGGUF && q8Diff.isFinite && q8Diff < 0.05)

        let noLnURL = try W56Qwen4AudioFixtures.writeTempFile(
            data: try W56Qwen4AudioFixtures.encodeGGUF(tower: reference, includePostNorm: false),
            suffix: "gguf"
        )
        defer { try? FileManager.default.removeItem(at: noLnURL) }
        let loadedNoLn = try Qwen4AuTProjectorLoader.loadAudioTower(from: noLnURL, targetHiddenSize: 64)
        #expect(!loadedNoLn.tower.hasPostLayerNorm)
    }
}

extension W56Qwen4AudioProjectorTests {
    @Test("Rejects mismatched hidden size, vision-only GGUF, duplicate keys, non-finite weights, and bad mel bins")
    func ggufLoaderFailClosedCases() throws {
        let config = W56Qwen4AudioFixtures.tiny128MelAudioConfig(outputDim: 64)
        let reference = W56Qwen4AudioFixtures.makeSeededTower(config: config)
        let url = try W56Qwen4AudioFixtures.writeTempFile(
            data: try W56Qwen4AudioFixtures.encodeGGUF(tower: reference),
            suffix: "gguf"
        )
        defer { try? FileManager.default.removeItem(at: url) }
        let loaded = try Qwen4AuTProjectorLoader.loadAudioTower(from: url, targetHiddenSize: 64)

        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.loadAudioTower(from: url, targetHiddenSize: 128)
        }
        #expect(throws: BasaltError.self) {
            _ = try loaded.encodeMelFeatures(MLXRandom.normal([1, 80, 24], key: MLXRandom.key(186461)))
        }
        var duplicateDict = W56Qwen4AudioFixtures.exportedOIHWDictionary(from: reference)
        duplicateDict["a.ln_post.weight"] = duplicateDict["a.post_ln.weight"]
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.loadAudioTower(weights: duplicateDict, config: config)
        }
        var nanDict = W56Qwen4AudioFixtures.exportedOIHWDictionary(from: reference)
        nanDict["a.post_ln.bias"] = MLXArray([Float](repeating: .nan, count: config.dModel))
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.loadAudioTower(weights: nanDict, config: config)
        }
        let visionOnly = try GGUFWriterCore.encode(
            metadata: [("clip.has_audio_encoder", .bool(false)), ("clip.has_vision_encoder", .bool(true))],
            tensors: [W56Qwen4AudioFixtures.f32Tensor(name: "v.patch_embd.weight", values: [1, 2, 3, 4], dims: [2, 2])]
        )
        let visionURL = try W56Qwen4AudioFixtures.writeTempFile(data: visionOnly, suffix: "gguf")
        defer { try? FileManager.default.removeItem(at: visionURL) }
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.loadAudioTower(from: visionURL)
        }
    }

    @Test("Round-trips SVE3 float32 and bfloat16 payloads and rejects malformed, truncated, overflow, or non-finite binaries")
    func sve3BinaryRoundTripAndValidation() throws {
        let values: [Float] = (0 ..< (3 * 64)).map { Float($0 - 96) * 0.03125 }
        let target = Qwen4SVE3ValidationTarget(expectedHiddenDim: 64, numLayers: 4, hcCount: 4)
        let f32Header = Qwen4SVE3EmbeddingHeader(dtype: .float32, injectionLayer: 2, tokenCount: 3, hiddenDim: 64)
        let encodedF32 = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(header: f32Header, values: values), target: target)
        let decodedF32 = try Qwen4SVE3BinaryCodec.decode(from: encodedF32, target: target)
        #expect(decodedF32.header == f32Header && decodedF32.values == values)

        let bf16Header = Qwen4SVE3EmbeddingHeader(dtype: .bfloat16, injectionLayer: 2, tokenCount: 3, hiddenDim: 64)
        let encodedBF16 = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(header: bf16Header, values: values), target: target)
        let decodedBF16 = try Qwen4SVE3BinaryCodec.decode(from: encodedBF16, target: target)
        let maxBF16Err = zip(values, decodedBF16.values).map { abs($0 - $1) }.max() ?? 1
        #expect(decodedBF16.header == bf16Header && maxBF16Err < 1e-2)

        let hyperHeader = Qwen4SVE3EmbeddingHeader(dtype: .float32, injectionLayer: 2, tokenCount: 2, hiddenDim: 256)
        let encodedHyper = try Qwen4SVE3BinaryCodec.encode(
            Qwen4SVE3Embedding(header: hyperHeader, values: [Float](repeating: 0.25, count: 2 * 256)),
            target: target
        )
        #expect(try Qwen4SVE3BinaryCodec.decode(from: encodedHyper, target: target).header.hiddenDim == 256)

        let corruptedList = Self.corruptedSVE3Payloads(encodedF32: encodedF32, encodedBF16: encodedBF16)
        for corrupted in corruptedList {
            #expect(throws: BasaltError.self) {
                _ = try Qwen4SVE3BinaryCodec.decode(from: corrupted, target: target)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen4SVE3BinaryCodec.decode(from: encodedF32, target: Qwen4SVE3ValidationTarget(expectedHiddenDim: 128, numLayers: 4))
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen4SVE3BinaryCodec.decode(from: encodedF32, target: Qwen4SVE3ValidationTarget(expectedHiddenDim: 64, numLayers: 2))
        }
        var nanValues = values
        nanValues[0] = .nan
        #expect(throws: BasaltError.self) {
            _ = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(header: f32Header, values: nanValues), target: target)
        }
        var overflowBF16Values = values
        overflowBF16Values[0] = Float.greatestFiniteMagnitude
        #expect(throws: BasaltError.self) {
            _ = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(header: bf16Header, values: overflowBF16Values), target: target)
        }
    }

    private static func corruptedSVE3Payloads(encodedF32: Data, encodedBF16: Data) -> [Data] {
        var badMagic = encodedF32; badMagic[3] = UInt8(ascii: "2")
        var badVersion = encodedF32; badVersion[4] = 2
        var badDType = encodedF32; badDType[8] = 9
        var badFlags = encodedF32; badFlags[24] = 1
        var badReserved = encodedF32; badReserved[28] = 1
        var overflowDims = encodedF32
        for offset in 16 ..< 24 { overflowDims[offset] = 0xFF }
        var nanF32 = encodedF32
        nanF32[32] = 0x00; nanF32[33] = 0x00; nanF32[34] = 0xC0; nanF32[35] = 0x7F
        var infBF16 = encodedBF16
        infBF16[32] = 0x80; infBF16[33] = 0x7F
        return [
            Data([0x53, 0x56, 0x45]),
            badMagic,
            badVersion,
            badDType,
            badFlags,
            badReserved,
            overflowDims,
            Data(encodedF32.dropLast(4)),
            encodedF32 + Data([0]),
            nanF32,
            infBF16,
        ]
    }
}

extension W56Qwen4AudioProjectorTests {
    @Test("Live GGUF Qwen3ASRAudioTower splices 128-mel embeddings into TinyModel.qwen4 with finite, audio-sensitive logits (#228)")
    func liveAuTSplicingIntoTinyQwen4() throws {
        let qwen4 = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let hiddenSize = qwen4.configuration.hiddenSize
        let audioTokenId = 250
        let inputIds = MLXArray([Int32(10), Int32(audioTokenId), Int32(audioTokenId), Int32(audioTokenId), 20, 30]).reshaped(1, 6)

        let tower = W56Qwen4AudioFixtures.makeSeededTower(config: W56Qwen4AudioFixtures.tiny128MelAudioConfig(outputDim: hiddenSize))
        let ggufURL = try W56Qwen4AudioFixtures.writeTempFile(data: try W56Qwen4AudioFixtures.encodeGGUF(tower: tower), suffix: "gguf")
        defer { try? FileManager.default.removeItem(at: ggufURL) }
        let projector = try Qwen4AuTProjectorLoader.loadAudioTower(from: ggufURL, targetHiddenSize: hiddenSize)

        let melA = MLXRandom.normal([1, 128, 24], key: MLXRandom.key(186470))
        let melB = MLXRandom.normal([1, 128, 24], key: MLXRandom.key(186471)) * 3.0 + 1.5
        let logitsA = try Qwen4AuTProjectorLoader.forwardWithMel(
            model: qwen4, projector: projector, inputIds: inputIds, melFeatures: melA, audioTokenId: audioTokenId
        )
        let logitsB = try Qwen4AuTProjectorLoader.forwardWithMel(
            model: qwen4, projector: projector, inputIds: inputIds, melFeatures: melB, audioTokenId: audioTokenId
        )
        eval(logitsA, logitsB)
        let finiteA = logitsA.asType(.float32).asArray(Float.self).allSatisfy({ $0.isFinite })
        let finiteB = logitsB.asType(.float32).asArray(Float.self).allSatisfy({ $0.isFinite })
        #expect(logitsA.shape == [1, 6, qwen4.vocabularySize] && finiteA && finiteB)
        #expect(MLX.abs(logitsA[0, 5] - logitsB[0, 5]).max().item(Float.self) > 1e-4)

        let pureTextIds = MLXArray([Int32(10), 20, 30]).reshaped(1, 3)
        let baseline = qwen4(pureTextIds, cache: nil)
        let emptySplice = try Qwen4AuTProjectorLoader.forwardWithAudio(
            model: qwen4,
            request: Qwen4AudioSpliceRequest(
                inputIds: pureTextIds,
                audioEmbeddings: MLXArray.zeros([0, hiddenSize]),
                audioTokenId: audioTokenId,
                injectionLayer: 0
            )
        )
        eval(baseline, emptySplice)
        #expect(MLX.abs(baseline - emptySplice).max().item(Float.self) == 0)
    }

    @Test("Live SVE3 single-stream and 4-stream layer-2 splicing into TinyModel.qwen4 produce finite, layer-sensitive logits and fail closed (#228)")
    func liveSVE3LayerSplicingIntoTinyQwen4() throws {
        let qwen4 = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let hiddenSize = qwen4.configuration.hiddenSize
        let hyperWidth = hiddenSize * qwen4.configuration.hcCount
        let audioTokenId = 250
        let inputIds = MLXArray([Int32(10), Int32(audioTokenId), Int32(audioTokenId), Int32(audioTokenId), 20, 30]).reshaped(1, 6)

        let sveValuesA = (0 ..< (3 * hiddenSize)).map { Float($0 % 17 - 8) * 0.1 }
        let sveValuesB = (0 ..< (3 * hiddenSize)).map { Float(($0 * 5) % 19 - 9) * 0.25 }
        let dataL2A = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(
            header: Qwen4SVE3EmbeddingHeader(dtype: .bfloat16, injectionLayer: 2, tokenCount: 3, hiddenDim: hiddenSize),
            values: sveValuesA
        ))
        let dataL2B = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(
            header: Qwen4SVE3EmbeddingHeader(dtype: .bfloat16, injectionLayer: 2, tokenCount: 3, hiddenDim: hiddenSize),
            values: sveValuesB
        ))
        let dataL0A = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(
            header: Qwen4SVE3EmbeddingHeader(dtype: .bfloat16, injectionLayer: 0, tokenCount: 3, hiddenDim: hiddenSize),
            values: sveValuesA
        ))
        let dataHyper = try Qwen4SVE3BinaryCodec.encode(Qwen4SVE3Embedding(
            header: Qwen4SVE3EmbeddingHeader(dtype: .float32, injectionLayer: 2, tokenCount: 3, hiddenDim: hyperWidth),
            values: (0 ..< (3 * hyperWidth)).map { Float($0 % 13 - 6) * 0.08 }
        ))

        let logitsL2A = try Qwen4AuTProjectorLoader.forwardWithSVE3(model: qwen4, sve3Data: dataL2A, inputIds: inputIds, audioTokenId: audioTokenId)
        let logitsL2B = try Qwen4AuTProjectorLoader.forwardWithSVE3(model: qwen4, sve3Data: dataL2B, inputIds: inputIds, audioTokenId: audioTokenId)
        let logitsL0A = try Qwen4AuTProjectorLoader.forwardWithSVE3(model: qwen4, sve3Data: dataL0A, inputIds: inputIds, audioTokenId: audioTokenId)
        let logitsHyper = try Qwen4AuTProjectorLoader.forwardWithSVE3(model: qwen4, sve3Data: dataHyper, inputIds: inputIds, audioTokenId: audioTokenId)
        eval(logitsL2A, logitsL2B, logitsL0A, logitsHyper)

        let finiteL2 = logitsL2A.asType(.float32).asArray(Float.self).allSatisfy({ $0.isFinite })
        let finiteHyper = logitsHyper.asType(.float32).asArray(Float.self).allSatisfy({ $0.isFinite })
        #expect(finiteL2 && finiteHyper && logitsL2A.shape == [1, 6, qwen4.vocabularySize])
        #expect(MLX.abs(logitsL2A[0, 5] - logitsL2B[0, 5]).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(logitsL2A[0, 5] - logitsL0A[0, 5]).max().item(Float.self) > 1e-4)

        let badCountIds = MLXArray([Int32(10), Int32(audioTokenId), Int32(audioTokenId), 20]).reshaped(1, 4)
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.forwardWithSVE3(model: qwen4, sve3Data: dataL2A, inputIds: badCountIds, audioTokenId: audioTokenId)
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.forwardWithAudio(
                model: qwen4,
                request: Qwen4AudioSpliceRequest(inputIds: inputIds, audioEmbeddings: MLXArray.zeros([1, 3, hiddenSize / 2]), audioTokenId: audioTokenId, injectionLayer: 2)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.forwardWithAudio(
                model: qwen4,
                request: Qwen4AudioSpliceRequest(inputIds: inputIds, audioEmbeddings: MLXArray.zeros([1, 3, hiddenSize]), audioTokenId: audioTokenId, injectionLayer: qwen4.configuration.numHiddenLayers)
            )
        }
    }
}
