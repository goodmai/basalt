import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("H-Net byte tokenizer core (#1592)")
struct HNetByteTokenizerCore1592Tests {
    @Test("Defaults use disjoint byte and special token IDs and round-trip ASCII, Cyrillic, CJK, emoji, and empty text")
    func byteTokenizerRoundTripAndSpecialTokens() {
        let tokenizer = HNetByteTokenizerCore()
        #expect(tokenizer.vocabSize == 259)
        #expect(tokenizer.bosTokenID == 256)
        #expect(tokenizer.eosTokenID == 257)
        #expect(tokenizer.padTokenID == 258)

        let samples = [
            "",
            "Cartesia H-Net 1D/2D/3D",
            "Привет, мир! Иерархическая модель.",
            "动态分块层次序列模型",
            "🚀🧪🔥👩‍🔬",
        ]
        for text in samples {
            let bare = tokenizer.encode(text)
            #expect(bare == text.utf8.map(Int32.init))
            #expect(tokenizer.decode(bare) == text)

            let framed = tokenizer.encode(text, addBOS: true, addEOS: true)
            #expect(framed.first == 256)
            #expect(framed.last == 257)
            #expect(framed.count == bare.count + 2)
            #expect(framed.allSatisfy { $0 >= 0 && $0 < Int32(tokenizer.vocabSize) })
            #expect(tokenizer.decode(framed, skipSpecialTokens: true) == text)
            #expect(tokenizer.decode(framed, skipSpecialTokens: false) == text)

            let padded = [Int32(258)] + framed + [Int32(258), Int32(258)]
            #expect(tokenizer.decode(padded, skipSpecialTokens: true) == text)
        }
    }

    @Test("Legacy 256-vocab configuration matches HNetByteTokenizer and preserves raw bytes when keeping special tokens")
    func legacyCompact256Compatibility() {
        let legacy = HNetByteTokenizer()
        let core = HNetByteTokenizerCore(
            vocabSize: legacy.vocabSize,
            bosTokenID: legacy.bosTokenID,
            eosTokenID: legacy.eosTokenID,
            padTokenID: nil
        )
        #expect(core.vocabSize == 256)
        #expect(core.bosTokenID == 254)
        #expect(core.eosTokenID == 255)
        #expect(core.padTokenID == nil)
        #expect(!core.isSpecialToken(258))

        let ids = core.encode("Hi", addBOS: true, addEOS: true)
        #expect(ids == [254, 72, 105, 255])
        #expect(core.decode(ids, skipSpecialTokens: true) == "Hi")
        #expect(core.decode(ids, skipSpecialTokens: false) == "\u{FFFD}Hi\u{FFFD}")
    }

    @Test("Streaming decoder yields valid multi-byte UTF-8 without premature replacement when fed one byte at a time")
    func streamingSingleByteDecodeParity() {
        let tokenizer = HNetByteTokenizerCore()
        let text = "AПривет世界🚀🧪👩‍🔬Z"
        let ids = tokenizer.encode(text, addBOS: true, addEOS: true)

        var decoder = tokenizer.makeStreamDecoder()
        var reconstructed = ""
        for tokenID in ids {
            let chunk = decoder.push(tokenID)
            #expect(!chunk.contains("\u{FFFD}"))
            reconstructed.append(chunk)
        }
        #expect(decoder.finish().isEmpty)
        #expect(reconstructed == text)
        #expect(decoder.finish().isEmpty)

        var chunked = tokenizer.makeStreamDecoder()
        let parts = stride(from: 0, to: ids.count, by: 2).map { start in
            Array(ids[start ..< Swift.min(start + 2, ids.count)])
        }
        let joined = parts.reduce(into: "") { acc, part in
            acc.append(chunked.push(part))
        } + chunked.finish()
        #expect(joined == text)
    }

    @Test("Malformed UTF-8 byte sequences emit U+FFFD identically in batch and 1-byte streaming decode")
    func malformedUTF8ReplacementParity() {
        let tokenizer = HNetByteTokenizerCore()
        let cases: [([Int32], String)] = [
            ([0xC3], "\u{FFFD}"),
            ([0xE4, 0xB8], "\u{FFFD}"),
            ([0xF0, 0x9F, 0x9A], "\u{FFFD}"),
            ([0x80], "\u{FFFD}"),
            ([0xFF], "\u{FFFD}"),
            ([0xFE], "\u{FFFD}"),
            ([0xC0, 0xAF], "\u{FFFD}\u{FFFD}"),
            ([0xE0, 0x80, 0xAF], "\u{FFFD}\u{FFFD}\u{FFFD}"),
            ([0xF0, 0x80, 0x80, 0xAF], "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"),
            ([0xED, 0xA0, 0x80], "\u{FFFD}\u{FFFD}\u{FFFD}"),
            ([0xF4, 0x90, 0x80, 0x80], "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"),
            ([0x41, 0xE0, 0xA0, 0x42], "A\u{FFFD}B"),
            ([0xC3, 257, 0xA9], "\u{FFFD}\u{FFFD}"),
            ([0x41, 0xF0, 0x9F, 0x9A], "A\u{FFFD}"),
            ([0xF0, 0x9F, 0x9A, 0x80, 0xFF, 0x80], "🚀\u{FFFD}\u{FFFD}"),
        ]

        for (ids, expected) in cases {
            #expect(tokenizer.decode(ids) == expected)

            var stream = tokenizer.makeStreamDecoder()
            var streamed = ""
            for tokenID in ids {
                streamed.append(stream.push(tokenID))
            }
            streamed.append(stream.finish())
            #expect(streamed == expected)
        }
    }

    @Test("Out-of-range and negative token IDs are ignored safely without trapping")
    func outOfRangeAndNegativeTokenIDs() {
        let tokenizer = HNetByteTokenizerCore()
        let invalidOnly: [Int32] = [Int32.min, -42, -1, 259, 999, Int32.max]
        #expect(tokenizer.decode(invalidOnly).isEmpty)

        var stream = tokenizer.makeStreamDecoder()
        #expect(stream.push(invalidOnly).isEmpty)
        #expect(stream.push([]).isEmpty)
        #expect(stream.finish().isEmpty)

        let mixed: [Int32] = [Int32.min, 256, 72, -1, 105, 300, 257, Int32.max]
        #expect(tokenizer.decode(mixed) == "Hi")
    }
}

@Suite("H-Net quantization preserve policy (#1592)")
struct HNetQuantizationPolicy1592Tests {
    @Test("Preserves H-Net router, chunker, dechunk, SSM gates, norms, embeddings, head, and empty keys")
    func preservesCriticalHNetTensors() {
        let preserved = [
            "embeddings.weight",
            "backbone.embeddings.weight",
            "lm_head.weight",
            "norm_f.weight",
            "backbone.norm_f.weight",
            "stages.0.routing_module.q_proj_layer.weight",
            "stages.0.routing_module.k_proj_layer.weight",
            "stages.1.routing_module.q_proj_layer.weight",
            "routing_module.q_proj.weight",
            "routing_module.k_proj.weight",
            "stages.0.chunker.gate.weight",
            "stages.0.router.weight",
            "stages.0.dechunk.residual_proj.weight",
            "backbone.residual_proj.weight",
            "dechunk.residual_proj.weight",
            "stages.0.pad_dimension",
            "stages.0.encoder.layers.0.ssm.norm.weight",
            "stages.0.encoder.layers.0.ssm.conv_weight",
            "stages.0.encoder.layers.0.ssm.conv_bias",
            "stages.0.encoder.layers.0.ssm.dt_proj.weight",
            "stages.0.encoder.layers.0.ssm.dt_proj.bias",
            "stages.0.encoder.layers.0.ssm.in_proj_ba.weight",
            "stages.0.encoder.layers.0.ssm.A_log",
            "stages.0.encoder.layers.0.ssm.D",
            "backbone.encoder.layers.0.mixer.dt_bias",
            "backbone.encoder.layers.0.mixer.conv1d.weight",
            "backbone.encoder.layers.0.mixer.conv1d.bias",
            "trunk.layers.0.attn.input_layernorm.weight",
            "trunk.layers.0.attn.post_attention_layernorm.weight",
            "encoder_norm.weight",
            "trunk_norm.weight",
            "decoder_norm.weight",
            "backbone.main_network.layers.0.rotary_emb.inv_freq",
            "",
        ]
        for key in preserved {
            #expect(HNetQuantizationPolicy.shouldPreserveHighPrecision(tensorName: key))
            #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [128, 128], groupSize: 64))
        }
    }

    @Test("Allows isotropic backbone linear projections to quantize only on valid shapes and group sizes")
    func quantizesEligibleBackboneLinears() {
        let quantizable = [
            "trunk.layers.0.attn.q_proj.weight",
            "trunk.layers.0.attn.k_proj.weight",
            "trunk.layers.0.attn.v_proj.weight",
            "trunk.layers.0.attn.o_proj.weight",
            "trunk.layers.0.attn.gate_proj.weight",
            "trunk.layers.0.attn.up_proj.weight",
            "trunk.layers.0.attn.down_proj.weight",
            "trunk.layers.0.attn.wqkv.weight",
            "stages.0.encoder.layers.0.ssm.in_proj.weight",
            "stages.0.encoder.layers.0.ssm.out_proj.weight",
            "stages.0.decoder.layers.0.ssm.in_proj.weight",
            "stages.0.decoder.layers.0.ssm.out_proj.weight",
            "stages.0.down_proj.weight",
            "stages.0.up_proj.weight",
            "backbone.main_network.layers.0.mlp.fc1.weight",
            "backbone.main_network.layers.0.mlp.fc2.weight",
            "backbone.main_network.layers.0.mlp.fc3.weight",
            "backbone.encoder.layers.0.mixer.in_proj.weight",
            "backbone.encoder.layers.0.mixer.out_proj.weight",
            "encoder_proj.weight",
            "trunk_up.weight",
            "trunk_down.weight",
            "decoder_proj.weight",
        ]
        for key in quantizable {
            #expect(!HNetQuantizationPolicy.shouldPreserveHighPrecision(tensorName: key))
            #expect(HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [128, 128], groupSize: 64))
            #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [128, 100], groupSize: 64))
            #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [128], groupSize: 64))
            #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [128, 128], groupSize: 0))
            #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [128, 0], groupSize: 64))
        }

        #expect(HNetQuantizationPolicy.shouldPreserveHighPrecision(
            tensorName: "trunk.layers.0.attn.q_proj.weight",
            extraProtectedSubstrings: ["attn.q_proj"]
        ))
        #expect(HNetQuantizationPolicy.shouldQuantizeTensor(
            name: "TRUNK.LAYERS.0.ATTN.Q_PROJ.WEIGHT",
            shape: [64, 64],
            groupSize: 64
        ))
    }

    @Test("Quantization policy classifies live HNetModel and HNetSpatialStage parameter dictionaries accurately")
    func quantizationPolicyMatchesLiveModuleParameters() throws {
        let model = try #require(TinyModel.make(.hnet) as? HNetModel)
        let modelParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let quantized = Set(modelParams.compactMap { key, tensor in
            HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: tensor.shape, groupSize: 8) ? key : nil
        })
        #expect(quantized.contains("trunk.layers.0.attn.q_proj.weight"))
        #expect(quantized.contains("trunk.layers.0.attn.gate_proj.weight"))
        #expect(quantized.contains("trunk.layers.0.attn.down_proj.weight"))
        #expect(quantized.contains("stages.0.encoder.layers.0.ssm.in_proj.weight"))
        #expect(quantized.contains("stages.0.decoder.layers.0.ssm.out_proj.weight"))
        #expect(!quantized.contains("stages.0.routing_module.q_proj_layer.weight"))
        #expect(!quantized.contains("stages.0.routing_module.k_proj_layer.weight"))
        #expect(!quantized.contains("stages.0.dechunk.residual_proj.weight"))
        #expect(!quantized.contains("stages.0.encoder.layers.0.ssm.in_proj_ba.weight"))
        #expect(!quantized.contains("stages.0.encoder.layers.0.ssm.dt_proj.weight"))
        #expect(!quantized.contains("embeddings.weight"))
        #expect(!quantized.contains("lm_head.weight"))
        #expect(!quantized.contains("norm_f.weight"))

        let downProjShape = try #require(modelParams["trunk.layers.0.attn.down_proj.weight"]?.shape)
        #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(
            name: "trunk.layers.0.attn.down_proj.weight",
            shape: downProjShape,
            groupSize: 32
        ))

        let spatial = try HNetSpatialStage(config: HNetSpatialConfig(dModel: 64))
        let spatialParams = Dictionary(uniqueKeysWithValues: spatial.parameters().flattened())
        let spatialQuantized = Set(spatialParams.compactMap { key, tensor in
            HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: tensor.shape, groupSize: 64) ? key : nil
        })
        #expect(spatialQuantized == Set([
            "encoder_proj.weight",
            "trunk_up.weight",
            "trunk_down.weight",
            "decoder_proj.weight",
        ]))
        #expect(HNetQuantizationPolicy.shouldPreserveHighPrecision(tensorName: "routing_module.q_proj.weight"))
        #expect(HNetQuantizationPolicy.shouldPreserveHighPrecision(tensorName: "routing_module.k_proj.weight"))
        #expect(HNetQuantizationPolicy.shouldPreserveHighPrecision(tensorName: "dechunk.residual_proj.weight"))
    }
}
