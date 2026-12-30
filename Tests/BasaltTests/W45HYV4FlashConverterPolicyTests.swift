import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import BasaltInference

@Suite("W45HYV4FlashConverterPolicyTests", .serialized)
struct W45HYV4FlashConverterPolicyTests {
    struct QuantModeCase: Sendable, CustomTestStringConvertible {
        let label: String
        let groupSize: Int
        let bits: Int
        let mode: QuantizationMode

        var testDescription: String { label }
    }

    static let quantModes: [QuantModeCase] = [
        QuantModeCase(label: "affine:4:64", groupSize: 64, bits: 4, mode: .affine),
        QuantModeCase(label: "mxfp4", groupSize: 32, bits: 4, mode: .mxfp4),
        QuantModeCase(label: "nvfp4", groupSize: 16, bits: 4, mode: .nvfp4),
    ]

    @Test("Protected-key classifier preserves every critical live Hy4.1-flash weight path and allows eligible linears")
    func protectedWeightKeyClassification() {
        for path in Self.criticalProtectedPaths {
            #expect(HYV4FlashConverterPolicyCore.isProtectedWeightKey(path), "Expected protected: \(path)")
        }
        for path in Self.eligibleQuantPaths {
            #expect(!HYV4FlashConverterPolicyCore.isProtectedWeightKey(path), "Expected eligible: \(path)")
        }
    }

    @Test("Bare stacked expert key detector matches BF16 and INT4 packed expert weights only")
    func bareStackedExpertKeyDetection() {
        #expect(HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.gate_up_proj"))
        #expect(HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.down_proj"))
        #expect(HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.gate_up_proj_packed"))
        #expect(HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.down_proj_packed"))
        #expect(!HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.gate_up_proj_scale"))
        #expect(!HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.gate_up_proj.weight"))
        #expect(!HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.0.mlp.down_proj.weight"))
        #expect(!HYV4FlashConverterPolicyCore.isBareStackedExpertKey("model.layers.1.mlp.experts.0.down_proj.weight"))
    }

    @Test("Compressed-tensors group classifier matches live Hy4.1-flash-INT4 FP8, INT4, DFly, Engram, and ignored groups")
    func compressedTensorsGroupClassification() {
        for (key, expected) in Self.int4GroupExpectations {
            #expect(
                HYV4FlashConverterPolicyCore.classifyCompressedTensorsGroup(for: key) == expected,
                "Unexpected group for \(key)"
            )
        }
    }

    @Test("GGUF sidecar classifier identifies DFly 2.1 drafter, mmproj vision, and Engram tables")
    func ggufSidecarClassification() {
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "DFly2.1-Q8_0.gguf") == "dfly_drafter")
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "/tmp/models/hy41-dfly21-f16.gguf") == "dfly_drafter")
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "mmproj-bf16.gguf") == "vision_mmproj")
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "/models/Hy4.1-flash-mmproj-F16.gguf") == "vision_mmproj")
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "Hy4.1-flash-engram-q4.gguf") == "engram_table")
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "engram_layer1.safetensors") == "engram_table")
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "Hy4.1-flash-Q4_K_M.gguf") == nil)
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "dfly_config.json") == nil)
        #expect(HYV4FlashConverterPolicyCore.classifyGGUFSidecar(filename: "mmproj_readme.md") == nil)
    }

    @Test("Safetensors header auditor passes on live Hy4.1-flash BF16 and INT4 schemas with 0-based Engram indices and accounts subsystem bytes")
    func auditSafetensorsHeadersPassesLiveSchema() {
        let cfg = Self.makeLiveConfig()
        let headers = Self.makeLiveSchemaHeaders()
        let report = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders(headers, config: cfg)
        #expect(report.passed, "Violations: \(report.violations)")
        #expect(report.violations.isEmpty)
        #expect(report.totalTensors == headers.count)
        #expect(report.matchedTensors == headers.count)
        #expect(report.engramTotalBytes > 0)
        #expect(report.backboneTotalBytes > 0)
        #expect(report.dflyTotalBytes > 0)
        #expect(report.visionTotalBytes > 0)
        let sum = report.engramTotalBytes + report.backboneTotalBytes + report.dflyTotalBytes + report.visionTotalBytes
        let expectedTotal = headers.reduce(Int64(0)) { $0 + $1.byteSize }
        #expect(sum == expectedTotal)
    }

    @Test("Safetensors header auditor fails on 1-based Engram mismatch, wrong SWA 64-head dimension, wrong shape, and byte size mismatch")
    func auditSafetensorsHeadersDetectsViolations() {
        let cfg = Self.makeLiveConfig()
        #expect(!HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([], config: cfg).passed)

        let wrongConfidence = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([
            Self.spec("model.dfly_layers.confidence_head.proj.weight", "BF16", [1, 3072]),
        ], config: cfg)
        #expect(!wrongConfidence.passed)

        let oneBasedEngram = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([
            Self.spec("model.layers.2.engram_layer.multi_head_embedding.embedding.weight", "BF16", [1024, 96]),
        ], config: cfg)
        #expect(!oneBasedEngram.passed)
        #expect(oneBasedEngram.violations.contains { $0.contains("1-based") })

        let wrongSWAHeads = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([
            Self.spec("model.layers.2.self_attn.q_b_proj.weight", "BF16", [8192, 1024]),
            Self.spec("model.layers.2.self_attn.learnable_sink_param", "F32", [32]),
        ], config: cfg)
        #expect(!wrongSWAHeads.passed)
        #expect(wrongSWAHeads.violations.count == 2)

        let badByteSize = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([
            HYV4FlashTensorHeaderSpec(name: "lm_head.weight", dtype: "BF16", shape: [120832, 3072], byteSize: 4096),
        ], config: cfg)
        #expect(!badByteSize.passed)
        #expect(badByteSize.violations.contains { $0.contains("byteSize mismatch") })

        let wrongMoEShape = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([
            Self.spec("model.layers.1.mlp.experts.gate_up_proj", "BF16", [256, 3072, 1536]),
            Self.spec("model.layers.2.self_attn.compressed_indexer.query_projection.weight", "BF16", [2048, 1024]),
        ], config: cfg)
        #expect(!wrongMoEShape.passed)
        #expect(wrongMoEShape.violations.count == 2)
    }

    @Test("DFly block scales, private head and packed corrections reject incorrect dimensions with consistent byte counts")
    func auditMixedDFlyHeaders() throws {
        var config = Self.makeLiveConfig()
        config.dflyConfig?.hasOwnLMHead = true
        let prefix = "model.dfly_layers."
        let correction = prefix + "logit_correction."
        let tensors = [
            Self.spec(prefix + "0.mlp.down_proj.weight_scale", "BF16", [24, 72]),
            Self.spec(prefix + "1.mlp.gate_proj.weight_scale", "BF16", [72, 24]),
            Self.spec(prefix + "4.mlp.up_proj.weight_scale", "BF16", [72, 24]),
            Self.spec(prefix + "lm_head.weight", "F8_E4M3", [120832, 3072]),
            Self.spec(prefix + "lm_head.weight_scale", "BF16", [944, 24]),
            Self.spec(correction + "down_proj.weight_packed", "I32", [128, 384]),
            Self.spec(correction + "gate_proj.weight_scale", "BF16", [3072, 48]),
            Self.spec(correction + "up_proj.weight_shape", "I64", [2]),
            Self.spec(correction + "out_proj.weight_packed", "I32", [120832, 16]),
        ]
        let result = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders(tensors, config: config)
        try #require(result.passed && result.matchedTensors == tensors.count)
        for tensor in tensors {
            var shape = tensor.shape
            shape[shape.count - 1] += 1
            let bad = Self.spec(tensor.name, tensor.dtype, shape)
            let audit = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([bad], config: config)
            #expect(!audit.passed && audit.matchedTensors == 0, "\(tensor.name)")
        }
    }

    @Test("HYV4FlashCheckpointQuant quantizes eligible Linear and SwitchLinear layers while preserving protected modules and finite logits", arguments: quantModes)
    func quantizeModelPreservesProtectedAndFiniteLogits(_ modeCase: QuantModeCase) {
        let cfg = Self.makeTinyModelConfig()
        let model = HYV4FlashModel(cfg)
        eval(model)

        let quantizedCount = HYV4FlashCheckpointQuant.quantizeModel(
            model,
            groupSize: modeCase.groupSize,
            bits: modeCase.bits,
            mode: modeCase.mode
        )
        #expect(quantizedCount > 0)

        var sawQuantizedLinear = false
        var sawQuantizedSwitch = false
        for (path, module) in model.leafModules().flattened() {
            if HYV4FlashConverterPolicyCore.isProtectedWeightKey(path) {
                #expect(!(module is any Quantized), "Protected module was quantized at \(path) under \(modeCase.label)")
            }
            if let ql = module as? QuantizedLinear {
                sawQuantizedLinear = true
                #expect(ql.mode == modeCase.mode)
                if modeCase.mode == .nvfp4 { #expect(ql.globalScale != nil) }
            }
            if let qsw = module as? QuantizedSwitchLinear {
                sawQuantizedSwitch = true
                #expect(qsw.mode == modeCase.mode)
                if modeCase.mode == .nvfp4 { #expect(qsw.globalScale != nil) }
            }
        }
        #expect(sawQuantizedLinear)
        #expect(sawQuantizedSwitch)

        let tokens = MLXArray([Int32(1), Int32(5), Int32(11), Int32(23)], [1, 4])
        let logits = model(tokens, cache: nil)
        eval(logits)
        #expect(logits.shape == [1, 4, cfg.vocabSize])
        #expect(isFinite(logits).all().item(Bool.self))
    }
}

private extension W45HYV4FlashConverterPolicyTests {
    static let criticalProtectedPaths: [String] = [
        "model.layers.0.hc_attn_layer.hc_pre.hc_base",
        "model.layers.0.hc_attn_layer.hc_pre.hc_fn",
        "model.layers.0.hc_attn_layer.hc_pre.hc_scale",
        "model.layers.0.hc_mlp_layer.hc_pre.hc_base",
        "model.layers.0.hc_mlp_layer.hc_pre.hc_fn",
        "model.layers.0.hc_mlp_layer.hc_pre.hc_scale",
        "model.hc_head.hc_head_base",
        "model.hc_head.hc_head_fn",
        "model.hc_head.hc_head_scale",
        "model.layers.0.self_attn.learnable_sink_param",
        "model.layers.2.self_attn.learnable_sink_param",
        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
        "model.layers.1.engram_layer.value_proj.weight",
        "model.layers.1.engram_layer.key_projs.0.weight",
        "model.layers.1.engram_layer.lookup_table",
        "vit.embeddings.patch_embedding.weight",
        "vit.layers.0.self_attn.q_proj.weight",
        "vit.perceive.proj.0.weight",
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.compressed_indexer.query_projection.weight",
        "model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.layers.1.mlp.router",
        "model.dfly_layers.confidence_head.proj.weight",
        "dfly.confidence_head.proj",
        "model.dfly_layers.mtp_fusion.eh_proj.weight",
        "model.dfly_layers.mtp_fusion.gate1",
    ]

    static let eligibleQuantPaths: [String] = [
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.0.self_attn.kv_b_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.linear_gate.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.routed_expert_down_proj.weight",
        "model.layers.1.mlp.routed_expert_up_proj.weight",
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.experts.down_proj",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.dfly_layers.0.self_attn.q_b_proj.weight",
        "model.dfly_layers.0.mlp.down_proj.weight",
        "model.dfly_layers.logit_correction.gate_proj.weight",
    ]

    static let int4GroupExpectations: [(String, HYV4FlashQuantGroup)] = [
        ("model.layers.1.self_attn.q_b_proj.weight", .linearFP8Block128),
        ("model.layers.1.self_attn.o_proj.weight_scale", .linearFP8Block128),
        ("model.layers.2.self_attn.linear_gate.weight", .linearFP8Block128),
        ("model.layers.0.self_attn.q_b_proj.weight", .preservedFP16OrFP32),
        ("model.layers.0.self_attn.o_proj.weight", .preservedFP16OrFP32),
        ("model.layers.42.self_attn.q_b_proj.weight", .preservedFP16OrFP32),
        ("model.layers.1.self_attn.q_a_proj.weight", .preservedFP16OrFP32),
        ("model.layers.1.self_attn.kv_b_proj.weight", .preservedFP16OrFP32),
        ("model.layers.1.mlp.experts.0.gate_proj.weight_packed", .moeInt4Group128),
        ("model.layers.1.mlp.experts.511.down_proj.weight", .moeInt4Group128),
        ("model.layers.1.mlp.experts.gate_up_proj_packed", .moeInt4Group128),
        ("model.layers.1.mlp.experts.down_proj_scale", .moeInt4Group128),
        ("model.layers.42.mlp.experts.0.down_proj.weight", .preservedFP16OrFP32),
        ("model.dfly_layers.0.mlp.gate_proj.weight", .draftFP8BlockDFly),
        ("model.dfly_layers.4.self_attn.o_proj.weight_scale", .draftFP8BlockDFly),
        ("model.dfly_layers.lm_head.weight", .draftFP8BlockDFly),
        ("model.dfly_layers.0.self_attn.kv_b_proj.weight", .preservedFP16OrFP32),
        ("model.dfly_layers.confidence_head.proj.weight", .preservedFP16OrFP32),
        ("model.dfly_layers.mtp_fusion.eh_proj.weight", .preservedFP16OrFP32),
        ("model.dfly_layers.logit_correction.gate_proj.weight_packed", .dflyLogitCorrectionInt4),
        ("dfly.logit_correction.gate_proj.weight", .dflyLogitCorrectionInt4),
        ("model.dfly_layers.logit_correction.out_proj.weight_scale", .dflyLogitCorrectionInt4),
        ("model.dfly_layers.logit_correction.embed_norm.weight", .preservedFP16OrFP32),
        ("model.layers.1.engram_layer.multi_head_embedding.embedding.weight", .engramStreamedTable),
        ("model.layers.1.engram_layer.value_proj.weight", .preservedFP16OrFP32),
        ("vit.layers.0.self_attn.q_proj.weight", .preservedFP16OrFP32),
        ("lm_head.weight", .preservedFP16OrFP32),
    ]
}

private extension W45HYV4FlashConverterPolicyTests {
    static func spec(_ name: String, _ dtype: String, _ shape: [Int]) -> HYV4FlashTensorHeaderSpec {
        let width: Int64 = switch dtype.uppercased() {
        case "F64", "I64", "U64": 8
        case "F32", "I32", "U32": 4
        case "F16", "BF16", "I16", "U16": 2
        default: 1
        }
        let elems = shape.reduce(Int64(1)) { $0 * Int64($1) }
        return HYV4FlashTensorHeaderSpec(name: name, dtype: dtype, shape: shape, byteSize: elems * width)
    }

    static func makeLiveConfig() -> HYV4FlashConfiguration {
        HYV4FlashConfiguration { cfg in
            cfg.compressedIndexer = HYV4FlashCompressedIndexerConfig()
            cfg.engram = HYV4FlashEngramConfig { engram in
                engram.vocabSizesPerHead = [
                    10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
                    10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259,
                ]
            }
            cfg.visionConfig = HYV4FlashVisionConfig()
            cfg.dflyConfig = HYV4FlashDFlyConfig()
        }
    }

    static func makeLiveSchemaHeaders() -> [HYV4FlashTensorHeaderSpec] {
        [
            spec("model.embed_tokens.weight", "BF16", [120832, 3072]),
            spec("lm_head.weight", "BF16", [120832, 3072]),
            spec("model.norm.weight", "BF16", [3072]),
            spec("model.hc_head.hc_head_base", "F32", [4]),
            spec("model.hc_head.hc_head_fn", "F32", [4, 12288]),
            spec("model.hc_head.hc_head_scale", "F32", [1]),
            spec("model.layers.0.self_attn.q_a_proj.weight", "BF16", [1024, 3072]),
            spec("model.layers.0.self_attn.q_b_proj.weight", "BF16", [8192, 1024]),
            spec("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", "BF16", [576, 3072]),
            spec("model.layers.0.self_attn.kv_b_proj.weight", "BF16", [14336, 512]),
            spec("model.layers.0.self_attn.o_proj.weight", "BF16", [3072, 8192]),
            spec("model.layers.0.self_attn.linear_gate.weight", "BF16", [8192, 3072]),
            spec("model.layers.0.self_attn.learnable_sink_param", "F32", [32]),
            spec("model.layers.0.self_attn.compressed_indexer.query_projection.weight", "BF16", [2048, 1024]),
            spec("model.layers.0.hc_attn_layer.hc_pre.hc_base", "F32", [8]),
            spec("model.layers.0.hc_attn_layer.hc_pre.hc_fn", "F32", [8, 12288]),
            spec("model.layers.0.hc_attn_layer.hc_pre.hc_scale", "F32", [2]),
            spec("model.layers.0.mlp.gate_proj.weight", "BF16", [13824, 3072]),
            spec("model.layers.1.engram_layer.multi_head_embedding.embedding.weight", "BF16", [164_994_380, 96]),
            spec("model.layers.1.engram_layer.value_proj.weight", "BF16", [3072, 1536]),
            spec("model.layers.1.engram_layer.key_projs.0.weight", "BF16", [3072, 1536]),
            spec("model.layers.1.mlp.experts.gate_up_proj", "BF16", [512, 3072, 1536]),
            spec("model.layers.1.mlp.experts.down_proj", "BF16", [512, 1536, 1536]),
            spec("model.layers.1.mlp.experts.gate_up_proj_packed", "I32", [512, 3072, 192]),
            spec("model.layers.1.mlp.experts.down_proj_scale", "BF16", [512, 1536, 12]),
            spec("model.layers.1.mlp.routed_expert_down_proj.weight", "BF16", [1536, 3072]),
            spec("model.layers.1.mlp.routed_expert_up_proj.weight", "BF16", [3072, 1536]),
            spec("model.layers.1.mlp.gate.weight", "BF16", [512, 3072]),
            spec("model.layers.1.mlp.gate.e_score_correction_bias", "F32", [512]),
            spec("model.layers.1.mlp.shared_experts.gate_proj.weight", "BF16", [1536, 3072]),
            spec("model.layers.2.self_attn.q_b_proj.weight", "F8_E4M3", [16384, 1024]),
            spec("model.layers.2.self_attn.q_b_proj.weight_scale", "BF16", [128, 8]),
            spec("model.layers.2.self_attn.kv_b_proj.weight", "BF16", [28672, 512]),
            spec("model.layers.2.self_attn.o_proj.weight", "BF16", [3072, 16384]),
            spec("model.layers.2.self_attn.linear_gate.weight", "BF16", [16384, 3072]),
            spec("model.layers.2.self_attn.learnable_sink_param", "F32", [64]),
            spec("model.dfly_layers.0.self_attn.q_b_proj.weight", "F8_E4M3", [8192, 1024]),
            spec("model.dfly_layers.0.mlp.gate_proj.weight", "BF16", [9216, 3072]),
            spec("model.dfly_layers.confidence_head.proj.weight", "BF16", [1, 3200]),
            spec("model.dfly_layers.final_norm.weight", "BF16", [3072]),
            spec("vit.embeddings.patch_embedding.weight", "BF16", [1152, 3, 16, 16]),
            spec("vit.layers.0.self_attn.q_proj.weight", "BF16", [1152, 1152]),
        ]
    }

    static func makeTinyModelConfig() -> HYV4FlashConfiguration {
        HYV4FlashConfiguration { cfg in
            cfg.hiddenSize = 64
            cfg.numHiddenLayers = 3
            cfg.vocabSize = 128
            cfg.numAttentionHeads = 2
            cfg.swaNumAttentionHeads = 4
            cfg.qLoraRank = 64
            cfg.kvLoraRank = 64
            cfg.qkNopeHeadDim = 16
            cfg.qkRopeHeadDim = 16
            cfg.vHeadDim = 32
            cfg.slidingWindow = 16
            cfg.mropeSection = [4, 2, 2]
            cfg.swaPattern = [0, 0, 1]
            cfg.hcMult = 4
            cfg.firstKDenseReplace = 1
            cfg.intermediateSize = 128
            cfg.moeIntermediateSize = 64
            cfg.moeLatentSize = 64
            cfg.nRoutedExperts = 4
            cfg.nSharedExperts = 1
            cfg.numExpertsPerTok = 2
            cfg.compressedIndexer = HYV4FlashCompressedIndexerConfig { idx in
                idx.numHeads = 2
                idx.headDim = 32
                idx.compressRatio = 2
                idx.groupTopK = 4
                idx.candidateTopK = 8
                idx.ropeHeadDim = 16
            }
            cfg.engram = HYV4FlashEngramConfig { eng in
                eng.rawLayerIDs = [2]
                eng.maxNgramSize = 3
                eng.nHeadPerNgram = 2
                eng.nEmbedPerNgram = 32
                eng.hcMult = 4
                eng.vocabSizesPerHead = [64, 64, 64, 64]
            }
            cfg.visionConfig = HYV4FlashVisionConfig { vis in
                vis.hiddenSize = 64
                vis.intermediateSize = 128
                vis.numHiddenLayers = 1
                vis.numAttentionHeads = 4
                vis.patchSize = 16
                vis.spatialMergeSize = 2
                vis.minResolution = 32
                vis.maxResolution = 64
            }
            cfg.dflyConfig = HYV4FlashDFlyConfig { df in
                df.blockSize = 4
                df.numLayers = 1
                df.targetKVLayers = [0]
                df.intermediateSize = 128
                df.logitCorrectionRank = 16
                df.logitCorrectionNumSlots = 3
            }
        }
    }
}

extension W45HYV4FlashConverterPolicyTests {
    @Test("Vision header checks cover all 441 Tencent tensors and reject independently resized tensors")
    func auditVisionCheckpointShapes() throws {
        let config = Self.makeLiveConfig()
        var tensors = [
            Self.spec("vit.embeddings.patch_embedding.weight", "BF16", [1152, 3, 16, 16]),
            Self.spec("vit.embeddings.patch_embedding.bias", "BF16", [1152]),
            Self.spec("vit.embeddings.position_embedding.weight", "BF16", [16385, 1152]),
            Self.spec("vit.perceive.norm.weight", "BF16", [1152]),
            Self.spec("vit.perceive.proj.0.weight", "BF16", [4608, 1152, 2, 2]),
            Self.spec("vit.perceive.proj.0.bias", "BF16", [4608]),
            Self.spec("vit.perceive.proj.2.weight", "BF16", [3072, 4608, 1, 1]),
            Self.spec("vit.perceive.proj.2.bias", "BF16", [3072]),
            Self.spec("vit.perceive.image_newline", "BF16", [3072])
        ]
        for layer in 0 ..< 27 {
            for (name, shape) in Self.visionBlocks {
                let key = "vit.layers.\(layer).\(name)"
                tensors.append(Self.spec(key + ".weight", "BF16", shape))
                tensors.append(Self.spec(key + ".bias", "BF16", [shape[0]]))
            }
        }
        let audit = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders(tensors, config: config)
        try #require(audit.passed && audit.totalTensors == 441 && audit.matchedTensors == 441)
        #expect(audit.visionTotalBytes == 933_258_720)
        for tensor in tensors {
            var wrong = tensor.shape
            wrong[0] += 1
            let bad = Self.spec(tensor.name, "BF16", wrong)
            let result = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([bad], config: config)
            #expect(!result.passed && result.matchedTensors == 0, "\(bad.name)")
        }
    }

    private static let visionBlocks = [
        ("input_layernorm", [1152]), ("post_attention_layernorm", [1152]),
        ("self_attn.q_proj", [1152, 1152]), ("self_attn.k_proj", [1152, 1152]),
        ("self_attn.v_proj", [1152, 1152]), ("self_attn.o_proj", [1152, 1152]),
        ("mlp.dense_h_to_4h", [4304, 1152]), ("mlp.dense_4h_to_h", [1152, 4304])
    ]

    @Test("Vision audit accepts mapped shapes, rejects unknown keys, invalid block indices and overflowing totals")
    func auditMappedVisionHeaders() {
        let config = Self.makeLiveConfig()
        let mapped = [
            Self.spec("vit.patch_embedding.weight", "BF16", [1152, 16, 16, 3]),
            Self.spec("vit.position_embedding.weight", "BF16", [16385, 1152]),
            Self.spec("vit.blocks.26.mlp.dense_h_to_4h.weight", "BF16", [4304, 1152]),
            Self.spec("vit.perceive.proj_0.weight", "BF16", [4608, 4608]),
            Self.spec("vit.perceive.proj_1.weight", "BF16", [3072, 4608])
        ]
        let valid = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders(mapped, config: config)
        #expect(valid.passed && valid.matchedTensors == mapped.count)
        for bad in ["vit.perceive.norm.bias", "vit.layers.27.input_layernorm.weight", "vit.blocks.-1.self_attn.k_proj.bias"] {
            let item = Self.spec(bad, "BF16", [1152])
            #expect(!HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([item], config: config).passed)
        }
        let huge = Self.spec("vit.patch_embedding.bias", "U8", [Int.max])
        let overflow = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([huge] + mapped, config: config)
        #expect(!overflow.passed && overflow.violations.contains { $0.contains("byte count overflow") })
    }
}

extension W45HYV4FlashConverterPolicyTests {
    @Test("Engram, compressed index and output norms reject wrong dimensions even for consistent byte sizes")
    func auditBackboneCheckpointShapes() throws {
        let config = Self.makeLiveConfig()
        let index = "model.layers.0.self_attn.compressed_indexer."
        let table = "model.layers.1.engram_layer."
        let tensors = [
            Self.spec(table + "multi_head_embedding.embedding.weight", "BF16", [164_994_380, 96]),
            Self.spec(table + "multi_head_embedding.weight", "BF16", [164_994_380, 96]),
            Self.spec(table + "lookup_per_head_norms.15.weight", "BF16", [96]),
            Self.spec(table + "lookup_table", "I32", [120818]),
            Self.spec(table + "norm_query.0.weight", "BF16", [3072]),
            Self.spec(table + "norm_key.1.weight", "BF16", [3072]),
            Self.spec(table + "key_projs.2.bias", "BF16", [3072]),
            Self.spec(table + "value_proj.bias", "BF16", [3072]),
            Self.spec(table + "unified_pre_gamma", "BF16", [3072]),
            Self.spec(table + "unified_per_hc_scales.3", "BF16", [3072]),
            Self.spec(table + "unified_per_hc_scales", "BF16", [4, 3072]),
            Self.spec(index + "intra_group_ape", "BF16", [4, 128]),
            Self.spec(index + "token_key_projection.weight", "BF16", [128, 3072]),
            Self.spec(index + "token_key_norm.weight", "BF16", [128]),
            Self.spec(index + "key_value_projection.weight", "BF16", [128, 128]),
            Self.spec(index + "key_gate_projection.weight", "BF16", [128, 128]),
            Self.spec(index + "head_weight_projection.weight", "BF16", [16, 3072]),
            Self.spec(index + "key_norm.weight", "BF16", [128]),
            Self.spec("model.layers.1.mlp.combine_output_norm.weight", "BF16", [3072]),
            Self.spec("model.layers.0.mlp.post_fc2_norm.weight", "BF16", [3072]),
        ]
        let valid = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders(tensors, config: config)
        try #require(valid.passed && valid.matchedTensors == tensors.count)
        for t in tensors {
            for axis in t.shape.indices {
                var shape = t.shape
                shape[axis] += 1
                let bad = Self.spec(t.name, t.dtype, shape)
                let result = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([bad], config: config)
                #expect(!result.passed && result.matchedTensors == 0, "\(t.name) axis \(axis)")
            }
        }
    }

    @Test("Engram rows are layer-specific and every head index is bounded")
    func auditEngramHeadRanges() throws {
        var config = Self.makeLiveConfig()
        config.engram?.rawLayerIDs = [2, 12]
        config.engram?.vocabSizesPerHead = [Int](repeating: 3, count: 16) + [Int](repeating: 5, count: 16)
        let table = "model.layers.11.engram_layer."
        let name = table + "multi_head_embedding.embedding.weight"
        let valid = HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([Self.spec(name, "BF16", [80, 96])], config: config)
        try #require(valid.passed && valid.matchedTensors == 1)
        let wrong = [
            Self.spec(name, "BF16", [48, 96]),
            Self.spec(table + "lookup_per_head_norms.16.weight", "BF16", [96]),
            Self.spec(table + "key_projs.-1.bias", "BF16", [3072]),
            Self.spec(table + "norm_query.4.weight", "BF16", [3072]),
            Self.spec(table + "unified_per_hc_scales.4", "BF16", [3072]),
        ]
        for header in wrong {
            #expect(!HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([header], config: config).passed)
        }
        config.engram?.vocabSizesPerHead = [7, 11]
        let compact = Self.spec(name, "BF16", [144, 96])
        #expect(HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([compact], config: config).passed)
        config.compressedIndexer?.numHeads = .max
        let query = Self.spec("model.layers.0.self_attn.compressed_indexer.query_projection.weight", "BF16", [2048, 1024])
        #expect(!HYV4FlashConverterPolicyCore.auditSafetensorsHeaders([query], config: config).passed)
    }
}
