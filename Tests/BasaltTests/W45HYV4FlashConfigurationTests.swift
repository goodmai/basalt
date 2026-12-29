import BasaltCore
import Foundation
import Testing

enum HYV4FlashTestFixtures {
    static let liveVLMJSON = """
    {
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "model_type": "hy_v4_flash",
      "spatial_merge_size": 2,
      "image_start_token_id": 120118,
      "image_end_token_id": 120119,
      "image_token_id": 120120,
      "image_newline_token_id": 120121,
      "video_start_token_id": 120122,
      "video_end_token_id": 120123,
      "video_token_id": 120124,
      "text_config": {
        "model_type": "hy_v4_flash",
        "hidden_size": 3072,
        "num_hidden_layers": 42,
        "vocab_size": 120832,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-05,
        "tie_word_embeddings": false,
        "enable_lm_head_fp32": true,
        "sandwich_norm": true,
        "head_dim": 64,
        "num_attention_heads": 32,
        "swa_num_attention_heads": 64,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "sliding_window": 512,
        "gated_mla": true,
        "learnable_sink": true,
        "qk_norm": true,
        "enable_ihc": true,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-06,
        "first_k_dense_replace": 1,
        "intermediate_size": 13824,
        "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536,
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": true,
        "swiglu_limit": 10.0,
        "use_compressed_indexer": true,
        "compressed_indexer_num_attention_heads": 16,
        "compressed_indexer_head_dim": 128,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_key_pooling": "gated",
        "compressed_indexer_group_topk": 512,
        "compressed_indexer_candidate_topk": 2048,
        "engram_layer_ids": [2, 12, 22, 32],
        "engram_max_ngram_size": 3,
        "engram_n_head_per_ngram": 8,
        "engram_n_embed_per_ngram": 768,
        "engram_seed": 0,
        "engram_embed_random_seed": 1234,
        "engram_pad_id": 120002,
        "engram_layer_head_vocab_sizes": {
          "22": [
            [10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747],
            [10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903]
          ],
          "2": [
            [10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147],
            [10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259]
          ],
          "32": [
            [10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057],
            [10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201]
          ],
          "12": [
            [10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453],
            [10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571]
          ]
        },
        "rope_parameters": {
          "sliding_attention": {
            "mrope_interleaved": true,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000
          },
          "deepseek_sparse_attention": {
            "mrope_interleaved": true,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000000
          }
        },
        "swa_pattern": [
          0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1,
          0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0
        ]
      },
      "vision_config": {
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "rope_2d_theta": 10000.0,
        "rms_norm_eps": 1e-05,
        "min_image_size": 512,
        "max_image_size": 2048
      },
      "dfly_block_size": 8,
      "dfly_num_hidden_layers": 5,
      "dfly_target_kv_layers": [25, 29, 33, 37, 41],
      "dfly_intermediate_size": 9216,
      "dfly_enable_ihc": false,
      "dfly_attn_causal": true,
      "dfly_logit_correction_rank": 128,
      "dfly_logit_correction_num_slots": 7,
      "dfly_has_own_lm_head": false,
    }
    """

    static let flatCausalJSON = """
    {
      "model_type": "hy_v4_flash",
      "hidden_size": 128,
      "num_hidden_layers": 4,
      "vocab_size": 1024,
      "max_position_embeddings": 4096,
      "rms_norm_eps": 1e-5,
      "num_attention_heads": 4,
      "swa_num_attention_heads": 8,
      "q_lora_rank": 32,
      "kv_lora_rank": 16,
      "qk_nope_head_dim": 12,
      "qk_rope_head_dim": 8,
      "v_head_dim": 16,
      "sliding_window": 64,
      "rope_theta": 1000000,
      "swa_rope_theta": 10000,
      "mrope_section": [2, 1, 1],
      "layer_types": [
        "deepseek_sparse_attention",
        "sliding_attention",
        "sliding_attention",
        "deepseek_sparse_attention"
      ],
      "first_k_dense_replace": 1,
      "intermediate_size": 256,
      "moe_intermediate_size": 64,
      "moe_latent_size": 64,
      "n_routed_experts": 8,
      "n_shared_experts": 1,
      "num_experts_per_tok": 2,
      "routed_scaling_factor": 2.5,
      "swiglu_limit": 10.0,
      "use_compressed_indexer": false,
      "engram_layer_ids": [2, 4],
      "engram_max_ngram_size": 3,
      "engram_n_head_per_ngram": 2,
      "engram_n_embed_per_ngram": 16,
      "dfly_block_size": 4,
      "dfly_target_kv_layers": [0, 3]
    }
    """
}

@Suite("W45HYV4FlashConfigurationTests")
struct W45HYV4FlashConfigurationTests {
    @Test("Default configuration matches live tencent/Hy4.1-flash parameters and passes validation")
    func defaultConfigurationValidates() throws {
        let cfg = try HYV4FlashConfiguration().validated()
        #expect(cfg.modelType == "hy_v4_flash")
        #expect(cfg.hiddenSize == 3072)
        #expect(cfg.numHiddenLayers == 42)
        #expect(cfg.vocabSize == 120832)
        #expect(cfg.maxPositionEmbeddings == 1_048_576)
        #expect(abs(cfg.rmsNormEps - 1e-5) < 1e-8)
        #expect(!cfg.tieWordEmbeddings)
        #expect(cfg.enableLMHeadFP32)
        #expect(cfg.sandwichNorm)
        #expect(cfg.numAttentionHeads == 32)
        #expect(cfg.swaNumAttentionHeads == 64)
        #expect(cfg.qLoraRank == 1024)
        #expect(cfg.kvLoraRank == 512)
        #expect(cfg.qkNopeHeadDim == 192)
        #expect(cfg.qkRopeHeadDim == 64)
        #expect(cfg.vHeadDim == 256)
        #expect(cfg.slidingWindow == 512)
        #expect(cfg.ropeTheta == 10_000_000)
        #expect(cfg.swaRopeTheta == 10_000)
        #expect(cfg.mropeSection == [12, 10, 10])
        #expect(cfg.gatedMLA && cfg.learnableSink && cfg.qkNorm && cfg.enableIHC && cfg.normTopkProb)
        #expect(cfg.hcMult == 4 && cfg.hcMagnitude == 2.0 && abs(cfg.hcEps - 1e-6) < 1e-9)
        #expect(cfg.firstKDenseReplace == 1 && cfg.intermediateSize == 13824)
        #expect(cfg.moeIntermediateSize == 1536 && cfg.moeLatentSize == 1536)
        #expect(cfg.nRoutedExperts == 512 && cfg.nSharedExperts == 1 && cfg.numExpertsPerTok == 16)
        #expect(abs(cfg.routedScalingFactor - 3.998) < 1e-5 && cfg.swigluLimit == 10.0)
        #expect(cfg.compressedIndexer == nil && cfg.engram == nil && cfg.visionConfig == nil && cfg.dflyConfig == nil)
    }

    @Test("Decodes live nested VLM JSON with text_config, vision_config, top-level dfly_* and JSON5 trailing commas")
    func decodesLiveVLMJSONAndRoundTrips() throws {
        let cfg = try HYV4FlashConfiguration.decodeFlexible(from: Data(HYV4FlashTestFixtures.liveVLMJSON.utf8))
        #expect(cfg.ropeTheta == 10_000_000)
        #expect(cfg.swaRopeTheta == 10_000)
        #expect(cfg.mropeSection == [12, 10, 10])
        #expect(cfg.moeLatentSize == 1536)

        let indexer = try #require(cfg.compressedIndexer)
        #expect(indexer.numHeads == 16 && indexer.headDim == 128 && indexer.compressRatio == 4)
        #expect(indexer.keyPooling == "gated" && indexer.groupTopK == 512 && indexer.candidateTopK == 2048)
        #expect(indexer.ropeHeadDim == 64 && indexer.intraGroupAPE)

        let engram = try #require(cfg.engram)
        #expect(engram.rawLayerIDs == [2, 12, 22, 32])
        #expect(engram.zeroBasedLayerIDs == Set([1, 11, 21, 31]))
        #expect(engram.vocabSizesPerHead.first == 10312007)
        #expect(engram.vocabSizesPerHead.last == 10313201)
        #expect(engram.vocabSizesPerHead.count == 64)

        let vision = try #require(cfg.visionConfig)
        #expect(vision.hiddenSize == 1152 && vision.intermediateSize == 4304 && vision.numHiddenLayers == 27)
        #expect(vision.numAttentionHeads == 16 && vision.patchSize == 16 && vision.spatialMergeSize == 2)
        #expect(vision.ropeTheta == 10_000 && abs(vision.layerNormEps - 1e-5) < 1e-8)
        #expect(vision.minResolution == 512 && vision.maxResolution == 2048)
        #expect(vision.imageStartTokenId == 120118 && vision.imageEndTokenId == 120119 && vision.imageTokenId == 120120)
        #expect(vision.imageNewlineTokenId == 120121 && vision.videoStartTokenId == 120122 && vision.videoEndTokenId == 120123 && vision.videoTokenId == 120124)

        let dfly = try #require(cfg.dflyConfig)
        #expect(dfly.blockSize == 8 && dfly.numLayers == 5 && dfly.targetKVLayers == [25, 29, 33, 37, 41])
        #expect(dfly.intermediateSize == 9216 && !dfly.enableIHC && dfly.attnCausal)
        #expect(dfly.logitCorrectionRank == 128 && dfly.logitCorrectionNumSlots == 7 && !dfly.hasOwnLMHead)

        let encoded = try JSONEncoder().encode(cfg)
        let roundTripped = try HYV4FlashConfiguration.decodeFlexible(from: encoded)
        #expect(roundTripped == cfg)
    }

    @Test("Decodes flat causal-LM JSON using layer_types fallback and isolates flat dfly_* defaults from text dims")
    func decodesFlatCausalLMJSON() throws {
        let cfg = try HYV4FlashConfiguration.decodeFlexible(from: Data(HYV4FlashTestFixtures.flatCausalJSON.utf8))
        #expect(cfg.numHiddenLayers == 4)
        #expect(cfg.swaPattern == [0, 1, 1, 0])
        #expect(cfg.dsaLayerIndices == [0, 3])
        #expect(cfg.swaLayerIndices == [1, 2])
        #expect(cfg.compressedIndexer == nil)
        #expect(cfg.visionConfig == nil)

        let engram = try #require(cfg.engram)
        #expect(engram.rawLayerIDs == [2, 4])
        #expect(engram.zeroBasedLayerIDs == Set([1, 3]))
        #expect(cfg.hasEngram(atLayer: 1) && cfg.hasEngram(atLayer: 3))
        #expect(!cfg.hasEngram(atLayer: 0) && !cfg.hasEngram(atLayer: 2))

        let dfly = try #require(cfg.dflyConfig)
        #expect(dfly.blockSize == 4 && dfly.numLayers == 5 && dfly.intermediateSize == 9216 && dfly.targetKVLayers == [0, 3])
    }

    @Test("Normalizes 1-based engram layer IDs [2, 12, 22, 32] to 0-based {1, 11, 21, 31} and respects 0-based mode")
    func normalizesEngramLayerIDs() throws {
        let oneBased = HYV4FlashEngramConfig()
        #expect(oneBased.rawLayerIDs == [2, 12, 22, 32])
        #expect(oneBased.oneBasedLayerIDs)
        #expect(oneBased.zeroBasedLayerIDs == Set([1, 11, 21, 31]))

        let cfg = try HYV4FlashConfiguration { $0.engram = oneBased }.validated()
        for layer in 0 ..< cfg.numHiddenLayers {
            #expect(cfg.hasEngram(atLayer: layer) == [1, 11, 21, 31].contains(layer))
        }
        #expect(!cfg.hasEngram(atLayer: -1) && !cfg.hasEngram(atLayer: 42))

        let zeroBased = HYV4FlashEngramConfig {
            $0.rawLayerIDs = [1, 11, 21, 31]
            $0.oneBasedLayerIDs = false
        }
        #expect(zeroBased.zeroBasedLayerIDs == Set([1, 11, 21, 31]))
        let zeroCfg = try HYV4FlashConfiguration { $0.engram = zeroBased }.validated()
        #expect(zeroCfg.hasEngram(atLayer: 1) && !zeroCfg.hasEngram(atLayer: 2))
    }

    @Test("Routes asymmetric 32-head DSA vs 64-head SWA, dual RoPE theta, and MoE layer schedule")
    func routesAsymmetricHeadsRopeThetaAndMoE() throws {
        let cfg = try HYV4FlashConfiguration().validated()
        let expectedDSA = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]
        #expect(cfg.dsaLayerIndices == expectedDSA)
        #expect(cfg.swaLayerIndices.count == 30)
        #expect(cfg.dsaLayerIndices.count + cfg.swaLayerIndices.count == 42)

        for layer in expectedDSA {
            #expect(cfg.attentionTier(forLayer: layer) == .deepseekSparseAttention)
            #expect(cfg.headsForLayer(layer) == 32)
            #expect(cfg.ropeThetaForLayer(layer) == 10_000_000)
        }
        for layer in cfg.swaLayerIndices {
            #expect(cfg.attentionTier(forLayer: layer) == .slidingWindowAttention)
            #expect(cfg.headsForLayer(layer) == 64)
            #expect(cfg.ropeThetaForLayer(layer) == 10_000)
        }
        #expect(!cfg.isMoELayer(0) && cfg.isMoELayer(1) && cfg.isMoELayer(41))
        #expect(!cfg.isMoELayer(-1) && !cfg.isMoELayer(42))
    }
}

extension W45HYV4FlashConfigurationTests {
    @Test("Rejects invalid swaPattern lengths, non-binary entries, and unsupported layer_types")
    func rejectsInvalidSWAPattern() {
        let wrongLen = HYV4FlashConfiguration { $0.swaPattern = [0, 1] }
        #expect(throws: BasaltError.self) { _ = try wrongLen.validated() }

        let badValue = HYV4FlashConfiguration {
            $0.numHiddenLayers = 4
            $0.swaPattern = [0, 2, 1, 0]
        }
        #expect(throws: BasaltError.self) { _ = try badValue.validated() }

        let badLayerTypeJSON = """
        {"model_type":"hy_v4_flash","num_hidden_layers":2,"layer_types":["deepseek_sparse_attention","unknown_attn"]}
        """
        #expect(throws: BasaltError.self) {
            _ = try HYV4FlashConfiguration.decodeFlexible(from: Data(badLayerTypeJSON.utf8))
        }
    }

    @Test("Rejects non-positive or non-finite swigluLimit values", arguments: [Float(0.0), Float(-1.5), Float.nan, Float.infinity])
    func rejectsInvalidSwigluLimit(limit: Float) {
        let bad = HYV4FlashConfiguration { $0.swigluLimit = limit }
        #expect(throws: BasaltError.self) { _ = try bad.validated() }
    }

    @Test("Rejects out-of-range engram layer IDs in both 1-based and 0-based modes")
    func rejectsOutOfRangeEngramLayerIDs() {
        let cases: [([Int], Bool)] = [
            ([0, 12], true),
            ([2, 43], true),
            ([-1, 11], false),
            ([1, 42], false),
        ]
        for (ids, oneBased) in cases {
            let bad = HYV4FlashConfiguration {
                $0.engram = HYV4FlashEngramConfig {
                    $0.rawLayerIDs = ids
                    $0.oneBasedLayerIDs = oneBased
                }
            }
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }
    }

    @Test("Rejects invalid hcMult < 1 and invalid sub-config dimensions", arguments: [0, -1, -4])
    func rejectsInvalidHCMultAndSubconfigs(hcMult: Int) {
        let badHC = HYV4FlashConfiguration { $0.hcMult = hcMult }
        #expect(throws: BasaltError.self) { _ = try badHC.validated() }

        let badDFly = HYV4FlashConfiguration {
            $0.dflyConfig = HYV4FlashDFlyConfig { $0.targetKVLayers = [42] }
        }
        #expect(throws: BasaltError.self) { _ = try badDFly.validated() }

        let badIndexer = HYV4FlashConfiguration {
            $0.compressedIndexer = HYV4FlashCompressedIndexerConfig { $0.compressRatio = 0 }
        }
        #expect(throws: BasaltError.self) { _ = try badIndexer.validated() }

        let badVision = HYV4FlashConfiguration {
            $0.visionConfig = HYV4FlashVisionConfig {
                $0.minResolution = 2048
                $0.maxResolution = 512
            }
        }
        #expect(throws: BasaltError.self) { _ = try badVision.validated() }
    }

    @Test("HYV4FlashGeometryCore prices expanded DSA, per-token index and capped SWA, and 0 GPU RAM MMap Engram")
    func computesKVGeometryAndLayerTierSummary() throws {
        let cfg = try HYV4FlashConfiguration {
            $0.compressedIndexer = HYV4FlashCompressedIndexerConfig()
            $0.engram = HYV4FlashEngramConfig { $0.vocabSizesPerHead = [10_312_000, 10_312_000] }
        }.validated()

        let summary = HYV4FlashGeometryCore.layerTierSummary(for: cfg)
        #expect(summary.totalLayers == 42)
        #expect(summary.dsaLayerCount == 12 && summary.swaLayerCount == 30)
        #expect(summary.denseMLPLayerCount == 1 && summary.moeLayerCount == 41)
        #expect(summary.engramLayerCount == 4)
        #expect(summary.dsaHeadCount == 32 && summary.swaHeadCount == 64)
        #expect(HYV4FlashGeometryCore.mlaLatentElementsPerToken(for: cfg) == 576)

        let shortFP = HYV4FlashGeometryCore.kvCacheFootprint(for: cfg, contextTokens: 256, bytesPerElement: 2, mmapEngram: true)
        #expect(shortFP.dsaKVBytes == Int64(12) * 256 * 32 * 512 * 2)
        #expect(shortFP.indexerKeyBytes == Int64(12) * 256 * (128 * 2 + 12))
        #expect(shortFP.swaKVBytes == Int64(30) * 256 * 64 * 512 * 2)
        #expect(shortFP.engramGPURAMBytes == 0)
        #expect(shortFP.totalGPURAMBytes == shortFP.dsaKVBytes + shortFP.indexerKeyBytes + shortFP.swaKVBytes)

        let oneMFP = HYV4FlashGeometryCore.kvCacheFootprint(for: cfg, contextTokens: 1_048_576, bytesPerElement: 2, mmapEngram: true)
        #expect(oneMFP.dsaKVBytes == Int64(12) * 1_048_576 * 32 * 512 * 2)
        #expect(oneMFP.swaKVBytes == Int64(30) * 512 * 64 * 512 * 2)
        #expect(oneMFP.indexerKeyBytes == Int64(12) * 1_048_576 * (128 * 2 + 12))
        #expect(oneMFP.engramGPURAMBytes == 0)

        let residentEngram = HYV4FlashGeometryCore.kvCacheFootprint(for: cfg, contextTokens: 512, bytesPerElement: 2, mmapEngram: false)
        #expect(residentEngram.engramGPURAMBytes == Int64(20_624_000) * 4 * 8 * 96 * 2)
        #expect(residentEngram.totalGPURAMBytes - residentEngram.engramGPURAMBytes == HYV4FlashGeometryCore.kvCacheFootprint(for: cfg, contextTokens: 512, bytesPerElement: 2, mmapEngram: true).totalGPURAMBytes)

        let geometry = HYV4FlashGeometryCore.kvCacheGeometry(for: cfg)
        #expect(geometry.window == 512)
        #expect(geometry.fixedStateBytes == 0)
        #expect(geometry.elementsPerToken == Double(12 * (32 * 512 + 128 + 6)))
        #expect(geometry.keyElementsPerToken == Double(12 * 32 * 256))
        #expect(geometry.windowedElementsPerToken == Double(30 * 64 * 512))
        #expect(geometry.bytes(tokens: TokenCount(1_048_576)).rawValue == oneMFP.totalGPURAMBytes)
        #expect(geometry.bytes(tokens: TokenCount(32_768), kvPrecision: .q4).rawValue == 13_996_916_736)
        #expect(HYV4FlashGeometryCore.kvCacheFootprint(for: cfg, contextTokens: .max).totalGPURAMBytes == .max)
    }
}
