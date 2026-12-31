import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W56Marlin9BTests", .serialized)
struct W56Marlin9BTests {
    @Test("SimeronAI/Marlin-9B checkpoint metadata and full JSON config decode cleanly with untied lm_head and mtp_num_hidden_layers=1")
    func marlin9BConfigDecodeAndMetadata() throws {
        #expect(Marlin9BCheckpointSpec.repoID == "SimeronAI/Marlin-9B")
        #expect(Marlin9BCheckpointSpec.upstreamRevision == "b745e56cf44f96511c66f46f1d374840a2a1f3e8")
        #expect(Marlin9BCheckpointSpec.license == "Apache-2.0")
        #expect(Marlin9BCheckpointSpec.hiddenSize == 4096)
        #expect(Marlin9BCheckpointSpec.numHiddenLayers == 32)
        #expect(Marlin9BCheckpointSpec.linearAttentionLayers == 24)
        #expect(Marlin9BCheckpointSpec.fullAttentionLayers == 8)
        #expect(Marlin9BCheckpointSpec.intermediateSize == 12_288)
        #expect(Marlin9BCheckpointSpec.headDim == 256)
        #expect(Marlin9BCheckpointSpec.numAttentionHeads == 16)
        #expect(Marlin9BCheckpointSpec.numKeyValueHeads == 4)
        #expect(Marlin9BCheckpointSpec.vocabSize == 248_320)
        #expect(Marlin9BCheckpointSpec.maxPositionEmbeddings == 262_144)
        #expect(Marlin9BCheckpointSpec.mtpNumHiddenLayers == 1)
        #expect(!Marlin9BCheckpointSpec.tieWordEmbeddings)
        #expect(Marlin9BCheckpointSpec.layerTypes.filter { $0 == "linear_attention" }.count == 24)
        #expect(Marlin9BCheckpointSpec.layerTypes.filter { $0 == "full_attention" }.count == 8)
        #expect(MarlinModelPreset.marlin9B.usesUntiedLMHead)
        #expect(!MarlinModelPreset.marlin9B.effectiveTieWordEmbeddings)
        #expect(!MarlinModelPreset.marlin4B.usesUntiedLMHead)
        #expect(MarlinModelPreset.marlin9B.pinnedUpstreamRevision == Marlin9BCheckpointSpec.upstreamRevision)

        let (_, audit) = try Marlin9BProjectionBridge.decodeAndVerifyConfig(
            from: Data(Marlin9BCheckpointSpec.canonicalConfigJSON.utf8)
        )
        #expect(audit.matchesMarlin9BGeometry)
        #expect(!audit.tieWordEmbeddings)
        #expect(audit.mtpNumHiddenLayers == 1)

        let tiedJSON = Marlin9BCheckpointSpec.canonicalConfigJSON.replacingOccurrences(
            of: "\"tie_word_embeddings\":false",
            with: "\"tie_word_embeddings\":true"
        )
        #expect(tiedJSON != Marlin9BCheckpointSpec.canonicalConfigJSON)
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.decodeAndVerifyConfig(from: Data(tiedJSON.utf8))
        }
    }

    @Test("Qwen35TextModel with Marlin-9B untied embeddings and mtp_num_hidden_layers=1 preserves lm_head.weight while stripping mtp.* keys")
    func marlin9BSanitizePreservesUntiedLMHeadAndStripsMTP() throws {
        let tinyUntiedJSON = """
        {
          "architectures": ["Qwen3_5ForCausalLM"],
          "model_type": "qwen3_5_text",
          "hidden_size": 64,
          "num_hidden_layers": 4,
          "intermediate_size": 128,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 16,
          "linear_num_value_heads": 4,
          "linear_num_key_heads": 2,
          "linear_key_head_dim": 16,
          "linear_value_head_dim": 16,
          "linear_conv_kernel_dim": 4,
          "full_attention_interval": 4,
          "rms_norm_eps": 1e-6,
          "vocab_size": 256,
          "max_position_embeddings": 4096,
          "mtp_num_hidden_layers": 1,
          "tie_word_embeddings": false,
          "eos_token_id": 248044
        }
        """
        let (cfg, audit) = try Marlin9BProjectionBridge.decodeAndVerifyConfig(from: Data(tinyUntiedJSON.utf8))
        #expect(!audit.tieWordEmbeddings)
        #expect(audit.mtpNumHiddenLayers == 1)

        let model = Qwen35TextModel(cfg)
        var raw = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let markerHead = MLXArray.full([256, 64], values: MLXArray(Float(0.25)), dtype: .float32)
        raw["lm_head.weight"] = markerHead
        raw["mtp.fc.weight"] = MLXArray.zeros([64, 128], dtype: .float32)
        raw["mtp.layers.0.self_attn.q_proj.weight"] = MLXArray.zeros([128, 64], dtype: .float32)

        let (sanitized, report) = try Marlin9BProjectionBridge.sanitizeAndVerifyUntied(model: model, rawWeights: raw)
        #expect(report.preservedLMHeadWeight)
        #expect(report.strippedMTPKeyCount == 2)
        #expect(report.remainingMTPKeyCount == 0)
        #expect(report.lmHeadShape == [256, 64])
        #expect(report.embedTokensShape == [256, 64])
        let preserved = try #require(sanitized["lm_head.weight"])
        let maxErr = MLX.abs(preserved.asType(.float32) - markerHead).max()
        eval(maxErr)
        #expect(maxErr.item(Float.self) == 0)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(model)

        var missingHead = raw
        missingHead.removeValue(forKey: "lm_head.weight")
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.sanitizeAndVerifyUntied(model: model, rawWeights: missingHead)
        }
    }
}

extension W56Marlin9BTests {
    private static func makeMatrix(rows: Int, cols: Int, seedOffset: Float) -> [[Float]] {
        (0 ..< rows).map { r in
            (0 ..< cols).map { c in
                sin(Float(r * cols + c + 1) * 0.31 + seedOffset) * 0.75 + cos(Float(r + 3 * c) * 0.17) * 0.25
            }
        }
    }

    private static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        precondition(lhs.count == rhs.count)
        var worst: Float = 0
        for (a, b) in zip(lhs, rhs) { worst = max(worst, abs(a - b)) }
        return worst
    }

    private static func cpuMatrix(from qLinear: QuantizedLinear) throws -> MarlinAffineQuantizedMatrixCPU {
        eval(qLinear.weight, qLinear.scales)
        if let biases = qLinear.biases { eval(biases) }
        if let linearBias = qLinear.bias { eval(linearBias) }
        let shape = MarlinAffineMatrixShape(
            rows: qLinear.shape.0,
            cols: qLinear.shape.1,
            bits: qLinear.bits,
            groupSize: qLinear.groupSize
        )
        return try MarlinAffineQuantizedMatrixCPU(
            shape: shape,
            packedWeights: contiguous(qLinear.weight).asArray(UInt32.self),
            scales: contiguous(qLinear.scales.asType(.float32)).asArray(Float.self),
            biases: qLinear.biases.map { contiguous($0.asType(.float32)).asArray(Float.self) },
            linearBias: qLinear.bias.map { contiguous($0.asType(.float32)).asArray(Float.self) }
        )
    }

    private static func cpuMatrix(from qEmbed: QuantizedEmbedding) throws -> MarlinAffineQuantizedMatrixCPU {
        eval(qEmbed.weight, qEmbed.scales)
        if let biases = qEmbed.biases { eval(biases) }
        let shape = MarlinAffineMatrixShape(
            rows: qEmbed.shape.0,
            cols: qEmbed.shape.1,
            bits: qEmbed.bits,
            groupSize: qEmbed.groupSize
        )
        return try MarlinAffineQuantizedMatrixCPU(
            shape: shape,
            packedWeights: contiguous(qEmbed.weight).asArray(UInt32.self),
            scales: contiguous(qEmbed.scales.asType(.float32)).asArray(Float.self),
            biases: qEmbed.biases.map { contiguous($0.asType(.float32)).asArray(Float.self) }
        )
    }

    @Test("Untied 4-bit QuantizedLinear lm_head and 4-bit QuantizedEmbedding Phi_k match dense dequantized and pure CPU references within 1e-4 (#228)")
    func untiedQuantizedPhiKParity() throws {
        let vocab = 48
        let dim = 64
        let headRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 0.9)
        let embedRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 2.7)
        let hiddenRows = Self.makeMatrix(rows: 3, cols: dim, seedOffset: 4.1)

        let denseHead = Linear(weight: MLXArray(headRows.flatMap { $0 }, [vocab, dim]), bias: nil)
        let denseEmbed = Embedding(weight: MLXArray(embedRows.flatMap { $0 }, [vocab, dim]))
        let qHead4 = QuantizedLinear(denseHead, groupSize: 32, bits: 4, mode: .affine)
        let qHead6 = QuantizedLinear(denseHead, groupSize: 32, bits: 6, mode: .affine)
        let qEmbed4 = QuantizedEmbedding(denseEmbed, groupSize: 32, bits: 4, mode: .affine)
        let hiddenMLX = MLXArray(hiddenRows.flatMap { $0 }, [1, 3, dim])

        let cases: [(head: QuantizedLinear, topK: Int, tau: Float, rms: Bool, chunk: Int)] = [
            (qHead4, 6, 1.0, true, 13),
            (qHead4, 6, 0.8, false, 4),
            (qHead4, 1, 1.0, true, 16),
            (qHead4, 64, 1.2, true, 17),
            (qHead6, 8, 1.0, true, 15),
        ]
        let cpuEmbed = try Self.cpuMatrix(from: qEmbed4)
        let deqEmbed = TokenRowSurgery.dequantizedRows(of: qEmbed4)

        for entry in cases {
            let softOpts = MarlinSoftDecodeOptions(topK: entry.topK, temperature: entry.tau, matchEmbeddingRMS: entry.rms)
            let bridgeOut = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: hiddenMLX, lmHead: entry.head, embedding: qEmbed4,
                options: Marlin9BProjectionOptions(softDecode: softOpts, targetDType: .float32, vocabChunkRows: entry.chunk)
            )
            let denseRef = try MarlinManifoldProjection.softDecodeTopK(
                hidden: hiddenMLX, outputWeight: TokenRowSurgery.dequantizedRows(of: entry.head),
                inputEmbeddings: deqEmbed, options: softOpts
            )
            let cpuOut = try MarlinUntiedProjectionCPU.softDecodeTopK(
                hidden: hiddenRows, outputHead: try Self.cpuMatrix(from: entry.head),
                inputEmbeddings: cpuEmbed, options: softOpts
            )
            eval(bridgeOut, denseRef)
            #expect(bridgeOut.shape == [1, 3, dim])
            let got = bridgeOut.reshaped(-1).asArray(Float.self)
            #expect(Self.maxAbsDiff(got, denseRef.reshaped(-1).asArray(Float.self)) < 1e-4)
            #expect(Self.maxAbsDiff(got, cpuOut.flatMap { $0 }) < 1e-4)
        }
    }
}

extension W56Marlin9BTests {
    @Test("Untied biased 4-bit QuantizedLinear lm_head matches pure CPU reference within 1e-4 (#228)")
    func untiedBiasedQuantizedPhiKParity() throws {
        let (vocab, dim) = (48, 64)
        let headRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 0.9)
        let embedRows = Self.makeMatrix(rows: vocab, cols: dim, seedOffset: 2.7)
        let hiddenRows = Self.makeMatrix(rows: 2, cols: dim, seedOffset: 4.1)
        let headBias = MLXArray((0 ..< vocab).map { sin(Float($0 + 1) * 0.43) * 0.2 }, [vocab])
        let qHead = QuantizedLinear(Linear(weight: MLXArray(headRows.flatMap { $0 }, [vocab, dim]), bias: headBias), groupSize: 32, bits: 4, mode: .affine)
        let qEmbed = QuantizedEmbedding(Embedding(weight: MLXArray(embedRows.flatMap { $0 }, [vocab, dim])), groupSize: 32, bits: 4, mode: .affine)
        let opts = MarlinSoftDecodeOptions(topK: 6, temperature: 1.0, matchEmbeddingRMS: true)
        let got = try Marlin9BProjectionBridge.softDecodeTopK(
            hidden: MLXArray(hiddenRows.flatMap { $0 }, [1, 2, dim]), lmHead: qHead, embedding: qEmbed,
            options: Marlin9BProjectionOptions(softDecode: opts, targetDType: .float32, vocabChunkRows: 11)
        )
        let cpu = try MarlinUntiedProjectionCPU.softDecodeTopK(
            hidden: hiddenRows, outputHead: try Self.cpuMatrix(from: qHead),
            inputEmbeddings: try Self.cpuMatrix(from: qEmbed), options: opts
        )
        eval(got)
        #expect(Self.maxAbsDiff(got.reshaped(-1).asArray(Float.self), cpu.flatMap { $0 }) < 1e-4)
    }

    @Test("Marlin9BProjectionBridge handles zero hidden states safely and fails closed on invalid shapes and chunk sizes")
    func bridgeZeroSafetyAndFailClosed() throws {
        let denseHead = Linear(weight: MLXArray.zeros([16, 32], dtype: .float32), bias: nil)
        let denseEmbed = Embedding(weight: MLXArray.zeros([16, 32], dtype: .float32))
        let qHead = QuantizedLinear(denseHead, groupSize: 32, bits: 4, mode: .affine)
        let qEmbed = QuantizedEmbedding(denseEmbed, groupSize: 32, bits: 4, mode: .affine)
        let zeroOut = try Marlin9BProjectionBridge.softDecodeTopK(
            hidden: MLXArray.zeros([1, 2, 32], dtype: .float32),
            lmHead: qHead,
            embedding: qEmbed,
            options: Marlin9BProjectionOptions(
                softDecode: MarlinSoftDecodeOptions(topK: 4, temperature: 1.0, matchEmbeddingRMS: true),
                vocabChunkRows: 5
            )
        )
        eval(zeroOut)
        #expect(zeroOut.reshaped(-1).asArray(Float.self).allSatisfy { $0.isFinite && abs($0) < 1e-6 })

        let mismatchedEmbed = Embedding(weight: MLXArray.zeros([12, 32], dtype: .float32))
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: MLXArray.zeros([1, 2, 32], dtype: .float32),
                lmHead: qHead,
                embedding: mismatchedEmbed
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: MLXArray.zeros([1, 2, 16], dtype: .float32),
                lmHead: qHead,
                embedding: qEmbed
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try Marlin9BProjectionBridge.softDecodeTopK(
                hidden: MLXArray.zeros([1, 2, 32], dtype: .float32),
                lmHead: qHead,
                embedding: qEmbed,
                options: Marlin9BProjectionOptions(vocabChunkRows: 0)
            )
        }
    }
}

extension W56Marlin9BTests {
    private static func verifyUntiedModelPrefillAndDecode(_ model: any LanguageModel) throws {
        let promptIds: [Int32] = [5, 19, 41, 13, 27, 8]
        let tokens = MLXArray(promptIds, [1, promptIds.count])

        let stockCache = try model.newCache(parameters: nil)
        let stockOut = model(LMInput.Text(tokens: tokens), cache: stockCache, state: nil)
        eval(stockOut.logits)

        let k1 = try MarlinLoopedPrefillRunner.prefill(
            model: model,
            tokens: tokens,
            config: MarlinLoopedMemoryConfig(loops: 1, virtualSlots: 4, topK: 16)
        )
        #expect(k1.telemetry.stockBypass)
        #expect(k1.telemetry.loopsExecuted == 1)
        #expect(k1.telemetry.effectivePrefixLength == promptIds.count)
        let diff = Self.maxAbsDiff(
            stockOut.logits.asType(.float32).reshaped(-1).asArray(Float.self),
            k1.logits.asType(.float32).reshaped(-1).asArray(Float.self)
        )
        #expect(diff < 1e-5)

        let k2 = try MarlinLoopedPrefillRunner.prefill(
            model: model,
            tokens: tokens,
            config: MarlinLoopedMemoryConfig(loops: 2, virtualSlots: 4, topK: 16, temperature: 1.0, matchEmbeddingRMS: true, bosCount: 1)
        )
        #expect(!k2.telemetry.stockBypass)
        #expect(k2.telemetry.loopsExecuted == 2)
        #expect(k2.telemetry.virtualSlots == 4)
        #expect(k2.telemetry.effectivePrefixLength == promptIds.count + 4)
        #expect(k2.logits.shape == [1, promptIds.count + 4, stockOut.logits.dim(-1)])
        #expect(k2.telemetry.lastSlotRMS.map { $0.isFinite && $0 > 0 } == true)

        let vocabSize = k2.logits.dim(-1)
        var nextToken = argMax(k2.logits[0..., -1, 0...], axis: -1)
        eval(nextToken)
        for _ in 0 ..< 4 {
            let tokenId = nextToken.item(Int.self)
            #expect((0 ..< vocabSize).contains(tokenId))
            let step = model(LMInput.Text(tokens: nextToken.reshaped(1, 1)), cache: k2.cache, state: nil)
            eval(step.logits)
            let finite = MLX.all(MLX.isFinite(step.logits.asType(.float32)))
            eval(finite)
            #expect(finite.item(Bool.self))
            nextToken = argMax(step.logits[0..., -1, 0...], axis: -1)
            eval(nextToken)
        }
    }

    @Test("TinyModel qwen35 with untied head runs k=1 drop-in and k=2 looped virtual-prefix prefill + cached decode in both dense and MACaQ-quantized vocab modes (#228)")
    func tinyQwen35UntiedDropInAndLoopedDecode() throws {
        let denseModel = try TinyModel.make(.qwen35)
        let denseSlots = try Marlin9BProjectionBridge.resolveUntiedSlots(in: denseModel as Module)
        #expect(denseSlots.lmHeadPath == "lm_head")
        #expect(denseSlots.lmHead.shape.0 == 256)
        #expect(denseSlots.lmHead.shape.1 == 64)
        try Self.verifyUntiedModelPrefillAndDecode(denseModel)

        let quantModel = try TinyModel.make(.qwen35)
        let recipe = try MarlinMACaQConversionRecipe.marlin9B(bodyBits: 4, groupSize: 32, embeddingBits: 4, lmHeadBits: 6)
        let summary = try recipe.quantizeVocabularyModules(in: quantModel as Module)
        #expect(summary.embedBits == 4)
        #expect(summary.lmHeadBits == 6)
        #expect(summary.lmHeadPath == "lm_head")
        let qSlots = try Marlin9BProjectionBridge.resolveUntiedSlots(in: quantModel as Module)
        #expect((qSlots.lmHead as? QuantizedLinear)?.bits == 6)
        #expect((qSlots.embedding as? QuantizedEmbedding)?.bits == 4)

        let probeHidden = MLXArray(Self.makeMatrix(rows: 2, cols: 64, seedOffset: 1.3).flatMap { $0 }, [1, 2, 64])
        let projected = try Marlin9BProjectionBridge.softDecodeTopK(
            hidden: probeHidden,
            in: quantModel as Module,
            options: Marlin9BProjectionOptions(
                softDecode: MarlinSoftDecodeOptions(topK: 16, temperature: 1.0, matchEmbeddingRMS: true),
                vocabChunkRows: 64
            )
        )
        eval(projected)
        #expect(projected.shape == [1, 2, 64])
        #expect(projected.asType(.float32).reshaped(-1).asArray(Float.self).allSatisfy { $0.isFinite })
        try Self.verifyUntiedModelPrefillAndDecode(quantModel)
    }
}

extension W56Marlin9BTests {
    @Test("Marlin-9B Apple Silicon UMA fit calculator classifies 16GB, 24GB, and 36GB+ tiers and recommends drop-in k=1 vs looped k=2..8")
    func umaFitCalculatorAndRecommendations() throws {
        #expect(Marlin9BCheckpointSpec.fixedSSMStateBytes == 24 * (3 * 8_192 * 2 + 32 * 128 * 128 * 4))
        #expect(Marlin9BCheckpointSpec.kvBytesPerToken == 2 * 8 * 4 * 256 * 2)
        #expect(Marlin9BQuantProfile.ggufQ4KM.officialGGUFFilename == "Marlin-9B-Q4_K_M.gguf")
        #expect(Marlin9BQuantProfile.ggufQ6K.officialGGUFFilename == "Marlin-9B-Q6_K.gguf")
        #expect(Marlin9BQuantProfile.macaq3Bit.estimatedWeightBytes < Marlin9BQuantProfile.macaq4Bit.estimatedWeightBytes)

        let fit16Q4 = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 16, profile: .ggufQ4KM, contextTokens: 8_192, loops: 2)
        let fit16BF16 = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 16, profile: .denseBF16, contextTokens: 8_192, loops: 1)
        #expect(fit16Q4.fitsResident)
        #expect(fit16Q4.loopScratchBytes > 0)
        #expect(fit16Q4.loopScratchBytes < Marlin9BCheckpointSpec.fullFP32HeadBytes)
        #expect(fit16BF16.fitLevel == .tooTight)

        let fit24MACaQ4 = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 24, profile: .macaq4Bit, contextTokens: 16_384, loops: 4)
        let fit24BF16 = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 24, profile: .denseBF16, contextTokens: 8_192, loops: 1)
        let fit24BF16Long = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 24, profile: .denseBF16, contextTokens: 32_768, loops: 2)
        #expect(fit24MACaQ4.fitsResident)
        #expect(fit24BF16.fitLevel == .marginal)
        #expect(fit24BF16Long.fitLevel == .tooTight)

        let fit36BF16 = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 36, profile: .denseBF16, contextTokens: 16_384, loops: 4)
        #expect(fit36BF16.fitsResident)

        let rec16Drop = try Marlin9BCheckpointSpec.recommend(unifiedMemoryGB: 16, workload: .dropIn)
        let rec16Loop = try Marlin9BCheckpointSpec.recommend(unifiedMemoryGB: 16, workload: .loopedReasoning)
        let rec24Loop = try Marlin9BCheckpointSpec.recommend(unifiedMemoryGB: 24, workload: .loopedReasoning)
        let rec36Loop = try Marlin9BCheckpointSpec.recommend(unifiedMemoryGB: 36, workload: .loopedReasoning)
        #expect(rec16Drop.config.loops == 1)
        #expect(!rec16Drop.config.isActive)
        #expect((2 ... 8).contains(rec16Loop.config.loops))
        #expect(rec24Loop.config.loops == 4)
        #expect(rec36Loop.config.loops == 8)
        #expect(rec24Loop.config.boundedThinkingBudget == 512)
        #expect(rec36Loop.supportsLoopedMemory)

        #expect(throws: BasaltError.self) { _ = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 0, profile: .ggufQ4KM) }
        #expect(throws: BasaltError.self) { _ = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 24, profile: .ggufQ4KM, contextTokens: 0) }
        #expect(throws: BasaltError.self) { _ = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 24, profile: .ggufQ4KM, contextTokens: 300_000) }
        #expect(throws: BasaltError.self) { _ = try Marlin9BCheckpointSpec.evaluateRAMFit(unifiedMemoryGB: 24, profile: .ggufQ4KM, loops: 0) }
    }

    @Test("MarlinMACaQConversionRecipe configures Marlin-4B tied and Marlin-9B untied higher-precision lm_head and fails closed on invalid bit-widths and shapes")
    func macaqConversionRecipeAndFailClosedChecks() throws {
        let r4 = try MarlinMACaQConversionRecipe.marlin4B(bodyBits: 4, groupSize: 64, embeddingBits: 6)
        #expect(r4.tieWordEmbeddings)
        #expect(r4.lmHeadBits == nil)
        #expect(r4.target == .macaqAffine(bits: 4, groupSize: 64))
        let map4 = try r4.perLayerQuantizationMap()
        #expect(map4["model.embed_tokens"]?.bits == 6)
        #expect(map4["lm_head"] == nil)

        let r9 = try MarlinMACaQConversionRecipe.marlin9B(bodyBits: 3, groupSize: 64, embeddingBits: 4, lmHeadBits: 8, pvTune: true)
        #expect(!r9.tieWordEmbeddings)
        #expect(r9.lmHeadBits == 8)
        #expect(r9.target == .macaqAffine(bits: 3, groupSize: 64))
        let map9 = try r9.perLayerQuantizationMap()
        #expect(map9["model.embed_tokens"]?.bits == 4)
        #expect(map9["lm_head"]?.bits == 8)
        let req9 = try r9.conversionRequest(source: Marlin9BCheckpointSpec.repoID, outputId: "local/Marlin-9B-MACaQ-3bit")
        #expect(req9.target == .macaqAffine(bits: 3, groupSize: 64))
        #expect(req9.hadamardBlock == 64)
        #expect(req9.pvTune)
        #expect(r9.isBodyProjectionPath("model.layers.0.linear_attn.in_proj_qkv"))
        #expect(r9.isBodyProjectionPath("model.layers.3.self_attn.q_proj"))
        #expect(!r9.isBodyProjectionPath("model.layers.0.linear_attn.in_proj_a"))
        #expect(!r9.isBodyProjectionPath("lm_head"))
        #expect(!r9.isBodyProjectionPath("model.embed_tokens"))

        #expect(throws: BasaltError.self) { _ = try MarlinMACaQConversionRecipe.marlin9B(bodyBits: 2) }
        #expect(throws: BasaltError.self) { _ = try MarlinMACaQConversionRecipe.marlin9B(bodyBits: 5) }
        #expect(throws: BasaltError.self) { _ = try MarlinMACaQConversionRecipe.marlin9B(lmHeadBits: 4) }
        #expect(throws: BasaltError.self) { _ = try MarlinMACaQConversionRecipe.marlin9B(lmHeadBits: 7) }
        #expect(throws: BasaltError.self) { _ = try MarlinMACaQConversionRecipe.marlin9B(embeddingBits: 2) }
        #expect(throws: BasaltError.self) { _ = try MarlinMACaQConversionRecipe.marlin9B(groupSize: 16) }
        #expect(throws: BasaltError.self) {
            _ = try MarlinMACaQConversionRecipe(
                preset: .marlin4B, tieWordEmbeddings: true, bodyBits: 4, embeddingBits: 6, lmHeadBits: 6
            ).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinMACaQConversionRecipe(
                preset: .marlin9B, tieWordEmbeddings: false, bodyBits: 4, embeddingBits: 4, lmHeadBits: nil
            ).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try MarlinAffineQuantizedMatrixCPU(
                shape: MarlinAffineMatrixShape(rows: 4, cols: 40, bits: 4, groupSize: 32),
                packedWeights: [],
                scales: [],
                biases: nil
            )
        }
        #expect(throws: BasaltError.self) {
            let tiny = try TinyModel.make(.qwen35)
            let badGroup = try MarlinMACaQConversionRecipe.marlin9B(bodyBits: 4, groupSize: 128, embeddingBits: 4, lmHeadBits: 6)
            _ = try badGroup.quantizeVocabularyModules(in: tiny as Module)
        }
    }
}
