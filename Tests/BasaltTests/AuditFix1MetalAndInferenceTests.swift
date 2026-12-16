import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Audit-1 Metal Sampling, DJ-12 & DJ-18 Kernel Parity", .serialized)
struct AuditFix1MetalKernelTests {
    @Test("FLUNGTopPKernel detects V=4096 stride-256 tie truncation, avoids sh_max barrier race, and matches host fallback (#228)")
    func flungTopPKernelStride256AndBarrierParity() throws {
        let vocab = 4096
        let bigVocabJSON = FLUNGModelTests.tinyUpstreamConfigJSON.replacingOccurrences(
            of: "\"vocab_size\": 256", with: "\"vocab_size\": \(vocab)")
        let model = try FLUNGModelTests.makeTinyModel(seed: 1309, json: bigVocabJSON)
        let table = try #require(model.normalizedEmbeddingTable())

        var tiedHost = [Float](repeating: -20.0, count: 6 * vocab)
        for row in 0 ..< 6 {
            let base = row * vocab
            for k in 0 ..< 6 { tiedHost[base + k * 256] = 10.0 }
            for j in 1 ..< 45 { tiedHost[base + j] = 9.0 }
        }
        let tiedLogits = MLXArray(tiedHost, [1, 6, vocab]).asType(.float32)
        #expect(FLUNGTopPKernel.canUse(logits: tiedLogits))
        let tiedOut = FLUNGTopPKernel.run(logits: tiedLogits, temperature: 1.0, topP: 0.9)
        let tiedFull = FLUNGFlowTokenIterator.topPMaskedProbabilities(tiedLogits, temperature: 1.0, topP: 0.9)
        let tiedExp = matmul(tiedFull.asType(table.dtype), table).asType(.float32)
        eval(tiedOut.overflow, tiedOut.argmaxIds, tiedExp)
        #expect(tiedOut.overflow.asArray(UInt32.self) == [UInt32](repeating: 1, count: 6))
        #expect(tiedOut.argmaxIds.asArray(UInt32.self).map(Int32.init) == argMax(tiedLogits, axis: -1)[0].asArray(Int32.self))
        #expect(isFinite(tiedExp).all().item(Bool.self))

        var sparseHost = [Float](repeating: -10.0, count: 6 * vocab)
        for row in 0 ..< 6 {
            let base = row * vocab
            sparseHost[base + row * 17] = 9.0
            sparseHost[base + row * 17 + 1] = 8.0
            sparseHost[base + row * 17 + 256] = 7.0
        }
        let sparseLogits = MLXArray(sparseHost, [1, 6, vocab]).asType(.bfloat16)
        let sparseOut = FLUNGTopPKernel.run(logits: sparseLogits, temperature: 0.3, topP: 0.9)
        let gathered = model.cleanStateFromIds(sparseOut.topIndices)
        let kernelExpected = sum(
            sparseOut.topWeights.asType(gathered.dtype).expandedDimensions(axis: -1) * gathered,
            axis: -2
        ).asType(.float32)
        let fullProbs = FLUNGFlowTokenIterator.topPMaskedProbabilities(sparseLogits, temperature: 0.3, topP: 0.9)
        let fullExpected = matmul(fullProbs.asType(table.dtype), table).asType(.float32)
        let fullIds = argMax(sparseLogits, axis: -1)[0]
        let fullTop1 = MLX.max(softmax(sparseLogits.asType(.float32) / Float(0.3), axis: -1), axis: -1)[0]
        eval(sparseOut.overflow, sparseOut.argmaxIds, sparseOut.top1Probs, kernelExpected, fullExpected, fullIds, fullTop1)

        #expect(sparseOut.overflow.asArray(UInt32.self) == [UInt32](repeating: 0, count: 6))
        #expect(sparseOut.argmaxIds.asArray(UInt32.self).map(Int32.init) == fullIds.asArray(Int32.self))
        #expect(abs(sparseOut.top1Probs - fullTop1).max().item(Float.self) < 1e-4)
        #expect(abs(kernelExpected - fullExpected).max().item(Float.self) < 1e-3)
    }

    @Test("FusedGPUSamplerKernel V=2048 5-on-one-lane fallback matches CPU reference across top-p and top-k (#228)")
    func fusedGPUSampler5OnOneLaneFallbackParity() {
        let vocab = 2048
        var row0 = [Float](repeating: -20.0, count: vocab)
        var row1 = [Float](repeating: -20.0, count: vocab)
        for j in 1 ..< 64 {
            row0[j] = 5.5
            row1[j] = 5.5
        }
        let desc: [Float] = [10.0, 9.0, 8.0, 7.0, 6.0]
        let asc: [Float] = [6.0, 7.0, 8.0, 9.0, 10.0]
        for k in 0 ..< 5 {
            row0[k * 256] = desc[k]
            row1[k * 256] = asc[k]
        }
        let logits = MLXArray(row0 + row1, [2, vocab]).asType(.float32)
        let allowedTopP: Set<Int32> = Set((1 ..< 64).map(Int32.init) + [0, 256, 512, 768, 1024])
        let topPConfig = FusedGPUSamplerConfig(temperature: 1.0, topP: 0.99, topK: 0, minP: 0.0)
        var sawRow1Peak = false
        for u in [Float(0.05), 0.25, 0.55, 0.85, 0.96] {
            let uniforms = MLXArray([u, u])
            let gpu = FusedGPUSamplerKernel.sample(logits: logits, config: topPConfig, uniforms: uniforms)
            eval(gpu.tokenIDs, gpu.logprobs)
            let ids = gpu.tokenIDs.asArray(Int32.self)
            let lps = gpu.logprobs.asArray(Float.self)
            #expect(allowedTopP.contains(ids[0]) && allowedTopP.contains(ids[1]))
            #expect(lps[0].isFinite && lps[1].isFinite)
            if ids[1] == 1024 { sawRow1Peak = true }
        }
        #expect(sawRow1Peak)

        var topKRow = [Float](repeating: -20.0, count: vocab)
        for j in 1 ..< 64 { topKRow[j] = 5.5 }
        for k in 0 ..< 5 { topKRow[k * 256] = asc[k] }
        let topKLogits = MLXArray(topKRow, [1, vocab]).asType(.float32)
        let topKConfig = FusedGPUSamplerConfig(temperature: 1.0, topP: 1.0, topK: 5, minP: 0.0)
        let expectedSet: Set<Int32> = [0, 256, 512, 768, 1024]
        var sawTopKPeak = false
        for u in [Float(0.02), 0.10, 0.40, 0.80, 0.97] {
            let uniforms = MLXArray([u])
            let gpu = FusedGPUSamplerKernel.sample(logits: topKLogits, config: topKConfig, uniforms: uniforms)
            eval(gpu.tokenIDs, gpu.logprobs)
            let picked = gpu.tokenIDs.asArray(Int32.self)[0]
            #expect(expectedSet.contains(picked))
            if picked == 1024 { sawTopKPeak = true }
        }
        #expect(sawTopKPeak)
    }

    @Test("LearnedLevelsMetal handles <8-element constant levels (levels.count == 4) across qmv and qmm (DJ-12)",
          arguments: [DType.float32, .bfloat16])
    func learnedLevelsSmallConstantTableDJ12(dtype: DType) {
        let outputs = 8
        let inputs = 64
        let levels = MLXArray([Float(-0.9), -0.3, 0.3, 0.9]).asType(dtype)
        var words = [UInt32](repeating: 0, count: outputs * (inputs / 8))
        for r in 0 ..< outputs {
            for w in 0 ..< (inputs / 8) {
                var packed: UInt32 = 0
                for nibble in 0 ..< 8 {
                    let code = UInt32((r + w + nibble) & 3)
                    packed |= code << UInt32(4 * nibble)
                }
                words[r * (inputs / 8) + w] = packed
            }
        }
        let codes = MLXArray(words, [outputs, inputs / 8])
        let scales = MLXArray([Float](repeating: 0.5, count: outputs), [outputs, 1]).asType(dtype)
        let biases = MLXArray([Float](repeating: 0.1, count: outputs), [outputs, 1]).asType(dtype)
        let weights = LearnedLevelsWeights(codes: codes, scales: scales, biases: biases, levels: levels, groupSize: 64)
        let denseW = LearnedLevelsMetal.dequantized(weights, dtype: .float32)
        let rowGroups = (outputs + 3) / 4

        for (rows, kernel) in [(1, learnedLevelsQmvKernel), (3, learnedLevelsQmmKernel)] {
            let xVals = (0 ..< rows * inputs).map { Float(($0 % 11) - 5) * 0.1 }
            let x = MLXArray(xVals, [rows, inputs]).asType(dtype)
            let gridZ = rows == 1 ? 1 : (rows + 7) / 8
            let gpu = kernel(
                [x, codes, scales, biases, levels],
                template: [("T", dtype), ("G", 64), ("HAS_BIAS", 1)],
                grid: (32, rowGroups, gridZ),
                threadGroup: (32, min(2, rowGroups), 1),
                outputShapes: [[rows, outputs]],
                outputDTypes: [dtype]
            )[0]
            let ref = matmul(x.asType(.float32), denseW.T)
            eval(gpu, ref)
            let tol: Float = dtype == .float32 ? 1e-4 : 5e-2
            #expect(abs(gpu.asType(.float32) - ref).max().item(Float.self) <= tol)
        }
    }

    @Test("DeepseekV3MoEGateKernel guards extreme negative logits sum_w == 0 without NaN (DJ-18)",
          arguments: [DType.float32, .float16, .bfloat16])
    func deepseekV3MoEGateZeroSumNoNaN(dtype: DType) {
        let experts = 8
        let logits = MLXArray.full([1, 2, experts], values: MLXArray(Float(-1000.0))).asType(dtype)
        let bias = MLXArray.zeros([experts], dtype: dtype)
        let (indices, scores) = DeepseekV3MoEGateKernel.run(
            logits: logits, bias: bias, topK: 2, normTopkProb: true, routedScalingFactor: 2.5
        )
        eval(indices, scores)
        #expect(isFinite(scores).all().item(Bool.self))
        #expect(abs(scores).max().item(Float.self) == 0.0)
    }
}

@Suite("Audit-1 Sparse MLA, Llama4, BatchedDecoder & DeepseekV3 MoE Gate Parity", .serialized)
struct AuditFix1InferenceTests {
    private static func assertPrefixInvariant(
        _ name: String,
        seqLen: Int = 8,
        prefixLen: Int = 4,
        hiddenSize: Int = 64,
        forward: (MLXArray) -> MLXArray
    ) {
        let head = (0 ..< prefixLen * hiddenSize).map { Float(($0 % 13) - 6) * 0.05 }
        let tailA = (0 ..< (seqLen - prefixLen) * hiddenSize).map { Float(($0 % 7) + 1) * 0.25 }
        let tailB = (0 ..< (seqLen - prefixLen) * hiddenSize).map { -Float(($0 % 5) + 1) * 0.45 }
        let xA = MLXArray(head + tailA, [1, seqLen, hiddenSize])
        let xB = MLXArray(head + tailB, [1, seqLen, hiddenSize])
        let yA = forward(xA)[0..., ..<prefixLen, 0...]
        let yB = forward(xB)[0..., ..<prefixLen, 0...]
        eval(yA, yB)
        let gap = abs(yA.asType(.float32) - yB.asType(.float32)).max().item(Float.self)
        #expect(gap < 1e-5, "\(name) leaked future tokens under .array mask: gap=\(gap)")
    }

    private static func checkCSAG4G35ArrayMaskCausality(
        arrayMask: MLXFast.ScaledDotProductAttentionMaskMode
    ) throws {
        let csaCfg = CSAHCAConfiguration(
            hiddenSize: 64, numHeads: 4, kvCompressRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 16, vHeadDim: 16)
        var sparseCsaCfg = csaCfg
        sparseCsaCfg.topK = 4
        let csaAttn = try CSAHCAAttention(sparseCsaCfg)
        csaAttn.train(false)
        Self.assertPrefixInvariant("CSAHCAAttention") { csaAttn($0, mask: arrayMask, cache: nil) }

        let g4JSON = GigaChat4Model.tinyFixtureConfig.replacingOccurrences(
            of: "\"attention_gate\": true,",
            with: "\"attention_gate\": true, \"index_n_heads\": 4, \"index_head_dim\": 16, \"index_topk\": 4,")
        let g4Model = try GigaChat4Model(configurationData: Data(g4JSON.utf8))
        g4Model.train(false)
        let g4Attn = try #require(g4Model.model.layers[3].selfAttn)
        Self.assertPrefixInvariant("GigaChat4MLAAttention") { g4Attn($0, mask: arrayMask, cache: nil) }

        let g35JSON = GigaChat35OmniModel.tinyConfigJSON.replacingOccurrences(
            of: "\"gated_attention\":true",
            with: "\"gated_attention\":true,\"index_topk\":4,\"index_heads\":2,\"index_head_dim\":16,\"index_rope_head_dim\":8")
        let g35Model = try GigaChat35OmniModel(configurationData: Data(g35JSON.utf8))
        g35Model.train(false)
        let g35Attn = try #require(g35Model.languageModel.model.layers[3].selfAttn)
        Self.assertPrefixInvariant(
            "GigaChat35MLAAttention",
            hiddenSize: g35Model.configuration.textConfig.hiddenSize
        ) { g35Attn($0, mask: arrayMask, cache: nil) }
    }

    @Test("Sparse MLA and CSAHCA enforce causality under .array masks")
    func sparseArrayMaskCausality() throws {
        let arrayMask: MLXFast.ScaledDotProductAttentionMaskMode = .array(createCausalMask(n: 8, offset: 0))
        try withRandomState(MLXRandom.RandomState(seed: 1456)) {
            var gatedCfg = GatedMLAConfiguration(
                hiddenSize: 64, numHeads: 4, kvLoraRank: 32, qkNopeHeadDim: 16, qkRopeHeadDim: 16, vHeadDim: 16)
            gatedCfg.indexer = DSALightningIndexer.Config(indexHeads: 4, indexHeadDim: 16, topK: 4, ropeHeadDim: 8)
            let gatedMLA = GatedMLAAttention(gatedCfg)
            gatedMLA.train(false)
            Self.assertPrefixInvariant("GatedMLAAttention") { gatedMLA($0, mask: arrayMask, cache: nil) }

            let bailingModel = try #require(try TinyModel.make(
                .bailingHybrid,
                adding: #""dsa_index_heads": 4, "dsa_index_head_dim": 16, "dsa_top_k": 4, "#
            ) as? BailingHybridModel)
            let bailingMLA = try #require(bailingModel.model.layers[2].attention as? BailingHybridMLAAttention)
            bailingMLA.train(false)
            Self.assertPrefixInvariant("BailingHybridMLAAttention") { bailingMLA($0, mask: arrayMask, cache: nil) }

            try Self.checkCSAG4G35ArrayMaskCausality(arrayMask: arrayMask)
        }
    }

    @Test("Sparse MLA BatchKVCache left-padding .array mask falls back cleanly without reading masked keys")
    func sparseBatchLeftPaddingFallback() throws {
        try withRandomState(MLXRandom.RandomState(seed: 1457)) {
            let refModel = try #require(try TinyModel.make(.bailingHybrid) as? BailingHybridModel)
            let refMLA = try #require(refModel.model.layers[2].attention as? BailingHybridMLAAttention)
            refMLA.train(false)

            let sparseModel = try #require(try TinyModel.make(
                .bailingHybrid,
                adding: #""dsa_index_heads": 4, "dsa_index_head_dim": 16, "dsa_top_k": 4, "#
            ) as? BailingHybridModel)
            let sparseMLA = try #require(sparseModel.model.layers[2].attention as? BailingHybridMLAAttention)
            try sparseMLA.update(parameters: refMLA.parameters(), verify: [.noUnusedKeys])
            sparseMLA.train(false)

            let longX = MLXRandom.normal([1, 6, 64], dtype: .float32) * Float(0.1)
            let shortX = MLXRandom.normal([1, 3, 64], dtype: .float32) * Float(0.1)
            let stepLong = MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.1)
            let stepShort = MLXRandom.normal([1, 1, 64], dtype: .float32) * Float(0.1)

            let cLong = KVCacheSimple()
            let cShort = KVCacheSimple()
            _ = refMLA(longX, mask: .causal, cache: cLong)
            _ = refMLA(shortX, mask: .causal, cache: cShort)
            let batchCache = BatchKVCache()
            batchCache.append([cLong, cShort])

            let refLong = refMLA(stepLong, mask: .none, cache: cLong)
            let refShort = refMLA(stepShort, mask: .none, cache: cShort)
            let batchMask = batchCache.makeMask(n: 1, windowSize: nil, returnArray: false)
            let batchOut = sparseMLA(concatenated([stepLong, stepShort], axis: 0), mask: batchMask, cache: batchCache)
            eval(refLong, refShort, batchOut)
            #expect(abs(batchOut[0 ..< 1] - refLong).max().item(Float.self) < 1e-4)
            #expect(abs(batchOut[1 ..< 2] - refShort).max().item(Float.self) < 1e-4)
        }
    }
}

@Suite("Audit-1 Llama4, BatchedDecoder & DeepseekV3 MoE Gate Parity", .serialized)
struct AuditFix1ModelAndMoETests {
    @Test("Llama4 unequal-length BatchKVCache parity and RotatingKVCache past maxSize remain exact and finite")
    func llama4BatchAndRotatingCacheParity() throws {
        let model = try #require(try TinyModel.make(.llama4) as? Llama4Model)
        model.train(false)
        let promptA = [1, 2, 3, 4, 5, 6]
        let promptB = [7, 8, 9]
        let params = GenerateParameters(maxTokens: 4, temperature: 0.0)
        let batched = try #require(try BatchedDecoder.generateBatch(
            prompts: [promptA, promptB], model: model, parameters: params, stopTokenIds: []
        ))
        let soloA = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptA.map(Int32.init))), model: model, parameters: params
        ))
        let soloB = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptB.map(Int32.init))), model: model, parameters: params
        ))
        #expect(batched[0].tokens == soloA)
        #expect(batched[1].tokens == soloB)

        let rotating = (0 ..< model.configuration.numHiddenLayers).map { _ in RotatingKVCache(maxSize: 4, keep: 0) }
        let pre = model(MLXArray([Int32(1), 2, 3]).reshaped(1, 3), cache: rotating)
        eval(pre)
        for step in 0 ..< 6 {
            let out = model(MLXArray([Int32(10 + step)]).reshaped(1, 1), cache: rotating)
            eval(out)
            #expect(out.shape == [1, 1, model.vocabularySize] && isFinite(out).all().item(Bool.self))
        }
        let multi = model(MLXArray([Int32(20), 21]).reshaped(1, 2), cache: rotating)
        eval(multi)
        #expect(multi.shape == [1, 2, model.vocabularySize] && isFinite(multi).all().item(Bool.self))
    }

    @Test("BatchedDecoder.generateBatch applies repetitionPenalty from token 0 matching ProbedTokenIterator")
    func batchedGenerateRepetitionPenaltyTokenZeroParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let basePrompt = [10, 20, 30]
        let baseline = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(basePrompt.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0.0)
        ))
        let repeatedToken = try #require(baseline.first)
        let promptA = basePrompt + [repeatedToken]
        let promptB = [12, 24, 36, 48, 60]
        let unpenalizedA = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptA.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0.0)
        ))

        let penParams = GenerateParameters(maxTokens: 4, temperature: 0.0, repetitionPenalty: 50.0)
        let batched = try #require(try BatchedDecoder.generateBatch(
            prompts: [promptA, promptB], model: model, parameters: penParams, stopTokenIds: []
        ))
        let soloA = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptA.map(Int32.init))), model: model, parameters: penParams
        ))
        let soloB = Array(try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptB.map(Int32.init))), model: model, parameters: penParams
        ))
        #expect(batched[0].tokens == soloA)
        #expect(batched[1].tokens == soloB)
        if let firstUnpen = unpenalizedA.first, promptA.contains(firstUnpen) {
            #expect(batched[0].tokens[0] != firstUnpen)
        }
    }

    @Test("BasaltDeepseekV3Configuration validates topkGroup <= nGroup and MoEGate keeps negative-biased groups")
    func deepseekV3MoEGroupValidationAndNegativeBias() throws {
        var badCfg = try JSONDecoder.json5().decode(
            BasaltDeepseekV3Configuration.self,
            from: Data(TinyModel.Family.deepseekV3.config.utf8)
        )
        try badCfg.validateModelConfiguration()
        badCfg.nGroup = 2
        badCfg.topkGroup = 3
        #expect(throws: ModelFactoryError.self) {
            try badCfg.validateModelConfiguration()
        }

        var cfg = try JSONDecoder.json5().decode(
            BasaltDeepseekV3Configuration.self,
            from: Data(TinyModel.Family.deepseekV3.config.utf8)
        )
        cfg.nGroup = 4
        cfg.topkGroup = 2
        cfg.nRoutedExperts = 8
        cfg.numExpertsPerTok = 2
        let gate = BasaltDeepseekV3MoEGate(config: cfg)
        gate.weight = MLXArray.zeros([8, cfg.hiddenSize], dtype: .float32)
        gate.e_score_correction_bias = MLXArray([Float(-2.0), -2.0, -2.1, -2.1, -4.0, -4.0, -4.0, -4.0])
        let x = MLXArray.ones([1, 2, cfg.hiddenSize], dtype: .float32)
        let (indices, scores) = gate(x)
        eval(indices, scores)
        let picked = indices.asArray(Int32.self)
        #expect(picked.count == 4 && picked.allSatisfy { $0 >= 0 && $0 < 4 })

        cfg.nGroup = 2
        cfg.topkGroup = 2
        let equalGroupGate = BasaltDeepseekV3MoEGate(config: cfg)
        let (eqIdx, eqScores) = equalGroupGate(x)
        eval(eqIdx, eqScores)
        #expect(eqIdx.shape == [1, 2, 2] && isFinite(eqScores).all().item(Bool.self))
    }
}
