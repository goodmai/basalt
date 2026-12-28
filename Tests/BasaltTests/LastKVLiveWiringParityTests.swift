import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum LastKVLiveWiringFixtures {
    static func makeQuantizableModel(
        headDim: Int = 64,
        chunkSize: Int = 4,
        dtype: DType = .float16,
        seed: UInt64 = 178871
    ) throws -> LastKVModel {
        let numHeads = 4
        let kvHeads = 2
        let hidden = numHeads * headDim
        let raw: [String: Any] = [
            "model_type": LastKVConfiguration.modelType,
            "architectures": [LastKVConfiguration.architecture],
            "akv254_kv_mode": "reusekv",
            "hidden_size": hidden,
            "intermediate_size": hidden,
            "num_attention_heads": numHeads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "num_hidden_layers": 3,
            "max_position_embeddings": 4096,
            "chunk_size": chunkSize,
            "v_gap": 95,
            "vocab_size": 256,
            "rms_norm_eps": 1e-5,
            "use_qk_norm": true,
            "use_nope": false,
            "deep_kv_rescale": true,
            "deep_rescale_mode": "v",
            "deep_scale_frozen": false,
            "rope_theta": 500000,
            "deep_v_scale_init": [[0.45, 1.35], [1.25, 0.65], [0.85, 1.15]],
            "rope_scaling": [
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            ]
        ]
        let data = try JSONSerialization.data(withJSONObject: raw)
        let model = try LastKVModel(configurationData: data)
        try seedWeights(model: model, dtype: dtype, seed: seed)
        model.train(false)
        eval(model)
        return model
    }

    private static func seedWeights(model: LastKVModel, dtype: DType, seed: UInt64) throws {
        let config = model.config
        let alphaRows: [[Float]] = [[-1.7, 0.9], [1.4, -0.6], [-0.3, 2.1]]
        let scaleRows: [[Float]] = [[0.45, 1.35], [1.25, 0.65], [0.85, 1.15]]
        var weights: [String: MLXArray] = [:]
        var cursor = seed
        for (key, tensor) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            cursor &+= 1
            if key.hasSuffix(".prev_chunk_alphas"), let idx = layerIndex(from: key) {
                weights[key] = MLXArray(alphaRows[idx], [config.numKeyValueHeads]).asType(.float32)
            } else if key.hasSuffix(".deep_v_scale"), let idx = layerIndex(from: key) {
                weights[key] = MLXArray(scaleRows[idx], [config.numKeyValueHeads]).asType(.float32)
            } else if key.hasSuffix(".q_norm.weight") || key.hasSuffix(".k_norm.weight") {
                weights[key] = seededQKNormWeight(headDim: config.headDim, cursor: cursor, dtype: dtype)
            } else if key.hasSuffix("norm.weight") {
                let jitter = MLXRandom.normal(tensor.shape, key: MLXRandom.key(cursor)).asType(.float32) * Float(0.10)
                weights[key] = (MLXArray.ones(tensor.shape, dtype: .float32) + jitter).asType(dtype)
            } else {
                let fanIn = Swift.max(1, tensor.dim(-1))
                let scale = Float(0.75) / Float(fanIn).squareRoot()
                weights[key] = (MLXRandom.normal(tensor.shape, key: MLXRandom.key(cursor)).asType(.float32) * scale)
                    .asType(dtype)
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
    }

    private static func seededQKNormWeight(headDim: Int, cursor: UInt64, dtype: DType) -> MLXArray {
        let ramp = (0 ..< headDim).map { dim -> Float in
            0.70 + 0.60 * Float(dim) / Float(Swift.max(1, headDim - 1))
        }
        let jitter = MLXRandom.normal([headDim], key: MLXRandom.key(cursor)).asType(.float32) * Float(0.05)
        return (MLXArray(ramp, [headDim]).asType(.float32) + jitter).asType(dtype)
    }

    private static func layerIndex(from key: String) -> Int? {
        let parts = key.split(separator: ".")
        guard parts.count > 2, parts[0] == "model", parts[1] == "layers" else { return nil }
        return Int(parts[2])
    }

    static func tokenBatch(batch: Int = 1, length: Int, vocabSize: Int, seedOffset: Int) -> MLXArray {
        var ids: [Int32] = []
        ids.reserveCapacity(batch * length)
        for row in 0 ..< batch {
            for col in 0 ..< length {
                let value = (seedOffset * 13 + row * 29 + col * 7 + 5) % vocabSize
                ids.append(Int32(value))
            }
        }
        return MLXArray(ids, [batch, length])
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        abs(lhs.asType(.float32) - rhs.asType(.float32)).max().item(Float.self)
    }

    static func cosineSimilarity(_ lhs: MLXArray, _ rhs: MLXArray) -> Double {
        let a = lhs.asType(.float32).asArray(Float.self)
        let b = rhs.asType(.float32).asArray(Float.self)
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for idx in a.indices {
            let av = Double(a[idx])
            let bv = Double(b[idx])
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        let denom = (normA * normB).squareRoot()
        guard denom > 0 else { return 0 }
        return dot / denom
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }

    static func assertExactParity(
        actual: MLXArray,
        reference: MLXArray,
        tolerance: Float,
        label: String
    ) {
        eval(actual, reference)
        #expect(actual.shape == reference.shape, "\(label): shape mismatch")
        let diff = maxAbsDiff(actual, reference)
        #expect(diff <= tolerance, "\(label): maxAbsDiff \(diff) > \(tolerance)")
        let exactTokens = arrayEqual(argMax(actual, axis: -1), argMax(reference, axis: -1)).item(Bool.self)
        #expect(exactTokens, "\(label): greedy token mismatch")
    }

    static func runPrefillAndDecode(
        model: LastKVModel,
        tokens: MLXArray,
        prefillCount: Int,
        cache: LastKVSequenceCache
    ) throws -> MLXArray {
        let total = tokens.dim(1)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(total - prefillCount + 1)
        outputs.append(try model.forward(inputIds: tokens[0..., 0 ..< prefillCount], cache: cache))
        for pos in prefillCount ..< total {
            outputs.append(try model.forward(inputIds: tokens[0..., pos ..< (pos + 1)], cache: cache))
        }
        return concatenated(outputs, axis: 1)
    }
}

@Suite("LastKVLiveWiringParityTests", .serialized)
struct LastKVLiveWiringParityTests {
    @Test(
        "Live LastKVModel prefill with fused Metal chunk-blend and post-RoPE QK-norm matches stock eager reference with native hits",
        arguments: [true, false]
    )
    func livePrefillMatchesStockReferenceWithNativeHits(useLlama3Scaling: Bool) throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: useLlama3Scaling, seed: useLlama3Scaling ? 178891 : 178892)
        model.train(false)
        let layers = model.config.numHiddenLayers
        let length = 2 * model.config.chunkSize + 3
        let inputIds = LastKVLiveWiringFixtures.tokenBatch(length: length, vocabSize: model.vocabularySize, seedOffset: 17)

        let reference = LastKVModelParityTests.eagerReferenceForward(model: model, inputIds: inputIds)
        let registry = NativeKernelStatusRegistry()
        let (liveLogits, stats) = try LastKVChunkBlendMetalKernel.withTelemetryScope(registry: registry) {
            try model.forward(inputIds: inputIds, cache: nil)
        }

        LastKVLiveWiringFixtures.assertExactParity(
            actual: liveLogits,
            reference: reference,
            tolerance: 2e-4,
            label: "livePrefill-llama3=\(useLlama3Scaling)"
        )
        #expect(stats.blendHits == 2 * layers)
        #expect(stats.qkNormHits == 6 * layers)
        #expect(stats.totalFallbacks == 0)
        let snap = registry.snapshot()
        #expect(snap.customKernelHits == stats.totalHits)
        #expect(snap.customKernelFallbacks == 0)
        #expect(snap.kernels.allSatisfy { $0.uses64BitOffsets })
    }

    @Test("Live LastKVModel single-token decode across chunk rollovers hits Metal kernels and matches stock reference")
    func liveSingleTokenDecodeMatchesStockReference() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178893)
        model.train(false)
        let chunk = model.config.chunkSize
        let layers = model.config.numHiddenLayers
        let total = 3 * chunk + 3
        let tokens = LastKVLiveWiringFixtures.tokenBatch(length: total, vocabSize: model.vocabularySize, seedOffset: 29)
        let reference = LastKVModelParityTests.eagerReferenceForward(model: model, inputIds: tokens)

        let cache = LastKVSequenceCache(configuration: model.config)
        let prefillCount = chunk + 1
        var chunks: [MLXArray] = []
        let prefillReg = NativeKernelStatusRegistry()
        let (prefillOut, prefillStats) = try LastKVChunkBlendMetalKernel.withTelemetryScope(registry: prefillReg) {
            try model.forward(inputIds: tokens[0..., 0 ..< prefillCount], cache: cache)
        }
        chunks.append(prefillOut)
        #expect(prefillStats.blendHits == layers)
        #expect(prefillStats.qkNormHits == 4 * layers)
        #expect(prefillStats.totalFallbacks == 0)

        for pos in prefillCount ..< total {
            let stepReg = NativeKernelStatusRegistry()
            let (stepOut, stepStats) = try LastKVChunkBlendMetalKernel.withTelemetryScope(registry: stepReg) {
                try model.forward(inputIds: tokens[0..., pos ..< (pos + 1)], cache: cache)
            }
            chunks.append(stepOut)
            #expect(stepStats.blendHits == layers)
            #expect(stepStats.qkNormHits == 2 * layers)
            #expect(stepStats.totalFallbacks == 0)
            #expect(stepReg.snapshot().customKernelFallbacks == 0)
        }
        #expect(cache.seenTokens == total)
        LastKVLiveWiringFixtures.assertExactParity(
            actual: concatenated(chunks, axis: 1),
            reference: reference,
            tolerance: 2e-4,
            label: "liveDecode"
        )
    }

    @Test("Live LastKVModel CPU device fallback matches GPU logits with explicit non-silent fallback telemetry")
    func liveCPUFallbackMatchesGPUWithZeroSilentFallback() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178894)
        model.train(false)
        let layers = model.config.numHiddenLayers
        let length = 2 * model.config.chunkSize + 3
        let inputIds = LastKVLiveWiringFixtures.tokenBatch(length: length, vocabSize: model.vocabularySize, seedOffset: 41)

        let (gpuLogits, gpuStats) = try LastKVChunkBlendMetalKernel.withTelemetryScope {
            let logits = try model.forward(inputIds: inputIds, cache: nil)
            eval(logits)
            return logits
        }
        let cpuRegistry = NativeKernelStatusRegistry()
        let (cpuLogits, cpuStats) = try LastKVChunkBlendMetalKernel.withTelemetryScope(registry: cpuRegistry) {
            try Device.withDefaultDevice(.cpu) {
                let logits = try model.forward(inputIds: inputIds, cache: nil)
                eval(logits)
                return logits
            }
        }

        #expect(gpuStats.blendHits == 2 * layers && gpuStats.qkNormHits == 6 * layers && gpuStats.totalFallbacks == 0)
        #expect(cpuStats.totalHits == 0 && cpuStats.blendFallbacks == 2 * layers && cpuStats.qkNormFallbacks == 6 * layers)
        #expect(cpuRegistry.snapshot().customKernelFallbacks == cpuStats.totalFallbacks)
        LastKVLiveWiringFixtures.assertExactParity(
            actual: gpuLogits,
            reference: cpuLogits,
            tolerance: 2e-4,
            label: "liveGPUVsCPUFallback"
        )
    }

    @Test("Live TokenIterator greedy generation hits fused Metal kernels and matches eager stock reference")
    func liveTokenIteratorHitsMetalKernels() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178895)
        model.train(false)
        var prefix = (0 ..< 9).map { Int32(2 + ($0 * 11) % (model.vocabularySize - 4)) }
        let params = GenerateParameters(maxTokens: 5, temperature: 0, prefill: .init(stepSize: 3))
        let cache = try model.newCache(parameters: params)
        let registry = NativeKernelStatusRegistry()
        let (generated, stats) = try LastKVChunkBlendMetalKernel.withTelemetryScope(registry: registry) {
            Array(try TokenIterator(input: LMInput(tokens: MLXArray(prefix)), model: model, cache: cache, parameters: params))
        }
        try #require(generated.count == 5)
        #expect(stats.blendHits > 0 && stats.qkNormHits > 0 && stats.totalFallbacks == 0)
        #expect(registry.snapshot().customKernelHits == stats.totalHits && registry.snapshot().customKernelFallbacks == 0)
        for token in generated {
            let ref = LastKVModelParityTests.eagerReferenceForward(model: model, inputIds: MLXArray(prefix, [1, prefix.count]))
            let expected = argMax(ref[0, -1], axis: -1).item(Int.self)
            #expect(token == expected)
            prefix.append(Int32(expected))
        }
    }
}

extension LastKVLiveWiringParityTests {
    @Test("Live LastKVModel with 8-bit and 4-bit LastKVDeepQuantizedBank produces finite low-error logits and hits Metal kernels")
    func liveQuantizedDeepBankEightBitAndFourBitVsFP16() throws {
        let model = try LastKVLiveWiringFixtures.makeQuantizableModel(headDim: 64, chunkSize: 4, dtype: .float16, seed: 178871)
        let chunk = model.config.chunkSize
        let total = 3 * chunk + 3
        let prefillCount = chunk + 2
        let tokens = LastKVLiveWiringFixtures.tokenBatch(length: total, vocabSize: model.vocabularySize, seedOffset: 73)

        let fp16Adapters = try model.newCache(parameters: GenerateParameters())
        let q8Adapters = try model.newCache(parameters: GenerateParameters(kvBits: 8))
        let q4Adapters = try model.newCache(parameters: GenerateParameters(kvBits: 4))
        let seqFP16 = try #require(try model.sequenceCache(fp16Adapters))
        let seq8 = try #require(try model.sequenceCache(q8Adapters))
        let seq4 = try #require(try model.sequenceCache(q4Adapters))
        #expect(!seqFP16.isDeepQuantized && seq8.isDeepQuantized && seq4.isDeepQuantized)

        let fp16Logits = try LastKVLiveWiringFixtures.runPrefillAndDecode(
            model: model, tokens: tokens, prefillCount: prefillCount, cache: seqFP16
        )
        let (q8Logits, stats8) = try LastKVChunkBlendMetalKernel.withTelemetryScope {
            try LastKVLiveWiringFixtures.runPrefillAndDecode(
                model: model, tokens: tokens, prefillCount: prefillCount, cache: seq8
            )
        }
        let (q4Logits, stats4) = try LastKVChunkBlendMetalKernel.withTelemetryScope {
            try LastKVLiveWiringFixtures.runPrefillAndDecode(
                model: model, tokens: tokens, prefillCount: prefillCount, cache: seq4
            )
        }
        eval(fp16Logits, q8Logits, q4Logits)

        #expect(LastKVLiveWiringFixtures.allFinite(fp16Logits))
        #expect(LastKVLiveWiringFixtures.allFinite(q8Logits))
        #expect(LastKVLiveWiringFixtures.allFinite(q4Logits))
        #expect(stats8.blendHits > 0 && stats8.qkNormHits > 0 && stats8.totalFallbacks == 0)
        #expect(stats4.blendHits > 0 && stats4.qkNormHits > 0 && stats4.totalFallbacks == 0)
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(q8Logits[0..., 0 ..< chunk, 0...], fp16Logits[0..., 0 ..< chunk, 0...]) == 0)
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(q4Logits[0..., 0 ..< chunk, 0...], fp16Logits[0..., 0 ..< chunk, 0...]) == 0)

        let tailFP16 = fp16Logits[0..., chunk..., 0...]
        let tailQ8 = q8Logits[0..., chunk..., 0...]
        let tailQ4 = q4Logits[0..., chunk..., 0...]
        let lInf8 = LastKVLiveWiringFixtures.maxAbsDiff(tailQ8, tailFP16)
        let lInf4 = LastKVLiveWiringFixtures.maxAbsDiff(tailQ4, tailFP16)
        let cos8 = LastKVLiveWiringFixtures.cosineSimilarity(tailQ8, tailFP16)
        let cos4 = LastKVLiveWiringFixtures.cosineSimilarity(tailQ4, tailFP16)
        #expect(lInf8 < 0.10 && cos8 > 0.995)
        #expect(lInf4 < 0.50 && cos4 > 0.97)
        #expect(lInf8 < lInf4 && cos8 > cos4)

        try assertQuantizedBankMetadataAndCompression(
            fp16: seqFP16, q8: (seq8, q8Adapters), q4: (seq4, q4Adapters), expectedDeepTokens: 3 * chunk
        )
    }

    private func assertQuantizedBankMetadataAndCompression(
        fp16: LastKVSequenceCache,
        q8: (seq: LastKVSequenceCache, adapters: [any KVCache]),
        q4: (seq: LastKVSequenceCache, adapters: [any KVCache]),
        expectedDeepTokens: Int
    ) throws {
        let bank8 = try #require(q8.seq.deepQuantizedBank)
        let bank4 = try #require(q4.seq.deepQuantizedBank)
        let fp16DeepBytes = ByteCount(Int64((fp16.deepKeys?.nbytes ?? 0) + (fp16.deepValues?.nbytes ?? 0)))
        #expect(q8.seq.deepKeys == nil && q8.seq.deepValues == nil)
        #expect(q4.seq.deepKeys == nil && q4.seq.deepValues == nil)
        #expect(bank8.tokenCount == expectedDeepTokens && bank4.tokenCount == expectedDeepTokens)
        #expect(bank4.liveByteCount < bank8.liveByteCount && bank8.liveByteCount < fp16DeepBytes)
        #expect(q8.adapters[0].metaState.last == "q8g64")
        #expect(q4.adapters[0].metaState.last == "q4g64")
        #expect(q8.adapters[0].innerState().count == 4)
        #expect(q8.adapters[q8.adapters.count - 1].innerState().count == 10)
        #expect(q8.adapters[q8.adapters.count - 1].state.count == 10)
    }

    @Test("newCache(parameters:) resolves legacy kvBits, kvScheme, typed affine KVCacheConfiguration, and strict groupSize checks")
    func newCacheResolvesQuantizedConfigurations() throws {
        let model64 = try LastKVLiveWiringFixtures.makeQuantizableModel(headDim: 64, chunkSize: 4, dtype: .float16, seed: 178872)
        let model32 = try LastKVLiveWiringFixtures.makeQuantizableModel(headDim: 32, chunkSize: 4, dtype: .float16, seed: 178873)

        let plain = try #require(try model64.sequenceCache(try model64.newCache(parameters: nil)))
        #expect(!plain.isDeepQuantized)

        let legacy4 = try #require(try model64.sequenceCache(try model64.newCache(parameters: GenerateParameters(kvBits: 4, kvGroupSize: 32))))
        #expect(legacy4.deepQuantSpec == (try LastKVDeepQuantSpec(bits: 4, groupSize: 32)))

        let scheme8 = try #require(try model64.sequenceCache(try model64.newCache(parameters: GenerateParameters(kvScheme: "affine8"))))
        #expect(scheme8.deepQuantSpec == (try LastKVDeepQuantSpec(bits: 8, groupSize: 64)))

        let typed8 = try #require(try model64.sequenceCache(try model64.newCache(
            parameters: GenerateParameters(kvCache: KVCacheConfiguration(strategy: .affine(try .init(bits: 8, groupSize: 32))))
        )))
        #expect(typed8.deepQuantSpec == (try LastKVDeepQuantSpec(bits: 8, groupSize: 32)))

        let badStrict = GenerateParameters(kvCache: KVCacheConfiguration(strategy: .affine(try .init(bits: 4, groupSize: 128))))
        #expect(throws: BasaltError.self) { _ = try model64.newCache(parameters: badStrict) }

        var partial = badStrict
        partial.kvCache?.compatibility = .allowPartial
        let fallback = try #require(try model64.sequenceCache(try model64.newCache(parameters: partial)))
        #expect(!fallback.isDeepQuantized)

        let fitted32 = try #require(try model32.sequenceCache(try model32.newCache(parameters: GenerateParameters(kvBits: 4))))
        #expect(fitted32.deepQuantSpec == (try LastKVDeepQuantSpec(bits: 4, groupSize: 32)))
    }
}

extension LastKVLiveWiringParityTests {
    @Test(
        "Quantized LastKVSequenceCache trim, offset, PromptCache snapshot, and cross-boundary fork stay exact and isolated",
        arguments: [4, 8]
    )
    func quantizedCacheTrimCopySnapshotAndForkIsolation(bits: Int) throws {
        let model = try LastKVLiveWiringFixtures.makeQuantizableModel(headDim: 64, chunkSize: 4, dtype: .float16, seed: 178874)
        let adapters = try model.newCache(parameters: GenerateParameters(kvBits: bits))
        let sequence = try #require(try model.sequenceCache(adapters))
        let prefix = LastKVLiveWiringFixtures.tokenBatch(length: 11, vocabSize: model.vocabularySize, seedOffset: 88)
        let beforeTrim = try model.forward(inputIds: prefix, cache: sequence)
        eval(beforeTrim)

        #expect(adapters.allSatisfy { $0.offset == 11 && $0.isTrimmable })
        #expect(sequence.deepTokenCount == 8)
        #expect(trimPromptCache(adapters, numTokens: 4) == 0)
        #expect(sequence.seenTokens == 11 && sequence.deepTokenCount == 8)

        #expect(trimPromptCache(adapters, numTokens: 2) == 2)
        #expect(adapters.allSatisfy { $0.offset == 9 })
        #expect(sequence.deepTokenCount == 8)

        let replayed = try model.forward(inputIds: prefix[0..., 9 ..< 11], cache: sequence)
        eval(replayed)
        #expect(adapters.allSatisfy { $0.offset == 11 })
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(replayed, beforeTrim[0..., 9 ..< 11, 0...]) <= 5e-3)

        let prompt = PromptCache(adapters)
        try #require(prompt.isHybrid)
        let frozen = prompt.snapshot(at: 11, state: nil)
        try #require(frozen.isSnapshot(of: 11))
        #expect(!frozen.isSnapshot(of: 10))

        let forkSeq = try #require(try model.sequenceCache(frozen.layers))
        let origBank = try #require(sequence.deepQuantizedBank)
        let forkBank = try #require(forkSeq.deepQuantizedBank)
        #expect(forkSeq !== sequence && forkBank !== origBank)

        let forkTail = LastKVLiveWiringFixtures.tokenBatch(length: 6, vocabSize: model.vocabularySize, seedOffset: 101)
        let forkOut = try model.forward(inputIds: forkTail, cache: forkSeq)
        eval(forkOut)
        #expect(LastKVLiveWiringFixtures.allFinite(forkOut))
        #expect(forkSeq.seenTokens == 17 && forkBank.tokenCount == 16)
        #expect(sequence.seenTokens == 11 && origBank.tokenCount == 8)

        let origTail = LastKVLiveWiringFixtures.tokenBatch(length: 5, vocabSize: model.vocabularySize, seedOffset: 202)
        let origOut = try model.forward(inputIds: origTail, cache: sequence)
        let freshAdapters = try model.newCache(parameters: GenerateParameters(kvBits: bits))
        let freshSeq = try #require(try model.sequenceCache(freshAdapters))
        let fullInputs = concatenated([prefix, origTail], axis: 1)
        let freshOut = try model.forward(inputIds: fullInputs, cache: freshSeq)
        eval(origOut, freshOut)
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(origOut, freshOut[0..., 11..., 0...]) <= 5e-3)
    }

    @Test("Quantized LastKVSequenceCache beam reorder and TokenIterator generation hold across chunk boundaries")
    func quantizedBeamReorderAndTokenIterator() throws {
        let model = try LastKVLiveWiringFixtures.makeQuantizableModel(headDim: 64, chunkSize: 4, dtype: .float16, seed: 178875)
        let batchPrefix = LastKVLiveWiringFixtures.tokenBatch(batch: 2, length: 10, vocabSize: model.vocabularySize, seedOffset: 303)
        let batchNext = LastKVLiveWiringFixtures.tokenBatch(batch: 2, length: 3, vocabSize: model.vocabularySize, seedOffset: 404)

        let quantAdapters = try model.newCache(parameters: GenerateParameters(kvBits: 4))
        let quantSeq = try #require(try model.sequenceCache(quantAdapters))
        _ = try model.forward(inputIds: batchPrefix, cache: quantSeq)
        try quantSeq.reorder(beamIndices: MLXArray([Int32(1), Int32(0)]))
        let reorderedOut = try model.forward(inputIds: batchNext, cache: quantSeq)

        let row1Seq = try #require(try model.sequenceCache(try model.newCache(parameters: GenerateParameters(kvBits: 4))))
        _ = try model.forward(inputIds: batchPrefix[1 ..< 2, 0...], cache: row1Seq)
        let row1Out = try model.forward(inputIds: batchNext[0 ..< 1, 0...], cache: row1Seq)
        let swappedSeq = try #require(try model.sequenceCache(try model.newCache(parameters: GenerateParameters(kvBits: 4))))
        let swappedPrefix = batchPrefix.take(MLXArray([Int32(1), Int32(0)]), axis: 0)
        _ = try model.forward(inputIds: swappedPrefix, cache: swappedSeq)
        let swappedOut = try model.forward(inputIds: batchNext, cache: swappedSeq)
        eval(reorderedOut, row1Out, swappedOut)
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(reorderedOut, swappedOut) == 0.0)
        let reorderedRow0VsSingle = LastKVLiveWiringFixtures.maxAbsDiff(reorderedOut[0 ..< 1, 0..., 0...], row1Out)
        let swappedRow0VsSingle = LastKVLiveWiringFixtures.maxAbsDiff(swappedOut[0 ..< 1, 0..., 0...], row1Out)
        #expect(reorderedRow0VsSingle == swappedRow0VsSingle)
        #expect(reorderedRow0VsSingle <= 3.5e-2)

        let q8Seq = try #require(try model.sequenceCache(try model.newCache(parameters: GenerateParameters(kvBits: 8))))
        _ = try model.forward(inputIds: batchPrefix, cache: q8Seq)
        try q8Seq.reorder(beamIndices: MLXArray([Int32(1), Int32(0)]))
        let q8Reordered = try model.forward(inputIds: batchNext, cache: q8Seq)
        let q8SwappedSeq = try #require(try model.sequenceCache(try model.newCache(parameters: GenerateParameters(kvBits: 8))))
        _ = try model.forward(inputIds: swappedPrefix, cache: q8SwappedSeq)
        let q8Swapped = try model.forward(inputIds: batchNext, cache: q8SwappedSeq)
        let q8SingleSeq = try #require(try model.sequenceCache(try model.newCache(parameters: GenerateParameters(kvBits: 8))))
        _ = try model.forward(inputIds: batchPrefix[1 ..< 2, 0...], cache: q8SingleSeq)
        let q8Row1 = try model.forward(inputIds: batchNext[0 ..< 1, 0...], cache: q8SingleSeq)
        eval(q8Reordered, q8Swapped, q8Row1)
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(q8Reordered, q8Swapped) == 0.0)
        #expect(
            LastKVLiveWiringFixtures.maxAbsDiff(q8Reordered[0 ..< 1, 0..., 0...], q8Row1)
                == LastKVLiveWiringFixtures.maxAbsDiff(q8Swapped[0 ..< 1, 0..., 0...], q8Row1)
        )
        #expect(LastKVLiveWiringFixtures.maxAbsDiff(q8Reordered[0 ..< 1, 0..., 0...], q8Row1) <= 1e-2)

        let promptIds = (0 ..< 7).map { Int32(3 + ($0 * 13) % (model.vocabularySize - 6)) }
        let params = GenerateParameters(maxTokens: 6, kvBits: 8, temperature: 0, prefill: .init(stepSize: 3))
        let iterCache = try model.newCache(parameters: params)
        let iterSeq = try #require(try model.sequenceCache(iterCache))
        let generated = Array(try TokenIterator(input: LMInput(tokens: MLXArray(promptIds)), model: model, cache: iterCache, parameters: params))
        try #require(generated.count == 6)
        #expect(generated.allSatisfy { (0 ..< model.vocabularySize).contains($0) })
        #expect(iterSeq.isDeepQuantized && iterSeq.deepTokenCount == 12)
        #expect(iterCache.allSatisfy { $0.offset == promptIds.count + generated.count })
    }
}
