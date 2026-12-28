@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("LastKVModelParityTests", .serialized)
package struct LastKVModelParityTests {
    package static func eagerReferenceForward(
        model: LastKVModel,
        inputIds: MLXArray
    ) -> MLXArray {
        LastKVEagerReference.forward(model: model, inputIds: inputIds, preRopeQKNorm: false)
    }

    @Test("Expected checkpoint keys match the exact 419-tensor 8B layout, module graph, and strict validator")
    func checkpointKeysMatchExact419LayoutAndRejectDrift() throws {
        let marin8B = try LastKVParityFixtures.decodeConfig(LastKVParityFixtures.marin8BConfigJSON)
        let expected8B = LastKVModel.expectedTensorKeys(for: marin8B)
        #expect(expected8B.count == 419)
        try LastKVModel.validateCheckpointKeys(expected8B, config: marin8B)

        var missingAlpha = expected8B
        missingAlpha.remove("model.layers.17.self_attn.prev_chunk_alphas")
        #expect(throws: BasaltError.self) {
            try LastKVModel.validateCheckpointKeys(missingAlpha, config: marin8B)
        }

        var missingScale = expected8B
        missingScale.remove("model.layers.31.self_attn.deep_v_scale")
        #expect(throws: BasaltError.self) {
            try LastKVModel.validateCheckpointKeys(missingScale, config: marin8B)
        }

        var missingHead = expected8B
        missingHead.remove("lm_head.weight")
        #expect(throws: BasaltError.self) {
            try LastKVModel.validateCheckpointKeys(missingHead, config: marin8B)
        }

        var extraTensor = expected8B
        extraTensor.insert("model.layers.0.self_attn.rotary_emb.inv_freq")
        #expect(throws: BasaltError.self) {
            try LastKVModel.validateCheckpointKeys(extraTensor, config: marin8B)
        }

        let tiny = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178801)
        let actualKeys = Set(tiny.parameters().flattened().map(\.0))
        #expect(actualKeys == LastKVModel.expectedTensorKeys(for: tiny.config))
        try LastKVModel.validateCheckpointKeys(actualKeys, config: tiny.config)
    }

    @Test(
        "Full-prefix forward matches independent eager reference across chunk boundaries with Llama-3 and standard RoPE",
        arguments: [true, false]
    )
    func fullPrefixParityAgainstIndependentEagerReference(_ useLlama3Scaling: Bool) throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: useLlama3Scaling, seed: useLlama3Scaling ? 178810 : 178820)
        let c = model.config.chunkSize
        let lengths = [1, c - 1, c, c + 1, 2 * c, 2 * c + 5, 3 * c + 2]
        for length in lengths {
            let inputIds = Self.tokenBatch(batch: 1, length: length, vocabSize: model.vocabularySize, seedOffset: length)
            let actual = try model.forward(inputIds: inputIds, cache: nil)
            let reference = Self.eagerReferenceForward(model: model, inputIds: inputIds)
            Self.assertParity(actual: actual, reference: reference, tolerance: 2e-4, label: "full-T\(length)-llama3=\(useLlama3Scaling)")
        }
    }

    @Test("Chunk-split prefill, mid-chunk partial prefill, and 1-by-1 decode match eager reference across all boundaries")
    func chunkSplitAndIrregularIncrementalDecodeMatchEagerReference() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178830)
        let c = model.config.chunkSize
        let lengths = [1, c - 1, c, c + 1, 2 * c, 2 * c + 5, 3 * c + 2]
        let irregularSpans = [2, 3, 2, 1, 4, 2, 1]
        for length in lengths {
            let tokens = Self.tokenBatch(batch: 1, length: length, vocabSize: model.vocabularySize, seedOffset: 100 + length)
            let reference = Self.eagerReferenceForward(model: model, inputIds: tokens)

            let fullCache = LastKVSequenceCache(configuration: model.config)
            let fullLogits = try model.forward(inputIds: tokens, cache: fullCache)
            #expect(fullCache.seenTokens == length)
            Self.assertParity(actual: fullLogits, reference: reference, tolerance: 2e-4, label: "fullCache-T\(length)")

            let stepByStep = try Self.runScheduledSteps(model: model, tokens: tokens, spans: Array(repeating: 1, count: length))
            Self.assertParity(actual: stepByStep, reference: reference, tolerance: 2e-4, label: "oneByOne-T\(length)")
            Self.assertParity(actual: stepByStep, reference: fullLogits, tolerance: 2e-4, label: "oneByOneVsFull-T\(length)")

            let irregular = try Self.runScheduledSteps(model: model, tokens: tokens, spans: Self.clippedSpans(irregularSpans, total: length))
            Self.assertParity(actual: irregular, reference: reference, tolerance: 2e-4, label: "irregular-T\(length)")
            Self.assertParity(actual: irregular, reference: fullLogits, tolerance: 2e-4, label: "irregularVsFull-T\(length)")
        }
    }

    @Test("Pre-RoPE QK-norm measurably diverges from LastKV post-RoPE QK-norm on non-uniform norm weights")
    func preRopeQKNormDivergesFromPostRopeQKNormRegression() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178840)
        let length = 2 * model.config.chunkSize + 2
        let tokens = Self.tokenBatch(batch: 1, length: length, vocabSize: model.vocabularySize, seedOffset: 400)
        let modelLogits = try model.forward(inputIds: tokens, cache: nil)
        let postRopeReference = LastKVEagerReference.forward(model: model, inputIds: tokens, preRopeQKNorm: false)
        let preRopeReference = LastKVEagerReference.forward(model: model, inputIds: tokens, preRopeQKNorm: true)
        eval(modelLogits, postRopeReference, preRopeReference)

        let postDiff = MLX.abs(modelLogits.asType(.float32) - postRopeReference.asType(.float32)).max().item(Float.self)
        let preDiff = MLX.abs(modelLogits.asType(.float32) - preRopeReference.asType(.float32)).max().item(Float.self)
        let orderDiff = MLX.abs(postRopeReference.asType(.float32) - preRopeReference.asType(.float32)).max().item(Float.self)
        #expect(postDiff <= 2e-4)
        #expect(preDiff > 1e-2)
        #expect(orderDiff > 1e-2)
    }

    @Test("prev_chunk_alphas and deep_v_scale leave chunk 0 unchanged and actively govern cross-chunk logits")
    func deepVScaleAndPrevChunkAlphasInfluenceCrossChunkLogits() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178850)
        let c = model.config.chunkSize
        let tokens = Self.tokenBatch(batch: 1, length: 2 * c + 2, vocabSize: model.vocabularySize, seedOffset: 500)
        let baseline = try model.forward(inputIds: tokens, cache: nil)
        eval(baseline)

        let alphaModel = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178850)
        try alphaModel.update(
            parameters: ModuleParameters.unflattened([
                "model.layers.0.self_attn.prev_chunk_alphas": MLXArray([Float(3.5), Float(-3.5)], [2])
            ]),
            verify: [.noUnusedKeys, .shapeMismatch]
        )
        let alphaLogits = try alphaModel.forward(inputIds: tokens, cache: nil)
        eval(alphaLogits)
        let alphaPreDiff = MLX.abs(alphaLogits[0..., ..<c, 0...] - baseline[0..., ..<c, 0...]).max().item(Float.self)
        let alphaPostDiff = MLX.abs(alphaLogits[0..., c..., 0...] - baseline[0..., c..., 0...]).max().item(Float.self)
        #expect(alphaPreDiff == 0)
        #expect(alphaPostDiff > 1e-3)

        let scaleModel = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178850)
        try scaleModel.update(
            parameters: ModuleParameters.unflattened([
                "model.layers.0.self_attn.deep_v_scale": MLXArray([Float(2.75), Float(0.2)], [2])
            ]),
            verify: [.noUnusedKeys, .shapeMismatch]
        )
        let scaleLogits = try scaleModel.forward(inputIds: tokens, cache: nil)
        eval(scaleLogits)
        let scalePreDiff = MLX.abs(scaleLogits[0..., ..<c, 0...] - baseline[0..., ..<c, 0...]).max().item(Float.self)
        let scalePostDiff = MLX.abs(scaleLogits[0..., c..., 0...] - baseline[0..., c..., 0...]).max().item(Float.self)
        #expect(scalePreDiff == 0)
        #expect(scalePostDiff > 1e-3)
    }

    @Test("Reject incompatible and unfinished LastKV chunks before advancing any layer")
    func rejectIncompatibleCacheBeforeAppend() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: false, seed: 178861)
        let config = model.config
        let ids = Self.tokenBatch(batch: 1, length: config.chunkSize, vocabSize: model.vocabularySize, seedOffset: 32)
        let wrong = try LastKVSequenceCache(numLayers: config.numHiddenLayers, chunkSize: config.chunkSize + 1)
        #expect(throws: BasaltError.self) { _ = try model.forward(inputIds: ids, cache: wrong) }
        #expect(wrong.seenTokens == 0)
        #expect(wrong.physicalRowCount() == 0)

        let pending = LastKVSequenceCache(configuration: config)
        let kv = MLXArray.zeros([1, config.numKeyValueHeads, 1, config.headDim])
        _ = try pending.appendCurrent(layerIndex: 1, keys: kv, values: kv)
        #expect(throws: BasaltError.self) { _ = try model.forward(inputIds: ids, cache: pending) }
        #expect(pending.seenTokens == 0)
        #expect(pending.physicalRowCount() == 1)
        #expect(pending.currentKeys[0] == nil)
        #expect(pending.currentKeys[1] === kv)
        #expect(pending.currentValues[1] === kv)
    }

    @Test("Batched sequences match eager reference and invalid inputs fail closed without mutating cache")
    func batchedSequencesAndInvalidInputGuards() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178860)
        let length = 2 * model.config.chunkSize + 3
        let batchTokens = Self.tokenBatch(batch: 2, length: length, vocabSize: model.vocabularySize, seedOffset: 600)
        let actual = try model.forward(inputIds: batchTokens, cache: nil)
        let reference = Self.eagerReferenceForward(model: model, inputIds: batchTokens)
        Self.assertParity(actual: actual, reference: reference, tolerance: 2e-4, label: "batch2-T\(length)")

        let cache = LastKVSequenceCache(configuration: model.config)
        #expect(throws: BasaltError.self) {
            _ = try model.forward(inputIds: MLXArray([Int32(1), Int32(2)]), cache: cache)
        }
        #expect(throws: BasaltError.self) {
            _ = try model.forward(inputIds: MLXArray.zeros([1, 0], dtype: .int32), cache: cache)
        }
        let tooLong = Self.tokenBatch(batch: 1, length: model.config.maxPositionEmbeddings + 1, vocabSize: model.vocabularySize, seedOffset: 700)
        #expect(throws: BasaltError.self) {
            _ = try model.forward(inputIds: tooLong, cache: cache)
        }
        #expect(cache.seenTokens == 0)

        let data = Data(TinyModel.Family.lastKV.config.utf8)
        let fromData = try LastKVModel(configurationData: data)
        #expect(fromData.vocabularySize == 256)
        #expect(fromData.loraLayers.count == 3)
    }
}

private enum LastKVParityFixtures {
    static var marin8BConfigJSON: [String: Any] {
        [
            "model_type": LastKVConfiguration.modelType,
            "architectures": [LastKVConfiguration.architecture],
            "akv254_kv_mode": "reusekv",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_hidden_layers": 32,
            "max_position_embeddings": 262144,
            "chunk_size": 1024,
            "v_gap": 95,
            "vocab_size": 128256,
            "rms_norm_eps": 1e-5,
            "use_qk_norm": true,
            "use_nope": false,
            "deep_kv_rescale": true,
            "deep_rescale_mode": "v",
            "deep_scale_frozen": false,
            "rope_theta": 500000,
            "rope_scaling": [
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            ]
        ]
    }

    static func decodeConfig(_ json: [String: Any]) throws -> LastKVConfiguration {
        let data = try JSONSerialization.data(withJSONObject: json)
        return try JSONDecoder().decode(LastKVConfiguration.self, from: data)
    }
}

private extension LastKVModelParityTests {
    static func tokenBatch(batch: Int, length: Int, vocabSize: Int, seedOffset: Int) -> MLXArray {
        var ids: [Int32] = []
        ids.reserveCapacity(batch * length)
        for row in 0 ..< batch {
            for col in 0 ..< length {
                let value = (seedOffset * 13 + row * 29 + col * 7 + 3) % vocabSize
                ids.append(Int32(value))
            }
        }
        return MLXArray(ids).reshaped(batch, length)
    }

    static func clippedSpans(_ pattern: [Int], total: Int) -> [Int] {
        var result: [Int] = []
        var consumed = 0
        var index = 0
        while consumed < total {
            let span = Swift.min(pattern[index % pattern.count], total - consumed)
            result.append(span)
            consumed += span
            index += 1
        }
        return result
    }

    static func runScheduledSteps(
        model: LastKVModel,
        tokens: MLXArray,
        spans: [Int]
    ) throws -> MLXArray {
        let cache = LastKVSequenceCache(configuration: model.config)
        var outputs: [MLXArray] = []
        var offset = 0
        for span in spans {
            let slice = tokens[0..., offset ..< (offset + span)]
            outputs.append(try model.forward(inputIds: slice, cache: cache))
            offset += span
        }
        #expect(cache.seenTokens == tokens.dim(1))
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }

    static func assertParity(
        actual: MLXArray,
        reference: MLXArray,
        tolerance: Float,
        label: String
    ) {
        eval(actual, reference)
        #expect(actual.shape == reference.shape, "\(label): shape mismatch")
        let maxDiff = MLX.abs(actual.asType(.float32) - reference.asType(.float32)).max().item(Float.self)
        #expect(maxDiff <= tolerance, "\(label): maxDiff=\(maxDiff) > \(tolerance)")
        let exactTokens = arrayEqual(argMax(actual, axis: -1), argMax(reference, axis: -1)).item(Bool.self)
        #expect(exactTokens, "\(label): greedy argmax mismatch")
    }
}

private enum LastKVEagerReference {
    struct State {
        var deepK: MLXArray?
        var deepV: MLXArray?
        var prevK: [MLXArray?]
        var prevV: [MLXArray?]
    }

    struct LayerInput {
        let layerIdx: Int
        let start: Int
        let invFreq: MLXArray
        let config: LastKVConfiguration
        let preRopeQKNorm: Bool
    }

    static func forward(
        model: LastKVModel,
        inputIds: MLXArray,
        preRopeQKNorm: Bool
    ) -> MLXArray {
        let config = model.config
        let hidden = model.model.embedTokens(inputIds)
        let total = inputIds.dim(1)
        let chunkSize = config.chunkSize
        let numLayers = config.numHiddenLayers
        let invFreq = inverseFrequencies(config)
        var state = State(
            deepK: nil,
            deepV: nil,
            prevK: Array(repeating: nil, count: numLayers),
            prevV: Array(repeating: nil, count: numLayers)
        )
        var outputs: [MLXArray] = []
        var start = 0
        while start < total {
            let take = Swift.min(chunkSize, total - start)
            var chunk = hidden[0..., start ..< (start + take), 0...]
            var currentK: [MLXArray] = []
            var currentV: [MLXArray] = []
            for layerIdx in 0 ..< numLayers {
                let layer = model.model.layers[layerIdx]
                let layerIn = LayerInput(
                    layerIdx: layerIdx,
                    start: start,
                    invFreq: invFreq,
                    config: config,
                    preRopeQKNorm: preRopeQKNorm
                )
                let attnIn = rmsNorm(chunk, weight: layer.inputLayerNorm.weight, eps: config.rmsNormEps)
                let (attnOut, k, v) = eagerAttention(layer.selfAttn, hidden: attnIn, input: layerIn, state: state)
                currentK.append(k)
                currentV.append(v)
                chunk = chunk + attnOut
                let mlpIn = rmsNorm(chunk, weight: layer.postAttentionLayerNorm.weight, eps: config.rmsNormEps)
                chunk = chunk + layer.mlp(mlpIn)
            }
            outputs.append(chunk)
            if (start + take) % chunkSize == 0 {
                let lastK = currentK[numLayers - 1]
                let lastV = currentV[numLayers - 1]
                state.deepK = state.deepK.map { concatenated([$0, lastK], axis: 2) } ?? lastK
                state.deepV = state.deepV.map { concatenated([$0, lastV], axis: 2) } ?? lastV
                state.prevK = currentK.map(Optional.some)
                state.prevV = currentV.map(Optional.some)
            }
            start += take
        }
        let joined = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
        return model.lmHead(rmsNorm(joined, weight: model.model.norm.weight, eps: config.rmsNormEps))
    }

    private static func eagerAttention(
        _ attn: LastKVAttention,
        hidden: MLXArray,
        input: LayerInput,
        state: State
    ) -> (MLXArray, MLXArray, MLXArray) {
        let batch = hidden.dim(0)
        let take = hidden.dim(1)
        let config = input.config
        var q = attn.qProj(hidden).reshaped(batch, take, config.numAttentionHeads, config.headDim).transposed(0, 2, 1, 3)
        var k = attn.kProj(hidden).reshaped(batch, take, config.numKeyValueHeads, config.headDim).transposed(0, 2, 1, 3)
        let v = attn.vProj(hidden).reshaped(batch, take, config.numKeyValueHeads, config.headDim).transposed(0, 2, 1, 3)
        if input.preRopeQKNorm {
            q = applyRoPE(rmsNorm(q, weight: attn.qNorm.weight, eps: config.rmsNormEps), invFreq: input.invFreq, offset: input.start)
            k = applyRoPE(rmsNorm(k, weight: attn.kNorm.weight, eps: config.rmsNormEps), invFreq: input.invFreq, offset: input.start)
        } else {
            q = rmsNorm(applyRoPE(q, invFreq: input.invFreq, offset: input.start), weight: attn.qNorm.weight, eps: config.rmsNormEps)
            k = rmsNorm(applyRoPE(k, invFreq: input.invFreq, offset: input.start), weight: attn.kNorm.weight, eps: config.rmsNormEps)
        }
        let (fullK, fullV) = threeZoneKV(attn: attn, k: k, v: v, input: input, state: state)
        let groups = config.numAttentionHeads / config.numKeyValueHeads
        let kExp = groups > 1 ? repeated(fullK, count: groups, axis: 1) : fullK
        let vExp = groups > 1 ? repeated(fullV, count: groups, axis: 1) : fullV
        var scores = matmul(q.asType(.float32), kExp.asType(.float32).swappedAxes(-1, -2)) * (1 / Float(config.headDim).squareRoot())
        if take > 1 {
            let keyLen = fullK.dim(2)
            let qPos = MLXArray(Int32(keyLen - take) ..< Int32(keyLen)).expandedDimensions(axis: 1)
            let kPos = MLXArray(Int32(0) ..< Int32(keyLen)).expandedDimensions(axis: 0)
            scores = MLX.where(kPos .<= qPos, scores, MLXArray(-Float.infinity))
        }
        let probs = softmax(scores, axis: -1, precise: true).asType(v.dtype)
        let attended = matmul(probs, vExp).transposed(0, 2, 1, 3).reshaped(batch, take, config.numAttentionHeads * config.headDim)
        return (attn.oProj(attended), k, v)
    }

    private static func threeZoneKV(
        attn: LastKVAttention,
        k: MLXArray,
        v: MLXArray,
        input: LayerInput,
        state: State
    ) -> (MLXArray, MLXArray) {
        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        if let dk = state.deepK,
           let dv = state.deepV,
           let pk = state.prevK[input.layerIdx],
           let pv = state.prevV[input.layerIdx] {
            let oldLen = dk.dim(2) - input.config.chunkSize
            let vScale = attn.deepVScale.asType(v.dtype).reshaped(1, -1, 1, 1)
            if oldLen > 0 {
                kParts.append(dk[0..., 0..., ..<oldLen, 0...])
                vParts.append(dv[0..., 0..., ..<oldLen, 0...] * vScale)
            }
            let alpha = sigmoid(attn.prevChunkAlphas).asType(k.dtype).reshaped(1, -1, 1, 1)
            let oneMinus = MLXArray(Float(1)).asType(k.dtype) - alpha
            kParts.append(alpha * dk[0..., 0..., oldLen..., 0...] + oneMinus * pk)
            vParts.append(alpha * (dv[0..., 0..., oldLen..., 0...] * vScale) + oneMinus * pv)
        }
        kParts.append(k)
        vParts.append(v)
        if kParts.count == 1 {
            return (kParts[0], vParts[0])
        }
        return (concatenated(kParts, axis: 2), concatenated(vParts, axis: 2))
    }

    private static func inverseFrequencies(_ config: LastKVConfiguration) -> MLXArray {
        let half = config.headDim / 2
        var invFreqs: [Float] = []
        invFreqs.reserveCapacity(half)
        for idx in 0 ..< half {
            var inv = Float(1.0 / Foundation.pow(Double(config.ropeTheta), Double(2 * idx) / Double(config.headDim)))
            if let scaling = config.ropeScaling {
                let oldLen = Float(scaling.originalMaxPositionEmbeddings)
                let lowWavelen = oldLen / scaling.lowFreqFactor
                let highWavelen = oldLen / scaling.highFreqFactor
                let wavelen = 2 * Float.pi / inv
                if wavelen > lowWavelen {
                    inv /= scaling.factor
                } else if wavelen >= highWavelen {
                    let smooth = (oldLen / wavelen - scaling.lowFreqFactor) / (scaling.highFreqFactor - scaling.lowFreqFactor)
                    inv = (1 - smooth) * inv / scaling.factor + smooth * inv
                }
            }
            invFreqs.append(inv)
        }
        return MLXArray(invFreqs, [half]).asType(.float32)
    }

    private static func applyRoPE(_ x: MLXArray, invFreq: MLXArray, offset: Int) -> MLXArray {
        let take = x.dim(2)
        let half = x.dim(3) / 2
        let positions = MLXArray(Int32(offset) ..< Int32(offset + take)).asType(.float32).expandedDimensions(axis: 1)
        let angles = positions * invFreq.expandedDimensions(axis: 0)
        let cosVal = MLX.cos(angles).reshaped(1, 1, take, half)
        let sinVal = MLX.sin(angles).reshaped(1, 1, take, half)
        let xf = x.asType(.float32)
        let x1 = xf[.ellipsis, ..<half]
        let x2 = xf[.ellipsis, half...]
        let rotated = concatenated([x1 * cosVal - x2 * sinVal, x2 * cosVal + x1 * sinVal], axis: -1)
        return rotated.asType(x.dtype)
    }

    private static func rmsNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let variance = (xf * xf).mean(axis: -1, keepDims: true)
        let normed = xf * MLX.rsqrt(variance + eps)
        return (normed * weight.asType(.float32)).asType(x.dtype)
    }
}
