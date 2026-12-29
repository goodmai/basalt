import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class LastKVAttention: Module {
    let layerIdx: Int
    let numHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let scale: Float
    let rope: any RoPELayer

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ParameterInfo(key: "prev_chunk_alphas") var prevChunkAlphas: MLXArray
    @ParameterInfo(key: "deep_v_scale") var deepVScale: MLXArray

    init(_ config: LastKVConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.numKeyValueHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = 1 / Float(config.headDim).squareRoot()
        self.rope = Self.makeRope(config)
        let qDims = config.numAttentionHeads * config.headDim
        let kvDims = config.numKeyValueHeads * config.headDim
        self._qProj.wrappedValue = Linear(config.hiddenSize, qDims, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenSize, kvDims, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenSize, kvDims, bias: false)
        self._oProj.wrappedValue = Linear(qDims, config.hiddenSize, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: config.headDim, eps: config.rmsNormEps)
        self._prevChunkAlphas.wrappedValue = MLXArray.zeros([config.numKeyValueHeads], dtype: .float32)
        let initialScales = config.deepVScale(forLayer: layerIdx) ?? Array(repeating: Float(1), count: config.numKeyValueHeads)
        self._deepVScale.wrappedValue = MLXArray(initialScales, [config.numKeyValueHeads]).asType(.float32)
    }

    static func makeRope(_ config: LastKVConfiguration) -> any RoPELayer {
        let scalingConfig: [String: StringOrNumber]? = config.ropeScaling.map { scaling in
            [
                "rope_type": .string(scaling.ropeType),
                "factor": .float(scaling.factor),
                "low_freq_factor": .float(scaling.lowFreqFactor),
                "high_freq_factor": .float(scaling.highFreqFactor),
                "original_max_position_embeddings": .int(scaling.originalMaxPositionEmbeddings)
            ]
        }
        return initializeRope(
            dims: config.headDim,
            base: config.ropeTheta,
            traditional: false,
            scalingConfig: scalingConfig,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    static func attentionMask(
        queryLength: Int,
        keyLength: Int
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if queryLength == 1 {
            return .none
        }
        if queryLength == keyLength {
            return .causal
        }
        return .array(createCausalMask(n: queryLength, offset: keyLength - queryLength))
    }

    func forward(
        _ x: MLXArray,
        offset: Int,
        cache: LastKVSequenceCache,
        deepSlices: LastKVDeepSlices? = nil
    ) throws(BasaltError) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let rawQueries = qProj(x).reshaped(batch, length, numHeads, headDim).transposed(0, 2, 1, 3)
        let rawKeys = kProj(x).reshaped(batch, length, numKeyValueHeads, headDim).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(batch, length, numKeyValueHeads, headDim).transposed(0, 2, 1, 3)
        let ropeOffset: RoPEOffset = .scalar(offset)
        let rotatedQueries = applyRotaryPosition(rope, to: rawQueries, offset: ropeOffset)
        let rotatedKeys = applyRotaryPosition(rope, to: rawKeys, offset: ropeOffset)
        let queries = training
            ? qNorm(rotatedQueries)
            : LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: rotatedQueries, weight: qNorm.weight, eps: qNorm.eps)
        let keys = training
            ? kNorm(rotatedKeys)
            : LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: rotatedKeys, weight: kNorm.weight, eps: kNorm.eps)
        let (fullKeys, fullValues) = try assembleKV(
            keys: keys,
            values: values,
            cache: cache,
            deepSlices: deepSlices
        )
        let mask = Self.attentionMask(queryLength: length, keyLength: fullKeys.dim(2))
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: fullKeys,
            values: fullValues,
            scale: scale,
            mask: mask
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, numHeads * headDim))
    }

    private func scaleDeepValues(_ values: MLXArray) -> MLXArray {
        values * deepVScale.asType(values.dtype).reshaped(1, -1, 1, 1)
    }

    private func blendedPreviousChunk(
        prevDeep: (keys: MLXArray, values: MLXArray),
        cache: LastKVSequenceCache
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray) {
        guard layerIdx < cache.previousKeys.count,
              layerIdx < cache.previousValues.count,
              let prevKeys = cache.previousKeys[layerIdx],
              let prevValues = cache.previousValues[layerIdx] else {
            throw .modelInferenceError(details: "LastKV cache missing previous chunk state for layer \(layerIdx)")
        }
        guard prevKeys.dim(2) == prevDeep.keys.dim(2),
              prevValues.dim(2) == prevDeep.values.dim(2) else {
            throw .modelInferenceError(details: "LastKV previous chunk length mismatch for layer \(layerIdx)")
        }
        if training {
            return LastKVChunkBlendMetalKernel.referenceBlendPreviousChunkKV(
                deepK: prevDeep.keys,
                deepV: prevDeep.values,
                prevK: prevKeys,
                prevV: prevValues,
                alpha: prevChunkAlphas,
                deepVScale: deepVScale
            )
        }
        return LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
            deepK: prevDeep.keys,
            deepV: prevDeep.values,
            prevK: prevKeys,
            prevV: prevValues,
            alpha: prevChunkAlphas,
            deepVScale: deepVScale
        )
    }

    private func assembleKV(
        keys: MLXArray,
        values: MLXArray,
        cache: LastKVSequenceCache,
        deepSlices: LastKVDeepSlices?
    ) throws(BasaltError) -> (MLXArray, MLXArray) {
        let current = try cache.appendCurrent(layerIndex: layerIdx, keys: keys, values: values)
        let resolved: LastKVDeepSlices
        if let deepSlices {
            resolved = deepSlices
        } else {
            resolved = try cache.resolveDeepSlices()
        }
        var allKeys: [MLXArray] = []
        var allValues: [MLXArray] = []
        allKeys.reserveCapacity(3)
        allValues.reserveCapacity(3)
        if let older = resolved.older, older.keys.dim(2) > 0 {
            allKeys.append(older.keys)
            allValues.append(scaleDeepValues(older.values))
        }
        if let prevDeep = resolved.previous, prevDeep.keys.dim(2) > 0 {
            let blended = try blendedPreviousChunk(prevDeep: prevDeep, cache: cache)
            allKeys.append(blended.keys)
            allValues.append(blended.values)
        }
        allKeys.append(current.keys)
        allValues.append(current.values)
        if allKeys.count == 1 {
            return (allKeys[0], allValues[0])
        }
        return (concatenated(allKeys, axis: 2), concatenated(allValues, axis: 2))
    }
}

final class LastKVMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: LastKVConfiguration) {
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

final class LastKVDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: LastKVAttention
    @ModuleInfo(key: "mlp") var mlp: LastKVMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: LastKVConfiguration, layerIdx: Int) {
        self._selfAttn.wrappedValue = LastKVAttention(config, layerIdx: layerIdx)
        self._mlp.wrappedValue = LastKVMLP(config)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func forward(
        _ x: MLXArray,
        offset: Int,
        cache: LastKVSequenceCache,
        deepSlices: LastKVDeepSlices? = nil
    ) throws(BasaltError) -> MLXArray {
        let attended = try selfAttn.forward(
            inputLayerNorm(x),
            offset: offset,
            cache: cache,
            deepSlices: deepSlices
        )
        let residual = x + attended
        return residual + mlp(postAttentionLayerNorm(residual))
    }
}

final class LastKVInnerModel: Module {
    let config: LastKVConfiguration

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [LastKVDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: LastKVConfiguration) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { LastKVDecoderLayer(config, layerIdx: $0) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func forward(
        inputIds: MLXArray,
        cache: LastKVSequenceCache? = nil
    ) throws(BasaltError) -> MLXArray {
        guard inputIds.ndim == 2, inputIds.dtype.isInteger, inputIds.dim(0) > 0, inputIds.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "LastKV inputIds must be integers with shape [batch, length] with positive dimensions")
        }
        let activeCache = cache ?? LastKVSequenceCache(configuration: config)
        try activeCache.validateForForward(configuration: config)
        let length = inputIds.dim(1)
        let slices = try LastKVChunkPlanCore(config).slices(
            seenTokens: activeCache.seenTokens,
            incomingLength: length
        )
        let hidden = embedTokens(inputIds)
        var outputs: [MLXArray] = []
        for slice in slices {
            let deepSlices = try activeCache.resolveDeepSlices()
            var chunk = (slice.start == 0 && slice.take == length)
                ? hidden
                : hidden[0..., slice.start ..< (slice.start + slice.take), 0...]
            for layer in layers {
                chunk = try layer.forward(
                    chunk,
                    offset: slice.absoluteStart,
                    cache: activeCache,
                    deepSlices: deepSlices
                )
            }
            outputs.append(chunk)
            let committed = try activeCache.advanceAndCommitIfBoundary(tokens: slice.take)
            guard committed == slice.commitsBoundary else {
                throw .invalidRequestStructure(details: "LastKV cache chunk boundary disagreed with model chunkSize")
            }
        }
        let joined = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
        return norm(joined)
    }
}

public final class LastKVModel: Module {
    public static let modelType = LastKVConfiguration.modelType
    public static let architecture = LastKVConfiguration.architecture

    public let config: LastKVConfiguration
    public let vocabularySize: Int
    package var selectiveRetentionConfig: LastKVSelectiveRetentionConfig?

    @ModuleInfo(key: "model") var model: LastKVInnerModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ config: LastKVConfiguration) {
        self.config = config
        self.vocabularySize = config.vocabSize
        self._model.wrappedValue = LastKVInnerModel(config)
        self._lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    }

    public convenience init(configurationData data: Data) throws {
        self.init(try JSONDecoder().decode(LastKVConfiguration.self, from: data))
    }

    public var loraLayers: [Module] { model.layers }

    func forward(
        inputIds: MLXArray,
        cache: LastKVSequenceCache? = nil
    ) throws(BasaltError) -> MLXArray {
        let hidden = try model.forward(inputIds: inputIds, cache: cache)
        return lmHead(hidden)
    }

    public static func expectedTensorKeys(for config: LastKVConfiguration) -> Set<String> {
        Set(LastKVCheckpoint.shapes(for: config).keys)
    }

    public static func validateCheckpointKeys(
        _ actual: Set<String>,
        config: LastKVConfiguration
    ) throws(BasaltError) {
        let expected = expectedTensorKeys(for: config)
        let missing = expected.subtracting(actual).sorted()
        let unexpected = actual.subtracting(expected).sorted()
        guard missing.isEmpty, unexpected.isEmpty else {
            var parts: [String] = []
            if !missing.isEmpty {
                parts.append("missing(\(missing.count)): \(missing.prefix(5).joined(separator: ", "))")
            }
            if !unexpected.isEmpty {
                parts.append("unexpected(\(unexpected.count)): \(unexpected.prefix(5).joined(separator: ", "))")
            }
            throw .weightsCorrupted(
                path: LastKVConfiguration.architecture,
                reason: "LastKV checkpoint key mismatch: \(parts.joined(separator: "; "))"
            )
        }
    }
}
