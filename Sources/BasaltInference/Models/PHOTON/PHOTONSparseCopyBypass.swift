import BasaltCore
import MLX
import MLXNN

package struct PHOTONSparseCopyAttentionStep {
    package let output: MLXArray
    package let attentionWeights: MLXArray
    package let sinkWeights: MLXArray?
    package let allowedKeyUpperBound: Int
}

final class PHOTONSparseCopyBypass: Module {
    let spec: PHOTONSparseCopySpec
    @ModuleInfo(key: "q_in_norm") var queryInputNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "k_conv") var keyConvolution: Conv1d
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ParameterInfo(key: "gate_alpha") var gateAlpha: MLXArray
    @ParameterInfo(key: "sink_logit") var sinkLogit: MLXArray?
    private let rope: RoPE?

    init(_ spec: PHOTONSparseCopySpec, configuration: PHOTONConfiguration) {
        self.spec = spec
        let width = configuration.hiddenDim
        let epsilon = configuration.rmsNormEps
        _queryInputNorm.wrappedValue = RMSNorm(dimensions: width, eps: epsilon)
        _queryProjection.wrappedValue = Linear(width, spec.queryWidth, bias: false)
        _keyProjection.wrappedValue = Linear(width, spec.keyValueWidth, bias: false)
        _valueProjection.wrappedValue = Linear(width, spec.keyValueWidth, bias: false)
        _keyConvolution.wrappedValue = Conv1d(
            inputChannels: spec.keyValueWidth,
            outputChannels: spec.keyValueWidth,
            kernelSize: spec.convolutionWidth,
            groups: spec.keyValueWidth,
            bias: false
        )
        _queryNorm.wrappedValue = RMSNorm(dimensions: spec.headDimension, eps: epsilon)
        _keyNorm.wrappedValue = RMSNorm(dimensions: spec.headDimension, eps: epsilon)
        _outputProjection.wrappedValue = Linear(spec.queryWidth, width, bias: false)
        _gateAlpha.wrappedValue = MLXArray.zeros(spec.perHeadGate ? [spec.queryHeads] : [])
        _sinkLogit.wrappedValue = spec.hasSink ? MLXArray.full([spec.queryHeads], values: MLXArray(Float(2))) : nil
        rope = spec.useRoPE ? RoPE(dimensions: spec.headDimension, traditional: false, base: configuration.ropeTheta) : nil
        super.init()
    }

    func appending(_ embeddings: MLXArray, to history: MLXArray?) -> MLXArray {
        let batch = embeddings.dim(0)
        let count = embeddings.dim(1)
        let offset = history?.dim(1) ?? 0
        let raw = keyProjection(embeddings)
        let values = valueProjection(embeddings)
        let context = previousKeys(raw, history: history)
        let convolved = convolve(context, count: count)
        let normalized = keyNorm(convolved.reshaped(batch, count, spec.keyValueHeads, spec.headDimension))
        let keys = rotate(normalized, offset: offset).transposed(0, 2, 1, 3).reshaped(batch, count, spec.keyValueWidth)
        let positions = stacked([raw, keys, values], axis: 2)
        return history.map { concatenated([$0, positions], axis: 1) } ?? positions
    }

    func callAsFunction(_ hidden: MLXArray, history: MLXArray, allowedKeyUpperBound: Int? = nil) -> MLXArray {
        let fullLength = history.dim(1)
        let visibleLength = allowedKeyUpperBound.map { max(0, min($0, fullLength)) } ?? fullLength
        guard fullLength >= spec.minimumDistance, visibleLength > 0 else { return hidden }
        let offset = fullLength - hidden.dim(1)
        let queries = makeRotatedQueries(hidden, offset: offset)
        let attention = PHOTONSparseCopyAttention(
            spec: spec,
            history: history,
            sink: sinkLogit,
            allowedKeyUpperBound: allowedKeyUpperBound
        )
        return applyAttentionOutput(attention(queries), to: hidden)
    }

    package func evaluateWithWeights(
        _ hidden: MLXArray,
        history: MLXArray,
        allowedKeyUpperBound: Int? = nil
    ) -> PHOTONSparseCopyAttentionStep {
        let batch = hidden.dim(0)
        let length = hidden.dim(1)
        let fullLength = history.dim(1)
        let visibleLength = allowedKeyUpperBound.map { max(0, min($0, fullLength)) } ?? fullLength
        guard fullLength >= spec.minimumDistance, visibleLength > 0 else {
            let zeroWeights = MLXArray.zeros([batch, spec.queryHeads, length, fullLength], dtype: .float32)
            let sinkWeights = sinkLogit != nil ? MLXArray.ones([batch, spec.queryHeads, length, 1], dtype: .float32) : nil
            return PHOTONSparseCopyAttentionStep(
                output: hidden,
                attentionWeights: zeroWeights,
                sinkWeights: sinkWeights,
                allowedKeyUpperBound: visibleLength
            )
        }
        let queries = makeRotatedQueries(hidden, offset: fullLength - length)
        let attention = PHOTONSparseCopyAttention(
            spec: spec,
            history: history,
            sink: sinkLogit,
            allowedKeyUpperBound: allowedKeyUpperBound
        )
        let evaluated = attention.evaluateWithWeights(queries)
        return PHOTONSparseCopyAttentionStep(
            output: applyAttentionOutput(evaluated.result, to: hidden),
            attentionWeights: evaluated.weights,
            sinkWeights: evaluated.sinkWeights,
            allowedKeyUpperBound: visibleLength
        )
    }

    private func makeRotatedQueries(_ hidden: MLXArray, offset: Int) -> MLXArray {
        let projected = queryProjection(queryInputNorm(hidden))
        let queries = queryNorm(projected.reshaped(hidden.dim(0), hidden.dim(1), spec.queryHeads, spec.headDimension))
        return rotate(queries, offset: offset + 1)
    }

    private func applyAttentionOutput(_ result: MLXArray, to hidden: MLXArray) -> MLXArray {
        let gate = tanh(gateAlpha.asType(.float32)).asType(result.dtype)
        let gated = spec.perHeadGate ? result * gate.reshaped(1, spec.queryHeads, 1, 1) : result
        let flat = gated.transposed(0, 2, 1, 3).reshaped(hidden.dim(0), hidden.dim(1), spec.queryWidth)
        let output = outputProjection(flat)
        let delta = spec.perHeadGate ? output : output * gate
        return hidden + delta.asType(hidden.dtype)
    }

    private func convolve(_ context: MLXArray, count: Int) -> MLXArray {
        let channels = spec.keyValueWidth
        let windows = asStrided(
            contiguous(context), [context.dim(0), count, channels, spec.convolutionWidth],
            strides: [context.dim(1) * channels, channels, 1, channels]
        )
        let kernel = keyConvolution.weight.squeezed(axis: 2).asType(context.dtype)
        let products = windows * kernel
        return products.asType(.float32).sum(axis: -1).asType(context.dtype)
    }

    private func previousKeys(_ raw: MLXArray, history: MLXArray?) -> MLXArray {
        let prior = history?.dim(1) ?? 0
        let width = spec.convolutionWidth
        let retained = min(width, prior)
        var parts = [MLXArray]()
        if retained < width {
            parts.append(MLXArray.zeros([raw.dim(0), width - retained, raw.dim(2)], dtype: raw.dtype))
        }
        if let history {
            parts.append(history[0..., (prior - retained)..., 0, 0...])
        }
        if raw.dim(1) > 1 {
            parts.append(raw[0..., ..<(raw.dim(1) - 1), 0...])
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
    }

    private func rotate(_ input: MLXArray, offset: Int) -> MLXArray {
        let heads = input.transposed(0, 2, 1, 3)
        return rope?(heads, offset: offset) ?? heads
    }
}

private struct PHOTONSparseCopyAttention {
    let spec: PHOTONSparseCopySpec
    let history: MLXArray
    let sink: MLXArray?
    let fullLength: Int
    let visibleLength: Int

    init(spec: PHOTONSparseCopySpec, history: MLXArray, sink: MLXArray?, allowedKeyUpperBound: Int?) {
        self.spec = spec
        let total = history.dim(1)
        self.fullLength = total
        let limit = allowedKeyUpperBound.map { max(0, min($0, total)) } ?? total
        self.visibleLength = limit
        self.history = limit < total ? history[0..., ..<limit, 0..., 0...] : history
        self.sink = sink
    }

    private var scale: Float { 1 / Float(spec.headDimension).squareRoot() }

    func callAsFunction(_ queries: MLXArray) -> MLXArray {
        run(queries, captureWeights: false).result
    }

    func evaluateWithWeights(_ queries: MLXArray) -> (result: MLXArray, weights: MLXArray, sinkWeights: MLXArray?) {
        let out = run(queries, captureWeights: true)
        let fallback = MLXArray.zeros([queries.dim(0), spec.queryHeads, queries.dim(2), fullLength], dtype: .float32)
        return (out.result, out.weights ?? fallback, out.sinkWeights)
    }

    private func run(
        _ queries: MLXArray,
        captureWeights: Bool
    ) -> (result: MLXArray, weights: MLXArray?, sinkWeights: MLXArray?) {
        let keys = groupHeads(plane: 1)
        let values = groupHeads(plane: 2)
        let blocks = blockMeans(keys)
        let transposed = keys.asType(.float32).transposed(0, 1, 3, 2)
        let count = queries.dim(2)
        var parts = [MLXArray]()
        var weightParts = [MLXArray]()
        var sinkParts = [MLXArray]()
        for start in stride(from: 0, to: count, by: 64) {
            let stop = min(count, start + 64)
            let q = queries[0..., 0..., start ..< stop, 0...].asType(.float32)
            let mask = allowed(q, blocks: blocks, offset: fullLength - count + start)
            let scores = matmul(q, transposed) * scale
            let normalized = normalizedScores(scores, mask: mask.expandedDimensions(axis: 1))
            parts.append(matmul(normalized.weights.asType(values.dtype), values))
            if captureWeights {
                weightParts.append(paddedFullWeights(normalized.weights))
                if let sinkChunk = normalized.sinkWeights {
                    sinkParts.append(sinkChunk)
                }
            }
        }
        let result = parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
        guard captureWeights else { return (result, nil, nil) }
        let weights = weightParts.count == 1 ? weightParts[0] : concatenated(weightParts, axis: 2)
        let sinkWeights = sinkParts.isEmpty ? nil : (sinkParts.count == 1 ? sinkParts[0] : concatenated(sinkParts, axis: 2))
        return (result, weights, sinkWeights)
    }

    private func paddedFullWeights(_ weights: MLXArray) -> MLXArray {
        guard visibleLength < fullLength else { return weights }
        let pad = MLXArray.zeros(
            [weights.dim(0), weights.dim(1), weights.dim(2), fullLength - visibleLength],
            dtype: weights.dtype
        )
        return concatenated([weights, pad], axis: -1)
    }

    private func groupHeads(plane: Int) -> MLXArray {
        let kv = history[0..., 0..., plane, 0...]
            .reshaped(history.dim(0), visibleLength, spec.keyValueHeads, spec.headDimension)
            .transposed(0, 2, 1, 3)
        let groups = spec.queryHeads / spec.keyValueHeads
        return groups > 1 ? repeated(kv, count: groups, axis: 1) : kv
    }

    private func blockMeans(_ keys: MLXArray) -> MLXArray? {
        let count = visibleLength / spec.blockSize
        guard count > spec.topKBlocks, spec.topKBlocks > 0 else { return nil }
        let chunks = keys[0..., 0..., ..<(count * spec.blockSize), 0...]
            .reshaped(keys.dim(0), keys.dim(1), count, spec.blockSize, spec.headDimension)
        return chunks.asType(.float32).mean(axis: 3).asType(keys.dtype).asType(.float32).transposed(0, 1, 3, 2)
    }

    private func allowed(_ q: MLXArray, blocks: MLXArray?, offset: Int) -> MLXArray {
        let positions = MLXArray(0 ..< visibleLength)
        let ends = MLXArray(offset ..< (offset + q.dim(2))) + (2 - spec.minimumDistance)
        let clamped = visibleLength < fullLength ? MLX.minimum(MLX.maximum(ends, 0), visibleLength) : MLX.maximum(ends, 0)
        let end = clamped.reshaped(1, -1, 1)
        let local = (positions .< end) .&& (positions .>= end - spec.localWindow)
        let count = visibleLength / spec.blockSize
        guard count > 0, spec.topKBlocks > 0 else { return local }
        let blockEnds = MLXArray(1 ... count) * spec.blockSize
        let valid = blockEnds .<= end
        let selected = blocks.map { chooseBlocks(q, keys: $0, valid: valid) } ?? valid
        let tokens = repeated(selected, count: spec.blockSize, axis: -1)
        let missing = visibleLength - count * spec.blockSize
        guard missing > 0 else { return local .|| tokens }
        let tail = MLXArray.zeros([tokens.dim(0), tokens.dim(1), missing], dtype: .bool)
        return local .|| concatenated([tokens, tail], axis: -1)
    }

    private func chooseBlocks(_ q: MLXArray, keys: MLXArray, valid: MLXArray) -> MLXArray {
        let scores = matmul(q, keys).max(axis: 1) * scale
        let ranked = MLX.where(valid, -scores, MLXArray(Float.infinity))
        let top = argPartition(ranked, kth: spec.topKBlocks - 1, axis: -1)[.ellipsis, ..<spec.topKBlocks]
        let all = MLXArray.zeros(scores.shape, dtype: .bool)
        let picked = MLXArray.ones(top.shape, dtype: .bool)
        return valid .&& putAlong(all, top, values: picked, axis: -1)
    }

    private func normalizedScores(
        _ scores: MLXArray,
        mask: MLXArray
    ) -> (weights: MLXArray, sinkWeights: MLXArray?) {
        let masked = MLX.where(mask, scores, MLXArray(Float(-1e9)))
        if let sink {
            let shape = [scores.dim(0), spec.queryHeads, scores.dim(2), 1]
            let extra = broadcast(sink.asType(.float32).reshaped(1, -1, 1, 1), to: shape)
            let logits = concatenated([masked, extra], axis: -1)
            let probs = softmax(logits, axis: -1)
            return (probs[.ellipsis, ..<visibleLength], probs[.ellipsis, visibleLength...])
        }
        return (softmax(masked, axis: -1) * mask.asType(.float32), nil)
    }
}
