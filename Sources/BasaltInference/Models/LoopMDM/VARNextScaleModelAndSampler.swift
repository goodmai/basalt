import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct VARAttentionHeads: Codable, Equatable, Sendable {
    public let query: Int
    public let kv: Int

    public init(query: Int, kv: Int) {
        self.query = query
        self.kv = kv
    }
}

public struct VARNextScaleConfiguration: Codable, Equatable, Sendable {
    public let vocabularySize: Int
    public let hiddenSize: Int
    public let heads: Int
    public let kvHeads: Int
    public let intermediateSize: Int
    public let layerCount: Int
    public let scales: [Int]
    public let rmsNormEps: Float
    public let ropeTheta: Float

    public init(
        vocabularySize: Int,
        hiddenSize: Int,
        attentionHeads: VARAttentionHeads,
        intermediateSize: Int,
        layerCount: Int,
        scales: [Int]
    ) {
        self.vocabularySize = vocabularySize
        self.hiddenSize = hiddenSize
        self.heads = attentionHeads.query
        self.kvHeads = attentionHeads.kv
        self.intermediateSize = intermediateSize
        self.layerCount = max(1, layerCount)
        self.scales = scales
        self.rmsNormEps = 1e-5
        self.ropeTheta = 10_000.0
    }

    public var headDim: Int {
        heads > 0 ? hiddenSize / heads : 0
    }
}

public final class VARScaleTransformerLayer: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "attn_norm") var attnNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "ff_norm") var ffNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    public init(_ config: VARNextScaleConfiguration) {
        self.heads = config.heads
        self.kvHeads = config.kvHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        _attnNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _wq.wrappedValue = Linear(config.hiddenSize, config.heads * config.headDim, bias: false)
        _wk.wrappedValue = Linear(config.hiddenSize, config.kvHeads * config.headDim, bias: false)
        _wv.wrappedValue = Linear(config.hiddenSize, config.kvHeads * config.headDim, bias: false)
        _wo.wrappedValue = Linear(config.heads * config.headDim, config.hiddenSize, bias: false)
        _ffNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _gate.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _up.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _down.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    public func callAsFunction(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let n = attnNorm(x)
        let q = rope(wq(n).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3))
        let k = rope(wk(n).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3))
        let v = wv(n).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        let h = x + wo(attn.transposed(0, 2, 1, 3).reshaped(batch, length, heads * headDim))
        let f = ffNorm(h)
        return h + down(silu(gate(f)) * up(f))
    }
}

public final class VARNextScaleModel: Module {
    public let config: VARNextScaleConfiguration
    @ModuleInfo(key: "token_codebook") public var tokenCodebook: Embedding
    @ModuleInfo(key: "scale_embeddings") public var scaleEmbeddings: Embedding
    @ModuleInfo(key: "start_token") public var startToken: Embedding
    @ModuleInfo(key: "residual_proj") public var residualProj: Linear
    @ModuleInfo(key: "layers") public var layers: [VARScaleTransformerLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "lm_head") public var lmHead: Linear

    public init(_ config: VARNextScaleConfiguration) {
        self.config = config
        _tokenCodebook.wrappedValue = Embedding(embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        _scaleEmbeddings.wrappedValue = Embedding(embeddingCount: max(1, config.scales.count), dimensions: config.hiddenSize)
        _startToken.wrappedValue = Embedding(embeddingCount: 1, dimensions: config.hiddenSize)
        _residualProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: false)
        _layers.wrappedValue = (0 ..< config.layerCount).map { _ in VARScaleTransformerLayer(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
    }

    public func embedScaleInputs(
        scaleRepresentations: [MLXArray],
        schedule: VARScaleSchedule
    ) -> MLXArray {
        var segments: [MLXArray] = []
        segments.reserveCapacity(scaleRepresentations.count)
        for (scaleIdx, rep) in scaleRepresentations.enumerated() {
            let scaleId = MLXArray([Int32(scaleIdx)])
            let scaleBias = scaleEmbeddings(scaleId)[.newAxis, 0..., 0...]
            segments.append(rep + scaleBias)
        }
        return concatenated(segments, axis: 1)
    }

    public func forwardScaleSequence(
        inputs: MLXArray,
        schedule: VARScaleSchedule,
        activeScaleCount: Int
    ) -> MLXArray {
        let total = inputs.dim(1)
        let prefixScales = Array(schedule.scales.prefix(activeScaleCount))
        let subSchedule = VARScaleSchedule(scales: prefixScales)
        let maskFlat = subSchedule.blockCausalMask()
        let maskArray = MLXArray(maskFlat).reshaped(1, 1, total, total)
        var h = inputs
        for layer in layers {
            h = layer(h, mask: .array(maskArray))
        }
        return lmHead(norm(h))
    }

    public func encodeScaleResidual(
        tokens: [Int],
        scaleIndex: Int,
        targetSize: Int,
        schedule: VARScaleSchedule
    ) -> MLXArray {
        let tokenArray = MLXArray(tokens.map(Int32.init))[.newAxis, 0...]
        let embedded = residualProj(tokenCodebook(tokenArray))
        return upsampleFeature(embedded, fromScale: scaleIndex, toSize: targetSize, schedule: schedule)
    }

    public func upsampleFeature(
        _ feature: MLXArray,
        fromScale scaleIndex: Int,
        toSize targetSize: Int,
        schedule: VARScaleSchedule
    ) -> MLXArray {
        let indexMap = schedule.upsampleIndexMap(fromScale: scaleIndex, toSize: targetSize)
        let gatherIdx = MLXArray(indexMap.map(Int32.init))
        return feature[0..., gatherIdx, 0...]
    }

    public func downsampleCanvas(
        _ canvas: MLXArray,
        toSize targetSize: Int
    ) -> MLXArray {
        let sourceSize = canvas.dim(1)
        guard sourceSize != targetSize else { return canvas }
        var indices: [Int32] = []
        indices.reserveCapacity(targetSize)
        for pos in 0 ..< targetSize {
            let mapped = min(sourceSize - 1, (pos * sourceSize) / max(1, targetSize))
            indices.append(Int32(mapped))
        }
        return canvas[0..., MLXArray(indices), 0...]
    }

    public func recomputeAccumulatedCanvas(
        scaleTokens: [[Int]],
        schedule: VARScaleSchedule
    ) -> MLXArray {
        let finest = schedule.finestScale
        var canvas = MLXArray.zeros([1, finest, config.hiddenSize], dtype: .float32)
        for (scaleIdx, tokens) in scaleTokens.enumerated() {
            let residual = encodeScaleResidual(
                tokens: tokens,
                scaleIndex: scaleIdx,
                targetSize: finest,
                schedule: schedule
            )
            canvas = canvas + residual.asType(.float32)
        }
        return canvas
    }
}

public struct VARNextScaleResult {
    public let scaleTokens: [[Int]]
    public let flattenedTokens: [Int]
    public let accumulatedCanvas: MLXArray
    public let scaleLogits: [MLXArray]
}

public enum VARNextScaleSampler {
    public static func sample(
        model: VARNextScaleModel,
        schedule: VARScaleSchedule,
        temperature: Float = 0.0,
        seed: UInt64 = 0
    ) throws(VARScaleScheduleError) -> VARNextScaleResult {
        let checked = try schedule.validated()
        let finest = checked.finestScale
        var accumulatedCanvas = MLXArray.zeros([1, finest, model.config.hiddenSize], dtype: .float32)
        var scaleInputs: [MLXArray] = []
        var allScaleTokens: [[Int]] = []
        var allScaleLogits: [MLXArray] = []

        for level in checked.levels {
            let scaleInput = buildScaleInput(
                model: model,
                level: level,
                accumulatedCanvas: accumulatedCanvas
            )
            scaleInputs.append(scaleInput)
            let packed = model.embedScaleInputs(scaleRepresentations: scaleInputs, schedule: checked)
            let allLogits = model.forwardScaleSequence(
                inputs: packed,
                schedule: checked,
                activeScaleCount: level.index + 1
            )
            let currentLogits = allLogits[0..., level.startOffset ..< level.endOffset, 0...]
            allScaleLogits.append(currentLogits)

            let chosenTokens = sampleScaleTokens(
                logits: currentLogits,
                temperature: temperature,
                seed: seed &+ UInt64(level.index) &* 0x9E37_79B9_7F4A_7C15
            )
            allScaleTokens.append(chosenTokens)

            let residual = model.encodeScaleResidual(
                tokens: chosenTokens,
                scaleIndex: level.index,
                targetSize: finest,
                schedule: checked
            )
            accumulatedCanvas = accumulatedCanvas + residual.asType(.float32)
        }
        eval(accumulatedCanvas)
        return VARNextScaleResult(
            scaleTokens: allScaleTokens,
            flattenedTokens: allScaleTokens.flatMap { $0 },
            accumulatedCanvas: accumulatedCanvas,
            scaleLogits: allScaleLogits
        )
    }

    public static func discreteDiffusionIsomorphismLogits(
        model: VARNextScaleModel,
        prefixScaleTokens: [[Int]],
        targetScaleIndex: Int,
        schedule: VARScaleSchedule
    ) throws(VARScaleScheduleError) -> MLXArray {
        let checked = try schedule.validated()
        let finest = checked.finestScale
        var canvas = MLXArray.zeros([1, finest, model.config.hiddenSize], dtype: .float32)
        var representations: [MLXArray] = []

        for level in checked.levels {
            let rep = buildScaleInput(model: model, level: level, accumulatedCanvas: canvas)
            representations.append(rep)
            if level.index < prefixScaleTokens.count {
                let res = model.encodeScaleResidual(
                    tokens: prefixScaleTokens[level.index],
                    scaleIndex: level.index,
                    targetSize: finest,
                    schedule: checked
                )
                canvas = canvas + res.asType(.float32)
            }
        }
        let packed = model.embedScaleInputs(scaleRepresentations: representations, schedule: checked)
        let fullLogits = model.forwardScaleSequence(
            inputs: packed,
            schedule: checked,
            activeScaleCount: checked.scales.count
        )
        let level = checked.levels[targetScaleIndex]
        return fullLogits[0..., level.startOffset ..< level.endOffset, 0...]
    }

    private static func buildScaleInput(
        model: VARNextScaleModel,
        level: VARScaleLevel,
        accumulatedCanvas: MLXArray
    ) -> MLXArray {
        if level.index == 0 {
            let start = model.startToken(MLXArray([Int32(0)]))[.newAxis, 0..., 0...]
            return repeated(start, count: level.size, axis: 1)
        }
        return model.downsampleCanvas(accumulatedCanvas, toSize: level.size)
    }

    private static func sampleScaleTokens(
        logits: MLXArray,
        temperature: Float,
        seed: UInt64
    ) -> [Int] {
        let f32 = logits[0].asType(.float32)
        let chosen: MLXArray
        if temperature > 1e-6 {
            let u = MLXRandom.uniform(Float(1e-6) ..< Float(1.0 - 1e-6), f32.shape, key: MLXRandom.key(seed))
            let gumbel = -MLX.log(-MLX.log(u))
            chosen = argMax(f32 / MLXArray(temperature) + gumbel, axis: -1)
        } else {
            chosen = argMax(f32, axis: -1)
        }
        eval(chosen)
        return chosen.asArray(Int32.self).map(Int.init)
    }
}
