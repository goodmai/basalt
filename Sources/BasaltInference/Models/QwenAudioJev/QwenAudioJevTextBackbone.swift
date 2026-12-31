import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class QwenAudioJevRMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float

    package init(dimensions: Int, eps: Float) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray) -> MLXArray {
        let normed = MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps)
        return (silu(gate.asType(.float32)) * normed.asType(.float32)).asType(hiddenStates.dtype)
    }
}

package final class QwenAudioJevGatedDeltaNet: Module {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: QwenAudioJevRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: QwenAudioJevTextConfig) {
        self.hiddenSize = config.hiddenSize
        self.numVHeads = config.linearNumValueHeads
        self.numKHeads = config.linearNumKeyHeads
        self.headKDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = config.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )
        self._inProjQKV.wrappedValue = Linear(hiddenSize, convDim, bias: false)
        self._inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        self._inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads])
        self._aLog.wrappedValue = log(MLXRandom.uniform(low: 0.01, high: 16.0, [numVHeads]))
        self._norm.wrappedValue = QwenAudioJevRMSNormGated(dimensions: headVDim, eps: config.rmsNormEps)
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
        super.init()
    }

    package func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil
    ) -> MLXArray {
        let (batch, seqLen) = (inputs.dim(0), inputs.dim(1))
        var qkv = inProjQKV(inputs)
        let z = inProjZ(inputs).reshaped(batch, seqLen, numVHeads, headVDim)
        let b = inProjB(inputs)
        let a = inProjA(inputs)
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }
        let convState = cache?[0] ?? MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: inputs.dtype)
        let fullInput = concatenated([convState, qkv], axis: 1)
        let convOut = silu(conv1d(fullInput))
        let newConvState = convKernelSize > 1
            ? contiguous(fullInput[0..., (-(convKernelSize - 1))..., 0...])
            : MLXArray.zeros([batch, 0, convDim], dtype: inputs.dtype)
        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = convSplit[0].reshaped(batch, seqLen, numKHeads, headKDim)
        let k = convSplit[1].reshaped(batch, seqLen, numKHeads, headKDim)
        let v = convSplit[2].reshaped(batch, seqLen, numVHeads, headVDim)
        let invScale = pow(Float(headKDim), -0.5)
        let qNormed = MLXArray(invScale * invScale).asType(q.dtype)
            * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
        let kNormed = MLXArray(invScale).asType(k.dtype)
            * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)
        let (out, newRecState) = gatedDeltaUpdate(
            q: qNormed,
            k: kNormed,
            v: v,
            a: a,
            b: b,
            aLog: aLog,
            dtBias: dtBias,
            state: cache?[1],
            mask: mask,
            useKernel: !training
        )
        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            cache.advance(seqLen)
        }
        return outProj(norm(out, gate: z).reshaped(batch, seqLen, -1))
    }
}

package final class QwenAudioJevTextAttention: Module {
    let attentionHeads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    package init(_ config: QwenAudioJevTextConfig) {
        self.attentionHeads = config.numAttentionHeads
        self.kvHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.rope = RoPE(
            dimensions: max(2, config.rotaryDim),
            traditional: false,
            base: config.ropeTheta
        )
        self._qProj.wrappedValue = Linear(config.hiddenSize, attentionHeads * headDim * 2, bias: config.attentionBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
        self._oProj.wrappedValue = Linear(attentionHeads * headDim, config.hiddenSize, bias: config.attentionBias)
        self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: (any KVCache)?
    ) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        let qSplit = qProj(x).reshaped(batch, seqLen, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
        let gate = qSplit[1].reshaped(batch, seqLen, -1)
        var keys = kNorm(kProj(x).reshaped(batch, seqLen, kvHeads, -1)).transposed(0, 2, 1, 3)
        var values = vProj(x).reshaped(batch, seqLen, kvHeads, -1).transposed(0, 2, 1, 3)
        let offset = cache?.offset ?? 0
        queries = rope(queries, offset: offset)
        keys = rope(keys, offset: offset)
        if let cache {
            (keys, values) = cache.update(keys: keys, values: values)
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: mask
        )
        let merged = attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1)
        return oProj(merged * sigmoid(gate))
    }
}

package final class QwenAudioJevTextLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: QwenAudioJevTextAttention?
    @ModuleInfo(key: "linear_attn") var linearAttn: QwenAudioJevGatedDeltaNet?
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: QwenAudioJevSwiGLUMLP

    package init(_ config: QwenAudioJevTextConfig, layerIdx: Int) {
        self.isLinear = config.isLinearLayer(at: layerIdx)
        if isLinear {
            self._linearAttn.wrappedValue = QwenAudioJevGatedDeltaNet(config)
        } else {
            self._selfAttn.wrappedValue = QwenAudioJevTextAttention(config)
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = QwenAudioJevSwiGLUMLP(
            hiddenSize: config.hiddenSize,
            intermediateSize: config.intermediateSize
        )
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: (any KVCache)?
    ) -> MLXArray {
        let residual: MLXArray
        if let linearAttn {
            residual = linearAttn(inputLayerNorm(x), mask: ssmMask, cache: cache as? MambaCache)
        } else if let selfAttn {
            residual = selfAttn(inputLayerNorm(x), mask: attentionMask, cache: cache)
        } else {
            residual = MLXArray.zeros(like: x)
        }
        let h = x + residual
        return h + mlp(postAttentionLayerNorm(h))
    }
}

public final class QwenAudioJevTextBackbone: Module {
    public let config: QwenAudioJevTextConfig
    let faIdx: Int
    let ssmIdx: Int

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [QwenAudioJevTextLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm

    public init(_ config: QwenAudioJevTextConfig) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let builtLayers = (0 ..< config.numHiddenLayers).map { QwenAudioJevTextLayer(config, layerIdx: $0) }
        self._layers.wrappedValue = builtLayers
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self.faIdx = builtLayers.firstIndex(where: { !$0.isLinear }) ?? 0
        self.ssmIdx = builtLayers.firstIndex(where: { $0.isLinear }) ?? 0
        super.init()
    }

    public func embed(_ inputIds: MLXArray) -> MLXArray {
        embedTokens(inputIds)
    }

    public func forwardEmbeds(
        _ inputsEmbeds: MLXArray,
        cache: [any KVCache]? = nil
    ) -> MLXArray {
        let faCache: (any KVCache)? = cache.flatMap { faIdx < $0.count ? $0[faIdx] : nil }
        let ssmCache: MambaCache? = cache.flatMap { ssmIdx < $0.count ? ($0[ssmIdx] as? MambaCache) : nil }
        let faMask = createAttentionMask(h: inputsEmbeds, cache: faCache)
        let ssmMask = createSSMMask(h: inputsEmbeds, cache: ssmCache)
        var hidden = inputsEmbeds
        for (idx, layer) in layers.enumerated() {
            let layerCache: (any KVCache)? = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = layer(
                hidden,
                attentionMask: layer.isLinear ? .none : faMask,
                ssmMask: layer.isLinear ? ssmMask : nil,
                cache: layerCache
            )
        }
        return norm(hidden)
    }

    public func callAsFunction(_ inputIds: MLXArray, cache: [any KVCache]? = nil) -> MLXArray {
        forwardEmbeds(embed(inputIds), cache: cache)
    }
}
