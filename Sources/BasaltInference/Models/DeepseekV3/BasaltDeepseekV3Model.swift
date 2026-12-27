import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package protocol LatentMLACacheModel: LanguageModel {
    var latentKVCache: Bool { get set }
    func prepare() throws
}

extension DeepseekV3Model: LatentMLACacheModel {}

final class BasaltDeepseekV3DecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: BasaltDeepseekV3Attention
    var mlp: UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    var compiledDecodeExecutions = 0

    private let preAttnTrace = CompiledTrace<BasaltDeepseekV3DecoderLayer>(
        state: { [$0.inputLayerNorm, $0.selfAttn] + $0.selfAttn.fusedTraceState }
    ) { layer, args in
        layer.selfAttn.prepareDecodeState(layer.inputLayerNorm(args[0]), ropeOffset: args[1])
    }

    private let postAttnTrace = CompiledTrace<BasaltDeepseekV3DecoderLayer>(
        state: { [$0] + $0.postAttnFusedTraceState }
    ) { layer, args in
        let h = args[0] + layer.selfAttn.finishDecodeOutput(args[1])
        return [h + layer.inlineMLPForward(layer.postAttentionLayerNorm(h))]
    }

    init(config: BasaltDeepseekV3Configuration, layerIdx: Int) {
        self._selfAttn.wrappedValue = BasaltDeepseekV3Attention(config: config)
        if config.nRoutedExperts != nil,
           layerIdx >= config.firstKDenseReplace,
           layerIdx % config.moeLayerFreq == 0
        {
            self.mlp = BasaltDeepseekV3MoE(config: config)
        } else {
            self.mlp = BasaltDeepseekV3MLP(config: config)
        }
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    private var postAttnFusedTraceState: [Module] {
        var extra = selfAttn.fusedTraceState
        if let moe = mlp as? BasaltDeepseekV3MoE {
            extra += moe.fusedTraceState
        } else if let dense = mlp as? BasaltDeepseekV3MLP {
            extra += dense.fusedTraceState
        }
        return extra
    }

    private func inlineMLPForward(_ x: MLXArray) -> MLXArray {
        if let moe = mlp as? BasaltDeepseekV3MoE {
            return moe.inlineForward(x)
        }
        if let dense = mlp as? BasaltDeepseekV3MLP {
            return dense.inlineForward(x)
        }
        return mlp(x)
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    @discardableResult
    func prepareFusedPacks() -> Bool {
        selfAttn.prepareFusedPacks()
        if let moe = mlp as? BasaltDeepseekV3MoE {
            return moe.prepareFusedPacks()
        }
        if let dense = mlp as? BasaltDeepseekV3MLP {
            dense.prepareFusedPacks()
        }
        return false
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        sharedRopeOffset: MLXArray? = nil
    ) -> MLXArray {
        if !training,
           !DeepseekV3MoEGateKernel.isDisabled,
           selfAttn.latentKVCache,
           x.dim(1) == 1,
           case .none = mask,
           let cache,
           BasaltDeepseekV3Attention.holdsLatent(cache)
        {
            return compiledDecodeStep(x, cache: cache, sharedRopeOffset: sharedRopeOffset)
        }
        let r = selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        return h + mlp(postAttentionLayerNorm(h))
    }

    private func compiledDecodeStep(
        _ x: MLXArray,
        cache: KVCache,
        sharedRopeOffset: MLXArray?
    ) -> MLXArray {
        _ = selfAttn.checkedProjections()
        if prepareFusedPacks() {
            postAttnTrace.invalidate()
        }
        let offsetArray: MLXArray
        if let sharedRopeOffset {
            offsetArray = sharedRopeOffset
        } else {
            offsetArray = switch cache.ropeOffset {
            case .scalar(let value):
                x.dim(0) == 1 ? MLXArray([Int32(value)]) : MLXArray(Array(repeating: Int32(value), count: x.dim(0)))
            case .batch(let values):
                values
            }
        }
        compiledDecodeExecutions += 1
        let pre = preAttnTrace(self, [x, offsetArray])
        let (qAbs, qPe, kvLatent, kPe) = (pre[0], pre[1], pre[2], pre[3])
        let (latent, pe) = cache.update(keys: kvLatent, values: kPe)
        let peScores = matmul(qPe, pe.swappedAxes(-1, -2)) * selfAttn.mla.scale
        let latentOut = MLXFast.scaledDotProductAttention(
            queries: qAbs, keys: latent, values: latent, scale: selfAttn.mla.scale, mask: .array(peScores)
        )
        if let moe = mlp as? BasaltDeepseekV3MoE, moe.switchMLP.gateProj is UntracedModule {
            let hidden = x + selfAttn.finishDecodeOutput(latentOut)
            return hidden + moe(postAttentionLayerNorm(hidden))
        }
        return postAttnTrace(self, [x, latentOut])[0]
    }
}

public final class BasaltDeepseekV3ModelInner: Module {
    let config: BasaltDeepseekV3Configuration
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    var layers: [BasaltDeepseekV3DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(config: BasaltDeepseekV3Configuration) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self.layers = (0 ..< config.numHiddenLayers).map {
            BasaltDeepseekV3DecoderLayer(config: config, layerIdx: $0)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, cache: [KVCache]?, inputEmbeddings: MLXArray? = nil) -> MLXArray {
        var h = inputEmbeddings ?? embedTokens(x)
        let attentionMask = createAttentionMask(h: h, cache: cache?.first)
        let sharedOffset: MLXArray? = Self.sharedDecodeRopeOffset(batchSize: h.dim(0), seqLen: h.dim(1), cache: cache)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: attentionMask, cache: cache?[i], sharedRopeOffset: sharedOffset)
        }
        return norm(h)
    }

    private static func sharedDecodeRopeOffset(batchSize: Int, seqLen: Int, cache: [KVCache]?) -> MLXArray? {
        guard seqLen == 1, let first = cache?.first else { return nil }
        switch first.ropeOffset {
        case .scalar(let value):
            guard cache?.allSatisfy({ $0.offset == value }) == true else { return nil }
            return batchSize == 1
                ? MLXArray([Int32(value)])
                : MLXArray(Array(repeating: Int32(value), count: batchSize))
        case .batch:
            return nil
        }
    }
}

public final class BasaltDeepseekV3Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel, LatentMLACacheModel {
    public var kvHeads: [Int] {
        Array(repeating: latentKVCache ? 1 : args.numKeyValueHeads, count: args.numHiddenLayers)
    }

    public var latentKVCache: Bool {
        get { model.layers.first?.selfAttn.latentKVCache ?? true }
        set { model.layers.forEach { $0.selfAttn.latentKVCache = newValue } }
    }

    public let args: BasaltDeepseekV3Configuration
    public var model: BasaltDeepseekV3ModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ args: BasaltDeepseekV3Configuration) {
        self.args = args
        self.model = BasaltDeepseekV3ModelInner(config: args)
        self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        lmHead(model(inputs, cache: cache))
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        inputEmbeddings: MLXArray?
    ) -> MLXArray {
        lmHead(model(inputs, cache: cache, inputEmbeddings: inputEmbeddings))
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        invalidateCompiledTraces()
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    public override func updateModule(key: String, _ value: Any) throws {
        invalidateCompiledTraces()
        try super.updateModule(key: key, value)
    }

    public func prepare() throws {
        for layer in model.layers {
            try layer.selfAttn.validateProjections(context: "deepseek_v3")
            if layer.prepareFusedPacks() {
                Memory.clearCache()
            }
        }
    }

    public var loraLayers: [Module] {
        model.layers
    }

    private func isMultiTokenPredictionLayer(_ key: String) -> Bool {
        let components = key.split(separator: ".", maxSplits: 3)
        guard components.count >= 3,
              components[0] == "model", components[1] == "layers",
              let layerIndex = Int(components[2])
        else { return false }
        return layerIndex >= args.numHiddenLayers
    }

    private static func dequantizeFP8Block(weight: MLXArray, scaleInv: MLXArray) -> MLXArray {
        let bs = 128
        let (m, n) = (weight.dim(0), weight.dim(1))
        let padBottom = (bs - m % bs) % bs
        let padSide = (bs - n % bs) % bs
        var padded = padded(weight, widths: [.init((0, padBottom)), .init((0, padSide))])
        padded = padded.reshaped([(m + padBottom) / bs, bs, (n + padSide) / bs, bs])
        let scaled = padded * scaleInv[0..., .newAxis, 0..., .newAxis]
        return scaled.reshaped([m + padBottom, n + padSide])[0 ..< m, 0 ..< n]
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var newWeights = weights
        for (key, value) in weights {
            if key.contains("weight_scale_inv") {
                let weightKey = key.replacingOccurrences(of: "_scale_inv", with: "")
                if let weight = weights[weightKey] {
                    newWeights[weightKey] = Self.dequantizeFP8Block(weight: weight, scaleInv: value)
                }
            } else if newWeights[key] == nil {
                newWeights[key] = value
            }
        }
        for l in 0 ..< args.numHiddenLayers {
            let prefix = "model.layers.\(l)"
            for projName in ["gate_proj", "down_proj", "up_proj"] {
                for key in ["weight", "scales", "biases"] {
                    let firstKey = "\(prefix).mlp.experts.0.\(projName).\(key)"
                    if weights[firstKey] != nil {
                        let joined = (0 ..< (args.nRoutedExperts ?? 1)).map {
                            weights["\(prefix).mlp.experts.\($0).\(projName).\(key)"]!
                        }
                        newWeights["\(prefix).mlp.switch_mlp.\(projName).\(key)"] = stacked(joined)
                    }
                }
            }
            if newWeights["\(prefix).self_attn.kv_b_proj.weight"] != nil {
                model.layers[l].selfAttn.useCombinedProjection()
            }
        }
        return newWeights.filter { key, _ in
            !isMultiTokenPredictionLayer(key) && !key.contains("rotary_emb.inv_freq")
        }
    }
}
