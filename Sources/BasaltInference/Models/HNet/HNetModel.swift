import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class HNetSSMBlock: Module {
    let dModel: Int
    let numHeads: Int
    let headDim: Int
    let dConv: Int

    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ParameterInfo(key: "conv_weight") var convWeight: MLXArray
    @ParameterInfo(key: "conv_bias") var convBias: MLXArray
    @ModuleInfo(key: "dt_proj") var dtProj: Linear
    @ModuleInfo(key: "in_proj_ba") var inProjBA: Linear
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "D") var dSkip: MLXArray
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(dModel: Int, numHeads: Int, dConv: Int, rmsNormEps: Float) {
        self.dModel = dModel
        self.numHeads = numHeads
        self.headDim = dModel / numHeads
        self.dConv = Swift.max(1, dConv)
        self._norm.wrappedValue = RMSNorm(dimensions: dModel, eps: rmsNormEps)
        self._inProj.wrappedValue = Linear(dModel, 2 * dModel, bias: false)
        self._convWeight.wrappedValue = MLXRandom.normal([self.dConv, dModel]) * Float(0.02)
        self._convBias.wrappedValue = MLXArray.zeros([dModel])
        self._dtProj.wrappedValue = Linear(dModel, numHeads, bias: true)
        self._inProjBA.wrappedValue = Linear(dModel, 2 * numHeads, bias: false)
        self._aLog.wrappedValue = MLXArray.zeros([numHeads])
        self._dSkip.wrappedValue = MLXArray.ones([numHeads])
        self._outProj.wrappedValue = Linear(dModel, dModel, bias: false)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, state: HNetLayerState?) -> (MLXArray, HNetLayerState) {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let projected = inProj(norm(x))
        let xBranch = projected[0..., 0..., ..<dModel]
        let zBranch = projected[0..., 0..., dModel...]
        let (xConv, nextConv) = runCausalConv(xBranch.asType(.float32), prevConv: state?.convState)
        let xAct = silu(xConv)
        let xActTyped = xAct.asType(x.dtype)
        let dt = softplus(dtProj(xActTyped).asType(.float32))
        let ba = inProjBA(xActTyped).asType(.float32)
        let (yHeads, nextSSM) = runDiagonalScan(
            xHeads: xAct.reshaped(batch, seqLen, numHeads, headDim), dt: dt, ba: ba, prevSSM: state?.ssmState
        )
        let gated = (yHeads.reshaped(batch, seqLen, dModel) * silu(zBranch.asType(.float32))).asType(x.dtype)
        let nextState = HNetLayerState(
            primary: nextConv.map { stopGradient($0) }, secondary: stopGradient(nextSSM), offset: (state?.offset ?? 0) + seqLen
        )
        return (x + outProj(gated), nextState)
    }

    private func runCausalConv(_ x32: MLXArray, prevConv: MLXArray?) -> (MLXArray, MLXArray?) {
        let batch = x32.dim(0)
        let seqLen = x32.dim(1)
        let padLen = dConv - 1
        guard padLen > 0 else {
            let out = x32 * convWeight[0].asType(.float32) + convBias.asType(.float32)
            return (out, nil)
        }
        let prev = prevConv?.asType(.float32) ?? MLXArray.zeros([batch, padLen, dModel], dtype: .float32)
        let padded = concatenated([prev, x32], axis: 1)
        let nextConv = padded[0..., seqLen..., 0...]
        var accum = convBias.asType(.float32)
        for k in 0 ..< dConv {
            accum = accum + padded[0..., k ..< (k + seqLen), 0...] * convWeight[k].asType(.float32)
        }
        return (accum, nextConv)
    }

    private func runDiagonalScan(
        xHeads: MLXArray,
        dt: MLXArray,
        ba: MLXArray,
        prevSSM: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let batch = xHeads.dim(0)
        let seqLen = xHeads.dim(1)
        let aVal = -exp(aLog.asType(.float32))
        let decay = exp(dt * aVal).expandedDimensions(axis: -1)
        let bScale = (dt * ba[0..., 0..., ..<numHeads]).expandedDimensions(axis: -1)
        let cScale = ba[0..., 0..., numHeads...].expandedDimensions(axis: -1)
        let dVal = dSkip.asType(.float32).reshaped(1, 1, numHeads, 1)
        var ssm = prevSSM?.asType(.float32) ?? MLXArray.zeros([batch, 1, numHeads, headDim], dtype: .float32)
        if seqLen == 1 {
            ssm = decay * ssm + bScale * xHeads
            return (cScale * ssm + dVal * xHeads, ssm)
        }
        var steps: [MLXArray] = []
        steps.reserveCapacity(seqLen)
        for ti in 0 ..< seqLen {
            let xt = xHeads[0..., ti ..< (ti + 1), 0..., 0...]
            let decT = decay[0..., ti ..< (ti + 1), 0..., 0...]
            let bT = bScale[0..., ti ..< (ti + 1), 0..., 0...]
            let cT = cScale[0..., ti ..< (ti + 1), 0..., 0...]
            ssm = decT * ssm + bT * xt
            steps.append(cT * ssm + dVal * xt)
        }
        return (concatenated(steps, axis: 1), ssm)
    }
}

package final class HNetTransformerBlock: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE

    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(dModel: Int, dIntermediate: Int, heads: Int, kvHeads: Int, rmsNormEps: Float, ropeTheta: Float) {
        self.heads = heads
        self.kvHeads = kvHeads
        self.headDim = dModel / heads
        self.scale = 1.0 / Float(self.headDim).squareRoot()
        self.rope = RoPE(dimensions: self.headDim, traditional: false, base: ropeTheta)
        self._inputNorm.wrappedValue = RMSNorm(dimensions: dModel, eps: rmsNormEps)
        self._wq.wrappedValue = Linear(dModel, heads * self.headDim, bias: false)
        self._wk.wrappedValue = Linear(dModel, kvHeads * self.headDim, bias: false)
        self._wv.wrappedValue = Linear(dModel, kvHeads * self.headDim, bias: false)
        self._wo.wrappedValue = Linear(heads * self.headDim, dModel, bias: false)
        self._postNorm.wrappedValue = RMSNorm(dimensions: dModel, eps: rmsNormEps)
        self._gateProj.wrappedValue = Linear(dModel, dIntermediate, bias: false)
        self._upProj.wrappedValue = Linear(dModel, dIntermediate, bias: false)
        self._downProj.wrappedValue = Linear(dIntermediate, dModel, bias: false)
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        let normed = inputNorm(x)
        let ropeOffset = cache?.ropeOffset
        let q = applyRotaryPosition(rope, to: wq(normed).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3), offset: ropeOffset)
        let k = applyRotaryPosition(rope, to: wk(normed).reshaped(batch, seqLen, kvHeads, headDim).transposed(0, 2, 1, 3), offset: ropeOffset)
        let v = wv(normed).reshaped(batch, seqLen, kvHeads, headDim).transposed(0, 2, 1, 3)
        let attended = attentionWithCacheUpdate(
            queries: q, keys: k, values: v, cache: cache, scale: scale, mask: createAttentionMask(h: x, cache: cache)
        )
        let h = x + wo(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
        let mlpIn = postNorm(h)
        return h + downProj(silu(gateProj(mlpIn)) * upProj(mlpIn))
    }
}

package final class HNetLayerBlock: Module {
    let isSSM: Bool
    @ModuleInfo(key: "ssm") var ssm: HNetSSMBlock?
    @ModuleInfo(key: "attn") var attn: HNetTransformerBlock?

    package init(config: HNetConfiguration, depth: Int, isSSM: Bool) {
        self.isSSM = isSSM
        if isSSM {
            self._ssm.wrappedValue = HNetSSMBlock(
                dModel: config.dModel[depth],
                numHeads: config.numHeads[depth],
                dConv: config.dConv,
                rmsNormEps: config.rmsNormEps
            )
            self._attn.wrappedValue = nil
        } else {
            self._ssm.wrappedValue = nil
            self._attn.wrappedValue = HNetTransformerBlock(
                dModel: config.dModel[depth],
                dIntermediate: config.dIntermediate[depth],
                heads: config.numHeads[depth],
                kvHeads: config.numKVHeads[depth],
                rmsNormEps: config.rmsNormEps,
                ropeTheta: config.ropeTheta
            )
        }
        super.init()
    }
}

package final class HNetSequenceStack: Module {
    @ModuleInfo(key: "layers") var layers: [HNetLayerBlock]

    package init(config: HNetConfiguration, depth: Int, layout: [HNetLayerSpec]) {
        var built: [HNetLayerBlock] = []
        for spec in layout {
            for _ in 0 ..< spec.count {
                built.append(HNetLayerBlock(config: config, depth: depth, isSSM: spec.isSSM))
            }
        }
        self._layers.wrappedValue = built
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        cache: HNetCache?,
        slotForLayer: (Int) -> HNetLayerSlotTarget
    ) -> MLXArray {
        var hidden = x
        for (idx, layer) in layers.enumerated() {
            let slot = slotForLayer(idx)
            if let ssm = layer.ssm {
                let prev = cache.flatMap { Self.readLayerState(cache: $0, slot: slot) }
                let (nextHidden, nextState) = ssm(hidden, state: prev)
                hidden = nextHidden
                if let cache {
                    Self.writeLayerState(cache: cache, slot: slot, state: nextState)
                }
            } else if let attn = layer.attn {
                let kv = cache.map { HNetAttentionSlotCache(owner: $0, target: slot) }
                hidden = attn(hidden, cache: kv)
            }
        }
        return hidden
    }

    private static func readLayerState(cache: HNetCache, slot: HNetLayerSlotTarget) -> HNetLayerState {
        switch slot {
        case .encoder(let stage, let layer): return cache.stages[stage].encoderState[layer]
        case .decoder(let stage, let layer): return cache.stages[stage].decoderState[layer]
        case .trunk(let layer): return cache.trunkState[layer]
        }
    }

    private static func writeLayerState(cache: HNetCache, slot: HNetLayerSlotTarget, state: HNetLayerState) {
        switch slot {
        case .encoder(let stage, let layer): cache.stages[stage].encoderState[layer] = state
        case .decoder(let stage, let layer): cache.stages[stage].decoderState[layer] = state
        case .trunk(let layer): cache.trunkState[layer] = state
        }
    }
}

package final class HNetStageModule: Module {
    let stageIndex: Int
    let outerDim: Int
    let innerDim: Int

    @ModuleInfo(key: "encoder") var encoder: HNetSequenceStack
    @ModuleInfo(key: "routing_module") var routingModule: HNetRoutingModule
    @ModuleInfo(key: "dechunk") var dechunk: HNetDeChunkLayer
    @ModuleInfo(key: "decoder") var decoder: HNetSequenceStack
    @ParameterInfo(key: "pad_dimension") var padDimension: MLXArray?
    @ModuleInfo(key: "down_proj") var downProj: Linear?
    @ModuleInfo(key: "up_proj") var upProj: Linear?
    let chunkLayer = HNetChunkLayer()

    package init(config: HNetConfiguration, stageIndex: Int) {
        self.stageIndex = stageIndex
        let dOuter = config.dModel[stageIndex]
        let dInner = config.dModel[stageIndex + 1]
        self.outerDim = dOuter
        self.innerDim = dInner
        self._encoder.wrappedValue = HNetSequenceStack(config: config, depth: stageIndex, layout: config.encoderLayout(at: stageIndex))
        self._routingModule.wrappedValue = HNetRoutingModule(dModel: dOuter, targetRatio: config.targetRatios[stageIndex])
        self._dechunk.wrappedValue = HNetDeChunkLayer(dModel: dOuter)
        self._decoder.wrappedValue = HNetSequenceStack(config: config, depth: stageIndex, layout: config.decoderLayout(at: stageIndex))
        self._padDimension.wrappedValue = dInner > dOuter ? MLXArray.zeros([dInner - dOuter]) : nil
        self._downProj.wrappedValue = dInner < dOuter ? Linear(dOuter, dInner, bias: false) : nil
        self._upProj.wrappedValue = dInner < dOuter ? Linear(dInner, dOuter, bias: false) : nil
        super.init()
    }

    package func projectToInner(_ x: MLXArray) -> MLXArray {
        if innerDim == outerDim { return x }
        if let padDimension {
            let pad = broadcast(padDimension.asType(x.dtype), to: [x.dim(0), x.dim(1), innerDim - outerDim])
            return concatenated([x, pad], axis: -1)
        }
        return downProj?(x) ?? x[0..., 0..., ..<innerDim]
    }

    package func projectToOuter(_ x: MLXArray) -> MLXArray {
        if innerDim == outerDim { return x }
        if padDimension != nil {
            return x[0..., 0..., ..<outerDim]
        }
        return upProj?(x) ?? x[0..., 0..., ..<outerDim]
    }
}

public final class HNetModel: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelTypes = ["hnet", "cartesia_hnet"]
    public static let modelType = HNetConfiguration.modelType
    public static let supportedModelTypes = HNetConfiguration.supportedModelTypes

    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: HNetConfiguration

    @ModuleInfo(key: "embeddings") public var embeddings: Embedding
    @ModuleInfo(key: "stages") package var stageModules: [HNetStageModule]
    @ModuleInfo(key: "trunk") package var trunk: HNetSequenceStack
    @ModuleInfo(key: "norm_f") public var finalNorm: RMSNorm
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ configuration: HNetConfiguration) throws(BasaltError) {
        let config = try configuration.validated()
        self.configuration = config
        self.vocabularySize = config.vocabSize
        self.kvHeads = Self.computeKVHeads(config)
        self._embeddings.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.dModel[0])
        self._stageModules.wrappedValue = (0 ..< config.stages).map { HNetStageModule(config: config, stageIndex: $0) }
        self._trunk.wrappedValue = HNetSequenceStack(config: config, depth: config.stages, layout: config.trunkLayout())
        self._finalNorm.wrappedValue = RMSNorm(dimensions: config.dModel[0], eps: config.rmsNormEps)
        self._lmHead.wrappedValue = config.tieWordEmbeddings ? nil : Linear(config.dModel[0], config.vocabSize, bias: false)
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        try self.init(JSONDecoder.json5().decode(HNetConfiguration.self, from: data))
    }

    public var loraLayers: [Module] {
        let stageLayers = stageModules.flatMap { $0.encoder.layers + $0.decoder.layers }
        return stageLayers + trunk.layers
    }

    public func newCache(parameters _: GenerateParameters?) throws -> [any KVCache] {
        [HNetCache(validated: configuration)]
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithRoutingMetrics(inputs, cache: cache).logits
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let logits = forwardWithRoutingMetrics(input.tokens, cache: cache).logits
        return LMOutput(logits: logits, state: state)
    }

    public func forwardWithRoutingMetrics(
        _ inputs: MLXArray,
        cache: [any KVCache]?
    ) -> (logits: MLXArray, ratioLoss: MLXArray, boundaryRate: Float) {
        let batchTokens = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        guard batchTokens.dim(1) > 0 else {
            return (
                MLXArray.zeros([batchTokens.dim(0), 0, vocabularySize], dtype: .float32),
                MLXArray(Float(0.0)),
                0.0
            )
        }
        let hnetCache = cache?.hnetCache
        let embedded = embeddings(batchTokens)
        let stageRes = runStage(0, hidden: embedded, cache: hnetCache)
        let normed = finalNorm(stageRes.hidden)
        let logits = lmHead.map { $0(normed) } ?? embeddings.asLinear(normed)
        hnetCache?.recordRollbackPoint()
        let rateTensor = stageRes.topBoundaryFraction
        eval(rateTensor)
        return (logits, stageRes.ratioLossSum, rateTensor.item(Float.self))
    }

    private func runStage(
        _ stageIndex: Int,
        hidden: MLXArray,
        cache: HNetCache?
    ) -> (hidden: MLXArray, ratioLossSum: MLXArray, topBoundaryFraction: MLXArray) {
        let stage = stageModules[stageIndex]
        let encoded = stage.encoder(hidden, cache: cache) { .encoder(stage: stageIndex, layer: $0) }
        let prevKey = cache?.stages[stageIndex].lastRoutingKey
        let routing = stage.routingModule(encoded, previousKey: prevKey, forceFirstBoundary: prevKey == nil)
        let chunked = stage.chunkLayer(encoded, routing: routing)
        var totalRatioLoss = routing.ratioLoss
        let innerOut: MLXArray
        if chunked.selectedCount > 0 {
            let innerIn = stage.projectToInner(chunked.selectedHidden)
            if stageIndex + 1 < configuration.stages {
                let child = runStage(stageIndex + 1, hidden: innerIn, cache: cache)
                innerOut = stage.projectToOuter(child.hidden)
                totalRatioLoss = totalRatioLoss + child.ratioLossSum
            } else {
                let trunkOut = trunk(innerIn, cache: cache) { .trunk(layer: $0) }
                innerOut = stage.projectToOuter(trunkOut)
            }
        } else {
            innerOut = MLXArray.zeros([encoded.dim(0), 0, stage.outerDim], dtype: encoded.dtype)
        }
        let dechunkState = HNetDeChunkState(
            emaState: cache?.stages[stageIndex].lastEMAState,
            selectedOutput: cache?.stages[stageIndex].lastSelectedMainOutput
        )
        let dechunked = stage.dechunk(
            chunkOutputs: innerOut,
            chunked: chunked,
            routing: routing,
            residual: encoded,
            state: dechunkState
        )
        let decoded = stage.decoder(dechunked.output, cache: cache) { .decoder(stage: stageIndex, layer: $0) }
        if let cache {
            cache.stages[stageIndex].lastRoutingKey = stopGradient(routing.lastKey)
            cache.stages[stageIndex].lastEMAState = dechunked.nextState.emaState
            cache.stages[stageIndex].lastSelectedMainOutput = dechunked.nextState.selectedOutput
            cache.stages[stageIndex].tokenOffset += hidden.dim(1)
            cache.stages[stageIndex].chunkOffset += chunked.selectedCount
        }
        return (decoded, totalRatioLoss, routing.boundaryFraction)
    }

    private static func computeKVHeads(_ config: HNetConfiguration) -> [Int] {
        var result: [Int] = []
        for s in 0 ..< config.stages {
            let encCount = config.encoderLayout(at: s).reduce(0) { $0 + $1.count }
            let decCount = config.decoderLayout(at: s).reduce(0) { $0 + $1.count }
            result.append(contentsOf: Array(repeating: config.numKVHeads[s], count: encCount + decCount))
        }
        let trunkCount = config.trunkLayout().reduce(0) { $0 + $1.count }
        result.append(contentsOf: Array(repeating: config.numKVHeads[config.stages], count: trunkCount))
        return result
    }
}

extension HNetModel {
    public static func mapCartesiaPyTorchWeightKey(_ key: String) -> String? {
        if key.contains("rotary_emb.inv_freq") || key.contains("freqs_cis") { return nil }
        if let top = Self.topLevelKeyMap[key] { return top }
        guard key.hasPrefix("backbone.") else { return key }
        var rest = String(key.dropFirst("backbone.".count))
        var depth = 0
        while rest.hasPrefix("main_network.") {
            rest = String(rest.dropFirst("main_network.".count))
            depth += 1
        }
        if rest.hasPrefix("layers.") {
            return mapLayerKey(prefix: "trunk.", layerSubkey: rest, defaultSSM: false)
        }
        if rest == "norm_f.weight" { return "norm_f.weight" }
        return mapStageSubkey(rest, stagePrefix: "stages.\(depth).")
    }

    private static let topLevelKeyMap: [String: String] = [
        "embeddings.weight": "embeddings.weight",
        "backbone.embeddings.weight": "embeddings.weight",
        "lm_head.weight": "lm_head.weight",
        "norm_f.weight": "norm_f.weight",
        "backbone.norm_f.weight": "norm_f.weight",
    ]

    private static func mapStageSubkey(_ rest: String, stagePrefix: String) -> String? {
        if rest.hasPrefix("routing_module.") || rest == "pad_dimension" {
            return stagePrefix + rest
        }
        if rest.hasPrefix("residual_proj.") {
            return stagePrefix + "dechunk." + rest
        }
        if rest.hasPrefix("encoder.layers.") {
            return mapLayerKey(prefix: stagePrefix + "encoder.", layerSubkey: String(rest.dropFirst("encoder.".count)), defaultSSM: true)
        }
        if rest.hasPrefix("decoder.layers.") {
            return mapLayerKey(prefix: stagePrefix + "decoder.", layerSubkey: String(rest.dropFirst("decoder.".count)), defaultSSM: true)
        }
        return nil
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(weights.count)
        for (rawKey, value) in weights {
            guard let targetKey = Self.mapCartesiaPyTorchWeightKey(rawKey) else { continue }
            if configuration.tieWordEmbeddings && targetKey.hasPrefix("lm_head.") {
                continue
            }
            if targetKey.hasSuffix(".ssm.conv_weight"), value.ndim == 3, value.dim(1) == 1 {
                mapped[targetKey] = value.squeezed(axis: 1).transposed(1, 0)
            } else {
                mapped[targetKey] = value
            }
        }
        return mapped
    }

    private static func mapLayerKey(prefix: String, layerSubkey: String, defaultSSM: Bool) -> String? {
        let parts = layerSubkey.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "layers" else { return nil }
        let idx = parts[1]
        let leaf = String(parts[2])
        let layerBase = "\(prefix)layers.\(idx)."
        if leaf == "mixer.out_proj.weight" {
            return layerBase + (defaultSSM ? "ssm.out_proj.weight" : "attn.o_proj.weight")
        }
        if leaf == "norm1.weight" || leaf == "norm.weight" {
            return layerBase + (defaultSSM ? "ssm.norm.weight" : "attn.input_layernorm.weight")
        }
        if let ssmLeaf = mapSSMLeaf(leaf) {
            return layerBase + "ssm." + ssmLeaf
        }
        if let attnLeaf = mapAttentionLeaf(leaf) {
            return layerBase + "attn." + attnLeaf
        }
        return nil
    }

    private static func mapSSMLeaf(_ leaf: String) -> String? {
        switch leaf {
        case "mixer.in_proj.weight": return "in_proj.weight"
        case "mixer.conv1d.weight": return "conv_weight"
        case "mixer.conv1d.bias": return "conv_bias"
        case "mixer.dt_proj.weight": return "dt_proj.weight"
        case "mixer.dt_proj.bias", "mixer.dt_bias": return "dt_proj.bias"
        case "mixer.in_proj_ba.weight": return "in_proj_ba.weight"
        case "mixer.A_log": return "A_log"
        case "mixer.D": return "D"
        default: return nil
        }
    }

    private static func mapAttentionLeaf(_ leaf: String) -> String? {
        switch leaf {
        case "input_layernorm.weight": return "input_layernorm.weight"
        case "norm2.weight", "post_attention_layernorm.weight": return "post_attention_layernorm.weight"
        case "mixer.Wqkv.weight": return "wqkv.weight"
        case "mixer.q_proj.weight", "self_attn.q_proj.weight": return "q_proj.weight"
        case "mixer.k_proj.weight", "self_attn.k_proj.weight": return "k_proj.weight"
        case "mixer.v_proj.weight", "self_attn.v_proj.weight": return "v_proj.weight"
        case "mixer.o_proj.weight", "self_attn.o_proj.weight", "self_attn.out_proj.weight": return "o_proj.weight"
        case "mlp.fc1.weight", "mlp.gate_proj.weight": return "gate_proj.weight"
        case "mlp.fc3.weight", "mlp.up_proj.weight": return "up_proj.weight"
        case "mlp.fc2.weight", "mlp.down_proj.weight": return "down_proj.weight"
        default: return nil
        }
    }
}
