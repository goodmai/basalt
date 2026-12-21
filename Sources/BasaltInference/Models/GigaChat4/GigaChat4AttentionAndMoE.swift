import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GigaChat4ProbeHelper {
    package static func applyHeadProbe(
        _ perHead: MLXArray,
        layerIdx: Int,
        heads: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        guard let probe else { return perHead }
        var out = perHead
        if let mask = probe.headMask(layer: layerIdx) {
            let shaped = mask.ndim == 2
                ? mask.transposed(1, 0).reshaped(1, heads, mask.dim(0), 1)
                : mask.reshaped(1, heads, 1, 1)
            out = out * shaped.asType(out.dtype)
        }
        probe.headOutputs(layer: layerIdx, out)
        return out
    }
}

package final class GigaChat4MLAAttention: Module {
    let layerIdx: Int
    let mla: BasaltMLAConfig
    let numHeads: Int
    let qLoraRank: Int?
    let kvLoraRank: Int
    let qkNopeHeadDim: Int
    let qkRopeHeadDim: Int
    let vHeadDim: Int
    let qHeadDim: Int
    let rope: any RoPELayer
    private weak var validatedKvBProj: Linear?

    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: GigaChat4Norm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProjWithMqa: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: GigaChat4Norm
    @ModuleInfo(key: "embed_q") var embedQ: BasaltMultiLinearProjection?
    @ModuleInfo(key: "unembed_out") var unembedOut: BasaltMultiLinearProjection?
    @ModuleInfo(key: "kv_b_proj") var kvBProj: Linear?
    @ModuleInfo(key: "g_proj") var gProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "indexer") var indexer: DSALightningIndexer?

    package init(_ config: GigaChat4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.numHeads = config.numAttentionHeads
        self.qLoraRank = config.qLoraRank
        self.kvLoraRank = config.kvLoraRank
        self.qkNopeHeadDim = config.qkNopeHeadDim
        self.qkRopeHeadDim = config.qkRopeHeadDim
        self.vHeadDim = config.vHeadDim
        self.qHeadDim = config.qkHeadDim
        let ropeScaling = Self.mlxRoPEScaling(config.ropeScaling)
        self.mla = BasaltMLAConfig(
            heads: numHeads,
            kvLoraRank: kvLoraRank,
            qkNopeHeadDim: qkNopeHeadDim,
            qkRopeHeadDim: qkRopeHeadDim,
            vHeadDim: vHeadDim,
            ropeScaling: ropeScaling
        )
        let hidden = config.hiddenSize
        let bias = config.attentionBias
        if let qLoraRank {
            self._qAProj.wrappedValue = Linear(hidden, qLoraRank, bias: bias)
            self._qALayerNorm.wrappedValue = GigaChat4Norm(dimensions: qLoraRank, config: config, scale: config.alphaQ)
            self._qBProj.wrappedValue = Linear(qLoraRank, numHeads * qHeadDim, bias: false)
        } else {
            self._qProj.wrappedValue = Linear(hidden, numHeads * qHeadDim, bias: bias)
        }
        self._kvAProjWithMqa.wrappedValue = Linear(hidden, kvLoraRank + qkRopeHeadDim, bias: bias)
        self._kvALayerNorm.wrappedValue = GigaChat4Norm(dimensions: kvLoraRank, config: config, scale: config.alphaKV)
        self._embedQ.wrappedValue = BasaltMultiLinear(inputDims: qkNopeHeadDim, outputDims: kvLoraRank, numHeads: numHeads)
        self._unembedOut.wrappedValue = BasaltMultiLinear(inputDims: kvLoraRank, outputDims: vHeadDim, numHeads: numHeads)
        if config.attentionGate {
            self._gProj.wrappedValue = Linear(hidden, numHeads * vHeadDim, bias: false)
        }
        self._oProj.wrappedValue = Linear(numHeads * vHeadDim, hidden, bias: bias)
        if config.usesDSAIndexer(at: layerIdx), let topK = config.indexTopK {
            var idxCfg = DSALightningIndexer.Config(
                indexHeads: config.indexNHeads ?? 64,
                indexHeadDim: config.indexHeadDim ?? 128,
                topK: topK,
                ropeHeadDim: qkRopeHeadDim,
                useMetal: true
            )
            idxCfg.ropeTheta = config.ropeTheta
            idxCfg.ropeInterleave = false
            idxCfg.rmsNormEps = config.rmsNormEps
            idxCfg.useRMSNormForKeys = true
            idxCfg.maxPositionEmbeddings = config.maxPositionEmbeddings
            idxCfg.ropeScaling = ropeScaling
            self._indexer.wrappedValue = DSALightningIndexer(hiddenSize: hidden, qInputDim: qLoraRank, config: idxCfg)
        }
        self.rope = initializeRope(
            dims: qkRopeHeadDim,
            base: config.ropeTheta,
            traditional: config.ropeInterleave,
            scalingConfig: ropeScaling,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )
    }

    package var projections: BasaltMLAProjections {
        if let kvBProj { return .combined(kvBProj) }
        guard let embedQ, let unembedOut else {
            preconditionFailure("GigaChat4MLAAttention missing MLA output projections")
        }
        return .perHead(embedQ: embedQ, unembedOut: unembedOut)
    }

    package func useCombinedProjection() {
        guard kvBProj == nil else { return }
        update(
            modules: ModuleChildren(values: [
                "embed_q": .none,
                "unembed_out": .none,
                "kv_b_proj": .value(Linear(kvLoraRank, numHeads * (qkNopeHeadDim + vHeadDim), bias: false)),
            ])
        )
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let prevOffset = cache?.offset ?? 0
        let ropeOffset = cache?.ropeOffset
        let (qNope, qPe, qLatent) = projectQuery(x, batch: batch, length: length, offset: ropeOffset)
        let (kvLatent, kPe) = projectLatentKV(x, batch: batch, length: length, offset: ropeOffset)
        let currentProj = checkedProjections()
        var attended = attend(GigaChat4AttendContext(
            qNope: qNope, qPe: qPe, qLatent: qLatent, kvLatent: kvLatent, kPe: kPe,
            x: x, mask: mask, prevOffset: prevOffset, cache: cache, projections: currentProj
        ))
        attended = GigaChat4ProbeHelper.applyHeadProbe(attended, layerIdx: layerIdx, heads: numHeads, probe: probe)
        var merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, -1)
        if let gProj {
            merged = merged * sigmoid(gProj(x).asType(.float32)).asType(merged.dtype)
        }
        return oProj(merged)
    }

    private func attend(_ ctx: GigaChat4AttendContext) -> MLXArray {
        if let indexer {
            let dsaCache = ctx.cache as? DSALatentKVCache
            let totalLen = (dsaCache?.cachedKIndex?.dim(1) ?? 0) + ctx.x.dim(1)
            if totalLen > indexer.config.topK, !Self.requiresDenseMaskFallback(ctx.mask, cache: ctx.cache) {
                let isCausal = Self.isCausalMask(ctx.mask)
                let topIdx = indexer.selectTopK(x: ctx.x, qInput: ctx.qLatent, cache: dsaCache, causal: isCausal, qOffset: ctx.prevOffset).indices
                let (latent, pe) = ctx.cache?.update(keys: ctx.kvLatent, values: ctx.kPe) ?? (ctx.kvLatent, ctx.kPe)
                let latentOut = DSALightningIndexerMetal.sparseLatentAttention(
                    DSALightningIndexerMetal.SparseLatentInputs(qAbsorbed: ctx.projections.absorbQuery(ctx.qNope, mla), qPe: ctx.qPe, cKV: latent, kPe: pe, topIndices: topIdx, valueHeadGate: nil),
                    options: DSALightningIndexerMetal.SparseLatentOptions(scale: mla.scale, causal: isCausal, qOffset: ctx.prevOffset, useMetal: indexer.config.useMetal && !training)
                )
                return ctx.projections.unembed(latentOut, mla)
            }
            indexer.recordKeysOnly(x: ctx.x, cache: dsaCache, offset: ctx.prevOffset)
        }
        let (latent, pe) = ctx.cache?.update(keys: ctx.kvLatent, values: ctx.kPe) ?? (ctx.kvLatent, ctx.kPe)
        return mla.attention(qNope: ctx.qNope, qPe: ctx.qPe, latent: latent, pe: pe, mask: ctx.mask, projections: ctx.projections)
    }

    private func projectQuery(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (qNope: MLXArray, qPe: MLXArray, qLatent: MLXArray?) {
        let qLatent: MLXArray?
        let qRaw: MLXArray
        if let qAProj, let qALayerNorm, let qBProj {
            let latent = qALayerNorm(qAProj(x))
            qLatent = latent
            qRaw = qBProj(latent)
        } else if let qProj {
            qLatent = nil
            qRaw = qProj(x)
        } else {
            preconditionFailure("GigaChat4MLAAttention missing query projection")
        }
        let shaped = qRaw.reshaped(batch, length, numHeads, qHeadDim).transposed(0, 2, 1, 3)
        let parts = split(shaped, indices: [qkNopeHeadDim], axis: -1)
        return (parts[0], applyRotaryPosition(rope, to: parts[1], offset: offset), qLatent)
    }

    private func projectLatentKV(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (kvLatent: MLXArray, kPe: MLXArray) {
        let splitKV = split(kvAProjWithMqa(x), indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(splitKV[0]), axis: 1)
        let kPeRaw = splitKV[1].reshaped(batch, length, 1, qkRopeHeadDim).transposed(0, 2, 1, 3)
        return (kvLatent, applyRotaryPosition(rope, to: kPeRaw, offset: offset))
    }

    private func checkedProjections() -> BasaltMLAProjections {
        let current = projections
        guard let kvBProj else { return current }
        if validatedKvBProj === kvBProj { return current }
        do {
            try current.validate(mla, context: "gigachat4")
        } catch {
            preconditionFailure("\(error)")
        }
        validatedKvBProj = kvBProj
        return current
    }

    private static func mlxRoPEScaling(_ raw: [String: GigaChat4ConfigScalar]?) -> [String: StringOrNumber]? {
        raw?.mapValues { scalar in
            switch scalar {
            case .bool(let v): .bool(v)
            case .int(let v): .int(v)
            case .float(let v): .float(v)
            case .ints(let v): .ints(v)
            case .floats(let v): .floats(v)
            case .string(let v): .string(v)
            }
        }
    }
}

extension GigaChat4MLAAttention {
    private static func isCausalMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .causal, .array: true
        case .none: false
        case .arrays(let list): !list.isEmpty
        }
    }

    private static func requiresDenseMaskFallback(
        _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> Bool {
        if cache is BatchKVCache || cache is BatchRotatingKVCache { return true }
        switch mask {
        case .array:
            return true
        case .arrays(let list):
            return !list.isEmpty
        case .causal, .none:
            return false
        }
    }
}

package final class GigaChat4RMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let useSigmoidGate: Bool
    let gateScale: Float

    package init(dimensions: Int, eps: Float, useSigmoidGate: Bool = false, gateScale: Float = 1.0) {
        self.eps = eps
        self.useSigmoidGate = useSigmoidGate
        self.gateScale = gateScale
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    package func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray? = nil) -> MLXArray {
        if useSigmoidGate {
            var y = MLXFast.rmsNorm(hiddenStates.asType(.float32), weight: weight.asType(.float32), eps: eps)
            if let gate {
                y = y * sigmoid(gate.asType(.float32))
            }
            let cast = y.asType(hiddenStates.dtype)
            return gateScale == 1.0 ? cast : (cast * gateScale).asType(hiddenStates.dtype)
        }
        var x = MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps)
        if let gate {
            x = (silu(gate.asType(.float32)) * x.asType(.float32)).asType(hiddenStates.dtype)
        }
        return x
    }
}

package final class GigaChat4LinearAttention: Module {
    let layerIdx: Int
    let hiddenSize: Int
    let numKHeads: Int
    let numVHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear?
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear?
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear?
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear?
    @ModuleInfo(key: "in_proj_qkvz") var inProjQKVZ: Linear?
    @ModuleInfo(key: "in_proj_ba") var inProjBA: Linear?
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: GigaChat4RMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: GigaChat4Configuration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self.hiddenSize = config.hiddenSize
        self.numKHeads = config.linearNumKeyHeads
        self.numVHeads = config.linearNumValueHeads
        self.headKDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.keyDim = numKHeads * headKDim
        self.valueDim = numVHeads * headVDim
        self.convKernelSize = config.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
            stride: 1, padding: 0, dilation: 1, groups: convDim, bias: false
        )
        if config.usesFusedLinearProj {
            self._inProjQKVZ.wrappedValue = Linear(hiddenSize, convDim + valueDim, bias: false)
            self._inProjBA.wrappedValue = Linear(hiddenSize, numVHeads * 2, bias: false)
        } else {
            self._inProjQKV.wrappedValue = Linear(hiddenSize, convDim, bias: false)
            self._inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
            self._inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
            self._inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        }
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads], dtype: .float32)
        self._aLog.wrappedValue = log(MLXRandom.uniform(low: 0.01, high: 16, [numVHeads], dtype: .float32))
        self._norm.wrappedValue = GigaChat4RMSNormGated(
            dimensions: headVDim,
            eps: config.linearAttnONormEps ?? config.rmsNormEps,
            useSigmoidGate: config.usesLinearSigmoidGate,
            gateScale: config.linearSigmoidGateScale
        )
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
    }

    package func callAsFunction(
        _ x: MLXArray,
        cache: KVCache? = nil,
        probe: (any ForwardProbe)? = nil,
        recordCheckpoints: Bool = false
    ) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        guard steps > 0 else { return MLXArray.zeros([batch, 0, hiddenSize], dtype: x.dtype) }
        let ssmMask = (cache as? ArraysCache)?.makeMask(N: steps)
        let (qkv, z, b, a) = projectInputs(x, batch: batch, steps: steps)
        let linearCache = recordCheckpoints ? (cache as? GigaChat4LinearCache) : nil
        let (convOut, newConvState, stepConvs) = convolveQKVSteps(
            qkv, batch: batch, prevConvState: slotValue(cache, 0), mask: ssmMask,
            captureSteps: linearCache != nil && steps > 1 && steps <= GigaChat4LinearCache.maximumRewind
        )
        let (qNormed, kNormed, v) = normalizeQKV(convOut, batch: batch, steps: steps)
        let inputs = GigaChat4RecurrentInputs(q: qNormed, k: kNormed, v: v, a: a, b: b, prevRecState: slotValue(cache, 1))
        let (out, newRecState) = runRecurrentUpdate(inputs, linearCache: linearCache, stepConvs: stepConvs, mask: ssmMask)
        commitLinearCache(cache, convState: newConvState, recState: newRecState, steps: steps, recordCheckpoints: recordCheckpoints)
        var gated = norm(out, gate: z)
        if let probe {
            let perHead = GigaChat4ProbeHelper.applyHeadProbe(
                gated.transposed(0, 2, 1, 3), layerIdx: layerIdx, heads: numVHeads, probe: probe
            )
            gated = perHead.transposed(0, 2, 1, 3)
        }
        return outProj(gated.reshaped(batch, steps, -1))
    }

    private func projectInputs(_ x: MLXArray, batch: Int, steps: Int) -> (qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray) {
        if let inProjQKVZ, let inProjBA {
            let vPerK = numVHeads / max(1, numKHeads)
            let parts = MLX.split(inProjQKVZ(x).reshaped(batch, steps, numKHeads, -1), indices: [headKDim, 2 * headKDim, 2 * headKDim + vPerK * headVDim], axis: -1)
            let ba = MLX.split(inProjBA(x).reshaped(batch, steps, numKHeads, -1), indices: [vPerK], axis: -1)
            let mixed = concatenated([parts[0].reshaped(batch, steps, keyDim), parts[1].reshaped(batch, steps, keyDim), parts[2].reshaped(batch, steps, valueDim)], axis: -1)
            return (mixed, parts[3].reshaped(batch, steps, numVHeads, headVDim), ba[0].reshaped(batch, steps, numVHeads), ba[1].reshaped(batch, steps, numVHeads))
        }
        guard let inProjQKV, let inProjZ, let inProjB, let inProjA else {
            preconditionFailure("GigaChat4LinearAttention missing input projections")
        }
        return (inProjQKV(x), inProjZ(x).reshaped(batch, steps, numVHeads, headVDim), inProjB(x), inProjA(x))
    }

    private func convolveQKV(
        _ qkvRaw: MLXArray,
        batch: Int,
        cache: ArraysCache?,
        mask: MLXArray?
    ) -> (convOut: MLXArray, newState: MLXArray) {
        var qkv = qkvRaw
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }
        let history = max(convKernelSize - 1, 0)
        let prevConv = cache?[0] ?? MLXArray.zeros([batch, history, convDim], dtype: qkv.dtype)
        let convInput = concatenated([prevConv, qkv], axis: 1)
        let newState = history == 0
            ? MLXArray.zeros([batch, 0, convDim], dtype: qkv.dtype)
            : contiguous(convInput[0..., (convInput.dim(1) - history)..., 0...])
        return (silu(conv1d(convInput)), newState)
    }

    private func normalizeQKV(_ convOut: MLXArray, batch: Int, steps: Int) -> (MLXArray, MLXArray, MLXArray) {
        let splitConv = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = splitConv[0].reshaped(batch, steps, numKHeads, headKDim)
        let k = splitConv[1].reshaped(batch, steps, numKHeads, headKDim)
        let v = splitConv[2].reshaped(batch, steps, numVHeads, headVDim)
        let invScale = pow(Float(headKDim), -0.5)
        let qNormed = MLXArray(invScale * invScale).asType(q.dtype) * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
        let kNormed = MLXArray(invScale).asType(k.dtype) * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)
        return (qNormed, kNormed, v)
    }
}

package final class GigaChat4MLP: Module, UnaryLayer {
    let swigluLimit: Float
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(hiddenSize: Int, intermediateSize: Int, swigluLimit: Float = 0, bias: Bool = false) {
        self.swigluLimit = swigluLimit
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: bias)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: bias)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(GigaChat4Activation.clampedSwiGLU(gate: gateProj(x), up: upProj(x), limit: swigluLimit))
    }
}
