import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

struct NemotronPrefillMambaLayer {
    let norm: any UnaryLayer
    let conv1d: Conv1d
    let inProj: any UnaryLayer
    let outProj: any UnaryLayer
    let aLog: MLXArray
    let dtBias: MLXArray
    let dParam: MLXArray
    let normWeight: MLXArray
    let normOnes: MLXArray
    let dtLimits: NemotronDTLimits
    let normEps: Float
    let numHeads: Int
    let numGroups: Int
    let headDim: Int
    let ssmStateSize: Int
    let kernelSize: Int
    let intermediateSize: Int
    let convDim: Int
    let groupSize: Int
}

struct NemotronPrefillAttentionLayer {
    let norm: any UnaryLayer
    let wq: any UnaryLayer
    let wk: any UnaryLayer
    let wv: any UnaryLayer
    let wo: any UnaryLayer
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
}

struct NemotronPrefillUnaryLayer {
    let norm: any UnaryLayer
    let mixer: any UnaryLayer
}

enum NemotronPrefillLayerKind {
    case mamba(NemotronPrefillMambaLayer, cacheIndex: Int)
    case attention(NemotronPrefillAttentionLayer, cacheIndex: Int)
    case unary(NemotronPrefillUnaryLayer)
}

struct NemotronPrefillLayerEntry {
    let layerIndex: Int
    let kind: NemotronPrefillLayerKind
}

struct NemotronPrefillPlan {
    let embeddings: Embedding
    let normF: RMSNorm
    let lmHead: Linear?
    let layers: [NemotronPrefillLayerEntry]
    let mambaSlots: [NemotronMambaCacheSlot]
    let expectedCacheCount: Int
    let firstAttentionCacheIndex: Int?
}

enum NemotronPrefillPlanner {
    private struct BuilderState {
        var layers: [NemotronPrefillLayerEntry] = []
        var mambaSlots: [NemotronMambaCacheSlot] = []
        var cacheCount = 0
        var firstAttentionCacheIndex: Int?
    }

    static func extract(from model: NemotronLightningModel) -> NemotronPrefillPlan? {
        let top = model.backbone.children()
        guard let embeddings = top[unwrapping: "embeddings"] as? Embedding,
              let normF = top[unwrapping: "norm_f"] as? RMSNorm,
              case .array(let layerItems)? = top["layers"],
              !layerItems.isEmpty
        else { return nil }
        var state = BuilderState()
        for (layerIndex, item) in layerItems.enumerated() {
            guard case .value(let layerMod) = item,
                  appendLayer(layerMod, layerIndex: layerIndex, config: model.configuration, state: &state)
            else { return nil }
        }
        guard !state.mambaSlots.isEmpty else { return nil }
        return NemotronPrefillPlan(
            embeddings: embeddings,
            normF: normF,
            lmHead: model.lmHead,
            layers: state.layers,
            mambaSlots: state.mambaSlots,
            expectedCacheCount: state.cacheCount,
            firstAttentionCacheIndex: state.firstAttentionCacheIndex
        )
    }

    private static func appendLayer(
        _ layerMod: Module,
        layerIndex: Int,
        config: NemotronHConfiguration,
        state: inout BuilderState
    ) -> Bool {
        let children = layerMod.children()
        guard let norm = children[unwrapping: "norm"] as? any UnaryLayer,
              let mixer = children[unwrapping: "mixer"]
        else { return false }
        let mc = mixer.children()
        if mc[unwrapping: "conv1d"] != nil {
            guard let mamba = extractMamba(norm: norm, mixer: mixer, config: config) else { return false }
            let cacheIndex = state.cacheCount
            state.layers.append(NemotronPrefillLayerEntry(layerIndex: layerIndex, kind: .mamba(mamba, cacheIndex: cacheIndex)))
            state.mambaSlots.append(NemotronMambaCacheSlot(
                cacheIndex: cacheIndex, convDim: mamba.convDim, kernelSize: mamba.kernelSize,
                numHeads: mamba.numHeads, headDim: mamba.headDim, ssmStateSize: mamba.ssmStateSize
            ))
            state.cacheCount += 1
            return true
        }
        if mc[unwrapping: "q_proj"] != nil {
            guard let attn = extractAttention(norm: norm, mixer: mixer, config: config) else { return false }
            let cacheIndex = state.cacheCount
            if state.firstAttentionCacheIndex == nil { state.firstAttentionCacheIndex = cacheIndex }
            state.layers.append(NemotronPrefillLayerEntry(layerIndex: layerIndex, kind: .attention(attn, cacheIndex: cacheIndex)))
            state.cacheCount += 1
            return true
        }
        guard let unaryMixer = mixer as? any UnaryLayer else { return false }
        state.layers.append(NemotronPrefillLayerEntry(
            layerIndex: layerIndex,
            kind: .unary(NemotronPrefillUnaryLayer(norm: norm, mixer: unaryMixer))
        ))
        return true
    }

    private static func extractAttention(
        norm: any UnaryLayer,
        mixer: Module,
        config: NemotronHConfiguration
    ) -> NemotronPrefillAttentionLayer? {
        let mc = mixer.children()
        let numHeads = config.numAttentionHeads
        let numKVHeads = config.numKeyValueHeads
        let headDim = config.headDim ?? (config.hiddenSize / max(1, numHeads))
        guard numHeads > 0, numKVHeads > 0, headDim > 0,
              let wq = mc[unwrapping: "q_proj"] as? any UnaryLayer,
              let wk = mc[unwrapping: "k_proj"] as? any UnaryLayer,
              let wv = mc[unwrapping: "v_proj"] as? any UnaryLayer,
              let wo = mc[unwrapping: "o_proj"] as? any UnaryLayer
        else { return nil }
        return NemotronPrefillAttentionLayer(
            norm: norm, wq: wq, wk: wk, wv: wv, wo: wo,
            numHeads: numHeads, numKVHeads: numKVHeads, headDim: headDim,
            scale: pow(Float(headDim), -0.5)
        )
    }

    private static func extractMamba(
        norm: any UnaryLayer,
        mixer: Module,
        config: NemotronHConfiguration
    ) -> NemotronPrefillMambaLayer? {
        guard hasValidMambaDims(config) else { return nil }
        let inter = config.mambaNumHeads * config.mambaHeadDim
        let convDim = inter + 2 * config.nGroups * config.ssmStateSize
        let mc = mixer.children()
        guard let conv1d = mc[unwrapping: "conv1d"] as? Conv1d,
              isValidConv1d(conv1d, convDim: convDim, kernelSize: config.convKernel),
              let inProj = mc[unwrapping: "in_proj"] as? any UnaryLayer,
              let outProj = mc[unwrapping: "out_proj"] as? any UnaryLayer,
              let params = extractMambaParams(mixer, numHeads: config.mambaNumHeads, inter: inter)
        else { return nil }
        let groupSize = inter / config.nGroups
        return NemotronPrefillMambaLayer(
            norm: norm, conv1d: conv1d, inProj: inProj, outProj: outProj,
            aLog: params.aLog, dtBias: params.dtBias, dParam: params.dParam,
            normWeight: params.normWeight,
            normOnes: MLXArray.ones([groupSize], dtype: .float32),
            dtLimits: NemotronDTLimits(min: config.timeStepLimitMin, max: config.timeStepLimitMax),
            normEps: config.layerNormEpsilon, numHeads: config.mambaNumHeads, numGroups: config.nGroups,
            headDim: config.mambaHeadDim, ssmStateSize: config.ssmStateSize, kernelSize: config.convKernel,
            intermediateSize: inter, convDim: convDim, groupSize: groupSize
        )
    }
}

extension NemotronPrefillPlanner {
    private static func hasValidMambaDims(_ config: NemotronHConfiguration) -> Bool {
        let numHeads = config.mambaNumHeads
        let headDim = config.mambaHeadDim
        let stateSize = config.ssmStateSize
        let numGroups = config.nGroups
        let k = config.convKernel
        guard numHeads > 0, headDim > 0, stateSize > 0, numGroups > 0 else { return false }
        let inter = numHeads * headDim
        return numHeads.isMultiple(of: numGroups)
            && inter.isMultiple(of: numGroups)
            && k >= NemotronFusedSSMPrefillKernel.minKernelSize
            && k <= NemotronFusedSSMPrefillKernel.maxKernelSize
    }

    private static func isValidConv1d(_ conv1d: Conv1d, convDim: Int, kernelSize: Int) -> Bool {
        let weightDType = conv1d.weight.dtype
        let biasOK = conv1d.bias.map { $0.shape == [convDim] && $0.dtype == weightDType } ?? true
        return conv1d.stride == 1 && conv1d.padding == 0 && conv1d.dilation == 1
            && conv1d.groups == convDim
            && conv1d.weight.shape == [convDim, kernelSize, 1]
            && NemotronFusedSSMPrefillKernel.supportedDTypes.contains(weightDType)
            && biasOK
    }

    private static func extractMambaParams(
        _ mixer: Module,
        numHeads: Int,
        inter: Int
    ) -> (aLog: MLXArray, dtBias: MLXArray, dParam: MLXArray, normWeight: MLXArray)? {
        let mp = mixer.parameters()
        guard let normMod = mixer.children()[unwrapping: "norm"],
              case .value(let normWeight)? = normMod.parameters()["weight"],
              case .value(let aLog)? = mp["A_log"],
              case .value(let dtBias)? = mp["dt_bias"],
              case .value(let dParam)? = mp["D"],
              normWeight.shape == [inter], aLog.shape == [numHeads],
              dtBias.shape == [numHeads], dParam.shape == [numHeads],
              NemotronFusedSSMPrefillKernel.supportedDTypes.contains(aLog.dtype),
              NemotronFusedSSMPrefillKernel.supportedDTypes.contains(dtBias.dtype)
        else { return nil }
        return (aLog, dtBias, dParam, normWeight)
    }
}

enum NemotronFusedSSMPrefillExecutor {
    private static let ssmChunkSize = 256

    private struct SSMChunkInputs {
        let dtx: MLXArray
        let dtA: MLXArray
        let bMat: MLXArray
        let cMat: MLXArray
        let repeats: Int
    }

    static func runMambaPrefill(
        _ hidden: MLXArray,
        plan: NemotronPrefillMambaLayer,
        cache: MambaCache?
    ) -> MLXArray {
        let xNorm = plan.norm(hidden)
        let (b, l) = (xNorm.dim(0), xNorm.dim(1))
        let projected = plan.inProj(xNorm)
        let convReq = NemotronPrefillConvSiluRequest(
            x: projected,
            convState: cache?[0],
            convWeight: plan.conv1d.weight,
            convBias: plan.conv1d.bias,
            inputOffset: plan.intermediateSize
        )
        let conv = NemotronFusedSSMPrefillKernel.convSiluPrefill(convReq, useMetal: true)
        let dtReq = NemotronPrefillDTDecayRequest(
            dt: projected,
            dtBias: plan.dtBias,
            aLog: plan.aLog,
            timeStepLimit: plan.dtLimits,
            dtOffset: plan.intermediateSize + plan.convDim
        )
        let dtDecay = NemotronFusedSSMPrefillKernel.dtDecayPrefill(dtReq, useMetal: true)
        let inter = plan.intermediateSize
        let gd = plan.numGroups * plan.ssmStateSize
        let x = conv.convOut[0..., 0..., 0 ..< inter].reshaped([b, l, plan.numHeads, plan.headDim]).asType(.float32)
        let bMat = conv.convOut[0..., 0..., inter ..< (inter + gd)].reshaped([b, l, plan.numGroups, plan.ssmStateSize]).asType(.float32)
        let cMat = conv.convOut[0..., 0..., (inter + gd) ..< plan.convDim].reshaped([b, l, plan.numGroups, plan.ssmStateSize]).asType(.float32)
        let (y, nextState) = runSSMScan(
            x: x,
            bMat: bMat,
            cMat: cMat,
            dt: dtDecay.dt,
            plan: plan,
            previousState: cache?[1]
        )
        if let cache {
            cache[0] = conv.newConvState
            cache[1] = nextState
            cache.advance(l)
        }
        let gate = projected[0..., 0..., 0 ..< inter]
        let flattenedY = y.asType(xNorm.dtype).flattened(start: 2)
        let gated = flattenedY.asType(.float32) * silu(gate.asType(.float32))
        let unflat = gated.reshaped([b, l, plan.numGroups, plan.groupSize])
        let normed = MLXFast.rmsNorm(unflat, weight: plan.normOnes, eps: plan.normEps)
        let normOut = (plan.normWeight * normed.reshaped([b, l, inter])).asType(xNorm.dtype)
        return hidden + plan.outProj(normOut)
    }

    static func runAttentionPrefill(
        _ attn: NemotronPrefillAttentionLayer,
        hidden: MLXArray,
        cache: KVCache?,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (b, l) = (hidden.dim(0), hidden.dim(1))
        let normH = attn.norm(hidden)
        let q = attn.wq(normH).reshaped(b, l, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        let k = attn.wk(normH).reshaped(b, l, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let v = attn.wv(normH).reshaped(b, l, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let out = attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: attn.scale, mask: mask)
            .transposed(0, 2, 1, 3)
            .reshaped(b, l, -1)
        return hidden + attn.wo(out)
    }

    private static func runSSMScan(
        x: MLXArray,
        bMat: MLXArray,
        cMat: MLXArray,
        dt: MLXArray,
        plan: NemotronPrefillMambaLayer,
        previousState: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let (b, l, h, _) = x.shape4
        let repeats = plan.numHeads / plan.numGroups
        let aVal = -MLX.exp(plan.aLog).asType(dt.dtype)
        let dtA = dt * aVal.reshaped(1, 1, h)
        let dtx = dt.reshaped(b, l, h, 1) * x
        let stateType = previousState?.dtype ?? x.dtype
        var state = previousState
        var ys: [MLXArray] = []
        ys.reserveCapacity((l + ssmChunkSize - 1) / ssmChunkSize)
        for start in stride(from: 0, to: l, by: ssmChunkSize) {
            let end = min(start + ssmChunkSize, l)
            let chunk = SSMChunkInputs(
                dtx: dtx[0..., start ..< end],
                dtA: dtA[0..., start ..< end],
                bMat: bMat[0..., start ..< end],
                cMat: cMat[0..., start ..< end],
                repeats: repeats
            )
            let (yChunk, nextState) = ssmChunkStep(chunk, state: state, stateType: stateType)
            ys.append(yChunk)
            state = nextState
        }
        let yJoined = ys.count == 1 ? ys[0] : concatenated(ys, axis: 1)
        let y = yJoined + x * plan.dParam.reshaped(1, 1, h, 1)
        guard let finalState = state else {
            preconditionFailure("Nemotron fused SSM prefill scan requires seqLen > 0")
        }
        return (y, finalState)
    }

    private static func ssmChunkStep(
        _ chunk: SSMChunkInputs,
        state: MLXArray?,
        stateType: DType
    ) -> (MLXArray, MLXArray) {
        let (b, s, _, dh) = chunk.dtx.shape4
        let (_, _, g, d) = chunk.bMat.shape4
        let bTrans = MLX.transposed(chunk.bMat, axes: [0, 2, 3, 1])
        let cb = MLX.repeated(MLX.swappedAxes(chunk.cMat, 1, 2).matmul(bTrans), count: chunk.repeats, axis: 1)
        let decayMat = MLX.exp(MLXLLM::segsum(chunk.dtA.swappedAxes(1, 2), mask: nil))
        let surrogate = MLX.tril(cb * decayMat, k: 0)
        var y = MLX.swappedAxes(surrogate.matmul(chunk.dtx.swappedAxes(1, 2)), 1, 2)
        let tailDecay = decayMat[0..., 0..., (-1)..., 0...].transposed(0, 3, 1, 2)
        let bRep = MLX.repeated(bTrans, count: chunk.repeats, axis: 1).swappedAxes(2, 3)
        let dtxDecay = (chunk.dtx * tailDecay).swappedAxes(1, 2).swappedAxes(2, 3)
        var nextState = dtxDecay.matmul(bRep)
        if let prev = state {
            let prevF32 = prev.dtype == .float32 ? prev : prev.asType(.float32)
            let expDtACumsum = MLX.exp(MLX.cumsum(chunk.dtA, axis: -2))
            nextState = nextState + expDtACumsum[0..., -1, 0..., .newAxis, .newAxis] * prevF32
            let prevReshaped = prevF32.reshaped(b, 1, g, chunk.repeats, dh, d)
            let cReshaped = chunk.cMat.reshaped(b, s, g, 1, d, 1)
            let yPrev = prevReshaped.matmul(cReshaped).squeezed(axis: -1).flattened(start: 2, end: 3)
            y = y + expDtACumsum[.ellipsis, .newAxis] * yPrev
        }
        return (y.asType(chunk.dtx.dtype), nextState.asType(stateType))
    }
}

extension NemotronLightningModel {
    package var allowFusedSSMPrefill: Bool {
        get { compiledDecode.allowFusedSSMPrefill }
        set { compiledDecode.allowFusedSSMPrefill = newValue }
    }

    func forwardFusedPrefillLogits(ids: MLXArray, was1D: Bool, cache: [KVCache]?) -> MLXArray? {
        guard let fused = forwardFusedSSMPrefill(ids: ids, cache: cache, emitHidden: false, auxConfig: nil) else {
            return nil
        }
        if let cache {
            Self.advanceMambaOffsets(in: cache, by: ids.dim(1))
        }
        return was1D ? fused.logits.squeezed(axis: 0) : fused.logits
    }

    func forwardFusedSSMPrefill(
        ids: MLXArray,
        cache: [KVCache]?,
        emitHidden: Bool,
        auxConfig: AuxCaptureConfig?
    ) -> NemotronCompiledStepOutput? {
        let activeAux = emitHidden ? auxConfig : nil
        guard canUseFusedSSMPrefill(ids: ids, cache: cache, auxConfig: activeAux),
              let plan = compiledDecode.resolvePrefillPlan(for: self)
        else { return nil }
        var hidden = plan.embeddings(ids)
        guard canRunFusedPrefill(
            batch: ids.dim(0),
            seqLen: ids.dim(1),
            hiddenDType: hidden.dtype,
            cache: cache,
            plan: plan
        ) else { return nil }
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = plan.firstAttentionCacheIndex.map { idx in
            createAttentionMask(h: hidden, cache: cache.flatMap { idx < $0.count ? $0[idx] : nil })
        } ?? .none
        let targets = activeAux.map { Set($0.targetLayerIds) } ?? []
        let tapStyle = activeAux?.tapStyle
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(targets.count)
        for entry in plan.layers {
            switch entry.kind {
            case .mamba(let mamba, let cacheIndex):
                let mambaCache = cache.flatMap { Self.unwrapMambaCache($0[cacheIndex]) }
                hidden = NemotronFusedSSMPrefillExecutor.runMambaPrefill(hidden, plan: mamba, cache: mambaCache)
            case .attention(let attn, let cacheIndex):
                let attnCache = cache.map { $0[cacheIndex] }
                hidden = NemotronFusedSSMPrefillExecutor.runAttentionPrefill(attn, hidden: hidden, cache: attnCache, mask: mask)
            case .unary(let unary):
                hidden = hidden + unary.mixer(unary.norm(hidden))
            }
            if let tapStyle, targets.contains(entry.layerIndex) {
                captured[entry.layerIndex] = NemotronDecodeExecutor.formatCapturedHidden(hidden, tapStyle: tapStyle)
            }
        }
        let normed = plan.normF(hidden)
        let logits = plan.lmHead.map { $0(normed) } ?? plan.embeddings.asLinear(normed)
        let finalHidden: MLXArray? = (emitHidden && activeAux == nil) ? normed : nil
        return NemotronCompiledStepOutput(logits: logits, finalHidden: finalHidden, captured: captured)
    }

    private func canUseFusedSSMPrefill(
        ids: MLXArray,
        cache: [KVCache]?,
        auxConfig: AuxCaptureConfig?
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              !training,
              allowFusedSSMPrefill,
              currentBasaltForwardProbe == nil,
              !(cache.map(Self.hasArmedMamba(in:)) ?? false),
              ids.ndim == 2,
              ids.dim(0) > 0,
              ids.dim(1) > 1
        else { return false }
        if let auxConfig {
            guard !auxConfig.usesExternalProbe,
                  auxConfig.targetHiddenSize == configuration.hiddenSize
            else { return false }
        }
        return true
    }

    private func canRunFusedPrefill(
        batch: Int,
        seqLen: Int,
        hiddenDType: DType,
        cache: [KVCache]?,
        plan: NemotronPrefillPlan
    ) -> Bool {
        guard NemotronFusedSSMPrefillKernel.supportedDTypes.contains(hiddenDType),
              Self.hasCompatibleConvDTypes(plan: plan, hiddenDType: hiddenDType)
        else { return false }
        guard let cache else { return true }
        return Self.hasCompatiblePrefillCaches(
            cache: cache,
            batch: batch,
            seqLen: seqLen,
            hiddenDType: hiddenDType,
            plan: plan
        )
    }

    private static func hasCompatibleConvDTypes(plan: NemotronPrefillPlan, hiddenDType: DType) -> Bool {
        for entry in plan.layers {
            guard case .mamba(let mamba, _) = entry.kind else { continue }
            guard mamba.conv1d.weight.dtype == hiddenDType else { return false }
            if let bias = mamba.conv1d.bias, bias.dtype != hiddenDType { return false }
            if let qLin = mamba.inProj as? QuantizedLinear {
                if qLin.mode == .affine, qLin.scales.dtype != hiddenDType { return false }
            } else if let lin = mamba.inProj as? Linear, !(lin is any Quantized), lin.weight.dtype != hiddenDType {
                return false
            }
        }
        return true
    }

    private static func hasCompatiblePrefillCaches(
        cache: [KVCache],
        batch: Int,
        seqLen: Int,
        hiddenDType: DType,
        plan: NemotronPrefillPlan
    ) -> Bool {
        guard cache.count == plan.expectedCacheCount else { return false }
        for slot in plan.mambaSlots {
            guard let mamba = Self.unwrapMambaCache(cache[slot.cacheIndex]),
                  mamba.makeMask(N: seqLen) == nil
            else { return false }
            if let conv = mamba[0],
               conv.shape != [batch, slot.kernelSize - 1, slot.convDim] || conv.dtype != hiddenDType
            {
                return false
            }
            if let ssm = mamba[1],
               ssm.shape != [batch, slot.numHeads, slot.headDim, slot.ssmStateSize]
               || !NemotronFusedSSMPrefillKernel.supportedDTypes.contains(ssm.dtype)
            {
                return false
            }
        }
        return true
    }
}
