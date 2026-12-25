import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

struct NemotronMambaLayerPlan {
    let norm: RMSNorm
    let conv1d: Conv1d
    let inProj: Linear
    let outProj: Linear
    let aLog: MLXArray
    let dtBias: MLXArray
    let dParam: MLXArray
    let normWeight: MLXArray
    let normOnes: MLXArray
    let dtLimits: MLXArray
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

struct NemotronAttnLayerPlan {
    let norm: RMSNorm
    let wq: Linear
    let wk: Linear
    let wv: Linear
    let wo: Linear
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float
}

struct NemotronMLPLayerPlan {
    let norm: RMSNorm
    let upProj: Linear
    let downProj: Linear
}

struct NemotronMoELayerPlan {
    let norm: RMSNorm
    let gateWeight: MLXArray
    let gateBias: MLXArray
    let routerConfig: NemotronFastRouter.Config
    let fc1: SwitchLinear
    let fc2: SwitchLinear
    let fc1LatentProj: Linear?
    let fc2LatentProj: Linear?
    let sharedUp: Linear?
    let sharedDown: Linear?
}

enum NemotronLayerPlan {
    case mamba(NemotronMambaLayerPlan)
    case mlp(NemotronMLPLayerPlan)
    case moe(NemotronMoELayerPlan)
}

struct NemotronMambaCacheSlot {
    let cacheIndex: Int
    let convDim: Int
    let kernelSize: Int
    let numHeads: Int
    let headDim: Int
    let ssmStateSize: Int
}

struct NemotronCompiledSegment {
    let layers: [NemotronLayerPlan]
    let modules: [Module]
    let mambaSlots: [NemotronMambaCacheSlot]
}

struct NemotronCompiledDecodePlan {
    let embeddings: Embedding
    let normF: RMSNorm
    let lmHead: Linear?
    let segments: [NemotronCompiledSegment]
    let attentions: [(cacheIndex: Int, plan: NemotronAttnLayerPlan)]
    let expectedCacheCount: Int
    let firstAttentionCacheIndex: Int?
}

package final class NemotronCompiledDecodeCache: CompiledTraceInvalidating {
    private var plan: NemotronCompiledDecodePlan?
    private var attempted = false
    private var segmentRunners: [(([MLXArray]) -> [MLXArray])?] = []
    package private(set) var compiledSegmentExecutions = 0
    package private(set) var invalidationCount = 0

    package var hasResolvedPlan: Bool { attempted && plan != nil }
    package var nonEmptySegmentCount: Int { plan?.segments.filter { !$0.layers.isEmpty }.count ?? 0 }

    package init() {}

    package func invalidate() {
        plan = nil
        attempted = false
        segmentRunners.removeAll(keepingCapacity: false)
        invalidationCount += 1
    }

    func recordSegmentExecution() {
        compiledSegmentExecutions += 1
    }

    func resolvePlan(for model: NemotronLightningModel) -> NemotronCompiledDecodePlan? {
        if attempted { return plan }
        attempted = true
        let extracted = NemotronDecodePlanner.extract(from: model)
        plan = extracted
        if let extracted {
            segmentRunners = Array(repeating: nil, count: extracted.segments.count)
        }
        return extracted
    }

    func runner(for index: Int, segment: NemotronCompiledSegment) -> (([MLXArray]) -> [MLXArray])? {
        if let existing = segmentRunners[index] {
            return existing
        }
        let weights = segment.modules.flatMap { $0.innerState() }
        let layers = segment.layers
        let compiled = MLX.compile(inputs: [weights], shapeless: false) { args in
            NemotronDecodeExecutor.runPureSegment(args: args, layers: layers)
        }
        segmentRunners[index] = compiled
        return compiled
    }
}

private enum NemotronDecodePlanner {
    static func extract(from model: NemotronLightningModel) -> NemotronCompiledDecodePlan? {
        let top = model.backbone.children()
        guard let embeddings = top[unwrapping: "embeddings"] as? Embedding,
              let normF = top[unwrapping: "norm_f"] as? RMSNorm,
              !BasaltCompiledTraceSeam.containsUntracedModule(in: model.backbone),
              case .array(let layerItems)? = top["layers"],
              !layerItems.isEmpty
        else { return nil }
        var state = SegmentBuilder()
        var cacheCount = 0
        var firstAttnIdx: Int?
        for item in layerItems {
            guard case .value(let layerMod) = item,
                  appendLayer(layerMod, config: model.configuration, state: &state, cacheCount: &cacheCount, firstAttnIdx: &firstAttnIdx)
            else { return nil }
        }
        let finalSeg = state.flush()
        state.segments.append(finalSeg)
        let head = model.lmHead
        if let head, BasaltCompiledTraceSeam.containsUntracedModule(in: head) { return nil }
        return NemotronCompiledDecodePlan(
            embeddings: embeddings,
            normF: normF,
            lmHead: head,
            segments: state.segments,
            attentions: state.attentions,
            expectedCacheCount: cacheCount,
            firstAttentionCacheIndex: firstAttnIdx
        )
    }

    private struct SegmentBuilder {
        var layers: [NemotronLayerPlan] = []
        var modules: [Module] = []
        var mambaSlots: [NemotronMambaCacheSlot] = []
        var segments: [NemotronCompiledSegment] = []
        var attentions: [(cacheIndex: Int, plan: NemotronAttnLayerPlan)] = []

        mutating func flush() -> NemotronCompiledSegment {
            let seg = NemotronCompiledSegment(layers: layers, modules: modules, mambaSlots: mambaSlots)
            layers.removeAll(keepingCapacity: true)
            modules.removeAll(keepingCapacity: true)
            mambaSlots.removeAll(keepingCapacity: true)
            return seg
        }
    }

    private static func appendLayer(
        _ layerMod: Module,
        config: NemotronHConfiguration,
        state: inout SegmentBuilder,
        cacheCount: inout Int,
        firstAttnIdx: inout Int?
    ) -> Bool {
        let children = layerMod.children()
        guard let norm = children[unwrapping: "norm"] as? RMSNorm,
              let mixer = children[unwrapping: "mixer"]
        else { return false }
        let mc = mixer.children()
        if mc[unwrapping: "conv1d"] != nil {
            guard let mamba = NemotronMambaPlanner.extract(norm: norm, mixer: mixer, config: config) else { return false }
            state.layers.append(.mamba(mamba))
            state.modules.append(contentsOf: [norm, mixer])
            state.mambaSlots.append(NemotronMambaCacheSlot(
                cacheIndex: cacheCount, convDim: mamba.convDim, kernelSize: mamba.kernelSize,
                numHeads: mamba.numHeads, headDim: mamba.headDim, ssmStateSize: mamba.ssmStateSize
            ))
            cacheCount += 1
            return true
        }
        if mc[unwrapping: "q_proj"] != nil {
            guard let attn = extractAttn(norm: norm, mixer: mixer, config: config) else { return false }
            state.segments.append(state.flush())
            if firstAttnIdx == nil { firstAttnIdx = cacheCount }
            state.attentions.append((cacheIndex: cacheCount, plan: attn))
            cacheCount += 1
            return true
        }
        if mc[unwrapping: "switch_mlp"] != nil {
            guard let moe = extractMoE(norm: norm, mixer: mixer, config: config) else { return false }
            state.layers.append(.moe(moe))
            state.modules.append(contentsOf: [norm, mixer])
            return true
        }
        guard let mlp = extractMLP(norm: norm, mixer: mixer) else { return false }
        state.layers.append(.mlp(mlp))
        state.modules.append(contentsOf: [norm, mixer])
        return true
    }

    private static func extractAttn(
        norm: RMSNorm,
        mixer: Module,
        config: NemotronHConfiguration
    ) -> NemotronAttnLayerPlan? {
        let mc = mixer.children()
        let numHeads = config.numAttentionHeads
        let numKVHeads = config.numKeyValueHeads
        let headDim = config.headDim ?? (config.hiddenSize / max(1, numHeads))
        guard numHeads > 0, numKVHeads > 0, headDim > 0,
              let wq = mc[unwrapping: "q_proj"] as? Linear,
              let wk = mc[unwrapping: "k_proj"] as? Linear,
              let wv = mc[unwrapping: "v_proj"] as? Linear,
              let wo = mc[unwrapping: "o_proj"] as? Linear
        else { return nil }
        return NemotronAttnLayerPlan(
            norm: norm, wq: wq, wk: wk, wv: wv, wo: wo,
            numHeads: numHeads, numKVHeads: numKVHeads, headDim: headDim,
            scale: pow(Float(headDim), -0.5)
        )
    }

    private static func extractMLP(norm: RMSNorm, mixer: Module) -> NemotronMLPLayerPlan? {
        let mc = mixer.children()
        guard let up = mc[unwrapping: "up_proj"] as? Linear,
              let down = mc[unwrapping: "down_proj"] as? Linear
        else { return nil }
        return NemotronMLPLayerPlan(norm: norm, upProj: up, downProj: down)
    }

    private static func extractMoE(
        norm: RMSNorm,
        mixer: Module,
        config: NemotronHConfiguration
    ) -> NemotronMoELayerPlan? {
        let mc = mixer.children()
        guard let gateMod = mc[unwrapping: "gate"],
              let switchMod = mc[unwrapping: "switch_mlp"],
              case .value(let gateWeight)? = gateMod.parameters()["weight"],
              case .value(let gateBias)? = gateMod.parameters()["e_score_correction_bias"],
              let fc1 = switchMod.children()[unwrapping: "fc1"] as? SwitchLinear,
              let fc2 = switchMod.children()[unwrapping: "fc2"] as? SwitchLinear
        else { return nil }
        var sharedUp: Linear?
        var sharedDown: Linear?
        if let sharedMod = mc[unwrapping: "shared_experts"] {
            let sharedChildren = sharedMod.children()
            guard let up = sharedChildren[unwrapping: "up_proj"] as? Linear,
                  let down = sharedChildren[unwrapping: "down_proj"] as? Linear
            else { return nil }
            sharedUp = up
            sharedDown = down
        }
        var fc1Latent: Linear?
        if let mod = mc[unwrapping: "fc1_latent_proj"] {
            guard let linear = mod as? Linear else { return nil }
            fc1Latent = linear
        }
        var fc2Latent: Linear?
        if let mod = mc[unwrapping: "fc2_latent_proj"] {
            guard let linear = mod as? Linear else { return nil }
            fc2Latent = linear
        }
        let routerConfig = NemotronFastRouter.Config(
            topK: config.numExpertsPerTok,
            nGroup: config.nGroup,
            topkGroup: config.topkGroup,
            normTopkProb: config.normTopkProb,
            routedScalingFactor: config.routedScalingFactor
        )
        return NemotronMoELayerPlan(
            norm: norm, gateWeight: gateWeight, gateBias: gateBias, routerConfig: routerConfig,
            fc1: fc1, fc2: fc2,
            fc1LatentProj: fc1Latent,
            fc2LatentProj: fc2Latent,
            sharedUp: sharedUp, sharedDown: sharedDown
        )
    }
}

private enum NemotronMambaPlanner {
    static func extract(
        norm: RMSNorm,
        mixer: Module,
        config: NemotronHConfiguration
    ) -> NemotronMambaLayerPlan? {
        guard isValidDims(config) else { return nil }
        let mc = mixer.children()
        let inter = config.mambaNumHeads * config.mambaHeadDim
        let convDim = inter + 2 * config.nGroups * config.ssmStateSize
        guard let conv1d = mc[unwrapping: "conv1d"] as? Conv1d,
              isValidConv1d(conv1d, convDim: convDim, kernelSize: config.convKernel),
              let inProj = mc[unwrapping: "in_proj"] as? Linear,
              let outProj = mc[unwrapping: "out_proj"] as? Linear,
              let p = extractParams(mixer, numHeads: config.mambaNumHeads, inter: inter)
        else { return nil }
        let groupSize = inter / config.nGroups
        return NemotronMambaLayerPlan(
            norm: norm, conv1d: conv1d, inProj: inProj, outProj: outProj,
            aLog: p.aLog, dtBias: p.dtBias, dParam: p.dParam, normWeight: p.normWeight,
            normOnes: MLXArray.ones([groupSize], dtype: .float32),
            dtLimits: FusedMamba2DecodeKernel.makeDTLimits(min: config.timeStepLimitMin, max: config.timeStepLimitMax),
            normEps: config.layerNormEpsilon, numHeads: config.mambaNumHeads, numGroups: config.nGroups,
            headDim: config.mambaHeadDim, ssmStateSize: config.ssmStateSize, kernelSize: config.convKernel,
            intermediateSize: inter, convDim: convDim, groupSize: groupSize
        )
    }

    private static func isValidDims(_ config: NemotronHConfiguration) -> Bool {
        let numHeads = config.mambaNumHeads
        let headDim = config.mambaHeadDim
        let stateSize = config.ssmStateSize
        let numGroups = config.nGroups
        let k = config.convKernel
        guard numHeads > 0, headDim > 0, stateSize > 0, numGroups > 0 else { return false }
        let inter = numHeads * headDim
        return numHeads.isMultiple(of: numGroups)
            && inter.isMultiple(of: numGroups)
            && k >= FusedMamba2DecodeKernel.minKernelSize
            && k <= FusedMamba2DecodeKernel.maxKernelSize
    }

    private static func isValidConv1d(_ conv1d: Conv1d, convDim: Int, kernelSize: Int) -> Bool {
        conv1d.stride == 1 && conv1d.padding == 0 && conv1d.dilation == 1
            && conv1d.groups == convDim
            && conv1d.weight.shape == [convDim, kernelSize, 1]
            && FusedMamba2DecodeKernel.supportedDTypes.contains(conv1d.weight.dtype)
    }

    private static func extractParams(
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
              dtBias.shape == [numHeads], dParam.shape == [numHeads]
        else { return nil }
        return (aLog, dtBias, dParam, normWeight)
    }
}

private enum NemotronDecodeExecutor {
    static func runPureSegment(args: [MLXArray], layers: [NemotronLayerPlan]) -> [MLXArray] {
        var hidden = args[0]
        var stateCursor = 1
        var nextStates: [MLXArray] = []
        for layer in layers {
            switch layer {
            case .mamba(let mamba):
                let convState = args[stateCursor]
                let ssmState = args[stateCursor + 1]
                stateCursor += 2
                let res = runMamba(mamba.norm(hidden), plan: mamba, convState: convState, ssmState: ssmState)
                hidden = hidden + res.output
                nextStates.append(res.nextConv)
                nextStates.append(res.nextSSM)
            case .mlp(let mlp):
                hidden = hidden + mlp.downProj(relu2(mlp.upProj(mlp.norm(hidden))))
            case .moe(let moe):
                hidden = hidden + runMoE(moe.norm(hidden), plan: moe)
            }
        }
        return [hidden] + nextStates
    }

    static func runAttention(
        _ attn: NemotronAttnLayerPlan,
        hidden: MLXArray,
        cache: KVCache,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let normH = attn.norm(hidden)
        let q = attn.wq(normH).reshaped(1, 1, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        let k = attn.wk(normH).reshaped(1, 1, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let v = attn.wv(normH).reshaped(1, 1, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let out = attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: attn.scale, mask: mask)
            .transposed(0, 2, 1, 3)
            .reshaped(1, 1, -1)
        return hidden + attn.wo(out)
    }

    private static func runMamba(
        _ x: MLXArray,
        plan: NemotronMambaLayerPlan,
        convState: MLXArray,
        ssmState: MLXArray
    ) -> (output: MLXArray, nextConv: MLXArray, nextSSM: MLXArray) {
        let projected = plan.inProj(x)
        let convReq = Mamba2ConvSiluRequest(
            projected: projected,
            convState: convState,
            convWeight: plan.conv1d.weight,
            convBias: plan.conv1d.bias,
            convOffset: plan.intermediateSize
        )
        let conv = FusedMamba2DecodeKernel.convSiluStep(convReq)
        let ssmReq = Mamba2SSMGatedRequest(
            convOut: conv.convOut,
            projected: projected,
            stateIn: ssmState,
            params: Mamba2SSMParameters(
                aLog: plan.aLog,
                dtBias: plan.dtBias,
                dParam: plan.dParam,
                dtLimits: plan.dtLimits
            ),
            geometry: Mamba2SSMGeometry(
                numHeads: plan.numHeads,
                numGroups: plan.numGroups,
                headDim: plan.headDim,
                ssmStateSize: plan.ssmStateSize,
                dtOffset: plan.intermediateSize + plan.convDim
            )
        )
        let ssm = FusedMamba2DecodeKernel.ssmGatedStep(ssmReq)
        let unflat = ssm.gatedY.reshaped([1, 1, plan.numGroups, plan.groupSize])
        let normed = MLXFast.rmsNorm(unflat, weight: plan.normOnes, eps: plan.normEps)
        let normOut = (plan.normWeight * normed.reshaped([1, 1, plan.intermediateSize])).asType(x.dtype)
        return (plan.outProj(normOut), conv.nextConvState, ssm.nextState)
    }

    private static func runMoE(_ x: MLXArray, plan: NemotronMoELayerPlan) -> MLXArray {
        let logits = matmul(x.asType(plan.gateWeight.dtype), plan.gateWeight.T)
        let routed = NemotronFastRouter.route(logits, expertBias: plan.gateBias, config: plan.routerConfig, training: false)
        let latentIn = plan.fc1LatentProj.map { $0(x) } ?? x
        var y: MLXArray
        if routed.indices.size < 64, let fused = tryFusedDownReduce(latentIn, routed: routed, plan: plan) {
            y = plan.fc2LatentProj.map { $0(fused) } ?? fused
        } else {
            let expanded = MLX.expandedDimensions(latentIn, axes: [-2, -3])
            let activated = (routed.indices.size < 64
                ? NemotronReLU2SwitchMLP.fusedFC1ReLU2(plan.fc1, x: expanded, indices: routed.indices)
                : nil) ?? relu2(plan.fc1(expanded, routed.indices, sortedIndices: false))
            let expertOut = plan.fc2(activated, routed.indices, sortedIndices: false).squeezed(axis: -2)
            y = weightedExpertSum(expertOut, routed.weights).asType(expertOut.dtype)
            if let fc2Latent = plan.fc2LatentProj {
                y = fc2Latent(y)
            }
        }
        if let sharedUp = plan.sharedUp, let sharedDown = plan.sharedDown {
            y = y + sharedDown(relu2(sharedUp(x)))
        }
        return y
    }

    private static func tryFusedDownReduce(
        _ x: MLXArray,
        routed: FusedMoERouterOutput,
        plan: NemotronMoELayerPlan
    ) -> MLXArray? {
        guard let extracted = NemotronReLU2SwitchMLP.extractAffineSwitch(plan.fc2) else { return nil }
        let expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let h1 = plan.fc1(expanded, routed.indices, sortedIndices: false).squeezed(axis: -2)
        let req = MoEReLU2DownReduceRequest(
            hidden: h1,
            indices: routed.indices,
            routerWeights: routed.weights,
            weights: extracted.weights,
            transform: extracted.transform
        )
        guard FusedMoEReLU2Kernel.supportsDownReduce(req) else { return nil }
        return FusedMoEReLU2Kernel.relu2DownReduce(req)
    }

    private static func relu2(_ x: MLXArray) -> MLXArray {
        let clamped = maximum(x, MLXArray(0, dtype: x.dtype))
        return clamped * clamped
    }
}

extension NemotronLightningModel {
    func forwardCompiledSingleToken(ids: MLXArray, cache: [KVCache]) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              let plan = compiledDecode.resolvePlan(for: self),
              cache.count == plan.expectedCacheCount,
              canRunCompiledDecode(cache: cache, plan: plan)
        else { return nil }
        var hidden = plan.embeddings(ids)
        let attentionMask = plan.firstAttentionCacheIndex.map {
            createAttentionMask(h: hidden, cache: cache[$0])
        } ?? .none
        for segIdx in 0 ..< plan.segments.count {
            let segment = plan.segments[segIdx]
            if !segment.layers.isEmpty {
                hidden = executeSegment(index: segIdx, segment: segment, hidden: hidden, cache: cache)
            }
            if segIdx < plan.attentions.count {
                let attn = plan.attentions[segIdx]
                hidden = NemotronDecodeExecutor.runAttention(attn.plan, hidden: hidden, cache: cache[attn.cacheIndex], mask: attentionMask)
            }
        }
        let normed = plan.normF(hidden)
        return plan.lmHead.map { $0(normed) } ?? plan.embeddings.asLinear(normed)
    }

    private func canRunCompiledDecode(cache: [KVCache], plan: NemotronCompiledDecodePlan) -> Bool {
        for segment in plan.segments {
            for slot in segment.mambaSlots {
                guard let mamba = Self.unwrapMambaCache(cache[slot.cacheIndex]),
                      mamba.makeMask(N: 1) == nil
                else { return false }
                if let conv = mamba[0],
                   conv.shape != [1, slot.kernelSize - 1, slot.convDim] {
                    return false
                }
                if let ssm = mamba[1],
                   ssm.shape != [1, slot.numHeads, slot.headDim, slot.ssmStateSize] {
                    return false
                }
            }
        }
        return true
    }

    private func executeSegment(
        index: Int,
        segment: NemotronCompiledSegment,
        hidden: MLXArray,
        cache: [KVCache]
    ) -> MLXArray {
        guard let runner = compiledDecode.runner(for: index, segment: segment) else { return hidden }
        var args: [MLXArray] = [hidden]
        var mambas: [MambaCache] = []
        args.reserveCapacity(1 + segment.mambaSlots.count * 2)
        mambas.reserveCapacity(segment.mambaSlots.count)
        for slot in segment.mambaSlots {
            guard let mamba = Self.unwrapMambaCache(cache[slot.cacheIndex]) else { return hidden }
            mambas.append(mamba)
            let conv = mamba[0] ?? MLXArray.zeros([1, slot.kernelSize - 1, slot.convDim], dtype: hidden.dtype)
            let ssm = mamba[1] ?? MLXArray.zeros([1, slot.numHeads, slot.headDim, slot.ssmStateSize], dtype: .float32)
            args.append(conv)
            args.append(ssm)
        }
        compiledDecode.recordSegmentExecution()
        let outputs = runner(args)
        for (i, mamba) in mambas.enumerated() {
            mamba[0] = outputs[1 + i * 2]
            mamba[1] = outputs[2 + i * 2]
            mamba.advance(1)
        }
        return outputs[0]
    }

    private static func unwrapMambaCache(_ entry: KVCache) -> MambaCache? {
        if let wrapped = entry as? NemotronMambaCache { return wrapped.inner }
        return entry as? MambaCache
    }
}
