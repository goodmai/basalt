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

struct NemotronSegmentLayer {
    let layerIndex: Int
    let plan: NemotronLayerPlan
}

struct NemotronAttentionStep {
    let layerIndex: Int
    let cacheIndex: Int
    let plan: NemotronAttnLayerPlan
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
    let layers: [NemotronSegmentLayer]
    let modules: [Module]
    let mambaSlots: [NemotronMambaCacheSlot]
}

struct NemotronCompiledDecodePlan {
    let embeddings: Embedding
    let normF: RMSNorm
    let lmHead: Linear?
    let segments: [NemotronCompiledSegment]
    let attentions: [NemotronAttentionStep]
    let expectedCacheCount: Int
    let firstAttentionCacheIndex: Int?
}

struct NemotronSegmentRunnerKey: Hashable, Sendable {
    let segmentIndex: Int
    let seqLen: Int
    let capturedLocalOffsets: [Int]
    let recordCheckpoints: Bool

    init(
        segmentIndex: Int,
        seqLen: Int = 1,
        capturedLocalOffsets: [Int] = [],
        recordCheckpoints: Bool = false
    ) {
        self.segmentIndex = segmentIndex
        self.seqLen = seqLen
        self.capturedLocalOffsets = capturedLocalOffsets
        self.recordCheckpoints = recordCheckpoints
    }
}

struct NemotronCompiledStepOutput {
    let logits: MLXArray
    let finalHidden: MLXArray?
    let captured: [Int: MLXArray]
}

package final class NemotronCompiledDecodeCache: CompiledTraceInvalidating {
    private var plan: NemotronCompiledDecodePlan?
    private var attempted = false
    private var prefillPlan: NemotronPrefillPlan?
    private var prefillAttempted = false
    private var segmentRunners: [NemotronSegmentRunnerKey: ([MLXArray]) -> [MLXArray]] = [:]
    package var allowFusedSSMPrefill = true
    package private(set) var compiledSegmentExecutions = 0
    package private(set) var compiledBatchedArmedExecutions = 0
    package private(set) var invalidationCount = 0

    package var hasResolvedPlan: Bool { attempted && plan != nil }
    package var nonEmptySegmentCount: Int { plan?.segments.filter { !$0.layers.isEmpty }.count ?? 0 }
    package var cachedRunnerCount: Int { segmentRunners.count }

    package init() {}

    package func invalidate() {
        plan = nil
        attempted = false
        prefillPlan = nil
        prefillAttempted = false
        segmentRunners.removeAll(keepingCapacity: false)
        invalidationCount += 1
    }

    func recordSegmentExecution() {
        compiledSegmentExecutions += 1
    }

    func recordBatchedArmedExecution() {
        compiledSegmentExecutions += 1
        compiledBatchedArmedExecutions += 1
    }

    func resolvePlan(for model: NemotronLightningModel) -> NemotronCompiledDecodePlan? {
        if attempted { return plan }
        attempted = true
        let extracted = NemotronDecodePlanner.extract(from: model)
        plan = extracted
        return extracted
    }

    func resolvePrefillPlan(for model: NemotronLightningModel) -> NemotronPrefillPlan? {
        if prefillAttempted { return prefillPlan }
        prefillAttempted = true
        let extracted = NemotronPrefillPlanner.extract(from: model)
        prefillPlan = extracted
        return extracted
    }

    func runner(
        key: NemotronSegmentRunnerKey,
        segment: NemotronCompiledSegment
    ) -> ([MLXArray]) -> [MLXArray] {
        if let existing = segmentRunners[key] {
            return existing
        }
        let weights = segment.modules.flatMap { $0.innerState() }
        let layers = segment.layers
        let seqLen = key.seqLen
        let capturedLocalOffsets = key.capturedLocalOffsets
        let recordCheckpoints = key.recordCheckpoints
        let compiled = MLX.compile(inputs: [weights], shapeless: false) { args in
            if recordCheckpoints && seqLen > 1 {
                return NemotronDecodeExecutor.runArmedBatchedSegment(
                    args: args,
                    layers: layers,
                    seqLen: seqLen,
                    capturedLocalOffsets: capturedLocalOffsets
                )
            }
            return NemotronDecodeExecutor.runPureSegment(
                args: args,
                layers: layers,
                capturedLocalOffsets: capturedLocalOffsets
            )
        }
        segmentRunners[key] = compiled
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
        for (layerIndex, item) in layerItems.enumerated() {
            guard case .value(let layerMod) = item,
                  appendLayer(layerMod, layerIndex: layerIndex, config: model.configuration, state: &state)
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
            expectedCacheCount: state.cacheCount,
            firstAttentionCacheIndex: state.firstAttentionCacheIndex
        )
    }

    private struct SegmentBuilder {
        var layers: [NemotronSegmentLayer] = []
        var modules: [Module] = []
        var mambaSlots: [NemotronMambaCacheSlot] = []
        var segments: [NemotronCompiledSegment] = []
        var attentions: [NemotronAttentionStep] = []
        var cacheCount = 0
        var firstAttentionCacheIndex: Int?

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
        layerIndex: Int,
        config: NemotronHConfiguration,
        state: inout SegmentBuilder
    ) -> Bool {
        let children = layerMod.children()
        guard let norm = children[unwrapping: "norm"] as? RMSNorm,
              let mixer = children[unwrapping: "mixer"]
        else { return false }
        let mc = mixer.children()
        if mc[unwrapping: "conv1d"] != nil {
            guard let mamba = NemotronMambaPlanner.extract(norm: norm, mixer: mixer, config: config) else { return false }
            state.layers.append(NemotronSegmentLayer(layerIndex: layerIndex, plan: .mamba(mamba)))
            state.modules.append(contentsOf: [norm, mixer])
            state.mambaSlots.append(NemotronMambaCacheSlot(
                cacheIndex: state.cacheCount, convDim: mamba.convDim, kernelSize: mamba.kernelSize,
                numHeads: mamba.numHeads, headDim: mamba.headDim, ssmStateSize: mamba.ssmStateSize
            ))
            state.cacheCount += 1
            return true
        }
        if mc[unwrapping: "q_proj"] != nil {
            guard let attn = extractAttn(norm: norm, mixer: mixer, config: config) else { return false }
            state.segments.append(state.flush())
            if state.firstAttentionCacheIndex == nil { state.firstAttentionCacheIndex = state.cacheCount }
            state.attentions.append(NemotronAttentionStep(layerIndex: layerIndex, cacheIndex: state.cacheCount, plan: attn))
            state.cacheCount += 1
            return true
        }
        if mc[unwrapping: "switch_mlp"] != nil {
            guard let moe = extractMoE(norm: norm, mixer: mixer, config: config) else { return false }
            state.layers.append(NemotronSegmentLayer(layerIndex: layerIndex, plan: .moe(moe)))
            state.modules.append(contentsOf: [norm, mixer])
            return true
        }
        guard let mlp = extractMLP(norm: norm, mixer: mixer) else { return false }
        state.layers.append(NemotronSegmentLayer(layerIndex: layerIndex, plan: .mlp(mlp)))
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
