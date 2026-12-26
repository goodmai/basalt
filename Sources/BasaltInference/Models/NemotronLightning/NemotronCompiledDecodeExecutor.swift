import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

enum NemotronDecodeExecutor {
    static func runPureSegment(
        args: [MLXArray],
        layers: [NemotronSegmentLayer],
        capturedLocalOffsets: [Int] = []
    ) -> [MLXArray] {
        var hidden = args[0]
        var stateCursor = 1
        var nextStates: [MLXArray] = []
        var captureCursor = 0
        var captured: [MLXArray] = []
        captured.reserveCapacity(capturedLocalOffsets.count)
        for (localIdx, entry) in layers.enumerated() {
            switch entry.plan {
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
            if captureCursor < capturedLocalOffsets.count, capturedLocalOffsets[captureCursor] == localIdx {
                captured.append(hidden)
                captureCursor += 1
            }
        }
        return [hidden] + nextStates + captured
    }

    static func formatCapturedHidden(_ hidden: MLXArray, tapStyle: DFlashTapStyle) -> MLXArray {
        switch tapStyle {
        case .output:
            return hidden
        case .blockInput:
            return contiguous(hidden)
        }
    }

    static func runAttention(
        _ attn: NemotronAttnLayerPlan,
        hidden: MLXArray,
        cache: KVCache,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let seqLen = hidden.dim(1)
        let normH = attn.norm(hidden)
        let q = attn.wq(normH).reshaped(1, seqLen, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        let k = attn.wk(normH).reshaped(1, seqLen, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let v = attn.wv(normH).reshaped(1, seqLen, attn.numKVHeads, attn.headDim).transposed(0, 2, 1, 3)
        let out = attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: attn.scale, mask: mask)
            .transposed(0, 2, 1, 3)
            .reshaped(1, seqLen, -1)
        return hidden + attn.wo(out)
    }

    static func stepMambaRecurrence(
        projectedStep: MLXArray,
        plan: NemotronMambaLayerPlan,
        convState: MLXArray,
        ssmState: MLXArray
    ) -> (gatedY: MLXArray, nextConv: MLXArray, nextSSM: MLXArray) {
        let convReq = Mamba2ConvSiluRequest(
            projected: projectedStep,
            convState: convState,
            convWeight: plan.conv1d.weight,
            convBias: plan.conv1d.bias,
            convOffset: plan.intermediateSize
        )
        let conv = FusedMamba2DecodeKernel.convSiluStep(convReq)
        let ssmReq = Mamba2SSMGatedRequest(
            convOut: conv.convOut,
            projected: projectedStep,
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
        return (ssm.gatedY, conv.nextConvState, ssm.nextState)
    }

    private static func runMamba(
        _ x: MLXArray,
        plan: NemotronMambaLayerPlan,
        convState: MLXArray,
        ssmState: MLXArray
    ) -> (output: MLXArray, nextConv: MLXArray, nextSSM: MLXArray) {
        let projected = plan.inProj(x)
        let step = stepMambaRecurrence(
            projectedStep: projected,
            plan: plan,
            convState: convState,
            ssmState: ssmState
        )
        let unflat = step.gatedY.reshaped([1, 1, plan.numGroups, plan.groupSize])
        let normed = MLXFast.rmsNorm(unflat, weight: plan.normOnes, eps: plan.normEps)
        let normOut = (plan.normWeight * normed.reshaped([1, 1, plan.intermediateSize])).asType(x.dtype)
        return (plan.outProj(normOut), step.nextConv, step.nextSSM)
    }

    static func runMoE(_ x: MLXArray, plan: NemotronMoELayerPlan) -> MLXArray {
        let logits = matmul(x.asType(plan.gateWeight.dtype), plan.gateWeight.T)
        let routed = NemotronFastRouter.route(logits, expertBias: plan.gateBias, config: plan.routerConfig, training: false)
        let latentIn = plan.fc1LatentProj.map { $0(x) } ?? x
        var y: MLXArray
        if routed.indices.size < 64, let fused = tryFusedDownReduce(latentIn, routed: routed, plan: plan) {
            y = plan.fc2LatentProj.map { $0(fused) } ?? fused
        } else {
            y = runSwitchMoE(latentIn, routed: routed, plan: plan)
        }
        if let sharedUp = plan.sharedUp, let sharedDown = plan.sharedDown {
            y = y + sharedDown(relu2(sharedUp(x)))
        }
        return y
    }

    private static func runSwitchMoE(
        _ latentIn: MLXArray,
        routed: FusedMoERouterOutput,
        plan: NemotronMoELayerPlan
    ) -> MLXArray {
        var expanded = MLX.expandedDimensions(latentIn, axes: [-2, -3])
        let sorted = routed.indices.size >= 64
        var idx = routed.indices
        var invOrder = MLXArray()
        if sorted {
            (expanded, idx, invOrder) = gatherSort(x: expanded, indices: routed.indices)
        }
        let activated = (!sorted
            ? NemotronReLU2SwitchMLP.fusedFC1ReLU2(plan.fc1, x: expanded, indices: idx)
            : nil) ?? relu2(plan.fc1(expanded, idx, sortedIndices: sorted))
        var rawOut = plan.fc2(activated, idx, sortedIndices: sorted)
        if sorted {
            rawOut = scatterUnsort(x: rawOut, invOrder: invOrder, shape: routed.indices.shape)
        }
        let expertOut = rawOut.squeezed(axis: -2)
        let combined = weightedExpertSum(expertOut, routed.weights).asType(expertOut.dtype)
        return plan.fc2LatentProj.map { $0(combined) } ?? combined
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

    static func relu2(_ x: MLXArray) -> MLXArray {
        let clamped = maximum(x, MLXArray(0, dtype: x.dtype))
        return clamped * clamped
    }
}

struct NemotronSegmentCaptureSpec {
    let internalOffsets: [Int]
    let internalLayerIDs: [Int]
    let lastLayerID: Int?
}

struct NemotronSegmentExecutionRequest {
    let index: Int
    let segment: NemotronCompiledSegment
    let capture: NemotronSegmentCaptureSpec
    let tapStyle: DFlashTapStyle?
}

struct NemotronCompiledPassContext {
    let plan: NemotronCompiledDecodePlan
    let attentionMask: MLXFast.ScaledDotProductAttentionMaskMode
    let targetSet: Set<Int>
    let tapStyle: DFlashTapStyle?
    let seqLen: Int

    init(
        plan: NemotronCompiledDecodePlan,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        targetSet: Set<Int>,
        tapStyle: DFlashTapStyle?,
        seqLen: Int = 1
    ) {
        self.plan = plan
        self.attentionMask = attentionMask
        self.targetSet = targetSet
        self.tapStyle = tapStyle
        self.seqLen = seqLen
    }
}

extension NemotronLightningModel {
    func canUseCompiledSingleToken(ids: MLXArray, auxConfig: AuxCaptureConfig?) -> Bool {
        guard Device.defaultDevice() == .gpu,
              !training,
              currentBasaltForwardProbe == nil,
              !(configuration.nGroup > 1 && configuration.topkGroup < configuration.nGroup),
              ids.ndim == 2,
              ids.dim(0) == 1,
              ids.dim(1) == 1
        else { return false }
        if let auxConfig {
            guard !auxConfig.usesExternalProbe,
                  auxConfig.targetHiddenSize == configuration.hiddenSize
            else { return false }
        }
        return true
    }

    func forwardCompiledSingleToken(
        ids: MLXArray,
        cache: [KVCache],
        emitHidden: Bool = false,
        auxConfig: AuxCaptureConfig? = nil
    ) -> NemotronCompiledStepOutput? {
        let activeAux = emitHidden ? auxConfig : nil
        guard canUseCompiledSingleToken(ids: ids, auxConfig: activeAux),
              let plan = compiledDecode.resolvePlan(for: self),
              cache.count == plan.expectedCacheCount,
              canRunCompiledDecode(cache: cache, plan: plan)
        else { return nil }
        var hidden = plan.embeddings(ids)
        let mask = plan.firstAttentionCacheIndex.map { createAttentionMask(h: hidden, cache: cache[$0]) } ?? .none
        let targets = activeAux.map { Set($0.targetLayerIds) } ?? []
        let context = NemotronCompiledPassContext(plan: plan, attentionMask: mask, targetSet: targets, tapStyle: activeAux?.tapStyle)
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(targets.count)
        for segIdx in 0 ..< plan.segments.count {
            hidden = runCompiledStage(segIdx: segIdx, hidden: hidden, cache: cache, context: context, captured: &captured)
        }
        let normed = plan.normF(hidden)
        let logits = plan.lmHead.map { $0(normed) } ?? plan.embeddings.asLinear(normed)
        let finalHidden: MLXArray? = (emitHidden && activeAux == nil) ? normed : nil
        return NemotronCompiledStepOutput(logits: logits, finalHidden: finalHidden, captured: captured)
    }

    private func runCompiledStage(
        segIdx: Int,
        hidden initialHidden: MLXArray,
        cache: [KVCache],
        context: NemotronCompiledPassContext,
        captured: inout [Int: MLXArray]
    ) -> MLXArray {
        var hidden = initialHidden
        let segment = context.plan.segments[segIdx]
        if !segment.layers.isEmpty {
            let req = NemotronSegmentExecutionRequest(
                index: segIdx,
                segment: segment,
                capture: Self.captureSpec(for: segment, targets: context.targetSet),
                tapStyle: context.tapStyle
            )
            hidden = executeSegment(req, hidden: hidden, cache: cache, captured: &captured)
        }
        if segIdx < context.plan.attentions.count {
            let attn = context.plan.attentions[segIdx]
            hidden = NemotronDecodeExecutor.runAttention(
                attn.plan,
                hidden: hidden,
                cache: cache[attn.cacheIndex],
                mask: context.attentionMask
            )
            if let tapStyle = context.tapStyle, context.targetSet.contains(attn.layerIndex) {
                captured[attn.layerIndex] = NemotronDecodeExecutor.formatCapturedHidden(hidden, tapStyle: tapStyle)
            }
        }
        return hidden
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
}

extension NemotronLightningModel {
    fileprivate func executeSegment(
        _ req: NemotronSegmentExecutionRequest,
        hidden: MLXArray,
        cache: [KVCache],
        captured: inout [Int: MLXArray]
    ) -> MLXArray {
        let key = NemotronSegmentRunnerKey(
            segmentIndex: req.index,
            seqLen: 1,
            capturedLocalOffsets: req.capture.internalOffsets,
            recordCheckpoints: false
        )
        let runner = compiledDecode.runner(key: key, segment: req.segment)
        var args: [MLXArray] = [hidden]
        var mambas: [MambaCache] = []
        args.reserveCapacity(1 + req.segment.mambaSlots.count * 2)
        mambas.reserveCapacity(req.segment.mambaSlots.count)
        for slot in req.segment.mambaSlots {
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
        let captureStart = 1 + mambas.count * 2
        let style = req.tapStyle ?? .output
        for (i, layerID) in req.capture.internalLayerIDs.enumerated() {
            captured[layerID] = NemotronDecodeExecutor.formatCapturedHidden(outputs[captureStart + i], tapStyle: style)
        }
        if let lastID = req.capture.lastLayerID {
            captured[lastID] = NemotronDecodeExecutor.formatCapturedHidden(outputs[0], tapStyle: style)
        }
        return outputs[0]
    }

    static func captureSpec(
        for segment: NemotronCompiledSegment,
        targets: Set<Int>
    ) -> NemotronSegmentCaptureSpec {
        guard !targets.isEmpty, !segment.layers.isEmpty else {
            return NemotronSegmentCaptureSpec(internalOffsets: [], internalLayerIDs: [], lastLayerID: nil)
        }
        let lastOffset = segment.layers.count - 1
        var internalOffsets: [Int] = []
        var internalLayerIDs: [Int] = []
        var lastID: Int?
        for (offset, entry) in segment.layers.enumerated() where targets.contains(entry.layerIndex) {
            if offset == lastOffset {
                lastID = entry.layerIndex
            } else {
                internalOffsets.append(offset)
                internalLayerIDs.append(entry.layerIndex)
            }
        }
        return NemotronSegmentCaptureSpec(
            internalOffsets: internalOffsets,
            internalLayerIDs: internalLayerIDs,
            lastLayerID: lastID
        )
    }

    static func unwrapMambaCache(_ entry: KVCache) -> MambaCache? {
        if let wrapped = entry as? NemotronMambaCache { return wrapped.inner }
        return entry as? MambaCache
    }
}
