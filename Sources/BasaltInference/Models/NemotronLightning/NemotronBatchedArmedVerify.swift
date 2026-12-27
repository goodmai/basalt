import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

extension NemotronDecodeExecutor {
    static func runArmedBatchedSegment(
        args: [MLXArray],
        layers: [NemotronSegmentLayer],
        seqLen: Int,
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
                let res = runMambaBatched(
                    mamba.norm(hidden),
                    plan: mamba,
                    convState: convState,
                    ssmState: ssmState,
                    seqLen: seqLen
                )
                hidden = hidden + res.output
                nextStates.append(contentsOf: res.stepConvs)
                nextStates.append(contentsOf: res.stepSSMs)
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

    private static func runMambaBatched(
        _ x: MLXArray,
        plan: NemotronMambaLayerPlan,
        convState: MLXArray,
        ssmState: MLXArray,
        seqLen: Int
    ) -> (output: MLXArray, stepConvs: [MLXArray], stepSSMs: [MLXArray]) {
        let projected = plan.inProj(x)
        var curConv = convState
        var curSSM = ssmState
        var gatedSteps: [MLXArray] = []
        var stepConvs: [MLXArray] = []
        var stepSSMs: [MLXArray] = []
        gatedSteps.reserveCapacity(seqLen)
        stepConvs.reserveCapacity(seqLen)
        stepSSMs.reserveCapacity(seqLen)
        for pos in 0 ..< seqLen {
            let step = stepMambaRecurrence(
                projectedStep: projected[0..., pos ..< (pos + 1), 0...],
                plan: plan,
                convState: curConv,
                ssmState: curSSM
            )
            curConv = step.nextConv
            curSSM = step.nextSSM
            gatedSteps.append(step.gatedY)
            stepConvs.append(curConv)
            stepSSMs.append(curSSM)
        }
        let gatedAll = concatenated(gatedSteps, axis: 1)
        let unflat = gatedAll.reshaped([1, seqLen, plan.numGroups, plan.groupSize])
        let normed = MLXFast.rmsNorm(unflat, weight: plan.normOnes, eps: plan.normEps)
        let normOut = (plan.normWeight * normed.reshaped([1, seqLen, plan.intermediateSize])).asType(x.dtype)
        return (plan.outProj(normOut), stepConvs, stepSSMs)
    }
}

extension NemotronLightningModel {
    func canUseCompiledArmedBatch(ids: MLXArray, auxConfig: AuxCaptureConfig?) -> Bool {
        guard Device.defaultDevice() == .gpu,
              !training,
              currentBasaltForwardProbe == nil,
              !(configuration.nGroup > 1 && configuration.topkGroup < configuration.nGroup),
              ids.ndim == 2,
              ids.dim(0) == 1,
              ids.dim(1) > 1,
              ids.dim(1) <= NemotronMambaCache.maximumRewind
        else { return false }
        if let auxConfig {
            guard !auxConfig.usesExternalProbe,
                  auxConfig.targetHiddenSize == configuration.hiddenSize
            else { return false }
        }
        return true
    }

    func forwardCompiledArmedBatch(
        ids: MLXArray,
        cache: [KVCache],
        emitHidden: Bool = false,
        auxConfig: AuxCaptureConfig? = nil
    ) -> NemotronCompiledStepOutput? {
        let activeAux = emitHidden ? auxConfig : nil
        guard canUseCompiledArmedBatch(ids: ids, auxConfig: activeAux),
              let plan = compiledDecode.resolvePlan(for: self),
              cache.count == plan.expectedCacheCount,
              canRunCompiledArmedBatch(cache: cache, plan: plan)
        else { return nil }
        let seqLen = ids.dim(1)
        var hidden = plan.embeddings(ids)
        let mask = plan.firstAttentionCacheIndex.map { createAttentionMask(h: hidden, cache: cache[$0]) } ?? .none
        let targets = activeAux.map { Set($0.targetLayerIds) } ?? []
        let context = NemotronCompiledPassContext(
            plan: plan,
            attentionMask: mask,
            targetSet: targets,
            tapStyle: activeAux?.tapStyle,
            seqLen: seqLen
        )
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(targets.count)
        for segIdx in 0 ..< plan.segments.count {
            hidden = runArmedBatchedStage(
                segIdx: segIdx,
                hidden: hidden,
                cache: cache,
                context: context,
                captured: &captured
            )
        }
        let normed = plan.normF(hidden)
        let logits = plan.lmHead.map { $0(normed) } ?? plan.embeddings.asLinear(normed)
        let finalHidden: MLXArray? = (emitHidden && activeAux == nil) ? normed : nil
        return NemotronCompiledStepOutput(logits: logits, finalHidden: finalHidden, captured: captured)
    }

    private func canRunCompiledArmedBatch(cache: [KVCache], plan: NemotronCompiledDecodePlan) -> Bool {
        for segment in plan.segments {
            for slot in segment.mambaSlots {
                guard let mamba = cache[slot.cacheIndex] as? NemotronMambaCache,
                      mamba.isRewindArmed,
                      mamba.inner.makeMask(N: 1) == nil
                else { return false }
                if let conv = mamba.inner[0],
                   conv.shape != [1, slot.kernelSize - 1, slot.convDim]
                   || !FusedMamba2DecodeKernel.supportedDTypes.contains(conv.dtype)
                {
                    return false
                }
                if let ssm = mamba.inner[1],
                   ssm.shape != [1, slot.numHeads, slot.headDim, slot.ssmStateSize]
                   || !FusedMamba2DecodeKernel.supportedDTypes.contains(ssm.dtype)
                {
                    return false
                }
            }
        }
        for attn in plan.attentions {
            let kv = cache[attn.cacheIndex]
            guard type(of: kv) == KVCacheSimple.self, kv.maxSize == nil, kv.isTrimmable else { return false }
        }
        return true
    }
}

extension NemotronLightningModel {
    private func runArmedBatchedStage(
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
            hidden = executeArmedBatchedSegment(req, hidden: hidden, cache: cache, seqLen: context.seqLen, captured: &captured)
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

    private func executeArmedBatchedSegment(
        _ req: NemotronSegmentExecutionRequest,
        hidden: MLXArray,
        cache: [KVCache],
        seqLen: Int,
        captured: inout [Int: MLXArray]
    ) -> MLXArray {
        let key = NemotronSegmentRunnerKey(
            segmentIndex: req.index,
            seqLen: seqLen,
            capturedLocalOffsets: req.capture.internalOffsets,
            recordCheckpoints: true
        )
        let runner = compiledDecode.runner(key: key, segment: req.segment)
        var args: [MLXArray] = [hidden]
        var mambas: [NemotronMambaCache] = []
        args.reserveCapacity(1 + req.segment.mambaSlots.count * 2)
        mambas.reserveCapacity(req.segment.mambaSlots.count)
        for slot in req.segment.mambaSlots {
            guard let mamba = cache[slot.cacheIndex] as? NemotronMambaCache else { return hidden }
            mambas.append(mamba)
            let conv = mamba.inner[0] ?? MLXArray.zeros([1, slot.kernelSize - 1, slot.convDim], dtype: hidden.dtype)
            let ssm = mamba.inner[1] ?? MLXArray.zeros([1, slot.numHeads, slot.headDim, slot.ssmStateSize], dtype: .float32)
            args.append(conv)
            args.append(ssm)
        }
        compiledDecode.recordBatchedArmedExecution()
        let outputs = runner(args)
        let stride = 2 * seqLen
        for (i, mamba) in mambas.enumerated() {
            let base = 1 + i * stride
            let convs = Array(outputs[base ..< (base + seqLen)])
            let ssms = Array(outputs[(base + seqLen) ..< (base + stride)])
            mamba.inner.advance(seqLen)
            mamba.recordArmedSteps(convStates: convs, recurrentStates: ssms)
        }
        let captureStart = 1 + mambas.count * stride
        let style = req.tapStyle ?? .output
        for (i, layerID) in req.capture.internalLayerIDs.enumerated() {
            captured[layerID] = NemotronDecodeExecutor.formatCapturedHidden(outputs[captureStart + i], tapStyle: style)
        }
        if let lastID = req.capture.lastLayerID {
            captured[lastID] = NemotronDecodeExecutor.formatCapturedHidden(outputs[0], tapStyle: style)
        }
        return outputs[0]
    }
}
