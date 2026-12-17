import Foundation
import MLX
import MLXLMCommon

public struct Qwen4ThinkLoopState: Sendable, Equatable {
    public var insideThink: Bool

    public init(insideThink: Bool = true) {
        self.insideThink = insideThink
    }

    public mutating func observe(tokens: [Int32], startId: Int32?, endId: Int32?) {
        for tok in tokens {
            if let startId, tok == startId {
                insideThink = true
            } else if let endId, tok == endId {
                insideThink = false
            }
        }
    }
}

extension Qwen4LoopBridgeConfig {
    public var usesWave4LoopFeatures: Bool {
        shareQSAMode > 0 || shareQSAIds || prefillTailTokens > 0 || adaptiveThinkDepth
    }

    public func isQueryOnly(pass: Int) -> Bool {
        (shareQSAMode == 1 && pass >= 1) || (shareQSAMode == 2 && pass >= 2)
    }
}

extension Qwen4ExpTextModel {
    func clonePass0State(bridge: Qwen4LoopBridge, cache: [KVCache]?) {
        guard let cache else { return }
        let cfg = bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        for pass in 1 ..< cfg.numPasses {
            let passBase = cfg.coreStart + pass * coreCount
            for offset in 0 ..< coreCount {
                let srcSlot = cfg.coreStart + offset
                let dstSlot = passBase + offset
                guard srcSlot < cache.count, dstSlot < cache.count else { continue }
                let src = cache[srcSlot]
                let dst = cache[dstSlot]
                if ObjectIdentifier(src as AnyObject) == ObjectIdentifier(dst as AnyObject) { continue }
                if let srcGDN = src as? Qwen4GDNCache, let dstGDN = dst as? Qwen4GDNCache {
                    dstGDN.state = srcGDN.state.map { contiguous($0) }
                    dstGDN.offset = srcGDN.offset
                    dstGDN.pleHistory = srcGDN.pleHistory
                } else if let srcQSA = src as? Qwen4QSACache, let dstQSA = dst as? Qwen4QSACache {
                    dstQSA.state = srcQSA.state.map { contiguous($0) }
                    dstQSA.quantKV = srcQSA.quantKV?.copy()
                    dstQSA.offset = srcQSA.offset
                    dstQSA.pleHistory = srcQSA.pleHistory
                }
            }
        }
    }

    func effectiveDecodePasses(
        bridge: Qwen4LoopBridge,
        tokenIds: MLXArray?,
        insideThink: Bool
    ) -> Int {
        let cfg = bridge.config
        guard cfg.adaptiveThinkDepth else { return cfg.numPasses }
        var inThink = insideThink
        if let tokenIds, tokenIds.size > 0 {
            let ids = tokenIds.asArray(Int32.self)
            var tracker = Qwen4ThinkLoopState(insideThink: inThink)
            tracker.observe(tokens: ids, startId: cfg.thinkStartTokenId, endId: cfg.thinkEndTokenId)
            inThink = tracker.insideThink
        }
        return inThink ? cfg.numPasses : 1
    }

    func forwardLoopedWave4(
        _ bridge: Qwen4LoopBridge,
        initialHyper: MLXArray,
        inputs: LoopedForwardInputs,
        insideThink: Bool = true
    ) -> MLXArray {
        let cfg = bridge.config
        let seqLen = initialHyper.dim(1)
        if seqLen > 1, cfg.prefillTailTokens > 0, let cache = inputs.cache {
            let split = max(0, seqLen - cfg.prefillTailTokens)
            if split > 0 {
                let prefixIn = sliceLoopInputs(inputs, range: 0 ..< split)
                _ = runLoopedCoreAndCoda(bridge, initialHyper: initialHyper[0..., 0 ..< split, 0...], inputs: prefixIn, effectivePasses: 1)
                clonePass0State(bridge: bridge, cache: cache)
                let tailIn = sliceLoopInputs(inputs, range: split ..< seqLen)
                let tailOut = runLoopedCoreAndCoda(bridge, initialHyper: initialHyper[0..., split ..< seqLen, 0...], inputs: tailIn, effectivePasses: cfg.numPasses)
                let prefixPlaceholder = MLXArray.zeros([initialHyper.dim(0), split, initialHyper.dim(2)], dtype: tailOut.dtype)
                return concatenated([prefixPlaceholder, tailOut], axis: 1)
            }
        }
        let effPasses = seqLen == 1 ? effectiveDecodePasses(bridge: bridge, tokenIds: inputs.tokenIds, insideThink: insideThink) : cfg.numPasses
        return runLoopedCoreAndCoda(bridge, initialHyper: initialHyper, inputs: inputs, effectivePasses: effPasses)
    }

    private func sliceLoopInputs(_ inputs: LoopedForwardInputs, range: Range<Int>) -> LoopedForwardInputs {
        let cosSlice = inputs.cos.dim(1) >= range.upperBound ? inputs.cos[0..., range, 0...] : inputs.cos
        let sinSlice = inputs.sin.dim(1) >= range.upperBound ? inputs.sin[0..., range, 0...] : inputs.sin
        let tokSlice = inputs.tokenIds.map { $0.dim(1) >= range.upperBound ? $0[0..., range] : $0 }
        return LoopedForwardInputs(cos: cosSlice, sin: sinSlice, tokenIds: tokSlice, dtype: inputs.dtype, cache: inputs.cache, probe: inputs.probe)
    }
}

extension Qwen4ExpTextModel {
    private struct Wave4PassState {
        let bridge: Qwen4LoopBridge
        let inputs: LoopedForwardInputs
        let anchor: MLXArray
        let sharedMasks: [Int: MLXFast.ScaledDotProductAttentionMaskMode]
    }

    private struct Wave4LayerStep {
        let layerIdx: Int
        let slot: Int
        let pass: Int
        let sharedMask: MLXFast.ScaledDotProductAttentionMaskMode?
    }

    private func runLoopedCoreAndCoda(
        _ bridge: Qwen4LoopBridge,
        initialHyper: MLXArray,
        inputs: LoopedForwardInputs,
        effectivePasses: Int
    ) -> MLXArray {
        let cfg = bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = runWave4Range(0 ..< cfg.coreStart, slotOffset: 0, hyper: initialHyper, inputs: inputs, useTokens: true)
        let anchor = hyper
        var prevTaps: [Int: MLXArray] = [:]
        var sharedMasks: [Int: MLXFast.ScaledDotProductAttentionMaskMode] = [:]
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if bridge.isLayerTapMixer { prevTaps[lid] = hyper }
            let step = stepWave4CoreLayer(
                Wave4LayerStep(layerIdx: lid, slot: lid, pass: 0, sharedMask: nil),
                hyper: hyper, bridge: bridge, inputs: inputs
            )
            hyper = step.output
            if let captured = step.capturedMask { sharedMasks[lid] = captured }
        }
        let s0 = hyper
        var (sPrev, sPenultimate) = (hyper, hyper)
        let passState = Wave4PassState(bridge: bridge, inputs: inputs, anchor: anchor, sharedMasks: sharedMasks)
        for pass in 1 ..< effectivePasses {
            sPenultimate = sPrev
            let passResult = runWave4LoopPass(pass, state: passState, sPrev: sPrev, prevTaps: prevTaps)
            hyper = passResult.output
            prevTaps = passResult.nextTaps
            sPrev = hyper
        }
        if effectivePasses >= 2 {
            hyper = bridge.applyLoopCD(finalState: sPrev, firstPass: s0, penultimatePass: sPenultimate)
        }
        let codaBase = cfg.coreStart + cfg.numPasses * coreCount
        return runWave4Range(cfg.coreEnd ..< layers.count, slotOffset: codaBase - cfg.coreEnd, hyper: hyper, inputs: inputs, useTokens: false)
    }

    private func runWave4LoopPass(
        _ pass: Int,
        state: Wave4PassState,
        sPrev: MLXArray,
        prevTaps: [Int: MLXArray]
    ) -> (output: MLXArray, nextTaps: [Int: MLXArray]) {
        let cfg = state.bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = state.bridge.applyWorkspaceEntry(pass: pass, anchor: state.anchor, previous: sPrev)
        var nextTaps: [Int: MLXArray] = [:]
        let passBase = cfg.coreStart + pass * coreCount
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if state.bridge.isLayerTapMixer { nextTaps[lid] = hyper }
            let mSource = (state.bridge.isLayerTapMixer ? prevTaps[lid] : nil) ?? sPrev
            hyper = state.bridge.applyMixer(pass: pass, layerIdx: lid, current: hyper, source: mSource)
            let layerStep = Wave4LayerStep(
                layerIdx: lid, slot: passBase + offset, pass: pass,
                sharedMask: cfg.shareQSAIds ? state.sharedMasks[lid] : nil
            )
            hyper = stepWave4CoreLayer(layerStep, hyper: hyper, bridge: state.bridge, inputs: state.inputs).output
        }
        return (hyper, nextTaps)
    }

    private func runWave4Range(
        _ range: Range<Int>,
        slotOffset: Int,
        hyper: MLXArray,
        inputs: LoopedForwardInputs,
        useTokens: Bool
    ) -> MLXArray {
        var state = hyper
        for lid in range {
            let slot = lid + slotOffset
            let layerCache = inputs.cache.flatMap { slot < $0.count ? $0[slot] : nil }
            let out = layers[lid](state, cos: inputs.cos, sin: inputs.sin, tokenIds: useTokens ? inputs.tokenIds : nil, cache: layerCache, probe: inputs.probe)
            state = inputs.probe?.residual(layer: lid, out) ?? out
        }
        return state
    }

    private func stepWave4CoreLayer(
        _ step: Wave4LayerStep,
        hyper: MLXArray,
        bridge: Qwen4LoopBridge,
        inputs: LoopedForwardInputs
    ) -> (output: MLXArray, capturedMask: MLXFast.ScaledDotProductAttentionMaskMode?) {
        let layer = layers[step.layerIdx]
        let layerCache = inputs.cache.flatMap { step.slot < $0.count ? $0[step.slot] : nil }
        let queryOnly = bridge.config.isQueryOnly(pass: step.pass)
        let needsCapture = step.pass == 0 && bridge.config.shareQSAIds && !layer.isLinear
        guard !layer.isLinear, (queryOnly || needsCapture || step.sharedMask != nil), let selfAttn = layer.selfAttn else {
            let out = layer(hyper, cos: inputs.cos, sin: inputs.sin, tokenIds: nil, cache: layerCache, probe: inputs.probe)
            return (inputs.probe?.residual(layer: step.layerIdx, out) ?? out, nil)
        }
        let attnMix = layer.attnHyperConnection.mixRawInjection(hyper)
        var req = Qwen4QSAQueryOnlyRequest(
            hiddenStates: attnMix.mixed, cos: inputs.cos, sin: inputs.sin,
            cache: layerCache, sharedMask: step.sharedMask
        )
        req.layerIdx = step.layerIdx
        req.probe = inputs.probe
        let attnOut: MLXArray
        var capturedMask: MLXFast.ScaledDotProductAttentionMaskMode?
        if queryOnly {
            attnOut = selfAttn.callAsFunctionQueryOnly(req)
        } else if needsCapture {
            let res = selfAttn.callAsFunctionCapturingMask(req)
            attnOut = res.output
            capturedMask = res.mask
        } else {
            attnOut = selfAttn.callAsFunctionUsingSharedMask(req)
        }
        let afterAttn = Qwen4GatedResidual.combineRaw(
            hyperInput: hyper, sublayerOutput: attnOut, rawInjection: attnMix.rawInjection!, hcCount: layer.hcCount
        )
        let mlpMix = layer.mlpHyperConnection.mixRawInjection(afterAttn)
        let mlpOut = Qwen4ForwardProbe.forwardMLP(layer.mlp, input: mlpMix.mixed, layerIdx: step.layerIdx, probe: inputs.probe)
        let finalOut = Qwen4GatedResidual.combineRaw(
            hyperInput: afterAttn, sublayerOutput: mlpOut, rawInjection: mlpMix.rawInjection!, hcCount: layer.hcCount
        )
        return (inputs.probe?.residual(layer: step.layerIdx, finalOut) ?? finalOut, capturedMask)
    }
}
