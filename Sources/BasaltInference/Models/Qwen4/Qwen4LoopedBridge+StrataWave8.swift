import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LoopThinkingPhaseTracker: Sendable, Equatable {
    public private(set) var thinkAfter: [Bool]
    public private(set) var adaptiveSkipPos: Int
    public let startTokenId: Int32
    public let endTokenId: Int32

    public init(
        startTokenId: Int32 = 248_068,
        endTokenId: Int32 = 248_069,
        thinkAfter: [Bool] = [],
        adaptiveSkipPos: Int = Int.max
    ) {
        self.startTokenId = startTokenId
        self.endTokenId = endTokenId
        self.thinkAfter = thinkAfter
        self.adaptiveSkipPos = adaptiveSkipPos
    }

    public mutating func observe(
        tokens: [Int32],
        pos0: Int,
        isDecode: Bool,
        adaptiveEnabled: Bool
    ) -> (thinkFlags: [Float], afterCloseFlags: [Float], adaptiveT1: Bool) {
        let safePos0 = max(0, pos0)
        var inThink = (safePos0 > 0 && safePos0 - 1 < thinkAfter.count) ? thinkAfter[safePos0 - 1] : false
        var seenClose = safePos0 > 0 && thinkAfter.prefix(safePos0).contains(false)
        let needed = safePos0 + tokens.count
        if thinkAfter.count < needed {
            thinkAfter.append(contentsOf: repeatElement(false, count: needed - thinkAfter.count))
        }
        var thinkFlags = [Float](repeating: 0, count: tokens.count)
        var afterCloseFlags = [Float](repeating: 0, count: tokens.count)
        for index in tokens.indices {
            let tok = tokens[index]
            if tok == startTokenId {
                inThink = true
            } else if tok == endTokenId {
                inThink = false
                seenClose = true
            }
            thinkAfter[safePos0 + index] = inThink
            thinkFlags[index] = inThink ? 1.0 : 0.0
            afterCloseFlags[index] = seenClose ? 1.0 : 0.0
        }
        var adaptiveT1 = false
        if adaptiveEnabled {
            if safePos0 <= adaptiveSkipPos { adaptiveSkipPos = Int.max }
            if isDecode {
                let allOutside = thinkFlags.allSatisfy { $0 <= 0.0 }
                adaptiveT1 = allOutside || safePos0 > adaptiveSkipPos
                if adaptiveT1 { adaptiveSkipPos = min(adaptiveSkipPos, safePos0) }
            }
        }
        return (thinkFlags, afterCloseFlags, adaptiveT1)
    }

    public mutating func rewind(to position: Int) {
        let clamped = max(0, position)
        if clamped <= adaptiveSkipPos {
            adaptiveSkipPos = Int.max
        }
        if clamped < thinkAfter.count {
            thinkAfter.removeSubrange(clamped...)
        }
    }
}

public enum Qwen4LoopRequestContext {
    @TaskLocal public static var current: LoopedRequestConfig? = nil

    public static func withRequest<R>(_ config: LoopedRequestConfig?, operation: () throws -> R) rethrows -> R {
        try $current.withValue(config, operation: operation)
    }
}

public let loopedRequestConfigStateKey = LMOutput.Key<LoopedRequestConfig>("basalt.looped_request_config")

extension Qwen4LoopBridge {
    public func with(
        config overrideConfig: Qwen4LoopBridgeConfig? = nil,
        loraHooks hooksOverride: [LoRAHookKey: LoRAHook]? = nil
    ) -> Qwen4LoopBridge {
        var copy = Qwen4LoopBridge(
            config: overrideConfig ?? config,
            entry: .init(normSWeight: normSWeight, normAWeight: normAWeight, entryAT: entryAT, entryBT: entryBT),
            workspacePasses: workspacePasses,
            mixers: mixers
        )
        copy.isDualCoda = isDualCoda
        copy.dualMixers = dualMixers
        copy.loraHooks = hooksOverride ?? loraHooks
        return copy
    }
}

extension Qwen4LoopBridgeConfig {
    public var usesWave8LoopFeatures: Bool {
        usesWave4LoopFeatures || loopCDThinking || loopCDOmega != 0 || isDualCoda
    }

    public func applyingEnvironmentOverrides(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen4LoopBridgeConfig {
        var copy = self
        if environment["STRATA_METAL_LOOP_ADAPTIVE"] == "1" {
            copy.adaptiveThinkDepth = true
        }
        if let rawShare = environment["STRATA_METAL_LOOP_SHARE_QSA"], let mode = Int(rawShare), (0 ... 2).contains(mode) {
            copy.shareQSAMode = mode
        }
        if environment["STRATA_METAL_LOOP_SHARE_QIDS"] == "1" {
            copy.shareQSAIds = true
        }
        if let rawTail = environment["STRATA_METAL_LOOP_PREFILL_TAIL"], let tail = Int(rawTail), tail >= 0 {
            copy.prefillTailTokens = tail
        }
        if let rawOmega = environment["STRATA_METAL_LOOP_CD_OMEGA"], let omega = Float(rawOmega), omega.isFinite {
            copy.loopCDOmega = omega
        }
        if environment["STRATA_METAL_LOOP_CD_THINKING"] == "1" {
            copy.loopCDThinking = true
        }
        return copy
    }

    func resolvedEffectiveSettings(request: LoopedRequestConfig?, directT1: Bool = false) -> ResolvedLoopedSettings {
        let req = request ?? LoopedRequestConfig()
        var resolved = req.resolved(
            defaultPasses: numPasses,
            maxPasses: maxPasses,
            defaultCDOmega: loopCDOmega,
            defaultCDThinking: loopCDThinking,
            directT1: directT1
        )
        if req.thinkStartTokenId == 248_068, let customStart = thinkStartTokenId {
            resolved = ResolvedLoopedSettings(
                activePasses: resolved.activePasses,
                cdOmega: resolved.cdOmega,
                cdThinking: resolved.cdThinking,
                thinkStartTokenId: customStart,
                thinkEndTokenId: thinkEndTokenId ?? resolved.thinkEndTokenId
            )
        }
        return resolved
    }
}

private struct Wave8RunContext {
    let bridge: Qwen4LoopBridge
    let inputs: Qwen4ExpTextModel.LoopedForwardInputs
    let resolved: ResolvedLoopedSettings
    let thinkFlags: [Float]
    let afterCloseFlags: [Float]
    let adaptiveT1: Bool
}

private struct Wave8CustomLayerRequest {
    let layerIdx: Int
    let layer: Qwen4ExpDecoderLayer
    let layerCache: KVCache?
    let pass: Int
    let tokenIds: MLXArray?
    let sharedMask: MLXFast.ScaledDotProductAttentionMaskMode?
    let queryOnly: Bool
    let needsCapture: Bool
}

extension Qwen4ExpTextModel {
    func forwardLoopedWave8(
        _ bridge: Qwen4LoopBridge,
        initialHyper: MLXArray,
        inputs: LoopedForwardInputs
    ) -> MLXArray {
        let seqLen = initialHyper.dim(1)
        let resolved = bridge.config.resolvedEffectiveSettings(request: inputs.loopRequest ?? Qwen4LoopRequestContext.current)
        let phase = resolveWave8Phase(bridge: bridge, resolved: resolved, seqLen: seqLen, inputs: inputs)
        if resolved.activePasses <= 1 {
            return runWave8Range(0 ..< layers.count, slotOffset: 0, pass: 0, hyper: initialHyper, context: phase)
        }
        if seqLen > 1, bridge.config.prefillTailTokens > 0, let cache = inputs.cache,
           inputs.prefillPassOverride == nil {
            let split = max(0, seqLen - bridge.config.prefillTailTokens)
            if split > 0 {
                return runWave8TailSplit(
                    initialHyper: initialHyper, inputs: inputs, phase: phase,
                    split: split, seqLen: seqLen, cache: cache
                )
            }
        }
        let requested = inputs.prefillPassOverride ?? resolved.activePasses
        let effPasses = phase.adaptiveT1 ? 1 : max(1, min(requested, bridge.config.numPasses))
        return executeWave8CoreAndCoda(initialHyper, context: phase, effectivePasses: effPasses)
    }

    private func runWave8TailSplit(
        initialHyper: MLXArray,
        inputs: LoopedForwardInputs,
        phase: Wave8RunContext,
        split: Int,
        seqLen: Int,
        cache: [KVCache]
    ) -> MLXArray {
        let prefixIn = sliceWave8Inputs(inputs, range: 0 ..< split)
        let prefixPhase = Wave8RunContext(
            bridge: phase.bridge, inputs: prefixIn, resolved: phase.resolved,
            thinkFlags: Array(phase.thinkFlags.prefix(split)),
            afterCloseFlags: Array(phase.afterCloseFlags.prefix(split)),
            adaptiveT1: true
        )
        _ = executeWave8CoreAndCoda(initialHyper[0..., 0 ..< split, 0...], context: prefixPhase, effectivePasses: 1)
        clonePass0State(bridge: phase.bridge, cache: cache)
        let tailIn = sliceWave8Inputs(inputs, range: split ..< seqLen)
        let tailPhase = Wave8RunContext(
            bridge: phase.bridge, inputs: tailIn, resolved: phase.resolved,
            thinkFlags: Array(phase.thinkFlags.dropFirst(split)),
            afterCloseFlags: Array(phase.afterCloseFlags.dropFirst(split)),
            adaptiveT1: false
        )
        let tailOut = executeWave8CoreAndCoda(initialHyper[0..., split ..< seqLen, 0...], context: tailPhase, effectivePasses: phase.resolved.activePasses)
        let pad = MLXArray.zeros([initialHyper.dim(0), split, initialHyper.dim(2)], dtype: tailOut.dtype)
        return concatenated([pad, tailOut], axis: 1)
    }

    private func resolveWave8Phase(
        bridge: Qwen4LoopBridge,
        resolved: ResolvedLoopedSettings,
        seqLen: Int,
        inputs: LoopedForwardInputs
    ) -> Wave8RunContext {
        let cfg = bridge.config
        let isDecode = seqLen == 1 && inputs.prefillPassOverride == nil
        let tokenArray: [Int32] = inputs.tokenIds.map { $0.size > 0 ? $0.asArray(Int32.self) : [] } ?? []
        let pos0 = max(0, (inputs.cache.flatMap { cfg.coreStart < $0.count ? $0[cfg.coreStart].offset : nil } ?? 0))
        var tracker = existingLoopPhaseTracker(in: inputs.cache) ?? LoopThinkingPhaseTracker(
            startTokenId: resolved.thinkStartTokenId,
            endTokenId: resolved.thinkEndTokenId
        )
        let observed = tracker.observe(
            tokens: tokenArray,
            pos0: pos0,
            isDecode: isDecode,
            adaptiveEnabled: cfg.adaptiveThinkDepth && resolved.activePasses >= 2
        )
        storeLoopPhaseTracker(tracker, into: inputs.cache)
        return Wave8RunContext(
            bridge: bridge,
            inputs: inputs,
            resolved: resolved,
            thinkFlags: observed.thinkFlags,
            afterCloseFlags: observed.afterCloseFlags,
            adaptiveT1: observed.adaptiveT1
        )
    }

    private func executeWave8CoreAndCoda(
        _ initialHyper: MLXArray,
        context: Wave8RunContext,
        effectivePasses: Int
    ) -> MLXArray {
        let cfg = context.bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = runWave8Range(0 ..< cfg.coreStart, slotOffset: 0, pass: 0, hyper: initialHyper, context: context)
        let anchor = hyper
        var prevTaps: [Int: MLXArray] = [:]
        var sharedMasks: [Int: MLXFast.ScaledDotProductAttentionMaskMode] = [:]
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if context.bridge.isLayerTapMixer { prevTaps[lid] = hyper }
            let step = stepWave8Layer(lid, slot: lid, pass: 0, hyper: hyper, sharedMask: nil, context: context)
            hyper = step.output
            if let captured = step.capturedMask { sharedMasks[lid] = captured }
        }
        let s0 = hyper
        var (sPrev, sPenultimate) = (hyper, hyper)
        for pass in 1 ..< effectivePasses {
            sPenultimate = sPrev
            (hyper, prevTaps) = runWave8ExtraPass(
                pass, anchor: anchor, sPrev: sPrev, prevTaps: prevTaps, sharedMasks: sharedMasks, context: context
            )
            sPrev = hyper
        }
        if effectivePasses >= 2, context.resolved.cdOmega != 0 {
            let omegas: [Float]? = context.resolved.cdThinking
                ? context.thinkFlags.map { $0 > 0.5 ? context.resolved.cdOmega : 0.0 }
                : nil
            hyper = context.bridge.applyLoopCD(
                finalState: sPrev, firstPass: s0, penultimatePass: sPenultimate,
                omegaPerToken: omegas, omegaOverride: context.resolved.cdOmega
            )
        }
        let codaBase = cfg.coreStart + cfg.numPasses * coreCount
        return runWave8Range(cfg.coreEnd ..< layers.count, slotOffset: codaBase - cfg.coreEnd, pass: 0, hyper: hyper, context: context)
    }
}

extension Qwen4ExpTextModel {
    private func runWave8ExtraPass(
        _ pass: Int,
        anchor: MLXArray,
        sPrev: MLXArray,
        prevTaps: [Int: MLXArray],
        sharedMasks: [Int: MLXFast.ScaledDotProductAttentionMaskMode],
        context: Wave8RunContext
    ) -> (MLXArray, [Int: MLXArray]) {
        let cfg = context.bridge.config
        let coreCount = cfg.coreEnd - cfg.coreStart
        var hyper = context.bridge.applyWorkspaceEntry(pass: pass, anchor: anchor, previous: sPrev)
        var nextTaps: [Int: MLXArray] = [:]
        let passBase = cfg.coreStart + pass * coreCount
        for offset in 0 ..< coreCount {
            let lid = cfg.coreStart + offset
            if context.bridge.isLayerTapMixer { nextTaps[lid] = hyper }
            let mSource = (context.bridge.isLayerTapMixer ? prevTaps[lid] : nil) ?? sPrev
            hyper = context.bridge.applyMixer(pass: pass, layerIdx: lid, current: hyper, source: mSource)
            let mask = cfg.shareQSAIds ? sharedMasks[lid] : nil
            hyper = stepWave8Layer(lid, slot: passBase + offset, pass: pass, hyper: hyper, sharedMask: mask, context: context).output
        }
        return (hyper, nextTaps)
    }

    private func runWave8Range(
        _ range: Range<Int>,
        slotOffset: Int,
        pass: Int,
        hyper: MLXArray,
        context: Wave8RunContext
    ) -> MLXArray {
        var state = hyper
        for lid in range {
            state = stepWave8Layer(lid, slot: lid + slotOffset, pass: pass, hyper: state, sharedMask: nil, context: context).output
        }
        return state
    }

    private func stepWave8Layer(
        _ layerIdx: Int,
        slot: Int,
        pass: Int,
        hyper: MLXArray,
        sharedMask: MLXFast.ScaledDotProductAttentionMaskMode?,
        context: Wave8RunContext
    ) -> (output: MLXArray, capturedMask: MLXFast.ScaledDotProductAttentionMaskMode?) {
        let layer = layers[layerIdx]
        let layerCache = context.inputs.cache.flatMap { slot < $0.count ? $0[slot] : nil }
        let useTokens = layerIdx < context.bridge.config.coreStart && pass == 0
        let tokenIds = useTokens ? context.inputs.tokenIds : nil
        let queryOnly = context.bridge.config.isQueryOnly(pass: pass)
        let inCore = layerIdx >= context.bridge.config.coreStart && layerIdx < context.bridge.config.coreEnd
        let needsCapture = pass == 0 && context.bridge.config.shareQSAIds && !layer.isLinear && inCore
        let hasDualLoRA = context.bridge.hasBlockLoRA(pass: pass, layer: layerIdx)
        if !hasDualLoRA, !queryOnly, !needsCapture, sharedMask == nil {
            let out = layer(hyper, cos: context.inputs.cos, sin: context.inputs.sin, tokenIds: tokenIds, cache: layerCache, probe: context.inputs.probe)
            return (context.inputs.probe?.residual(layer: layerIdx, out) ?? out, nil)
        }
        let req = Wave8CustomLayerRequest(
            layerIdx: layerIdx, layer: layer, layerCache: layerCache, pass: pass,
            tokenIds: tokenIds, sharedMask: sharedMask, queryOnly: queryOnly, needsCapture: needsCapture
        )
        return stepWave8CustomLayer(req, hyper: hyper, context: context)
    }

    private func stepWave8CustomLayer(
        _ req: Wave8CustomLayerRequest,
        hyper: MLXArray,
        context: Wave8RunContext
    ) -> (output: MLXArray, capturedMask: MLXFast.ScaledDotProductAttentionMaskMode?) {
        let current = req.layer.applyPLE(hyper, tokenIds: req.tokenIds, dtype: hyper.dtype, cache: req.layerCache)
        let attnMix = req.layer.attnHyperConnection.mixRawInjection(current)
        let (attnRaw, capturedMask) = runWave8Attention(req, mixed: attnMix.mixed, context: context)
        let afterClose = context.afterCloseFlags.isEmpty ? nil : MLXArray(context.afterCloseFlags)
        let attnOut = context.bridge.applyBlockLoRA(
            pass: req.pass, layer: req.layerIdx, target: .dualAttn,
            input: attnMix.mixed, output: attnRaw, afterCloseFlags: afterClose
        )
        let afterAttn = Qwen4GatedResidual.combineRaw(
            hyperInput: current, sublayerOutput: attnOut, rawInjection: attnMix.rawInjection!, hcCount: req.layer.hcCount
        )
        let mlpMix = req.layer.mlpHyperConnection.mixRawInjection(afterAttn)
        let mlpRaw = Qwen4ForwardProbe.forwardMLP(req.layer.mlp, input: mlpMix.mixed, layerIdx: req.layerIdx, probe: context.inputs.probe)
        let mlpOut = context.bridge.applyBlockLoRA(
            pass: req.pass, layer: req.layerIdx, target: .dualMLP,
            input: mlpMix.mixed, output: mlpRaw, afterCloseFlags: afterClose
        )
        let finalOut = Qwen4GatedResidual.combineRaw(
            hyperInput: afterAttn, sublayerOutput: mlpOut, rawInjection: mlpMix.rawInjection!, hcCount: req.layer.hcCount
        )
        return (context.inputs.probe?.residual(layer: req.layerIdx, finalOut) ?? finalOut, capturedMask)
    }

    private func runWave8Attention(
        _ req: Wave8CustomLayerRequest,
        mixed: MLXArray,
        context: Wave8RunContext
    ) -> (MLXArray, MLXFast.ScaledDotProductAttentionMaskMode?) {
        if let linearAttn = req.layer.linearAttn {
            return (linearAttn(mixed, cache: req.layerCache, layerIdx: req.layerIdx, probe: context.inputs.probe), nil)
        }
        guard let selfAttn = req.layer.selfAttn else {
            preconditionFailure("Qwen4ExpDecoderLayer missing attention module")
        }
        var qsaReq = Qwen4QSAQueryOnlyRequest(
            hiddenStates: mixed, cos: context.inputs.cos, sin: context.inputs.sin,
            cache: req.layerCache, sharedMask: req.sharedMask
        )
        qsaReq.layerIdx = req.layerIdx
        qsaReq.probe = context.inputs.probe
        if req.queryOnly {
            return (selfAttn.callAsFunctionQueryOnly(qsaReq), nil)
        }
        if req.needsCapture {
            let res = selfAttn.callAsFunctionCapturingMask(qsaReq)
            return (res.output, res.mask)
        }
        if req.sharedMask != nil {
            return (selfAttn.callAsFunctionUsingSharedMask(qsaReq), nil)
        }
        return (selfAttn(mixed, cos: context.inputs.cos, sin: context.inputs.sin, cache: req.layerCache, layerIdx: req.layerIdx, probe: context.inputs.probe), nil)
    }

    private func sliceWave8Inputs(_ inputs: LoopedForwardInputs, range: Range<Int>) -> LoopedForwardInputs {
        let cosSlice = inputs.cos.dim(1) >= range.upperBound ? inputs.cos[0..., range, 0...] : inputs.cos
        let sinSlice = inputs.sin.dim(1) >= range.upperBound ? inputs.sin[0..., range, 0...] : inputs.sin
        let tokSlice = inputs.tokenIds.map { $0.dim(1) >= range.upperBound ? $0[0..., range] : $0 }
        return LoopedForwardInputs(
            cos: cosSlice, sin: sinSlice, tokenIds: tokSlice, dtype: inputs.dtype,
            cache: inputs.cache, probe: inputs.probe,
            loopRequest: inputs.loopRequest, prefillPassOverride: inputs.prefillPassOverride
        )
    }

    private func existingLoopPhaseTracker(in cache: [KVCache]?) -> LoopThinkingPhaseTracker? {
        guard let first = cache?.first else { return nil }
        if let gdn = first as? Qwen4GDNCache { return gdn.loopPhaseTracker }
        if let qsa = first as? Qwen4QSACache { return qsa.loopPhaseTracker }
        return nil
    }

    private func storeLoopPhaseTracker(_ tracker: LoopThinkingPhaseTracker, into cache: [KVCache]?) {
        guard let first = cache?.first else { return }
        if let gdn = first as? Qwen4GDNCache {
            gdn.loopPhaseTracker = tracker
        } else if let qsa = first as? Qwen4QSACache {
            qsa.loopPhaseTracker = tracker
        }
    }
}
