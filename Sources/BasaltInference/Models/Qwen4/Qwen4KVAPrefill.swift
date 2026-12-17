import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct KVAPrefillConfig: Sendable, Equatable, Codable {
    public enum Mode: String, Sendable, Equatable, Codable, CaseIterable {
        case stateOnly = "state"
        case moeOnly = "moe"
    }

    public var enabled: Bool
    public var splitLayer: Int
    public var exactSuffix: Int
    public var minPrompt: Int
    public var mode: Mode
    public var anyModel: Bool

    public init(
        enabled: Bool = false,
        splitLayer: Int = 36,
        exactSuffix: Int = 2048,
        minPrompt: Int = 4096,
        mode: Mode = .stateOnly,
        anyModel: Bool = false
    ) {
        self.enabled = enabled
        self.splitLayer = max(1, splitLayer)
        self.exactSuffix = max(1, exactSuffix)
        self.minPrompt = max(1, minPrompt)
        self.mode = mode
        self.anyModel = anyModel
    }
}

public struct KVAPrefillEvalInput: Sendable, Equatable {
    public let promptTokens: Int
    public let pastOffset: Int
    public let numLayers: Int
    public let numExperts: Int
    public var hasMedia: Bool = false
    public var isBatched: Bool = false
    public let config: KVAPrefillConfig

    public init(
        promptTokens: Int,
        pastOffset: Int,
        numLayers: Int,
        numExperts: Int,
        config: KVAPrefillConfig
    ) {
        self.promptTokens = promptTokens
        self.pastOffset = pastOffset
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.config = config
    }
}

public enum KVAPrefillPlan: Sendable, Equatable {
    case exact(reason: String)
    case approximate(prefixLength: Int, suffixLength: Int, splitLayer: Int, mode: KVAPrefillConfig.Mode)

    public static func evaluate(_ input: KVAPrefillEvalInput) -> KVAPrefillPlan {
        let cfg = input.config
        guard cfg.enabled else { return .exact(reason: "kva disabled") }
        guard cfg.anyModel || (input.numLayers == 48 && input.numExperts == 512) else {
            return .exact(reason: "shape \(input.numLayers)L/\(input.numExperts)E requires anyModel")
        }
        guard !input.hasMedia, !input.isBatched else {
            return .exact(reason: "media or batched prefill unsupported")
        }
        guard input.pastOffset == 0 else {
            return .exact(reason: "non-cold start at offset \(input.pastOffset)")
        }
        guard cfg.splitLayer > 0, cfg.splitLayer < input.numLayers else {
            return .exact(reason: "splitLayer \(cfg.splitLayer) out of 1..<\(input.numLayers)")
        }
        guard input.promptTokens >= cfg.minPrompt, input.promptTokens > cfg.exactSuffix + 64 else {
            return .exact(reason: "prompt \(input.promptTokens) below minPrompt \(cfg.minPrompt) or suffix+64")
        }
        let prefix = input.promptTokens - cfg.exactSuffix
        return .approximate(prefixLength: prefix, suffixLength: cfg.exactSuffix, splitLayer: cfg.splitLayer, mode: cfg.mode)
    }
}

extension Qwen4ExpTextModel {
    package func forwardKVA(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        config: KVAPrefillConfig,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let normalized = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
        let total = normalized.dim(1)
        let pastOffset = cache?.first?.offset ?? 0
        let plan = KVAPrefillPlan.evaluate(KVAPrefillEvalInput(
            promptTokens: total,
            pastOffset: pastOffset,
            numLayers: layers.count,
            numExperts: configuration.numExperts,
            config: config
        ))
        guard case .approximate(let prefixLen, _, let splitLayer, let mode) = plan else {
            return callAsFunction(normalized, cache: cache, probe: probe)
        }
        let prefixTokens = normalized[0..., 0 ..< prefixLen]
        _ = forwardKVAPrefixChunk(prefixTokens, cache: cache, splitLayer: splitLayer, mode: mode, probe: probe)
        let suffixTokens = normalized[0..., prefixLen ..< total]
        return callAsFunction(suffixTokens, cache: cache, probe: probe)
    }

    private func forwardKVAPrefixChunk(
        _ tokens: MLXArray,
        cache: [KVCache]?,
        splitLayer: Int,
        mode: KVAPrefillConfig.Mode,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let legacyPLECache = prepareLegacyPLE(tokenIds: tokens, cache: cache)
        let embeds = embedTokens(tokens)
        let b = embeds.dim(0)
        let s = embeds.dim(1)
        let pastOffset = cache?.first?.offset ?? 0
        let pos = broadcast(MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s), to: [b, s])
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: embeds.dtype)
        var hyper = (!training ? Qwen4FusedGatedOpsKernel.gatedResidualExpand(embeds, hcCount: hcCount) : nil)
            ?? MLX.tiled(embeds, repetitions: [1, 1, hcCount])
        for index in 0 ..< splitLayer {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            hyper = layers[index](hyper, cos: cos, sin: sin, tokenIds: tokens, cache: layerCache, probe: probe)
            if let probe { hyper = probe.residual(layer: index, hyper) }
        }
        let boundaryHyper = hyper
        for index in splitLayer ..< layers.count {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            let inputHyper = mode == .stateOnly ? boundaryHyper : hyper
            let updated = layers[index].forwardKVALateLayer(
                inputHyper,
                cos: cos,
                sin: sin,
                cache: layerCache,
                mode: mode,
                probe: probe
            )
            if mode == .moeOnly {
                hyper = updated
            }
        }
        if let legacyPLECache, configuration.pleNGramSize > 1 {
            let limit = configuration.pleNGramSize - 1 + Qwen4GDNCache.maximumRewind
            legacyPLECache.pleHistory.append(tokens, limit: limit)
        }
        return hyperConnectionMixer.mix(hyper).mixed
    }
}

extension Qwen4ExpDecoderLayer {
    fileprivate func forwardKVALateLayer(
        _ hyperStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?,
        mode: KVAPrefillConfig.Mode,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let attnMix = attnHyperConnection.mixRawInjection(hyperStates)
        if mode == .stateOnly {
            if let linearAttn {
                linearAttn.updateStateOnly(attnMix.mixed, cache: cache)
            } else if let selfAttn {
                selfAttn.updateStateOnly(attnMix.mixed, cos: cos, sin: sin, cache: cache)
            }
            return hyperStates
        }
        let attnOut: MLXArray
        if let linearAttn {
            attnOut = linearAttn(attnMix.mixed, cache: cache, layerIdx: layerIdx, probe: probe)
        } else if let selfAttn {
            attnOut = selfAttn(attnMix.mixed, cos: cos, sin: sin, cache: cache, layerIdx: layerIdx, probe: probe)
        } else {
            preconditionFailure("Qwen4ExpDecoderLayer missing attention module")
        }
        return Qwen4GatedResidual.combineRaw(
            hyperInput: hyperStates,
            sublayerOutput: attnOut,
            rawInjection: attnMix.rawInjection!,
            hcCount: hcCount
        )
    }
}

extension Qwen4ExpTextModel {
    private static func preparedKVAInput(
        from text: LMInput.Text,
        lastRowLogitsOnly: Bool
    ) -> (batched: MLXArray, tail: MLXArray?, evalTotal: Int, total: Int)? {
        let singleRow = text.tokens.ndim <= 1 || (text.tokens.ndim == 2 && text.tokens.dim(0) == 1)
        let flat = text.tokens.ndim == 2 && singleRow ? text.tokens[0] : text.tokens
        let total = flat.ndim == 0 ? 0 : flat.dim(-1)
        let evalTotal = lastRowLogitsOnly ? total : total - 1
        guard evalTotal >= 1 else { return nil }
        let evalTokens = lastRowLogitsOnly ? flat : flat[.ellipsis, ..<evalTotal]
        let batched = singleRow ? evalTokens[.newAxis] : evalTokens
        let tail = lastRowLogitsOnly ? nil : flat[.ellipsis, (total - 1)...]
        return (batched, tail, evalTotal, total)
    }

    func runKVAPrefill(
        config kvaConfig: KVAPrefillConfig,
        input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters,
        projectLogits: (MLXArray) -> MLXArray
    ) -> PrepareResult? {
        guard kvaConfig.enabled,
              let prep = Self.preparedKVAInput(from: input.text, lastRowLogitsOnly: prefill.lastRowLogitsOnly)
        else { return nil }
        let activeCache = cache.isEmpty ? nil : cache
        let pastOffset = activeCache?.first?.offset ?? 0
        let plan = KVAPrefillPlan.evaluate(KVAPrefillEvalInput(
            promptTokens: prep.evalTotal,
            pastOffset: pastOffset,
            numLayers: layers.count,
            numExperts: configuration.numExperts,
            config: kvaConfig
        ))
        guard case .approximate = plan else { return nil }
        let hidden = withPreparedCache(cache, lengths: input.text.sequenceLengths) {
            forwardKVA(prep.batched, cache: activeCache, config: kvaConfig, probe: currentBasaltForwardProbe)
        }
        if !cache.isEmpty { eval(cache) }
        if let tail = prep.tail {
            return .tokens(LMInput.Text(tokens: tail))
        }
        let logits = projectLogits(hidden[.ellipsis, (-1)..., 0...])
        prefill.progress?(prep.total, prep.total)
        return .logits(LMOutput(logits: logits, state: state))
    }
}

extension Qwen4ExpModel: PrefillHeadAliasTarget {
    public var lmHeadByteSize: Int64 {
        Int64(lmHead?.weight.nbytes ?? 0)
    }

    public var isLMHeadLoaded: Bool {
        (lmHead?.weight.size ?? 0) > 0
    }

    public func unloadLMHeadForPrefill() -> Int64 {
        guard let lmHead else { return 0 }
        return lmHeadAliasSlot.unload(lmHead)
    }

    public func reloadLMHeadAfterPrefill() throws(BasaltError) {
        guard let lmHead else { return }
        try lmHeadAliasSlot.reload(into: lmHead)
    }

    func runKVAPrefillIfEligible(
        input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult? {
        model.runKVAPrefill(
            config: kvaConfig, input: input, cache: cache, state: state, prefill: prefill,
            projectLogits: { projectLogits($0) }
        )
    }
}
