import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class GigaChat4DFlashDraftHead: Module {
    public let spec: ResolvedGigaChat4DFlashSpec

    @ModuleInfo(key: "fc") public var fc: Linear
    @ModuleInfo(key: "hidden_norm") public var hiddenNorm: RMSNorm
    @ModuleInfo(key: "layers") var layers: [DFlashLayer]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "embed_proj") var embedProj: Linear?
    @ModuleInfo(key: "out_proj") var outProj: Linear?

    public convenience init(_ config: GigaChat4Configuration, dflash: GigaChat4DFlashConfig) {
        self.init(spec: dflash.resolved(against: config))
    }

    public init(spec: ResolvedGigaChat4DFlashSpec) {
        self.spec = spec
        let layerCfg = Self.makeLayerConfig(spec)
        self._fc.wrappedValue = Linear(spec.contextInputDim, spec.hiddenSize, bias: false)
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: spec.hiddenSize, eps: spec.rmsNormEps)
        self._layers.wrappedValue = (0 ..< spec.numLayers).map { _ in DFlashLayer(layerCfg) }
        self._norm.wrappedValue = RMSNorm(dimensions: spec.hiddenSize, eps: spec.rmsNormEps)
        if spec.hiddenSize != spec.targetHiddenSize {
            self._embedProj.wrappedValue = Linear(spec.targetHiddenSize, spec.hiddenSize, bias: false)
            self._outProj.wrappedValue = Linear(spec.hiddenSize, spec.targetHiddenSize, bias: false)
        }
        super.init()
    }

    private static func makeLayerConfig(_ spec: ResolvedGigaChat4DFlashSpec) -> DFlashConfig {
        var cfg = DFlashConfig(
            hiddenSize: spec.hiddenSize,
            vocabularySize: spec.vocabSize,
            numHiddenLayers: max(1, spec.numLayers),
            numAttentionHeads: spec.numHeads,
            blockSize: spec.blockSize,
            maskTokenId: spec.maskTokenId
        )
        cfg.targetHiddenSize = spec.targetHiddenSize
        cfg.numKeyValueHeads = spec.numKVHeads
        cfg.intermediateSize = spec.intermediateSize
        cfg.rmsNormEps = spec.rmsNormEps
        cfg.ropeTheta = spec.ropeTheta
        return cfg
    }
}

extension GigaChat4DFlashDraftHead {
    public func forwardHidden(
        seedTokens: MLXArray,
        targetHidden: MLXArray,
        embedTokens: ((MLXArray) -> MLXArray)? = nil,
        queryOffset: Int = 0,
        blockSize: Int? = nil
    ) -> MLXArray {
        let count = max(1, blockSize ?? spec.blockSize)
        let seed = seedTokens.ndim == 1 ? seedTokens.reshaped(-1, 1) : seedTokens
        let rawTarget = targetHidden.ndim == 2 ? targetHidden[.newAxis] : targetHidden
        let (initialHidden, context) = buildInputs(
            seed: seed,
            rawTarget: rawTarget,
            count: count,
            embedTokens: embedTokens
        )
        var hidden = initialHidden
        for layer in layers {
            hidden = layer(hidden, context: context, queryOffset: queryOffset)
        }
        let drafted = norm(hidden[0..., 1..., 0...])
        return outProj.map { $0(drafted) } ?? drafted
    }

    public func callAsFunction(
        seedTokens: MLXArray,
        targetHidden: MLXArray,
        embedTokens: ((MLXArray) -> MLXArray)? = nil,
        lmHead: (MLXArray) -> MLXArray,
        queryOffset: Int = 0,
        blockSize: Int? = nil
    ) -> MLXArray {
        lmHead(forwardHidden(
            seedTokens: seedTokens,
            targetHidden: targetHidden,
            embedTokens: embedTokens,
            queryOffset: queryOffset,
            blockSize: blockSize
        ))
    }

    public func draftBlock(
        targetHidden: MLXArray,
        seedToken: Int,
        embedTokens: ((MLXArray) -> MLXArray)? = nil,
        lmHead: (MLXArray) -> MLXArray,
        queryOffset: Int = 0,
        blockSize: Int? = nil
    ) -> (draftTokenIds: [Int], logits: MLXArray) {
        let seed = MLXArray([Int32(seedToken)]).reshaped(1, 1)
        let logits = self(
            seedTokens: seed,
            targetHidden: targetHidden,
            embedTokens: embedTokens,
            lmHead: lmHead,
            queryOffset: queryOffset,
            blockSize: blockSize
        )
        let greedy = MLX.argMax(logits[0], axis: -1)
        eval(logits, greedy)
        return (greedy.asArray(Int32.self).map(Int.init), logits)
    }

    public static func verifyGreedy(
        draftTokenIds: [Int],
        targetLogits: MLXArray
    ) -> DFlashVerificationResult {
        DFlashVerifier.verifyGreedy(draftTokens: draftTokenIds, targetLogits: targetLogits)
    }

    private func buildInputs(
        seed: MLXArray,
        rawTarget: MLXArray,
        count: Int,
        embedTokens: ((MLXArray) -> MLXArray)?
    ) -> (hidden: MLXArray, context: MLXArray) {
        let batch = seed.dim(0)
        if let embedTokens {
            let masks = MLXArray.full([batch, count], values: MLXArray(Int32(spec.maskTokenId)))
            let blockInput = concatenated([seed.asType(.int32), masks], axis: 1)
            var embedded = embedTokens(blockInput)
            if let embedProj { embedded = embedProj(embedded) }
            let context = hiddenNorm(fc(prepareContext(rawTarget, dtype: embedded.dtype)))
            return (embedded, context)
        }
        let targetDType = rawTarget.dtype.isFloatingPoint ? rawTarget.dtype : hiddenNorm.weight.dtype
        let context = hiddenNorm(fc(prepareContext(rawTarget, dtype: targetDType)))
        let seedSlot = context.dim(1) > 0
            ? context[0..., (context.dim(1) - 1)..., 0...]
            : MLXArray.zeros([batch, 1, spec.hiddenSize], dtype: context.dtype)
        let maskSlots = MLXArray.zeros([batch, count, spec.hiddenSize], dtype: context.dtype)
        return (concatenated([seedSlot, maskSlots], axis: 1), context)
    }

    private func prepareContext(_ rawTarget: MLXArray, dtype: DType) -> MLXArray {
        let typed = rawTarget.dtype == dtype ? rawTarget : rawTarget.asType(dtype)
        if typed.dim(-1) == spec.targetHiddenSize, spec.featureCount > 1 {
            return concatenated(Array(repeating: typed, count: spec.featureCount), axis: -1)
        }
        return typed
    }
}

extension GigaChat4DFlashDraftHead {
    fileprivate struct RolloutState {
        var cache: [any KVCache]
        var anchor: Int
        var generated: [Int]
        var contextHidden: MLXArray
        var offset: Int
        var rounds = 0
        var drafted = 0
        var accepted = 0
        var verified = 0
    }

    public static func generateGreedy(
        model: GigaChat4Model,
        promptTokens: [Int],
        maxNewTokens: Int,
        eosTokenId: Int? = nil
    ) throws -> DFlashGenerationResult {
        guard let dflash = model.dflash, !promptTokens.isEmpty, maxNewTokens > 0 else {
            return DFlashGenerationResult(tokens: promptTokens, generatedTokens: [], telemetry: SpeculativeDecodingTelemetry())
        }
        var state = try startRollout(model: model, dflash: dflash, promptTokens: promptTokens)
        if eosTokenId == state.anchor || state.generated.count >= maxNewTokens {
            return DFlashGenerationResult(
                tokens: promptTokens + state.generated,
                generatedTokens: state.generated,
                telemetry: SpeculativeDecodingTelemetry(emittedTokenCount: state.generated.count)
            )
        }
        while state.generated.count < maxNewTokens {
            if stepRollout(model: model, dflash: dflash, state: &state, maxNewTokens: maxNewTokens, eosTokenId: eosTokenId) {
                break
            }
        }
        return finishRollout(promptTokens: promptTokens, state: state)
    }

    private static func startRollout(
        model: GigaChat4Model,
        dflash: GigaChat4DFlashDraftHead,
        promptTokens: [Int]
    ) throws -> RolloutState {
        let cache = try model.newCache(parameters: nil)
        let promptTensor = MLXArray(promptTokens.map(Int32.init))[.newAxis]
        let (context, logits) = forwardContextAndLogits(model: model, dflash: dflash, tokens: promptTensor, cache: cache)
        let firstTensor = MLX.argMax(logits[0, -1, 0...], axis: -1)
        eval(cache.flatMap { $0.innerState() } + [firstTensor, context])
        let firstToken = Int(firstTensor.item(Int32.self))
        return RolloutState(
            cache: cache,
            anchor: firstToken,
            generated: [firstToken],
            contextHidden: context,
            offset: promptTokens.count
        )
    }

    private static func stepRollout(
        model: GigaChat4Model,
        dflash: GigaChat4DFlashDraftHead,
        state: inout RolloutState,
        maxNewTokens: Int,
        eosTokenId: Int?
    ) -> Bool {
        let remaining = maxNewTokens - state.generated.count
        let blockLen = min(dflash.spec.blockSize, remaining)
        let draft = dflash.draftBlock(
            targetHidden: state.contextHidden,
            seedToken: state.anchor,
            embedTokens: { model.model.embedTokens($0) },
            lmHead: { model.projectLogits($0) },
            queryOffset: state.offset,
            blockSize: blockLen
        )
        let fed = [state.anchor] + draft.draftTokenIds
        let verification = verifyAndCommit(model: model, dflash: dflash, fed: fed, draftTokens: draft.draftTokenIds, state: &state)
        let (emitted, hitEOS) = clampEmitted(verification.emittedTokens, remaining: remaining, eosTokenId: eosTokenId)
        guard !emitted.isEmpty else { return true }
        state.generated.append(contentsOf: emitted)
        if let last = emitted.last { state.anchor = last }
        state.rounds += 1
        state.drafted += blockLen
        state.accepted += verification.acceptedDraftCount
        state.verified += fed.count
        return hitEOS
    }

    private static func verifyAndCommit(
        model: GigaChat4Model,
        dflash: GigaChat4DFlashDraftHead,
        fed: [Int],
        draftTokens: [Int],
        state: inout RolloutState
    ) -> DFlashVerificationResult {
        let fedTensor = MLXArray(fed.map(Int32.init))[.newAxis]
        let needsSnapshot = state.cache.contains { !$0.isTrimmable || $0.isSnapshotOnly }
        let checkpoint = needsSnapshot ? state.cache.map { $0.copy() } : nil
        let (verifyContext, verifyLogits) = forwardContextAndLogits(model: model, dflash: dflash, tokens: fedTensor, cache: state.cache)
        let verification = verifyGreedy(draftTokenIds: draftTokens, targetLogits: verifyLogits)
        let accepted = verification.acceptedDraftCount
        if verification.cacheTrimCount > 0 {
            if let checkpoint {
                state.cache = checkpoint
                let committed = MLXArray(Array(fed.prefix(accepted + 1)).map(Int32.init))[.newAxis]
                state.contextHidden = forwardContextAndLogits(model: model, dflash: dflash, tokens: committed, cache: state.cache).context
            } else {
                _ = trimPromptCache(state.cache, numTokens: verification.cacheTrimCount)
                state.contextHidden = verifyContext[0..., 0 ... accepted, 0...]
            }
        } else {
            state.contextHidden = verifyContext[0..., 0 ... accepted, 0...]
        }
        eval(state.cache.flatMap { $0.innerState() } + [state.contextHidden])
        state.offset += accepted + 1
        return verification
    }
}

extension GigaChat4DFlashDraftHead {
    fileprivate static func forwardContextAndLogits(
        model: GigaChat4Model,
        dflash: GigaChat4DFlashDraftHead,
        tokens: MLXArray,
        cache: [any KVCache]
    ) -> (context: MLXArray, logits: MLXArray) {
        if dflash.spec.targetLayerIds.isEmpty {
            let (hidden, logits) = model.forwardHiddenAndLogits(tokens, cache: cache)
            return (hidden, logits)
        }
        let probe = DFlash2AuxHiddenProbe(
            targetLayerIds: dflash.spec.targetLayerIds,
            targetHiddenSize: model.configuration.hiddenSize
        )
        let (_, logits) = model.forwardHiddenAndLogits(tokens, cache: cache, probe: probe)
        let fused = probe.fusedAuxHidden(
            fallbackHiddenSize: model.configuration.hiddenSize,
            batch: tokens.dim(0),
            seqLen: tokens.dim(-1)
        )
        return (fused, logits)
    }

    fileprivate static func clampEmitted(_ emitted: [Int], remaining: Int, eosTokenId: Int?) -> ([Int], Bool) {
        let prefix = Array(emitted.prefix(remaining))
        if let eos = eosTokenId, let eosIndex = prefix.firstIndex(of: eos) {
            return (Array(prefix[...eosIndex]), true)
        }
        return (prefix, false)
    }

    fileprivate static func finishRollout(promptTokens: [Int], state: RolloutState) -> DFlashGenerationResult {
        let telemetry = SpeculativeDecodingTelemetry(
            roundCount: state.rounds,
            draftTokenCount: state.drafted,
            acceptedDraftTokenCount: state.accepted,
            targetModelCallCount: state.rounds,
            draftModelCallCount: state.rounds,
            targetVerifiedTokenCount: state.verified,
            emittedTokenCount: state.generated.count
        )
        return DFlashGenerationResult(
            tokens: promptTokens + state.generated,
            generatedTokens: state.generated,
            telemetry: telemetry
        )
    }
}

extension GigaChat4Checkpoint {
    static func dequantizeFP8Blocks(_ out: inout [String: MLXArray], config: GigaChat4Configuration) {
        let configured = config.quantization?.weightBlockSize
        let targetDType = preferredFloatDType(in: out)
        for scaleKey in Array(out.keys) where scaleKey.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: scaleKey) else { continue }
            let stem = String(scaleKey.dropLast(".weight_scale_inv".count))
            let weightKey = out["\(stem).weight"] != nil ? "\(stem).weight" : stem
            guard let weight = out[weightKey] else { continue }
            let normalized = normalizeScaleInv(scaleInv, weight: weight)
            let blockSize = resolvedFP8BlockSize(weight: weight, scaleInv: normalized, configured: configured)
            guard let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                weight, scaleInv: normalized, blockSize: blockSize, dtype: targetDType
            ) else {
                continue
            }
            out[weightKey] = decoded
        }
    }

    private static func normalizeScaleInv(_ scaleInv: MLXArray, weight: MLXArray) -> MLXArray {
        guard scaleInv.ndim < 2, scaleInv.size == 1, weight.ndim >= 2 else { return scaleInv }
        let lead = Array(weight.shape.dropLast(2))
        return MLX.broadcast(scaleInv.reshaped(Array(repeating: 1, count: weight.ndim)), to: lead + [1, 1])
    }

    private static func resolvedFP8BlockSize(
        weight: MLXArray,
        scaleInv: MLXArray,
        configured: [Int]?
    ) -> (Int, Int) {
        if let configured, configured.count >= 2 {
            return (max(1, configured[0]), max(1, configured[1]))
        }
        guard weight.ndim >= 2, scaleInv.ndim >= 2 else { return (128, 128) }
        let (m, n) = (weight.dim(-2), weight.dim(-1))
        let (sm, sn) = (scaleInv.dim(-2), scaleInv.dim(-1))
        if sm == (m + 127) / 128 && sn == (n + 127) / 128 { return (128, 128) }
        if sm == m && sn == (n + 31) / 32 { return (1, 32) }
        if sm > 0 && sn > 0 && m.isMultiple(of: sm) && n.isMultiple(of: sn) {
            return (m / sm, n / sn)
        }
        return (128, 128)
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        if let embed = weights["model.embed_tokens.weight"], embed.dtype.isFloatingPoint {
            return embed.dtype
        }
        for (key, value) in weights where !key.hasSuffix(".weight_scale_inv") {
            if value.dtype.isFloatingPoint { return value.dtype }
        }
        return .bfloat16
    }
}
