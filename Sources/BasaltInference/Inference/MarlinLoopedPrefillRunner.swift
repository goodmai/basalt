import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct MarlinLoopedPrefillOutput {
    public let logits: MLXArray
    public let cache: [any KVCache]
    public let telemetry: MarlinLoopTelemetry
    public let state: LMOutput.State?

    public init(
        logits: MLXArray,
        cache: [any KVCache],
        telemetry: MarlinLoopTelemetry,
        state: LMOutput.State? = nil
    ) {
        self.logits = logits
        self.cache = cache
        self.telemetry = telemetry
        self.state = state
    }
}

private final class MarlinScopedPrefixEmbedding: Embedding, BasaltUntracedModuleMarker {
    let original: Embedding
    let overrideEmbeddings: MLXArray

    init(wrapping original: Embedding, overrideEmbeddings: MLXArray) {
        self.original = original
        self.overrideEmbeddings = overrideEmbeddings
        super.init(weight: original.weight)
    }

    override var shape: (Int, Int) { original.shape }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        overrideEmbeddings
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        original.asLinear(x)
    }
}

private final class MarlinResidualProbe: ForwardProbe {
    private(set) var hidden: MLXArray?

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        self.hidden = hidden
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

private struct MarlinModelSlots {
    let embedPath: String
    let embed: Embedding
    let norm: any UnaryLayer
    let lmHead: (any UnaryLayer)?
}

public enum MarlinLoopedPrefillRunner {
    public static func prefill(
        model: any LanguageModel,
        tokens: MLXArray,
        config: MarlinLoopedMemoryConfig,
        parameters: GenerateParameters? = nil,
        attentionMask: MLXArray? = nil,
        leftPadding: Bool = false
    ) throws(BasaltError) -> MarlinLoopedPrefillOutput {
        let validated = try config.validated()
        let batchTokens = try normalizedBatch(tokens)
        let promptLen = batchTokens.dim(1)
        if let mask = attentionMask {
            guard mask.ndim == 2, mask.dim(0) == batchTokens.dim(0), mask.dim(1) == promptLen else {
                throw .invalidRequestStructure(details: "marlin prefill attentionMask must match [B, T]")
            }
        }
        if !validated.isActive {
            return try runStockSinglePass(model: model, batchTokens: batchTokens, attentionMask: attentionMask, parameters: parameters)
        }
        let slots = try resolveModelSlots(in: model as Module)
        try MarlinManifoldProjection.validateEmbedding(slots.embed)
        let refRMS: MLXArray? = validated.matchEmbeddingRMS ? MarlinManifoldProjection.referenceEmbeddingRMS(embedding: slots.embed) : nil
        let refRMSValue: Float?
        if let refRMS {
            eval(refRMS)
            let value = refRMS.item(Float.self)
            guard value.isFinite, value > 0 else { throw .nonFiniteLogits }
            refRMSValue = value
        } else {
            refRMSValue = nil
        }
        let promptEmbeds = slots.embed(batchTokens)
        eval(promptEmbeds)
        let effectiveBos = min(validated.bosCount, promptLen)
        return try executeRecurrentLoops(
            model: model,
            batchTokens: batchTokens,
            promptEmbeds: promptEmbeds,
            slots: slots,
            state: RecurrentLoopRequest(
                config: validated,
                effectiveBos: effectiveBos,
                parameters: parameters,
                attentionMask: attentionMask,
                leftPadding: leftPadding,
                refRMS: refRMS,
                refRMSValue: refRMSValue
            )
        )
    }

    private struct RecurrentLoopRequest {
        let config: MarlinLoopedMemoryConfig
        let effectiveBos: Int
        let parameters: GenerateParameters?
        let attentionMask: MLXArray?
        let leftPadding: Bool
        let refRMS: MLXArray?
        let refRMSValue: Float?
    }

    private struct LoopCarry {
        var prefixEmbeds: MLXArray?
        var activeMask: MLXArray?
        var lastSlots: MLXArray?
    }

    private struct ForwardPassResult {
        let logits: MLXArray
        let residual: MLXArray?
        let state: LMOutput.State?
    }

    private static func executeRecurrentLoops(
        model: any LanguageModel,
        batchTokens: MLXArray,
        promptEmbeds: MLXArray,
        slots: MarlinModelSlots,
        state: RecurrentLoopRequest
    ) throws(BasaltError) -> MarlinLoopedPrefillOutput {
        let promptLen = batchTokens.dim(1)
        var carry = LoopCarry(prefixEmbeds: nil, activeMask: state.attentionMask, lastSlots: nil)
        for loopIndex in 0 ..< state.config.loops {
            if Task.isCancelled { throw .cancelled }
            let isFinal = loopIndex == state.config.loops - 1
            let loopCache: [any KVCache]?
            if isFinal {
                loopCache = try makeFreshCache(model: model, parameters: state.parameters)
            } else {
                loopCache = nil
            }
            let pass = runForwardPass(
                model: model,
                slots: slots,
                tokens: batchTokens,
                prefixEmbeds: carry.prefixEmbeds,
                mask: carry.activeMask,
                cache: loopCache
            )
            if isFinal {
                return try finalizeLoopedPrefill(
                    pass: pass,
                    cache: loopCache ?? [],
                    carry: carry,
                    promptLen: promptLen,
                    state: state
                )
            }
            try advanceLoopCarry(
                &carry,
                pass: pass,
                promptEmbeds: promptEmbeds,
                slots: slots,
                state: state
            )
        }
        throw .inferenceError("marlin looped prefill produced no final logits")
    }

    private static func advanceLoopCarry(
        _ carry: inout LoopCarry,
        pass: ForwardPassResult,
        promptEmbeds: MLXArray,
        slots: MarlinModelSlots,
        state: RecurrentLoopRequest
    ) throws(BasaltError) {
        let seqLen = carry.prefixEmbeds?.dim(1) ?? promptEmbeds.dim(1)
        let slotLogits = try extractSlotLogits(
            passLogits: pass.logits,
            residual: pass.residual,
            seqLen: seqLen,
            slotCount: state.config.virtualSlots,
            slots: slots
        )
        let nextSlots = try MarlinManifoldProjection.softDecodeTopK(
            logits: slotLogits,
            embedding: slots.embed,
            targetDType: promptEmbeds.dtype,
            options: state.config.softDecodeOptions,
            referenceRMS: state.refRMS
        )
        if let existing = carry.prefixEmbeds {
            carry.prefixEmbeds = try MarlinVirtualPrefixMemory.overwriteRegisterSlots(
                currentPrefix: existing,
                newSlots: nextSlots,
                bosCount: state.effectiveBos,
                attentionMask: carry.activeMask,
                leftPadding: state.leftPadding
            )
        } else {
            let injected = try MarlinVirtualPrefixMemory.injectVirtualPrefix(
                promptEmbeds: promptEmbeds,
                memorySlots: nextSlots,
                bosCount: state.effectiveBos,
                attentionMask: state.attentionMask,
                leftPadding: state.leftPadding
            )
            carry.prefixEmbeds = injected.embeddings
            carry.activeMask = injected.attentionMask
        }
        carry.lastSlots = nextSlots
        if let current = carry.prefixEmbeds { eval(current, nextSlots) }
    }

    private static func finalizeLoopedPrefill(
        pass: ForwardPassResult,
        cache: [any KVCache],
        carry: LoopCarry,
        promptLen: Int,
        state: RecurrentLoopRequest
    ) throws(BasaltError) -> MarlinLoopedPrefillOutput {
        eval([pass.logits] + cache.flatMap { $0.innerState() })
        try requireFinite(pass.logits)
        let lastSlotRMS: Float?
        if let lastSlots = carry.lastSlots {
            let rmsScalar = MLX.sqrt(MLX.maximum(lastSlots.asType(.float32).square().mean(axis: -1), MLXArray(Float(1e-12)))).mean()
            eval(rmsScalar)
            lastSlotRMS = rmsScalar.item(Float.self)
        } else {
            lastSlotRMS = nil
        }
        let telemetry = MarlinLoopTelemetry(
            loopsExecuted: state.config.loops,
            virtualSlots: state.config.virtualSlots,
            promptTokens: promptLen,
            effectivePrefixLength: carry.prefixEmbeds?.dim(1) ?? promptLen,
            referenceEmbeddingRMS: state.refRMSValue,
            lastSlotRMS: lastSlotRMS
        )
        return MarlinLoopedPrefillOutput(logits: pass.logits, cache: cache, telemetry: telemetry, state: pass.state)
    }
}

extension MarlinLoopedPrefillRunner {
    private static func runStockSinglePass(
        model: any LanguageModel,
        batchTokens: MLXArray,
        attentionMask: MLXArray?,
        parameters: GenerateParameters?
    ) throws(BasaltError) -> MarlinLoopedPrefillOutput {
        let cache = try makeFreshCache(model: model, parameters: parameters)
        let output = model(LMInput.Text(tokens: batchTokens, mask: attentionMask), cache: cache, state: nil)
        eval([output.logits] + cache.flatMap { $0.innerState() })
        try requireFinite(output.logits)
        let promptLen = batchTokens.dim(1)
        let telemetry = MarlinLoopTelemetry(
            loopsExecuted: 1,
            virtualSlots: 0,
            promptTokens: promptLen,
            effectivePrefixLength: promptLen
        )
        return MarlinLoopedPrefillOutput(logits: output.logits, cache: cache, telemetry: telemetry, state: output.state)
    }

    private static func runForwardPass(
        model: any LanguageModel,
        slots: MarlinModelSlots,
        tokens: MLXArray,
        prefixEmbeds: MLXArray?,
        mask: MLXArray?,
        cache: [any KVCache]?
    ) -> ForwardPassResult {
        let probe = MarlinResidualProbe()
        guard let prefixEmbeds else {
            let out = withBasaltForwardProbe(probe) {
                model(LMInput.Text(tokens: tokens, mask: mask), cache: cache, state: nil)
            }
            return ForwardPassResult(logits: out.logits, residual: probe.hidden, state: out.state)
        }
        let root = model as Module
        let wrapped = MarlinScopedPrefixEmbedding(wrapping: slots.embed, overrideEmbeddings: prefixEmbeds)
        let dummyTokens = MLXArray.zeros([prefixEmbeds.dim(0), prefixEmbeds.dim(1)], dtype: .int32)
        root.update(modules: ModuleChildren.unflattened([(slots.embedPath, wrapped)]))
        root.invalidateCompiledTraces()
        defer {
            root.update(modules: ModuleChildren.unflattened([(slots.embedPath, slots.embed)]))
            root.invalidateCompiledTraces()
        }
        let out = withBasaltForwardProbe(probe) {
            model(LMInput.Text(tokens: dummyTokens, mask: mask), cache: cache, state: nil)
        }
        return ForwardPassResult(logits: out.logits, residual: probe.hidden, state: out.state)
    }

    private static func extractSlotLogits(
        passLogits: MLXArray,
        residual: MLXArray?,
        seqLen: Int,
        slotCount: Int,
        slots: MarlinModelSlots
    ) throws(BasaltError) -> MLXArray {
        if passLogits.ndim == 3, passLogits.dim(1) == seqLen {
            return selectSlots(from: passLogits, seqLen: seqLen, slotCount: slotCount)
        }
        guard let residual else {
            throw .inferenceError("marlin looped prefill failed to capture post-layer hidden states")
        }
        let postNorm = slots.norm(residual)
        let selectedHidden = selectSlots(from: postNorm, seqLen: postNorm.dim(1), slotCount: slotCount)
        if let head = slots.lmHead {
            return head(selectedHidden)
        }
        return slots.embed.asLinear(selectedHidden)
    }

    private static func selectSlots(from sequence: MLXArray, seqLen: Int, slotCount: Int) -> MLXArray {
        if seqLen >= slotCount {
            return sequence[0..., (seqLen - slotCount) ..< seqLen, 0...]
        }
        let indices = (0 ..< slotCount).map { slot in Int32(min(seqLen - 1, (slot * seqLen) / slotCount)) }
        let idxArray = MLXArray(indices).reshaped(1, slotCount, 1)
        return takeAlong(sequence, idxArray, axis: 1)
    }

    private static func resolveModelSlots(in root: Module) throws(BasaltError) -> MarlinModelSlots {
        let modules = root.namedModules()
        let embedPaths = ["language_model.model.embed_tokens", "model.embed_tokens", "embed_tokens"]
        let embedPair = embedPaths.compactMap { path in modules.first { $0.0 == path && $0.1 is Embedding } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "embed_tokens" && $0.1 is Embedding }
        guard let (embedPath, embedMod) = embedPair, let embed = embedMod as? Embedding else {
            throw .modelConfigurationInvalid(path: "embed_tokens", reason: "marlin looped memory requires an Embedding layer at embed_tokens")
        }
        let normPaths = [
            "language_model.model.norm", "model.norm", "norm",
            "language_model.model.norm_f", "model.norm_f", "norm_f",
            "language_model.model.ln_f", "model.ln_f", "ln_f",
        ]
        let normSuffixes: Set<Substring> = ["norm", "norm_f", "ln_f"]
        let normPair = normPaths.compactMap { path in modules.first { $0.0 == path && $0.1 is any UnaryLayer } }.first
            ?? modules.first {
                !$0.0.contains(".layers.")
                    && $0.0.split(separator: ".").last.map(normSuffixes.contains) == true
                    && $0.1 is any UnaryLayer
            }
        guard let norm = normPair?.1 as? any UnaryLayer else {
            throw .modelConfigurationInvalid(path: "norm", reason: "marlin looped memory requires a final norm UnaryLayer")
        }
        let headPaths = ["language_model.lm_head", "lm_head"]
        let lmHead = headPaths.compactMap { path in modules.first { $0.0 == path && $0.1 is any UnaryLayer } }.first?.1 as? any UnaryLayer
        return MarlinModelSlots(embedPath: embedPath, embed: embed, norm: norm, lmHead: lmHead)
    }

    private static func normalizedBatch(_ tokens: MLXArray) throws(BasaltError) -> MLXArray {
        let batchTokens = tokens.ndim == 1 ? tokens.reshaped(1, tokens.dim(0)) : tokens
        guard batchTokens.ndim == 2, batchTokens.dim(0) > 0, batchTokens.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "marlin prefill expects non-empty [T] or [B, T] tokens")
        }
        return batchTokens
    }

    private static func makeFreshCache(
        model: any LanguageModel,
        parameters: GenerateParameters?
    ) throws(BasaltError) -> [any KVCache] {
        do {
            return try model.newCache(parameters: parameters)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("marlin failed to allocate KV cache: \(error.localizedDescription)")
        }
    }

    private static func requireFinite(_ logits: MLXArray) throws(BasaltError) {
        let finite = MLX.all(MLX.isFinite(logits.asType(.float32)))
        eval(finite)
        guard finite.item(Bool.self) else {
            throw .nonFiniteLogits
        }
    }
}

extension MLXInferenceEngine {
    func prepareGenerationRequest(_ raw: GenerationRequest) -> GenerationRequest {
        var request = Self.withDefaultLogitProbe(raw)
        let resolvedMarlin = configuration.mergedMarlinMemory(request.marlinMemory)
        request.marlinMemory = resolvedMarlin
        return request.applyingMarlinThinkingBudget(
            resolvedMarlin,
            defaultReasoningEffort: configuration.reasoningEffort
        )
    }

    static func launchMarlinLoopedIfNeeded(
        start: GenerationLauncher,
        input: LMInput,
        options: LaunchOptions,
        context: ModelContext,
        launchParams: GenerateParameters
    ) throws -> GenerationLaunch? {
        guard let marlin = options.marlinMemory, marlin.isActive else { return nil }
        guard !carriesMoreThanTokens(input),
              options.batch == nil,
              !options.mtp,
              options.ringShards == nil,
              FWEMRequestContext.current?.enabled != true
        else {
            throw BasaltError.invalidRequestStructure(
                details: "marlin looped memory cannot run with multimodal/masked inputs, batched decode, MTP, FWEM, or ring attention"
            )
        }
        try options.components.validate(parameters: launchParams)
        let prefill = try MarlinLoopedPrefillRunner.prefill(
            model: context.model,
            tokens: input.text.tokens,
            config: marlin,
            parameters: launchParams
        )
        var decoding = start.decodingSettings(
            processor: options.components.makeProcessor(parameters: launchParams),
            parameters: launchParams
        )
        decoding.processor?.prompt(input.text.tokens)
        let lastLogits = prefill.logits[0..., -1, 0...]
        let processed = decoding.processor?.process(logits: lastLogits) ?? lastLogits
        let firstToken = decoding.sampler.sample(logits: processed)
        decoding.processor?.didSample(token: firstToken)
        let iterator = ProbedTokenIterator(
            prefilledToken: firstToken,
            model: context.model,
            cache: prefill.cache,
            state: prefill.state,
            decoding: decoding
        )
        return start.uncached(iterator, layers: prefill.cache)
    }
}
