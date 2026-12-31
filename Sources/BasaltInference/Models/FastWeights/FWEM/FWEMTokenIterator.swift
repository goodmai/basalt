import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct FWEMTokenIterator: TokenIteratorProtocol {
    package var evaluatedModel: (any LanguageModel)? { model }
    private let model: any LanguageModel
    private let runtime: FWEMRuntime
    private let memory: FWEMMemoryState
    private(set) var cache: [any KVCache]
    package private(set) var state: LMOutput.State?
    private var processor: (any LogitProcessor)?
    private let sampler: any LogitSampler
    private var gate: FWEMReadGateState
    private var lastOutput: LMOutput?
    private var finished = false

    package let maxTokens: Int?
    package var tokenCount = 0
    package var promptPrefillTime: TimeInterval = 0
    package var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { nil }

    package init(
        input: LMInput,
        model: any LanguageModel,
        runtime: FWEMRuntime,
        parameters: GenerateParameters,
        components: GenerationComponents = GenerationComponents(),
        requestContext: FWEMRequestContext? = nil
    ) throws {
        try components.validate(parameters: parameters)
        let started = ContinuousClock.now
        let promptIDs = input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        guard !promptIDs.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "FWEM prompt must contain at least one token")
        }
        let ctx = requestContext ?? FWEMRequestContext.current
        let prepared = try runtime.prepareMemoryForPrompt(
            on: model,
            promptTokens: promptIDs,
            namespace: ctx?.namespace,
            allowStore: ctx?.allowStore ?? false
        )
        let freshCache = try model.newCache(parameters: nil)
        var lmState = LMOutput.State()
        lmState[mtpEmitFlagKey] = true
        let retainedArray = MLXArray(prepared.retainedTokens.map(Int32.init)).expandedDimensions(axis: 0)
        var processor = components.makeProcessor(parameters: parameters)
        processor?.prompt(retainedArray)
        let output = model(LMInput.Text(tokens: retainedArray), cache: freshCache, state: lmState)
        if let nextState = output.state { lmState = nextState }
        lmState[mtpEmitFlagKey] = true
        eval(output.logits)

        self.model = model
        self.runtime = runtime
        self.memory = prepared.memory
        self.cache = freshCache
        self.state = lmState
        self.processor = processor
        self.sampler = parameters.sampler()
        self.gate = runtime.makeGateState()
        self.lastOutput = output
        self.maxTokens = parameters.maxTokens
        self.promptPrefillTime = started.duration(to: .now).inSeconds
    }

    package mutating func next() -> Int? {
        guard !finished else { return nil }
        if let maxTokens, tokenCount >= maxTokens {
            finish()
            return nil
        }
        let maxReadBudget = Swift.min(runtime.effectiveAnswerReads, FWEMCheckpointConfig.maxReadBudget) + 1
        var step = 0
        while step < maxReadBudget {
            step += 1
            guard let output = lastOutput, let hidden = output.state?[mtpLastHiddenStatesKey] else {
                finish()
                return nil
            }
            let hLast = hidden[0, hidden.dim(1) - 1, 0...]
            let gateVal = runtime.reader.gateLogit(hiddenState: hLast).asType(.float32)
            eval(gateVal)
            switch gate.step(gateLogit: gateVal.item(Float.self)) {
            case .readMemoryToken:
                stepMemoryRead(hiddenState: hLast)
            case .emitTextToken:
                return emitToken(from: output)
            }
        }
        finish()
        return nil
    }

    package mutating func discardGeneratedToken() {
        if tokenCount > 0 { tokenCount -= 1 }
    }

    private mutating func stepMemoryRead(hiddenState: MLXArray) {
        guard let injected = runtime.injectedEmbedding else {
            finish()
            return
        }
        let memEmbed = runtime.reader.readMemoryToken(
            hiddenState: hiddenState,
            memory: memory,
            targetRMS: runtime.tokenEmbeddingRMS
        ).reshaped([1, 1, runtime.geometry.hiddenSize]).asType(hiddenState.dtype)
        var lmState = state ?? LMOutput.State()
        lmState[mtpEmitFlagKey] = true
        let dummy = MLXArray.zeros([1, 1], type: Int32.self)
        let output = injected.withInjectedEmbeddings(memEmbed) {
            model(LMInput.Text(tokens: dummy), cache: cache, state: lmState)
        }
        if let nextState = output.state { lmState = nextState }
        lmState[mtpEmitFlagKey] = true
        self.state = lmState
        self.lastOutput = output
    }

    private mutating func emitToken(from output: LMOutput) -> Int {
        var logits = output.logits[0..., output.logits.dim(1) - 1, 0...]
        if let processed = processor?.process(logits: logits) {
            logits = processed
        }
        let tokenArray = sampler.sample(logits: logits)
        eval(tokenArray)
        let token = Int(tokenArray.reshaped(-1)[0].item(Int32.self))
        processor?.didSample(token: tokenArray.reshaped([1]))
        tokenCount += 1
        if let maxTokens, tokenCount >= maxTokens {
            finish()
        } else {
            var lmState = state ?? LMOutput.State()
            lmState[mtpEmitFlagKey] = true
            let nextInput = MLXArray([Int32(token)]).reshaped([1, 1])
            let nextOut = model(LMInput.Text(tokens: nextInput), cache: cache, state: lmState)
            if let nextState = nextOut.state { lmState = nextState }
            lmState[mtpEmitFlagKey] = true
            self.state = lmState
            self.lastOutput = nextOut
        }
        return token
    }

    private mutating func finish() {
        if !finished {
            finished = true
            runtime.recordReadStats(reads: gate.totalReads, openRate: gate.gateOpenRate)
            lastOutput = nil
        }
    }
}

extension MLXInferenceEngine {
    static func makeFWEMRequestContext(
        fwem: FWEMRuntimeOptions?,
        request: GenerationRequest,
        allowStore: Bool
    ) -> FWEMRequestContext? {
        guard let fwem else { return nil }
        let resolvedNamespace = FWEMSessionKey.resolve(
            FWEMSessionIsolationInput(
                persistSessions: fwem.persistSessions,
                allowStore: allowStore,
                isServiceRequest: request.isServiceRequest == true,
                cacheKey: request.cacheKey,
                sessionId: request.sessionId,
                budgetKey: request.budgetKey
            )
        )
        return FWEMRequestContext(
            enabled: true,
            namespace: resolvedNamespace,
            allowStore: resolvedNamespace != nil
        )
    }

    static func launchCustomIterator(
        start: GenerationLauncher,
        input: LMInput,
        options: LaunchOptions,
        context: ModelContext,
        launchParams: GenerateParameters
    ) throws -> GenerationLaunch? {
        if FWEMRequestContext.current?.enabled == true,
           let fwem = FWEMRuntime.attached(to: context.model)
        {
            guard !carriesMoreThanTokens(input), options.batch == nil, !options.mtp, options.ringShards == nil else {
                throw BasaltError.invalidRequestStructure(
                    details: "FWEM cannot run with multimodal/masked inputs, batched decode, MTP, or ring attention"
                )
            }
            let iterator = try FWEMTokenIterator(
                input: input, model: context.model, runtime: fwem, parameters: launchParams, components: options.components)
            return start.uncached(iterator, layers: iterator.cache)
        }
        if let marlin = try launchMarlinLoopedIfNeeded(
            start: start, input: input, options: options, context: context, launchParams: launchParams
        ) {
            return marlin
        }
        guard !carriesMoreThanTokens(input), options.batch == nil, !options.mtp, options.ringShards == nil else {
            return nil
        }
        if let photon = context.model as? PHOTONModel, photon.requiresPHOTONIterator {
            let iterator = try PHOTONDecodeBoostTokenIterator(
                input: input, model: photon, parameters: launchParams,
                components: options.components, forwardProbe: context.probe)
            return start.uncached(iterator, layers: iterator.cache)
        }
        return nil
    }

    func attachFWEMIfConfigured(_ container: ModelContainer) async throws(BasaltError) {
        guard let fwemOptions = configuration.fwem else { return }
        let validated = try fwemOptions.validated()
        let adapterURL = URL(fileURLWithPath: validated.adapterPath)
        do {
            let summary = try await container.performEvaluating(nonSendable: ()) { context, _ -> (Int, Int, Bool) in
                let runtime = try FWEMLoader.loadAndAttach(from: adapterURL, to: context.model, options: validated)
                return (runtime.geometry.neuronCount, runtime.geometry.hiddenSize, runtime.loraApplied)
            }
            logger.info(
                "FWEM attached from \(validated.adapterPath): neurons=\(summary.0), hidden=\(summary.1), lora=\(summary.2), window=\(validated.activeWindow), chunk=\(validated.evictChunkSize), persistSessions=\(validated.persistSessions)"
            )
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .weightsCorrupted(path: validated.adapterPath, reason: "Failed to attach FWEM adapter: \(error)")
        }
    }

    public func fwemTelemetrySnapshot() async -> FWEMTelemetrySnapshot? {
        guard configuration.fwem != nil, let container else { return nil }
        return await container.perform { context in
            FWEMRuntime.attached(to: context.model)?.telemetrySnapshot()
        }
    }
}
