import BasaltCore
import MLX

extension MLXInferenceEngine {
    func benchmarkProbe(for request: GenerationRequest) throws(BasaltError) -> BenchmarkProbe? {
        guard request.origin == BenchmarkScoring.origin, request.isServiceRequest == true,
              request.hasMeasuredInputs, container != nil, !modelModified, request.adapter == activeAdapter,
              request.adapter == nil || adapterNamespace != nil else { return nil }
        let plan = resolvedPlanSettings(for: request)
        let precision = request.kvPrecision ?? plan.kvPrecision
        let parameters = BenchmarkParameters(
            request: request, settings: plan, config: configuration, facts: modelFacts
        )
        return BenchmarkProbe(
            checkpoint: modelFacts.benchmarkCheckpoint, adapter: adapterNamespace,
            cachePolicy: "fresh:" + (precision?.description ?? "default"),
            parameters: try CanonicalManifestDigest.sha256Hex(of: parameters), peakBytes: Memory.activeMemory
        )
    }
}

private extension GenerationRequest {
    var hasMeasuredInputs: Bool {
        cacheKey == nil && sessionId == nil && budgetKey == nil && dkeOverlays == nil &&
        assistantPrefix == nil && answerTokenLimit == nil && ocrMode == nil && logitProbe == nil &&
        imageTokenBudget == nil && imageDetailBudget == nil && templateVerification == nil && messages == nil
    }
}

private struct BenchmarkParameters: Encodable {
    let request: GenerationRequest
    let sampling: Sampling
    let decoding: Decoding
    let cache: Cache

    init(request: GenerationRequest, settings: GenerationPlan.Settings, config: EngineConfiguration, facts: ModelFacts) {
        self.request = request
        sampling = Sampling(request, config, facts)
        decoding = Decoding(config, settings, facts)
        cache = Cache(request, config, settings)
    }

    struct Sampling: Encodable {
        let temperature: Double
        let topP: Double
        let topK: Int?
        let minP: Float?
        let repetition: Float?
        let seed: UInt64?
        let confidence: Bool
        let determinism: DeterminismMode
        let control: ControlTokenPolicy
        let reasoning: String?
        let profile: String

        init(_ request: GenerationRequest, _ config: EngineConfiguration, _ facts: ModelFacts) {
            let defaults = facts.samplingDefaults
            temperature = request.temperature ?? defaults.temperature ?? 0.7
            topP = request.topP ?? defaults.topP ?? 0.9
            topK = request.topK ?? config.topK ?? defaults.topK
            minP = request.minP.map(Float.init) ?? config.minP ?? facts.profile.defaultMinP
            repetition = request.repetitionPenalty.map(Float.init) ?? config.repetitionPenalty ?? defaults.repetitionPenalty.map(Float.init)
            seed = request.seed ?? config.seed
            confidence = request.recordConfidence || config.recordConfidence
            determinism = config.determinismMode
            control = request.controlTokenPolicy ?? config.controlTokenPolicy
            reasoning = request.reasoningEffort ?? config.reasoningEffort
            profile = facts.profile.name
        }
    }

    struct Decoding: Encodable {
        let policy: SpeculativePolicy
        let auto: Bool
        let speculativeLookup: Bool
        let disableLookup: Bool
        let lookupChain: Bool
        let recycling: Bool
        let disableMTP: Bool
        let mtp: Bool
        let mtpBlockSize: Int?
        let dflash: Bool
        let drafter: Bool
        let stateful: Bool
        let slots: Int
        let loop: String?

        init(_ config: EngineConfiguration, _ settings: GenerationPlan.Settings, _ facts: ModelFacts) {
            policy = config.speculativePolicy
            auto = settings.autoSpeculative
            speculativeLookup = settings.speculativeLookup
            disableLookup = settings.disableSpeculativeLookup
            lookupChain = settings.lookupChain
            recycling = config.effectiveSpeculativeRecycling
            disableMTP = settings.disableMTP
            mtp = config.mtp
            mtpBlockSize = config.mtpBlockSize
            dflash = config.dflash
            drafter = facts.hasMTPDrafter
            stateful = facts.mtpDrafterKeepsState
            slots = config.batchSlots
            loop = settings.loopCacheTag
        }
    }

    struct Cache: Encodable {
        let precision: String?
        let quantizedStart: Int
        let sink: Int?
        let window: Int?
        let migration: Int?
        let eviction: Double?
        let fullPrecision: Bool?
        let headMask: KVHeadMask?
        let requestedBackend: AttentionBackend
        let attentionBackend: AttentionBackend
        let quest: Int?
        let moba: Int
        let nsa: Int
        let rope: String?
        let paged: Bool
        let ring: Int?

        init(_ request: GenerationRequest, _ config: EngineConfiguration, _ settings: GenerationPlan.Settings) {
            precision = (request.kvPrecision ?? settings.kvPrecision)?.description
            quantizedStart = config.quantizedKVStart
            sink = settings.kvZones?.sinkTokens
            window = settings.kvZones?.windowTokens
            migration = settings.kvZones?.migrationStep
            eviction = settings.kvZones?.evictedMiddleFraction
            fullPrecision = settings.kvZones?.middleStaysFullPrecision
            headMask = settings.kvHeadMask
            requestedBackend = config.attentionBackend
            attentionBackend = settings.attentionBackend
            quest = settings.questTopK
            moba = settings.mobaTopK
            nsa = settings.nsaWindow
            rope = settings.ropeLabel
            paged = config.pagedKV
            ring = settings.ringShards
        }
    }
}
