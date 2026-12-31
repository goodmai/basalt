import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import MLXHuggingFace
import BasaltCore

extension MLXInferenceEngine {
    private static let aliasRegistration = Task {
        let registry = LLMTypeRegistry.shared
        await ModelFamilyAliases.registerAll()
        for type in Inkling2Model.modelTypes {
            await registry.registerModelType(type) { data in try Inkling2Model(configurationData: data) }
            await VLMTypeRegistry.shared.registerModelType(type) { data in try Inkling2Model(configurationData: data) }
        }
        await registry.registerModelType(FlintModel.modelType) { data in
            FlintModel(try JSONDecoder.json5().decode(FlintConfiguration.self, from: data).validated())
        }
        await VLMTypeRegistry.shared.registerModelType(FlintModel.modelType) { data in
            FlintModel(try JSONDecoder.json5().decode(FlintConfiguration.self, from: data).validated())
        }
        for type in [RicursiveModel.modelType, RicursiveModel.aliasModelType] {
            await registry.registerModelType(type) { data in
                RicursiveModel(try JSONDecoder.json5().decode(RicursiveConfiguration.self, from: data).validated())
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                RicursiveModel(try JSONDecoder.json5().decode(RicursiveConfiguration.self, from: data).validated())
            }
        }
        for type in [NemotronLightningModel.modelType, NemotronLightningModel.aliasModelType] {
            await registry.registerModelType(type) { data in
                try NemotronLightningModel(configurationData: data)
            }
            await VLMTypeRegistry.shared.registerModelType(type) { data in
                try NemotronLightningModel(configurationData: data)
            }
        }
        await registry.registerModelType(LLaDAModel.modelType) { data in try LLaDAModel(configurationData: data) }
        await registry.registerModelType(OuroModel.modelType) { data in try OuroModel(configurationData: data) }
        await registry.registerModelType(HuginnModel.modelType) { data in try HuginnModel(configurationData: data) }
        await registry.registerModelType(PLTModel.modelType) { data in try PLTModel(configurationData: data) }
        await registry.registerModelType(RWKV7Model.modelType) { data in try RWKV7Model(configurationData: data) }
        await registry.registerModelType(XLSTMModel.modelType) { data in try XLSTMModel(configurationData: data) }
        await registry.registerModelType(RetNetModel.modelType) { data in try RetNetModel(configurationData: data) }
        await registry.registerModelType(PrismHadamard.modelType) { data in
            try PrismHadamard.model(configuration: data)
        }
        await registry.registerModelType(NemotronTranscribeModel.modelType) { data in
            NemotronTranscribeModel(
                try JSONDecoder.json5().decode(NemotronTranscribeConfiguration.self, from: data)
            )
        }
        await registry.registerModelType(WhisperModel.modelType) { data in try WhisperModel(configurationData: data) }
        await registry.registerModelType(CohereAsrV2Model.modelType) { data in try CohereAsrV2Model(configurationData: data) }
        await VLMTypeRegistry.shared.registerModelType(PaddleOCRVL.modelType) { data in
            PaddleOCRVL(try JSONDecoder.json5().decode(PaddleOCRVLConfiguration.self, from: data))
        }
        await VLMProcessorTypeRegistry.shared.registerProcessorType(PaddleOCRVLProcessor.processorType) { data, tokenizer in
            PaddleOCRVLProcessor(try JSONDecoder.json5().decode(PaddleOCRVLProcessorConfiguration.self, from: data), tokenizer: tokenizer)
        }
        await VLMTypeRegistry.shared.registerModelType(DeepSeekOCR.modelType) { data in
            DeepSeekOCR(try JSONDecoder.json5().decode(DeepSeekOCRConfiguration.self, from: data).validated())
        }
        await VLMProcessorTypeRegistry.shared.registerProcessorType(DeepSeekOCRProcessor.processorType) { data, tokenizer in
            DeepSeekOCRProcessor(try JSONDecoder.json5().decode(DeepSeekOCRProcessorConfiguration.self, from: data), tokenizer: tokenizer)
        }
        await VLMTypeRegistry.shared.registerModelType(DeepSeekOCR2.modelType) { data in
            DeepSeekOCR2(try JSONDecoder.json5().decode(DeepSeekOCR2Configuration.self, from: data).validated())
        }
        await VLMProcessorTypeRegistry.shared.registerProcessorType(DeepSeekOCRProcessor.ocr2ProcessorType) { data, tokenizer in
            DeepSeekOCRProcessor(try JSONDecoder.json5().decode(DeepSeekOCRProcessorConfiguration.self, from: data), tokenizer: tokenizer, geometry: .v2)
        }
        VLMProcessorLoadingRegistry.shared.register(ModelTypeProcessorResolver(processorTypes: [DeepSeekOCR2.modelType: DeepSeekOCRProcessor.ocr2ProcessorType]))
        await registerMuseGlimmerAliases()
        await registerBailingHybridAliases()
        await registerHyperConnectionAliases()
        await registerMamba3Aliases()
        await registerGatedDeltaNet2Aliases()
        await registerAliceAIAliases()
        await registerRaonAliases()
        await registerQwen4Aliases()
        await registerMoshiAliases()
        await registerMiniCPM5Aliases()
        await registerFLUNGAliases()
        await registerPHOTONAliases()
        await registerRecentModelAliases()
    }

    private static func registerRecentModelAliases() async {
        await GraniteDoclingModel.registerAliases()
        await DeepseekVLV2Model.registerAliases()
        await GigaChat4Model.registerAliases()
        await GigaChat35OmniModel.registerAliases()
        await DeepseekV4Model.registerAliases()
        await HYV4FlashModel.registerAliases()
        await Llama4Model.registerAliases(); await KimiK2Model.registerAliases(); await FrontierSparseMoEModel.registerAliases()
        await ErgoModel.registerAliases()
        await MirageModel.registerAliases()
        await ThetaModel.registerAliases()
        await SAM3VideoModel.registerAliases()
        await SAM3DBodyDINOv3Model.registerAliases()
        await UniversalBrainBaseModel.registerAliases()
        await AldersonModel.registerAliases()
        await LTX25AVDiTModel.registerAliases()
        await Ideogram46Model.registerAliases()
        await Flux3KleinModel.registerAliases()
        await KandinskyImageSR2Model.registerAliases()
        await MagentaRealtime3Model.registerAliases()
        await registerFrontier2027Aliases()
    }

    private static func registerPHOTONAliases() async {
        for modelType in PHOTONModel.supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(modelType) { try PHOTONModel(configurationData: $0) }
        }
    }

    private static func registerRaonAliases() async {
        await LLMTypeRegistry.shared.registerModelType(Raon1NanoModel.modelType) { try Raon1NanoModel(configurationData: $0) }
        await VLMTypeRegistry.shared.registerModelType(Raon1NanoModel.modelType) { try Raon1NanoModel(configurationData: $0) }
        await LLMTypeRegistry.shared.registerModelType(Raon1MiniModel.modelType) { try Raon1MiniModel(configurationData: $0) }
        await VLMTypeRegistry.shared.registerModelType(Raon1MiniModel.modelType) { try Raon1MiniModel(configurationData: $0) }
    }

    public static func registerAliases() async {
        await aliasRegistration.value
    }

    public static func loadableModelTypes(among candidates: [String]) async -> [String] {
        await registerAliases()
        var loadable: [String] = []
        for type in candidates {
            if await LLMTypeRegistry.shared.contains(type) {
                loadable.append(type)
            } else if await VLMTypeRegistry.shared.contains(type) {
                loadable.append(type)
            }
        }
        return loadable
    }
}

extension MLXInferenceEngine {
    public var isLoaded: Bool { container != nil }

    private func refuseUnloadable(_ directory: URL, modelType: String?, modelPath: String) throws(BasaltError) {
        let config = ModelCache.config(at: directory)
        try ModelCapabilities.refuseStandaloneDFlash2Draft(config, path: modelPath)
        try ModelCapabilities.refuseUnverifiedKVBits(configuration.kvPrecision, modelType: modelType, path: modelPath)
        try ModelCapabilities.refuseDiffusionWithoutFlag(dllm: configuration.dllm, modelType: modelType, path: modelPath)
        try ModelCapabilities.refuseIncompleteCheckpoint(at: directory, modelType: modelType, path: modelPath)
        if try CaleNativeLoader.rawCoreType(at: directory) != nil { try CaleNativeLoader.checkDonorFiles(in: directory) }
        try ModelCapabilities.refuseUnsupportedPEFTKVCoDesign(
            configuration.peftKVCoDesign, config: config, modelType: modelType, path: modelPath)
        try LastKVRetentionCacheFactory.validateModelType(modelType, options: configuration.lastKVRetention)
    }

    private func gaugeRoPEPlan(_ directory: URL, modelPath: String) throws(BasaltError) -> (layout: GaugeRoPELayout?, codecs: [Int: GaugeRoPECodec]) {
        guard let layout = try ModelCapabilities.gaugeRoPELayout(
            configuration.kvPrecision, config: ModelCache.config(at: directory), ropeYarn: configuration.ropeYarn, path: modelPath) else { return (nil, [:]) }
        let stored = try GaugeRoPECodecStore.load(
            from: directory, layout: layout, fingerprint: GaugeRoPECodecStore.fingerprint(modelDirectory: directory))
        logger.info(stored.map { "GaugeRoPE: the codec stored in \(GaugeRoPECodecStore.fileName) covers \($0.count) full-attention layers, so requests compress from the first token" }
            ?? "GaugeRoPE: no \(GaugeRoPECodecStore.fileName) beside the weights, so each request calibrates its codec on its first \(layout.calibrationTokens) tokens; basalt models convert --to gaugerope stores one")
        return (layout, stored ?? [:])
    }

    private static func loadTucker3DCodecs(at directory: URL) throws(BasaltError) -> [Int: Tucker3DLayerCodec] {
        guard let manifest = try Tucker3DNativeLoader.manifest(in: directory) else { return [:] }
        return try Tucker3DCodecStore.load(from: directory, manifest: manifest) ?? [:]
    }

    static func imageToken(in config: [String: Any]?) -> Int? {
        (config?["image_token_id"] ?? config?["image_token_index"]) as? Int
    }

    public func load(modelPath: String) async throws(BasaltError) {
        logger.trace("Loading model from path: \(modelPath)")
        let previous = modelEpoch
        await Self.registerAliases()
        guard previous == modelEpoch else { return }
        let (directory, modelType, gaugeRoPE) = try resolveLoadTarget(modelPath)
        if warmingContainer != nil {
            guard let retired = await unloadCurrentModel(), retired == modelEpoch else { return }
        }
        do { try faults.check(.unload) } catch { throw await Self.loadFailure(error, modelPath: modelPath) }
        record(.loadStarted(path: modelPath))
        let epoch = modelEpoch
        do {
            try faults.check(.load)
            guard let staged = try await loadModelAndDrafterWithResidencyGuard(
                directory: directory, modelType: modelType, modelPath: modelPath, epoch: epoch
            ), epoch == modelEpoch else { return }
            let (source, assistantPlan, loaded) = (staged.source, staged.assistantPlan, staged.loaded)
            let (modelConfig, computedActiveBytes) = (ModelCache.config(at: directory), staged.computedActiveBytes)
            let (specialClosers, capabilities, drafts) = (staged.specialClosers, staged.capabilities, staged.drafts)
            let (keepsState, transcribes, streaming, preservesBoundary) = await loaded.perform {
                (drafts && $0.mtpDrafter is any StatefulMTPDrafterModel, $0.model is any SpeechRecognitionModel,
                 Self.expertStreamingSnapshot($0.model), HybridRecurrentCacheEligibility.preservesTemplateBoundary($0.model))
            }
            let steering = await Self.reasoningEffortSteering(in: loaded)
            let tucker3dCodecs = try Self.loadTucker3DCodecs(at: source)
            let resolvedProfile = ModelProfileRegistry.profile(forModelAt: modelPath)
            let facts = ModelFacts(
                profile: resolvedProfile, samplingDefaults: SamplingDefaults(generationConfig: ModelCache.generationConfig(at: directory)),
                controlTokens: ControlTokenGuard(modelDirectory: directory, profileName: resolvedProfile.name, modelType: modelType, modelID: modelPath),
                specialThinkingClosers: specialClosers, preservesTemplateBoundary: preservesBoundary,
                fingerprint: promptCacheDisk == nil ? nil : PromptCacheDiskStore.fingerprint(modelDirectory: source),
                benchmarkCheckpoint: BenchmarkCheckpoint(snapshot: source.resolvingSymlinksInPath()),
                description: modelPath, hasMTPDrafter: drafts, mtpDrafterKeepsState: keepsState,
                expertReserve: streaming.reserve, moESlabShieldBytes: streaming.shield, expertPrefetch: streaming.prefetch,
                capabilities: capabilities ?? .conservative, imageToken: Self.imageToken(in: modelConfig),
                transcribesAudio: transcribes, prefillScratch: prefillScratch(at: directory),
                fusedPrefillD512Plan: FusedPrefillD512Plan.detect(config: modelConfig, nax: PrefillAttentionScratch.deviceHasNAX),
                ropeStatus: staged.ropeStatus, gaugeRoPE: gaugeRoPE.layout, gaugeRoPECodecs: gaugeRoPE.codecs,
                tucker3dCodecs: tucker3dCodecs, coDesignHints: CoDesignModelHints(configJSON: modelConfig), reasoningEffortSteering: steering)
            guard attach(loaded, facts: facts, epoch: epoch, warming: true) else { return }
            recurrentBaselineNorms.removeAll()
            loadedWeightBytes = (computedActiveBytes, Self.loadedDrafterBytes(drafts: drafts, assistantPlan))
            if capabilities == nil { logger.warn(ModelCapabilities.unverifiedWarning(modelType: modelType)) }
            await warmUp(loaded, directory: directory, source: source, epoch: epoch)
            guard epoch == modelEpoch else { return }
            Memory.clearCache()
            try await connectDistributedRingIfNeeded(loaded, directory: source, epoch: epoch)
            guard epoch == modelEpoch else { return }
            await startResidencyKeepAliveIfNeeded()
            guard epoch == modelEpoch else { return }
            record(.warmed(epoch))
            logLoadedSummary(directory: directory)
        } catch {
            let failure = await Self.loadFailure(error, modelPath: modelPath)
            if epoch == modelEpoch { await releaseRetiredResources(state.attached?.facts.expertPrefetch) }
            record(.loadFailed(epoch, failure))
            throw failure
        }
    }
}

extension MLXInferenceEngine {
    func prepareLoadedModel(_ loaded: ModelContainer, config: [String: Any]?, modelPath: String, directory: URL? = nil) async throws -> UInt64 {
        let epoch = modelEpoch
        let cfg = configuration
        let installExpertTap = cfg.expertRoutingTelemetry && telemetry != nil
        let expertsPerToken = config.flatMap(ActiveWeightEstimator.resolveExpertsPerToken)
        let (activeBytes, turnToken) = try await loaded.perform {
            try Self.validateLoadedModel($0.model, modelPath: modelPath)
            try LastKVRetentionCacheFactory.configureLoadedModel($0.model, options: cfg.lastKVRetention)
            try PrismHadamard.prepareLoaded($0.model)
            MACaQSwitchLinear.runInScaleDType($0.model)
            if let photon = $0.model as? PHOTONModel, cfg.photonDecodeBoost.isActive {
                try photon.installDecodeBoost(cfg.photonDecodeBoost, tokenizer: $0.tokenizer, modelDirectory: directory)
            }
            if let qwen4Exp = $0.model as? Qwen4ExpModel {
                qwen4Exp.kvaConfig = cfg.kvaConfig
            } else if let qwen4VL = $0.model as? Qwen4MoeVLModel {
                qwen4VL.kvaConfig = cfg.kvaConfig
            }
            if let inkling2 = $0.model as? Inkling2Model {
                inkling2.kvMode = cfg.inklingKVMode
                inkling2.model.languageModel.tailSkipConfig = cfg.inklingTailSkip
            }
            SmallMQuantizedLinear.installIfEnabled(in: $0.model, enabled: cfg.smallMKernel)
            ThreeBitQMV.installIfEnabled(in: $0.model, enabled: cfg.q3Kernel)
            LearnedLevelsMetal.installIfEnabled(in: $0.model, enabled: cfg.learnedLevelsKernel)
            VectorCodebookMetal.installIfEnabled(in: $0.model, enabled: cfg.vectorCodebookKernel)
            let activeBytes = ActiveWeightEstimator.activeBytes(model: $0.model, expertsPerToken: expertsPerToken)
            if installExpertTap {
                ResidentExpertRoutingTap.installIfNeeded(in: $0.model)
            }
            return (activeBytes, Self.resolveTurnToken(in: $0.tokenizer))
        }
        guard epoch == modelEpoch else { return activeBytes }
        resolvedMessageTurnToken = turnToken
        try await attachFWEMIfConfigured(loaded)
        return activeBytes
    }

    func warmUp(_ loaded: ModelContainer, directory: URL, source: URL? = nil, epoch: ModelEpoch) async {
        let effectiveSource = source ?? directory
        await loadVisionTower(loaded, epoch: epoch)
        guard epoch == modelEpoch else { return }
        learnPolarGeometry(ModelCache.config(at: effectiveSource), epoch: epoch)
        await probeKVZones(epoch: epoch)
        guard epoch == modelEpoch else { return }
        if wiredTicket == nil { await wireWorkingSet(epoch: epoch) }
        guard epoch == modelEpoch else { return }
        await probeKVHeads(directory: effectiveSource, epoch: epoch)
        guard epoch == modelEpoch else { return }
        await probeAttentionCaches(directory: effectiveSource, epoch: epoch)
        guard epoch == modelEpoch else { return }
        await startExpertPlacement(loaded, directory: directory, epoch: epoch)
    }

    func attach(
        _ container: ModelContainer, profile: any ModelProfile = GenericProfile(),
        samplingDefaults: SamplingDefaults = SamplingDefaults(), controlTokens: ControlTokenGuard = .none,
        fingerprint: String? = nil, modelDescription: String = ""
    ) async {
        record(.loadStarted(path: modelDescription))
        let epoch = modelEpoch
        let steering = await Self.reasoningEffortSteering(in: container)
        let (supportsBatch, specialClosers, streaming, preservesBoundary, tailFamily) = await container.perform {
            (BatchedTokenIterator.supportsBatchedDecode($0.model), Self.specialThinkingClosers($0.tokenizer),
             Self.expertStreamingSnapshot($0.model), HybridRecurrentCacheEligibility.preservesTemplateBoundary($0.model), ($0.model as? any PrefillTailObservable)?.tailModelFamily)
        }
        attach(container, facts: ModelFacts(
            profile: profile, samplingDefaults: samplingDefaults, controlTokens: controlTokens,
            specialThinkingClosers: specialClosers, preservesTemplateBoundary: preservesBoundary,
            fingerprint: fingerprint, description: modelDescription, tailFamily: tailFamily,
            expertReserve: streaming.reserve, moESlabShieldBytes: streaming.shield, expertPrefetch: streaming.prefetch,
            capabilities: .unrestricted.resolving(supportsBatchedDecode: supportsBatch),
            reasoningEffortSteering: steering), epoch: epoch)
    }
}

extension MLXInferenceEngine {
    static let mtpPromptLimit = 8192
    static let mtpPrefixLimit = 4

    @discardableResult
    func useMTPDrafter(in container: ModelContainer, _ make: @Sendable (ModelContext) -> (any MTPDrafterModel)?) async -> Bool {
        let epoch = modelEpoch
        await container.update { $0.mtpDrafter = make($0) }
        let (drafts, keepsState) = await container.perform { ($0.mtpDrafter != nil, $0.mtpDrafter is any StatefulMTPDrafterModel) }
        record(.learned(epoch) { ($0.hasMTPDrafter, $0.mtpDrafterKeepsState) = (drafts, keepsState) })
        return drafts
    }

    static let ropeStagingRoot = FileManager.default.homeDirectoryForCurrentUser.appending(path: ".basalt/rope-yarn")

    public var ropeStatus: ModelRoPEStatus { modelFacts.ropeStatus }

    func ropeSource(_ directory: URL, modelType: String?, modelPath: String) -> URL {
        ropeSourceWithStatus(directory, modelType: modelType, modelPath: modelPath).url
    }

    func ropeSourceWithStatus(_ directory: URL, modelType: String?, modelPath: String) -> (url: URL, status: ModelRoPEStatus) {
        guard let factor = configuration.ropeYarn else {
            return (directory, RopeYarnStage.configuredStatus(at: directory))
        }
        do throws(RopeYarnStage.Refusal) {
            let staged = try RopeYarnStage.stage(directory: directory, modelType: modelType, factor: factor, root: Self.ropeStagingRoot)
            logger.info("--rope-yarn \(factor): YaRN over \(staged.nativeContext) native tokens, effective context \(staged.effectiveContext) (config staged at \(staged.directory.path))")
            let status = ModelRoPEStatus(factor: factor, nativeContext: staged.nativeContext, effectiveContext: staged.effectiveContext)
            return (staged.directory, status)
        } catch {
            let warning = "--rope-yarn \(factor) does not apply to \(modelPath): \(error.reason); the model loads with its stock RoPE"
            logger.warn(warning)
            let base = RopeYarnStage.configuredStatus(at: directory)
            return (directory, ModelRoPEStatus(factor: base.factor, nativeContext: base.nativeContext, effectiveContext: base.effectiveContext, loadWarnings: [warning]))
        }
    }
}

extension MLXInferenceEngine {
    public var supportsKVZones: Bool { modelAttendsThroughZones }

    func learnPolarGeometry(_ config: [String: Any]?, epoch: ModelEpoch) {
        let rotated = config.flatMap(PolarGeometry.rotatedDims(config:))
        if let rotated {
            record(.learned(epoch) { $0.polarRotated = rotated })
        }
        guard configuration.kvPrecision?.isPolar == true else { return }
        guard let rotated else {
            return logger.warn("--kv-bits polar4: this model's RoPE layout is not known to pair dimensions i and i + d/2 (Qwen3, Qwen3.5 and LFM2 do); its zoned middle keeps affine 4-bit keys")
        }
        logger.info("--kv-bits polar4 (experimental): zoned middle keys stored as one byte per RoPE pair (5-bit phase, 3-bit modulus) over \(rotated) rotated dims, the rest affine 4-bit")
    }

    func probeKVZones(epoch: ModelEpoch? = nil) async {
        let expected = epoch ?? modelEpoch
        guard expected == modelEpoch, let zones = configuration.kvZones, let container = warmingContainer else { return }
        guard modelFacts.capabilities.allows(.kvZones) else {
            logger.warn("--kv-zones is not verified on this model family (e.g. absorbed MLA latent caches), so the KV cache stays stock")
            return
        }
        let precision = configuration.kvPrecision ?? .q8
        let (probed, uniformKeyNorms) = (try? await container.perform { context in
            let raw = try context.model.newCache(parameters: nil)
            return (
                try ZonedKVCache.probe(context.model, precision: precision),
                LeJEPABackbone.hasUniformKeyNorms(context.model, caches: raw))
        }) ?? ((attendsThroughCache: false, rotatesValues: false, readsThroughUpdate: false), false)
        guard expected == modelEpoch else { return }
        let attends = probed.attendsThroughCache
        let uniformKeys = zones.evictedMiddleFraction > 0 && uniformKeyNorms
        let evictable = zones.evictedMiddleFraction > 0 && !uniformKeys && (attends || probed.readsThroughUpdate)
        let chunks = evictable ? await prefillsWithinWindow(zones: zones, precision: precision, container: container) : false
        guard expected == modelEpoch else { return }
        let rotationUnavailable = attends && precision.rotatesValues && !probed.rotatesValues
        let throughUpdate = !attends && chunks
        record(.learned(expected) {
            ($0.attendsThroughZones, $0.prefillsInChunks, $0.valueRotationUnavailable, $0.evictsThroughUpdate) =
                (attends, attends && chunks, rotationUnavailable, throughUpdate)
        })
        logKVZonesProbe(
            zones: zones, precision: precision, attends: attends, throughUpdate: throughUpdate,
            rotationUnavailable: rotationUnavailable, uniformKeys: uniformKeys)
    }

    private func logKVZonesProbe(
        zones: KVZones, precision: KVPrecision, attends: Bool, throughUpdate: Bool,
        rotationUnavailable: Bool, uniformKeys: Bool
    ) {
        if uniformKeys {
            logger.warn("--kv-evict does not apply to this model: its full-attention key norm scales are uniform (e.g. Gemma 4 k_norm), so key L2 norms cannot rank tokens; the KV cache keeps every token and is sized that way.")
        }
        if throughUpdate {
            logger.info("--kv-evict on this model: its attention reads the whole cache through update() or shares KV across layers, so its full-attention layers keep \(zones.sinkTokens) sink tokens, the last \(zones.windowTokens) and \(Int(((1 - zones.evictedMiddleFraction) * 100).rounded()))% of the tokens between them in fp16; --kv-zones and --kv-bits do not apply to its cache")
        } else if !attends {
            logger.warn("--kv-zones does not apply to this model: its attention reads the whole cache through update(), or its head dimension has no quantization group. Its quantized requests use uniform --kv-bits, k8v4 as 8-bit\(zones.evictedMiddleFraction > 0 ? ", and --kv-evict keeps every token" : "").")
        } else if rotationUnavailable {
            logger.warn("--kv-bits \(precision) cannot rotate this model's value heads: the Hadamard transform is its own inverse only for head dimensions 2^k and 12·2^k. It runs as k8v4.")
        }
    }

    private func prefillsWithinWindow(zones: KVZones, precision: KVPrecision, container: ModelContainer) async -> Bool {
        do {
            let chunks = try await container.perform {
                try ZonedKVCache.prefillsWithinWindow($0.model, zones: zones, precision: precision, prefill: GenerateParameters().prefill)
            }
            if !chunks {
                logger.warn("--kv-evict does not apply to this model: it prefills a prompt longer than the recent window in one pass, so its zoned cache keeps every token and is sized that way.")
            }
            return chunks
        } catch {
            logger.warn("--kv-evict is off for this model: its prefill probe failed (\(error)), so its zoned cache keeps every token and is sized that way.")
            return false
        }
    }

    func probeKVHeads(directory: URL, epoch: ModelEpoch? = nil) async {
        let expected = epoch ?? modelEpoch
        guard expected == modelEpoch, let ratio = configuration.kvHeadSplit, let container = warmingContainer else { return }
        guard modelFacts.capabilities.allows(.kvHeadSplit) else {
            logger.warn("--kv-head-split is not verified on this model family, so the KV cache stays dense")
            return
        }
        guard (try? await container.perform({ try ZonedKVCache.modelAttendsThroughCache($0.model) })) == true else {
            if expected == modelEpoch {
                logger.warn("--kv-head-split does not apply to this model: its attention does not go through the cache")
            }
            return
        }
        guard expected == modelEpoch else { return }
        do {
            let (started, logger) = (ContinuousClock.now, logger)
            let selection = try await KVHeadClassifier.loadOrSelect(directory: directory, container: container, ratio: ratio) { trials in
                logger.info("KV head split: choosing \(ratio) of the KV heads by output fidelity takes about \(trials) forward passes over a short calibration tail, once per model; the result is cached in ~/.basalt/head-scores")
            }
            guard expected == modelEpoch else { return }
            let measured = "answers kept \(selection.answersKept), mean KL \(selection.meanKL) nats per token against the dense cache (limit \(KVHeadSelection.maxMeanKL)), chosen or read in \(ContinuousClock.now - started)"
            guard selection.keepsFidelity else {
                logger.warn("--kv-head-split \(ratio) does not apply to this model: the \(selection.keptHeads) KV heads that best keep its output still lose the calibration passkeys (\(measured)); the KV cache stays dense")
                return
            }
            record(.learned(expected) { $0.kvHeadMask = selection.mask })
            logger.info("KV head split: \(selection.keptHeads) KV heads chosen by output fidelity keep the whole context, the rest keep \(HeadSplitKVCache.sinkTokens) sink and \(HeadSplitKVCache.windowTokens) recent tokens (\(measured))")
        } catch {
            logger.warn("--kv-head-split does not apply: \(error); the KV cache stays dense")
        }
    }

    func routesExperts(_ container: ModelContainer, epoch: ModelEpoch) async -> Bool {
        if epoch == modelEpoch, let known = modelFacts.routesExperts { return known }
        let routes = await container.perform { PromptLookupTokenIterator.routesExperts($0.model) }
        record(.learned(epoch) { $0.routesExperts = routes })
        return routes
    }

    func supportsMultiTokenForward(_ container: ModelContainer, epoch: ModelEpoch) async -> Bool {
        if epoch == modelEpoch, let known = modelFacts.supportsMultiTokenForward { return known }
        let supports = await container.perform { context in
            let cache = try? context.model.newCache(parameters: nil)
            return cache.map { PromptLookupTokenIterator.supports($0, routesExperts: PromptLookupTokenIterator.routesExperts(context.model)) } ?? false
        }
        record(.learned(epoch) { $0.supportsMultiTokenForward = supports })
        return supports
    }

    func cacheLayout(_ container: ModelContainer, epoch: ModelEpoch) async -> [String]? {
        if epoch == modelEpoch, let known = modelFacts.cacheLayout { return known }
        let layout = try? await container.perform { try $0.model.newCache(parameters: nil).map(PromptCacheDiskStore.layoutName) }
        guard epoch == modelEpoch else { return nil }
        record(.learned(epoch) { $0.cacheLayout = layout })
        return layout
    }
}

extension MLXInferenceEngine {
    public static func renewsResidency() {
        applyEnvironmentDefaults(residencyRefreshEnvironment)
    }

    func wireWorkingSet(epoch: ModelEpoch? = nil) async {
        let expected = epoch ?? modelEpoch
        guard expected == modelEpoch else { return }
        await releaseWiredMemory()
        guard configuration.wiresWorkingSet, expected == modelEpoch else { return }
        let ticket = WiredMemoryTicket(size: Int(PromptCacheBudget.gpuWorkingSet().rawValue), policy: WiredMaxPolicy(), kind: .active)
        let applied = await ticket.start()
        guard expected == modelEpoch else {
            await withTaskCancellationShield { _ = await ticket.end() }
            return
        }
        let previous = wiredTicket
        wiredTicket = ticket
        if let previous { await withTaskCancellationShield { _ = await previous.end() } }
        logger.info("Wired memory limit: \(applied >> 20) MB, Metal's recommended working set, while the model is loaded (--no-wired-limit leaves the system default)")
    }

    func releaseWiredMemory() async {
        guard let ticket = wiredTicket else { return }
        wiredTicket = nil
        await withTaskCancellationShield { _ = await ticket.end() }
    }

    var wiredLimitBytes: Int? { wiredTicket?.size }

    static func resolveCheckpointLayout(at directory: URL) -> (hasConfig: Bool, modelType: String?) {
        let rawConfig = ModelCache.config(at: directory)
        if let rawConfig {
            let inferred = detectFrontier2027ModelType(at: directory, configJSON: rawConfig)
                ?? (rawConfig["model_type"] as? String)
                ?? (UniversalBrainBaseConfiguration.describes(rawConfig) ? UniversalBrainBaseConfiguration.modelType : nil)
            return (true, inferred)
        }
        if SAM3Loader.isSAM3DBodyYAMLDirectory(directory) { return (true, SAM3DBodyDINOv3Model.dinov3ModelType) }
        if MagentaRealtime3Configuration.isUpstreamCheckpointDirectory(directory) { return (true, MagentaRealtime3Model.modelType) }
        if KandinskyImageSR2Loader.isKandinskySR2Directory(directory) { return (true, KandinskyImageSR2Configuration.modelType) }
        if Flux3KleinLoader.isRealFlux3Directory(directory) { return (true, Flux3KleinConfiguration.modelType) }
        if Ideogram46Loader.isIdeogram46Directory(directory) { return (true, Ideogram46Configuration.modelType) }
        if AldersonLoader.isAldersonDirectory(directory) { return (true, AldersonConfiguration.modelType) }
        if let type = try? CaleNativeLoader.rawCoreType(at: directory) { return (true, type) }
        return (false, nil)
    }

    private func resolveLoadTarget(
        _ modelPath: String
    ) throws(BasaltError) -> (directory: URL, modelType: String?, gaugeRoPE: (layout: GaugeRoPELayout?, codecs: [Int: GaugeRoPECodec])) {
        guard modelPath.hasPrefix("/") || modelPath.hasPrefix(".") else {
            throw .modelNotFound(
                identifier: "'\(modelPath)' not found in local cache. Run: basalt models download \(modelPath)"
            )
        }
        let directory = URL(fileURLWithPath: modelPath)
        let layout = Self.resolveCheckpointLayout(at: directory)
        guard layout.hasConfig else {
            logger.error("Refusing to load \(modelPath): no readable config.json; the current model stays loaded")
            throw .modelNotFound(identifier: modelPath)
        }
        let modelType = layout.modelType
        try verifyStartupLockfileIfPresent(at: directory)
        try refuseUnloadable(directory, modelType: modelType, modelPath: modelPath)
        return (directory, modelType, try gaugeRoPEPlan(directory, modelPath: modelPath))
    }

    private func verifyStartupLockfileIfPresent(at directory: URL) throws(BasaltError) {
        let candidate = directory.appending(component: BasaltLockfile.defaultFileName)
        var st = stat()
        guard Darwin.lstat(candidate.path, &st) == 0 || errno != ENOENT else { return }
        let activeKernels = LockfileVerifier.activeKernels(from: configuration)
        let kvTier = LockfileVerifier.tieredKVTier(from: configuration)
        let perLayerBits: [String: Double]
        let manifestSHA: String
        do {
            perLayerBits = try LockfileVerifier.inferPerLayerMinBitwidth(in: directory)
            manifestSHA = try LockfileVerifier.computeManifestSHA256(
                directory: directory,
                modelID: LockfileVerifier.inferModelID(directory: directory),
                requiredKernels: activeKernels,
                perLayerMinBitwidth: perLayerBits,
                maxTieredKVTier: kvTier
            )
        } catch {
            throw error.asBasaltError
        }
        let observed = ObservedStartupPlan(
            manifestSHA256: manifestSHA, availableUMABytes: SystemProfiler.availableSystemMemory(),
            activeKernels: activeKernels, perLayerBitwidth: perLayerBits, tieredKVTier: kvTier
        )
        _ = try LockfileVerifier.resolveLockfileHook(modelDirectory: directory, lockfilePath: nil, observed: observed)
    }

    private static func reasoningEffortSteering(in container: ModelContainer) async -> Raon1SteeringConfiguration? {
        await container.perform {
            guard let mini = $0.model as? Raon1MiniModel, mini.reasoningEffortEnabled else { return nil }
            return mini.configuration.reasoningEffortSteering
        }
    }

    private func logLoadedSummary(directory: URL) {
        logger.info("Sampling defaults from generation_config.json: \(samplingDefaults)")
        for line in ModelCache.config(at: directory).map(architectureLines(config:)) ?? [] { logger.info(line) }
        logger.info("Model loaded and initialized successfully.")
    }
}
