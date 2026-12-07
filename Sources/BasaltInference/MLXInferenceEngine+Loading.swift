import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import MLXHuggingFace
import Tokenizers
import Hub
import BasaltCore

struct TokenizerBridge: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer
    init(_ upstream: any Tokenizers.Tokenizer) { self.upstream = upstream }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { upstream.encode(text: text, addSpecialTokens: addSpecialTokens) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens) }
    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }
    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        } catch {
            throw error
        }
    }
}

struct DefaultTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        if let rwkv = try RWKVWorldTokenizer.load(from: directory) { return rwkv }
        let bridged = TokenizerBridge(try await MLXInferenceEngine.upstreamTokenizer(at: directory))
        return MetaspaceBoundaryTokenizer.wrapping(BOSInsertingTokenizer.wrapping(bridged, directory: directory), directory: directory)
    }
}

extension MLXInferenceEngine {
    private static let aliasRegistration = Task {
        let registry = LLMTypeRegistry.shared
        for type in ["qwen3_8", "qwen3.8", "qwen3_6", "qwen3.6"] {
            await registry.registerModelType(type) { data in
                MLXLLM.Qwen35Model(try JSONDecoder.json5().decode(MLXLLM.Qwen35Configuration.self, from: data))
            }
        }
        for type in ["qwen3_8_moe", "qwen3.8_moe", "qwen3_6_moe"] {
            await registry.registerModelType(type) { data in
                MLXLLM.Qwen35MoEModel(try JSONDecoder.json5().decode(MLXLLM.Qwen35Configuration.self, from: data))
            }
        }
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
        try ModelCapabilities.refuseUnverifiedKVBits(configuration.kvPrecision, modelType: modelType, path: modelPath)
        try ModelCapabilities.refuseDiffusionWithoutFlag(dllm: configuration.dllm, modelType: modelType, path: modelPath)
        try ModelCapabilities.refuseIncompleteCheckpoint(at: directory, modelType: modelType, path: modelPath)
        try ModelCapabilities.refuseUnsupportedPEFTKVCoDesign(
            configuration.peftKVCoDesign, config: ModelCache.config(at: directory), modelType: modelType, path: modelPath)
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

    static func imageToken(in config: [String: Any]?) -> Int? {
        (config?["image_token_id"] ?? config?["image_token_index"]) as? Int
    }

    public func load(modelPath: String) async throws(BasaltError) {
        logger.trace("Loading model from path: \(modelPath)")
        await Self.registerAliases()
        let (directory, modelType, gaugeRoPE) = try resolveLoadTarget(modelPath)
        if container != nil { await unloadCurrentModel() }
        do { try faults.check(.unload) } catch { throw await Self.loadFailure(error, modelPath: modelPath) }
        record(.loadStarted(path: modelPath))
        let epoch = modelEpoch
        do {
            try faults.check(.load)
            if let gpuCacheLimit = configuration.gpuCacheLimit {
                Memory.cacheLimit = gpuCacheLimit
                appliedCacheLimit = gpuCacheLimit
            }
            let rope = ropeSourceWithStatus(directory, modelType: modelType, modelPath: modelPath)
            let (source, assistantPlan) = (rope.url, mtpAssistantPlan(target: directory, source: rope.url, modelPath: modelPath))
            let loaded = try await loadContainer(from: source, reserving: assistantPlan.reserveBytes)
            let modelConfig = ModelCache.config(at: directory)
            let computedActiveBytes = try await prepareLoadedModel(loaded, config: modelConfig, modelPath: modelPath)
            try await probe(loaded, directory: source, modelPath: modelPath)
            let capabilities = ModelCapabilities.of(modelType: modelType)
            let drafts = await loadMTPDrafterIfEnabled(for: loaded, directory: source, modelPath: modelPath, capabilities: capabilities, plan: assistantPlan)
            let keepsState = drafts ? await loaded.perform { $0.mtpDrafter is any StatefulMTPDrafterModel } : false
            let transcribes = await loaded.perform { $0.model is any SpeechRecognitionModel }
            let steering = await Self.reasoningEffortSteering(in: loaded)
            let facts = ModelFacts(
                profile: ModelProfileRegistry.profile(forModelAt: modelPath),
                samplingDefaults: SamplingDefaults(generationConfig: ModelCache.generationConfig(at: directory)),
                controlTokens: ControlTokenGuard(modelDirectory: directory),
                fingerprint: promptCacheDisk == nil ? nil : PromptCacheDiskStore.fingerprint(modelDirectory: source),
                description: modelPath, hasMTPDrafter: drafts, mtpDrafterKeepsState: keepsState, expertReserve: await Self.expertReserve(loaded), capabilities: capabilities ?? .conservative,
                imageToken: Self.imageToken(in: modelConfig),
                transcribesAudio: transcribes, prefillScratch: prefillScratch(at: directory),
                fusedPrefillD512Plan: FusedPrefillD512Plan.detect(config: modelConfig, nax: PrefillAttentionScratch.deviceHasNAX),
                ropeStatus: rope.status, gaugeRoPE: gaugeRoPE.layout, gaugeRoPECodecs: gaugeRoPE.codecs,
                coDesignHints: CoDesignModelHints(configJSON: modelConfig),
                reasoningEffortSteering: steering)
            guard attach(loaded, facts: facts, epoch: epoch, warming: true) else { return }
            recurrentBaselineNorms.removeAll()
            loadedWeightBytes = (computedActiveBytes, Self.loadedDrafterBytes(drafts: drafts, assistantPlan.assistants))
            if capabilities == nil { logger.warn(ModelCapabilities.unverifiedWarning(modelType: modelType)) }
            await warmUp(loaded, directory: directory, source: source, epoch: epoch)
            guard epoch == modelEpoch else { return }
            try await connectDistributedRingIfNeeded(loaded, directory: source, epoch: epoch)
            guard epoch == modelEpoch else { return }
            record(.warmed(epoch))
            logLoadedSummary(directory: directory)
        } catch {
            let failure = await Self.loadFailure(error, modelPath: modelPath)
            if epoch == modelEpoch { await releaseWiredMemory() }
            record(.loadFailed(epoch, failure))
            throw failure
        }
    }

    static func validateLoadedModel(_ model: any LanguageModel, modelPath: String) throws(BasaltError) {
        guard let deepseek = model as? DeepseekV3Model else { return }
        do {
            try deepseek.prepare()
        } catch {
            throw .modelConfigurationInvalid(path: modelPath, reason: "deepseek_v3 MLA projection validation failed: \(error.localizedDescription)")
        }
    }

    private func prepareLoadedModel(_ loaded: ModelContainer, config: [String: Any]?, modelPath: String) async throws -> UInt64 {
        let cfg = configuration
        let installExpertTap = cfg.expertRoutingTelemetry && telemetry != nil
        let expertsPerToken = config.flatMap(ActiveWeightEstimator.resolveExpertsPerToken)
        return try await loaded.perform {
            try Self.validateLoadedModel($0.model, modelPath: modelPath)
            try PrismHadamard.prepareLoaded($0.model)
            MACaQSwitchLinear.runInScaleDType($0.model)
            SmallMQuantizedLinear.installIfEnabled(in: $0.model, enabled: cfg.smallMKernel)
            ThreeBitQMV.installIfEnabled(in: $0.model, enabled: cfg.q3Kernel)
            LearnedLevelsMetal.installIfEnabled(in: $0.model, enabled: cfg.learnedLevelsKernel)
            VectorCodebookMetal.installIfEnabled(in: $0.model, enabled: cfg.vectorCodebookKernel)
            let activeBytes = ActiveWeightEstimator.activeBytes(model: $0.model, expertsPerToken: expertsPerToken)
            if installExpertTap {
                ResidentExpertRoutingTap.installIfNeeded(in: $0.model)
            }
            return activeBytes
        }
    }

    func warmUp(_ loaded: ModelContainer, directory: URL, source: URL? = nil, epoch: ModelEpoch) async {
        let effectiveSource = source ?? directory
        await loadVisionTower(loaded, epoch: epoch)
        guard epoch == modelEpoch else { return }
        learnPolarGeometry(ModelCache.config(at: effectiveSource), epoch: epoch)
        await probeKVZones(epoch: epoch)
        guard epoch == modelEpoch else { return }
        await wireWorkingSet(epoch: epoch)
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
        let steering = await Self.reasoningEffortSteering(in: container)
        attach(container, facts: ModelFacts(
            profile: profile, samplingDefaults: samplingDefaults, controlTokens: controlTokens,
            fingerprint: fingerprint, description: modelDescription,
            reasoningEffortSteering: steering), epoch: modelEpoch)
    }
}

extension MLXInferenceEngine {
    package static func upstreamTokenizer(at directory: URL) async throws -> any Tokenizers.Tokenizer {
        let configuration = LanguageModelConfigurationFromHub(modelFolder: directory)
        let fallback: Config? = try await configuration.modelType == WhisperModel.modelType ? whisperTokenizerConfig : nil
        guard let tokenizerConfig = try await configuration.tokenizerConfig ?? fallback else { throw Tokenizers.TokenizerError.missingConfig }
        let (config, data) = (compatibleChatTemplate(in: tokenizerConfig), compatibleRegexes(in: try await configuration.tokenizerData))
        do {
            return try Tokenizers.PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: data)
        } catch Tokenizers.TokenizerError.unsupportedTokenizer(let name) {
            guard let cls = ["BPE": "PreTrainedTokenizer", "Unigram": "T5Tokenizer"][data.model.type.string() ?? ""] else {
                throw Tokenizers.TokenizerError.unsupportedTokenizer(name)
            }
            return try Tokenizers.PreTrainedTokenizer(tokenizerConfig: standardBPEClass(in: config, className: cls), tokenizerData: data)
        }
    }

    static func standardBPEClass(in tokenizerConfig: Config, className: String = "PreTrainedTokenizer") -> Config {
        guard var entries = tokenizerConfig.dictionary() else { return tokenizerConfig }
        entries["tokenizer_class"] = Config(className)
        return Config(entries)
    }

    static func compatibleRegexes(in tokenizerData: Config) -> Config {
        guard var entries = tokenizerData.dictionary() else { return tokenizerData }
        for key in ["normalizer", "pre_tokenizer", "post_processor", "decoder"] {
            if let section = entries[BinaryDistinctString(key)] { entries[BinaryDistinctString(key)] = rewritingRegexes(section) }
        }
        return Config(entries)
    }

    private static func rewritingRegexes(_ config: Config) -> Config {
        if let entries = config.dictionary() {
            return Config(entries.reduce(into: [:]) { result, entry in
                let regex = entry.key.string == "Regex" ? entry.value.string() : nil
                result[entry.key] = regex.map { Config(TokenizerRegexCompatibility.compatible($0)) } ?? rewritingRegexes(entry.value)
            })
        }
        if let items = config.array() { return Config(items.map(rewritingRegexes)) }
        return config
    }

    static let whisperTokenizerConfig: Config = [
        "tokenizer_class": "WhisperTokenizer", "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>",
    ]

    static func compatibleChatTemplate(in tokenizerConfig: Config) -> Config {
        guard let template = tokenizerConfig.chatTemplate.string(), var entries = tokenizerConfig.dictionary() else {
            return tokenizerConfig
        }
        let compatible = ChatTemplateCompatibility.compatible(template)
        guard compatible != template else { return tokenizerConfig }
        entries["chat_template"] = Config(compatible)
        return Config(entries)
    }
}

extension ModelContext {
    var mtpDrafter: (any MTPDrafterModel)? {
        get { userInfo["basalt.mtpDrafter"] as? any MTPDrafterModel }
        set { userInfo["basalt.mtpDrafter"] = newValue }
    }

    var batch: BatchCore? {
        get { userInfo["basalt.batch"] as? BatchCore }
        set { userInfo["basalt.batch"] = newValue }
    }

    var ringSession: DistributedRingSession? {
        get { userInfo["basalt.ringSession"] as? DistributedRingSession }
        set { userInfo["basalt.ringSession"] = newValue }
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
        setenv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000", 0)
    }

    func wireWorkingSet(epoch: ModelEpoch? = nil) async {
        let expected = epoch ?? modelEpoch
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

    private func resolveLoadTarget(
        _ modelPath: String
    ) throws(BasaltError) -> (directory: URL, modelType: String?, gaugeRoPE: (layout: GaugeRoPELayout?, codecs: [Int: GaugeRoPECodec])) {
        guard modelPath.hasPrefix("/") || modelPath.hasPrefix(".") else {
            throw .modelNotFound(
                identifier: "'\(modelPath)' not found in local cache. Run: basalt models download \(modelPath)"
            )
        }
        let directory = URL(fileURLWithPath: modelPath)
        guard ModelCache.hasUsableConfig(at: directory) else {
            logger.error("Refusing to load \(modelPath): no readable config.json; the current model stays loaded")
            throw .modelNotFound(identifier: modelPath)
        }
        let modelType = ModelCache.config(at: directory)?["model_type"] as? String
        try refuseUnloadable(directory, modelType: modelType, modelPath: modelPath)
        return (directory, modelType, try gaugeRoPEPlan(directory, modelPath: modelPath))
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
