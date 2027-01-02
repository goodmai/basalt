import BasaltCore
import Foundation
import Hub
import MLX
import MLXLMCommon
import MLXNN
import Tokenizers

struct AldersonInputProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        throw BasaltError.invalidRequestStructure(
            details: "alderson is a streaming security telemetry classifier and does not generate chat tokens")
    }
}

package enum AldersonLoader {
    package static func isAldersonDirectory(_ directory: URL) -> Bool {
        if let cfg = ModelCache.config(at: directory), AldersonConfiguration.describes(cfg) {
            return true
        }
        return AldersonConfiguration.isUpstreamDirectory(directory)
    }

    package static func safetensorsFiles(in directory: URL) -> [URL] {
        (try? verifiedSafetensorsFiles(in: directory)) ?? []
    }

    package static func verifiedSafetensorsFiles(in directory: URL) throws(BasaltError) -> [URL] {
        try rootFilesVerified(in: directory).map(\.logical)
    }
}

extension AldersonLoader {
    private static func rootFilesVerified(in directory: URL) throws(BasaltError) -> [(logical: URL, canonical: URL)] {
        let fm = FileManager.default
        let names = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
        var verified: [(logical: URL, canonical: URL)] = []
        for name in names.sorted() where name.hasSuffix(".safetensors") && !name.hasPrefix(".") {
            let candidate = directory.appending(component: name)
            guard let resolved = AldersonConfiguration.verifiedInputURL(candidate, under: directory) else {
                throw .weightsCorrupted(
                    path: candidate.path,
                    reason: "alderson safetensors shard escapes model directory or is not a regular file")
            }
            verified.append((logical: candidate, canonical: resolved))
        }
        return verified
    }

    package static func resolveTokenizerDirectory(in directory: URL) -> URL? {
        try? verifiedTokenizerDirectory(in: directory)
    }

    package static func verifiedTokenizerDirectory(in directory: URL) throws(BasaltError) -> URL? {
        let candidates = [directory, directory.appending(component: "onnx")]
        for candidateDir in candidates {
            let tokFile = candidateDir.appending(component: "tokenizer.json")
            guard PosixIO.lstat(path: tokFile.path) != nil else { continue }
            guard AldersonConfiguration.verifiedInputURL(tokFile, under: directory) != nil else {
                throw .modelConfigurationInvalid(
                    path: tokFile.path,
                    reason: "alderson tokenizer.json escapes model directory or is not a regular file")
            }
            for sidecar in ["tokenizer_config.json", "special_tokens_map.json"] {
                let sidecarURL = candidateDir.appending(component: sidecar)
                if PosixIO.lstat(path: sidecarURL.path) != nil,
                   AldersonConfiguration.verifiedInputURL(sidecarURL, under: directory) == nil {
                    throw .modelConfigurationInvalid(
                        path: sidecarURL.path,
                        reason: "alderson \(sidecar) escapes model directory or is not a regular file")
                }
            }
            return candidateDir
        }
        return nil
    }

    package static func resolvePrefilterURL(in directory: URL) -> URL? {
        try? verifiedPrefilterURL(in: directory)
    }

    package static func verifiedPrefilterURL(in directory: URL) throws(BasaltError) -> URL? {
        let candidates = [
            directory.appending(component: "stage1_prefilter.bin"),
            directory.appending(path: "onnx/stage1_prefilter.bin"),
        ]
        for candidate in candidates where PosixIO.lstat(path: candidate.path) != nil {
            guard let verified = AldersonConfiguration.verifiedInputURL(candidate, under: directory) else {
                throw .modelConfigurationInvalid(
                    path: candidate.path,
                    reason: "alderson stage1_prefilter.bin escapes model directory or is not a regular file")
            }
            return verified
        }
        return nil
    }
}

extension AldersonLoader {
    package static func loadModel(from directory: URL) throws(BasaltError) -> AldersonModel {
        let config = try AldersonConfiguration.load(from: directory)
        let shards = try rootFilesVerified(in: directory)
        guard !shards.isEmpty else {
            throw .weightsCorrupted(path: directory.path, reason: "no .safetensors shards found for alderson")
        }
        let model = AldersonModel(config)
        _ = try installQuantizationIfPresent(in: directory, model: model, shards: shards.map(\.canonical))
        var merged: [String: MLXArray] = [:]
        for shard in shards {
            let arrays: [String: MLXArray]
            do {
                arrays = try MLX.loadArrays(url: shard.logical)
            } catch {
                throw .weightsCorrupted(path: shard.logical.path, reason: error.localizedDescription)
            }
            for key in arrays.keys.sorted() {
                guard let value = arrays[key] else { continue }
                if merged[key] != nil {
                    throw .weightsCorrupted(
                        path: shard.logical.path,
                        reason: "duplicate alderson tensor key '\(key)' across safetensors shards")
                }
                merged[key] = value
            }
        }
        let sanitized = try model.sanitizeChecked(weights: merged, path: directory.path)
        do {
            try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        } catch {
            throw .weightsCorrupted(path: directory.path, reason: "alderson weight verification failed: \(error.localizedDescription)")
        }
        eval(model)
        return model
    }

    package static func loadTokenizer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async -> (any MLXLMCommon.Tokenizer)? {
        try? await loadVerifiedTokenizer(from: directory, tokenizerLoader: tokenizerLoader)
    }

    package static func loadVerifiedTokenizer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws(BasaltError) -> (any MLXLMCommon.Tokenizer)? {
        guard let tokDir = try verifiedTokenizerDirectory(in: directory) else { return nil }
        if let loaded = try? await tokenizerLoader.load(from: tokDir) {
            return loaded
        }
        let hubConfig = LanguageModelConfigurationFromHub(modelFolder: tokDir)
        guard let rawData = try? await hubConfig.tokenizerData else { return nil }
        let data = MLXInferenceEngine.compatibleRegexes(in: rawData)
        guard MLXInferenceEngine.supportsPostProcessor(data["postProcessor"]) else { return nil }
        let fallbackConfig = Config([
            "tokenizer_class": Config("PreTrainedTokenizer"),
            "cls_token": Config("[CLS]"),
            "sep_token": Config("[SEP]"),
            "pad_token": Config("[PAD]"),
            "unk_token": Config("[UNK]"),
            "mask_token": Config("[MASK]"),
            "model_max_length": Config(256),
        ])
        guard let tok = try? Tokenizers.PreTrainedTokenizer(tokenizerConfig: fallbackConfig, tokenizerData: data) else {
            return nil
        }
        return TokenizerBridge(tok)
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard isAldersonDirectory(directory) else { return nil }
        let model = try loadModel(from: directory)
        let tokenizer = try await loadVerifiedTokenizer(from: directory, tokenizerLoader: tokenizerLoader)
            ?? UniversalBrainDummyTokenizer()
        let context = ModelContext(
            configuration: ModelConfiguration(directory: directory),
            model: model,
            processor: AldersonInputProcessor(),
            tokenizer: tokenizer)
        return ModelContainer(context: context)
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: AldersonModel,
        shards: [URL]
    ) throws(BasaltError) -> Bool {
        var didQuantize = false
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            try MACaQNativeLoader.install(manifest.modules, in: model)
            didQuantize = true
        }
        let cfgURL = directory.appending(component: "config.json")
        guard PosixIO.lstat(path: cfgURL.path) != nil else { return didQuantize }
        let data = try HubPathContainment.readContainedFile(cfgURL, under: directory)
        guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
              let perLayer = base.perLayerQuantization else {
            return didQuantize
        }
        let quantKeys = collectQuantizationKeys(in: shards)
        if !quantKeys.scaleKeys.isEmpty {
            try MACaQNativeLoader.installUntouchedQuantized(
                perLayer: perLayer,
                scaleKeys: quantKeys.scaleKeys,
                globalScaleKeys: quantKeys.globalScaleKeys,
                in: model)
            didQuantize = true
        }
        return didQuantize
    }

    private static func collectQuantizationKeys(
        in shards: [URL]
    ) -> (scaleKeys: Set<String>, globalScaleKeys: Set<String>) {
        var scaleKeys: Set<String> = []
        var globalScaleKeys: Set<String> = []
        for shard in shards {
            guard let fd = try? PosixIO.openRegularReadOnly(path: shard.path),
                  let info = try? fd.stat() else { continue }
            if case .success(let header) = ModelInspector.readSafetensors(at: shard, fileSize: Int64(info.st_size)) {
                scaleKeys.formUnion(header.tensors.keys.filter { $0.hasSuffix(".scales") })
                globalScaleKeys.formUnion(header.tensors.keys.filter { $0.hasSuffix(".global_scale") })
            }
        }
        return (scaleKeys, globalScaleKeys)
    }
}

public actor AldersonSessionActor {
    private struct EntityEntry {
        var stateFP16: MLXArray
        var lastTimestamp: Double
        var lastWasError: Bool
        var seenCount: Int
    }

    private let model: AldersonModel
    private let tokenizer: (any MLXLMCommon.Tokenizer)?
    private let prefilter: AldersonStage1PrefilterCore?
    private let maxEntities: Int
    private var entities: [String: EntityEntry] = [:]
    private var lruOrder: [String] = []

    public init(
        model: AldersonModel,
        tokenizer: (any MLXLMCommon.Tokenizer)? = nil,
        prefilter: AldersonStage1PrefilterCore? = nil,
        maxEntities: Int = 10_000
    ) {
        self.model = model
        self.tokenizer = tokenizer
        self.prefilter = prefilter
        self.maxEntities = max(1, maxEntities)
    }

    public static func load(
        from directory: URL,
        tokenizerLoader: (any TokenizerLoader)? = nil,
        maxEntities: Int = 10_000,
        requireTokenizer: Bool = false
    ) async throws -> AldersonSessionActor {
        let model = try AldersonLoader.loadModel(from: directory)
        let tokenizer = try await AldersonLoader.loadVerifiedTokenizer(
            from: directory, tokenizerLoader: tokenizerLoader ?? DefaultTokenizerLoader())
        if requireTokenizer, tokenizer == nil {
            throw BasaltError.modelConfigurationInvalid(
                path: directory.path,
                reason: "alderson requires tokenizer.json for text scoring")
        }
        let prefilter = try AldersonLoader.verifiedPrefilterURL(in: directory).map {
            try AldersonStage1PrefilterCore.load(from: $0, overrideSafeThreshold: model.configuration.prefilterSafeThreshold)
        }
        return AldersonSessionActor(model: model, tokenizer: tokenizer, prefilter: prefilter, maxEntities: maxEntities)
    }

    public func resetEntity(_ entityId: String) {
        entities.removeValue(forKey: entityId)
        lruOrder.removeAll { $0 == entityId }
    }

    public func activeEntityCount() -> Int {
        entities.count
    }

    public func scoreTokens(
        _ tokenIds: [Int32],
        textForContext: String = "",
        meta: AldersonEventMetadata = AldersonEventMetadata(),
        allowPrefilterBypass: Bool = false
    ) throws(BasaltError) -> AldersonScoreResult {
        let validMeta = try AldersonGuardrailInputCore.validateMetadata(meta)
        let capped = Array(tokenIds.prefix(model.configuration.maxLength))
        guard !capped.isEmpty else {
            throw .invalidRequestStructure(details: "alderson: empty token sequence")
        }
        let vocabSize = model.configuration.vocabSize
        for id in capped where id < 0 || Int(id) >= vocabSize {
            throw .invalidRequestStructure(
                details: "alderson: token id \(id) is out of bounds for vocab_size \(vocabSize)")
        }
        let pfScore = prefilter?.score(textForContext)
        if let pfScore, !pfScore.isFinite {
            throw .nonFiniteLogits
        }
        let surface = AldersonEntityFeaturesCore.detectSurface(textForContext, hint: validMeta.surface)
        if allowPrefilterBypass, let pf = prefilter, let s = pfScore, pf.isSafeBypass(s) {
            return AldersonScoreResult(
                entityId: validMeta.entityId,
                surface: surface,
                tier: .allow,
                logits: AldersonScoreLogits(prefilterScore: s, baseLogit: s, eventLogit: s, entityLogit: s),
                diagnostics: AldersonScoreDiagnostics(
                    stageProbabilities: [:], surpriseNorm: [], activeStages: [], bypassedByPrefilter: true))
        }
        return try evaluateNeuralStep(
            tokenIds: capped, textForContext: textForContext, meta: validMeta, prefilterScore: pfScore)
    }

    public func scoreText(
        _ text: String,
        meta: AldersonEventMetadata = AldersonEventMetadata(),
        allowPrefilterBypass: Bool = false
    ) throws(BasaltError) -> AldersonScoreResult {
        let validMeta = try AldersonGuardrailInputCore.validateMetadata(meta)
        guard let tokenizer else {
            throw .invalidRequestStructure(details: "alderson: tokenizer not loaded; supply token IDs or include tokenizer.json")
        }
        let encodedIds = tokenizer.encode(text: text, addSpecialTokens: true)
        var ids: [Int32] = []
        ids.reserveCapacity(encodedIds.count)
        for rawId in encodedIds {
            guard let id = Int32(exactly: rawId) else {
                throw .invalidRequestStructure(details: "alderson: token id \(rawId) overflows Int32")
            }
            ids.append(id)
        }
        return try scoreTokens(ids, textForContext: text, meta: validMeta, allowPrefilterBypass: allowPrefilterBypass)
    }

    private func evaluateNeuralStep(
        tokenIds: [Int32],
        textForContext: String,
        meta: AldersonEventMetadata,
        prefilterScore: Float?
    ) throws(BasaltError) -> AldersonScoreResult {
        let ids = MLXArray(tokenIds, [1, tokenIds.count])
        let mask = MLXArray.ones([1, tokenIds.count], dtype: .float32)
        let (emb, baseArr) = model.encode(inputIds: ids, attentionMask: mask)
        let prev = entities[meta.entityId]
        let dt = prev.map { Float(max(0.0, meta.timestamp - $0.lastTimestamp)) } ?? 0.0
        guard dt.isFinite else {
            throw .invalidRequestStructure(details: "alderson: timestamp delta overflows Float32")
        }
        let ctx = AldersonEntityFeaturesCore.extractContextVector(
            text: textForContext, meta: meta, dtSeconds: dt,
            priorError: prev?.lastWasError ?? false, entitySeenCount: prev?.seenCount ?? 0)
        let statePrev = prev?.stateFP16.asType(.float32) ?? model.zeroEntityState(batch: 1, dtype: .float32)
        let step = model.stepState(
            eventEmb: emb,
            contextFeatures: MLXArray(ctx.features, [1, ctx.features.count]),
            dtSeconds: MLXArray([dt]),
            statePrev: statePrev,
            baseLogit: baseArr)
        let nextFP16 = step.nextState.asType(.float16)
        let nextFinite = MLX.all(MLX.isFinite(nextFP16))
        eval(baseArr, step.eventLogit, step.entityLogit, step.stageLogits, step.surpriseNorm, nextFP16, nextFinite)
        let stageValues = step.stageLogits.asArray(Float.self)
        let surpriseValues = step.surpriseNorm.asArray(Float.self)
        guard let baseL = baseArr.asArray(Float.self).first,
              let eventL = step.eventLogit.asArray(Float.self).first,
              let entityL = step.entityLogit.asArray(Float.self).first,
              baseL.isFinite, eventL.isFinite, entityL.isFinite,
              stageValues.allSatisfy({ $0.isFinite }),
              surpriseValues.allSatisfy({ $0.isFinite }),
              nextFinite.item(Bool.self) else {
            throw .nonFiniteLogits
        }
        storeEntity(id: meta.entityId, entry: EntityEntry(
            stateFP16: nextFP16, lastTimestamp: meta.timestamp,
            lastWasError: ctx.isError, seenCount: (prev?.seenCount ?? 0) + 1))
        let stages = AldersonEntityFeaturesCore.stageBreakdown(
            stageLogits: stageValues,
            threshold: model.configuration.stageProbThreshold)
        let tier = AldersonEntityFeaturesCore.classifyTier(
            baseLogit: baseL, eventLogit: eventL, entityLogit: entityL,
            prefilterScore: prefilterScore, config: model.configuration)
        return AldersonScoreResult(
            entityId: meta.entityId,
            surface: ctx.surface,
            tier: tier,
            logits: AldersonScoreLogits(
                prefilterScore: prefilterScore, baseLogit: baseL, eventLogit: eventL, entityLogit: entityL),
            diagnostics: AldersonScoreDiagnostics(
                stageProbabilities: stages.probabilities,
                surpriseNorm: surpriseValues,
                activeStages: stages.active,
                bypassedByPrefilter: false))
    }

    private func storeEntity(id: String, entry: EntityEntry) {
        if entities[id] == nil && entities.count >= maxEntities, let oldest = lruOrder.first {
            lruOrder.removeFirst()
            entities.removeValue(forKey: oldest)
        }
        lruOrder.removeAll { $0 == id }
        lruOrder.append(id)
        entities[id] = entry
    }
}
