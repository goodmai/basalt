import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class DFlashSidecarAdapter: Module, StatefulMTPDrafterModel {
    public let draftModel: DFlash2DraftModel
    public let confidenceHead: UzuConfidenceHead?
    public let targetHiddenSize: Int
    public let shortlist: DraftShortlistVocabulary?
    private let tiedSmallMHead: QuantizedLinear?

    public init(
        draftModel: DFlash2DraftModel,
        targetHiddenSize: Int,
        confidenceHead: UzuConfidenceHead? = nil,
        shortlist: DraftShortlistVocabulary? = nil,
        tiedSmallMHead: QuantizedLinear? = nil
    ) {
        self.draftModel = draftModel
        self.targetHiddenSize = max(1, targetHiddenSize)
        self.confidenceHead = confidenceHead
        self.shortlist = shortlist
        self.tiedSmallMHead = tiedSmallMHead
        super.init()
    }

    public var maximumBlockSize: Int? { max(2, draftModel.config.blockSize) }
    public var requiresSharedTargetKV: Bool { false }
    public var requiresPromptPrefill: Bool { true }
    public var requiresGreedySampling: Bool { false }
    public var draftWidthCost: Double? { 0.04 }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (raw, value) in weights.sorted(by: { $0.key < $1.key }) {
            guard let normalized = normalizeKey(raw) else { continue }
            out[normalized] = value
        }
        return out
    }

    public func makeState(parameters _: GenerateParameters?) -> MTPDrafterState {
        MTPDrafterState(cache: [draftModel.makeRingCache()])
    }

    public func prepareDrafterState(target _: any LanguageModel, input: MTPPrefillInput, state: inout MTPDrafterState, sampler _: any LogitSampler) {
        appendContextToState(input.targetHidden, state: &state)
        var toEval: [MLXArray] = [input.targetHidden]
        for cache in state.cache {
            if let ring = cache as? DFlashRingKVCache {
                toEval.append(contentsOf: ring.liveArraysWithoutFlushing)
            } else {
                toEval.append(contentsOf: cache.innerState())
            }
        }
        if let carry = state.carryHidden { toEval.append(carry) }
        eval(toEval)
        Stream.defaultStream.synchronize()
    }

    public func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        var state = makeState(parameters: nil)
        return draftBlock(target: target, input: input, state: &state, sampler: sampler)
    }

    func makeTargetIO(for target: any LanguageModel) -> Qwen4SharedTargetIO? {
        let baseTarget = (target as? DFlashAuxTargetModel)?.inner ?? target
        if let glimmer = baseTarget as? MuseGlimmerTextModel {
            let scale = glimmer.configuration.outputMultiplier
            let cap = glimmer.configuration.finalLogitSoftcapping
            let tied = tiedSmallMHead
            return Qwen4SharedTargetIO(
                embed: { glimmer.model.embedTokens($0) },
                project: { hidden in
                    var logits = glimmer.lmHead.map { $0(hidden) } ?? tied.map { $0(hidden) } ?? glimmer.model.embedTokens.asLinear(hidden)
                    if scale != 1.0 { logits = logits * scale }
                    if cap > 0 { logits = tanh(logits / cap) * cap }
                    return logits
                },
                shortlist: shortlist
            )
        }
        let headFn: ((MLXArray) -> MLXArray)? = tiedSmallMHead.map { head in { head($0) } }
        return Qwen4SharedTargetIO.from(model: target, shortlist: shortlist, tiedHeadOverride: headFn)
    }

    public func draftBlock(target: any LanguageModel, input: MTPDraftInput, state: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        guard let io = makeTargetIO(for: target) else {
            preconditionFailure("DFlashSidecarAdapter requires target embeddings and logit head")
        }
        return draftBlock(target: target, targetIO: io, input: input, state: &state, sampler: sampler)
    }

    func draftBlock(target _: any LanguageModel, targetIO io: Qwen4SharedTargetIO, input: MTPDraftInput, state: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        let (tokens, localIndices, logits, globalToLocal) = encodeAndSelectDraft(
            targetIO: io, input: input, state: &state, sampler: sampler
        )
        guard draftModel.draftMinConfidence > 0 else { return tokens }
        let policy = MTPDraftConfidencePolicy(minConfidence: draftModel.draftMinConfidence)
        let flat = tokens.flattened()
        let confs = Self.selectedTokenConfidences(
            tokens: tokens, localIndices: localIndices, logits: logits, globalToLocal: globalToLocal
        )
        let kept = policy.trimLength(stepProbabilities: Array(confs.prefix(flat.size)))
        guard kept < flat.size else { return tokens }
        return kept == 0 ? MLXArray.zeros([1, 0], dtype: .int32) : flat[0 ..< kept].reshaped(1, kept)
    }

    public func commitDrafterState(target _: any LanguageModel, input: MTPCommitInput, state: inout MTPDrafterState, sampler _: any LogitSampler) {
        let committed = min(input.targetHidden.dim(1), input.acceptedCount + 1)
        guard committed > 0 else { return }
        appendContextToState(input.targetHidden[0..., ..<committed, 0...], state: &state)
    }

    func selectTokens(
        anchor: MLXArray,
        draftHidden: MLXArray,
        logits: MLXArray,
        vocabMap: MLXArray?,
        sampler: any LogitSampler,
        drafts: Int
    ) -> (tokens: MLXArray, localIndices: MLXArray?) {
        let batch = logits.dim(0)
        if let selector = draftModel.candidateSelector, batch == 1 {
            let selected = selector.select(
                seedToken: anchor,
                hidden: draftHidden,
                unaryLogits: logits,
                vocabMap: vocabMap
            ).tokens
            return (selected, vocabMap == nil ? selected : nil)
        }
        if let confidenceHead, batch == 1, logits.dim(-1) > 1 {
            let k = max(1, min(confidenceHead.config.candidates, logits.dim(-1) - 1))
            let topIDs = argPartition(-logits[0], kth: k - 1, axis: -1)[0..., ..<k]
            let gathered = takeAlong(logits[0], topIDs, axis: -1)
            let feats = confidenceHead.poolFeatures(
                candidateLogits: gathered, candidateIDs: topIDs,
                depthSeeds: Array(repeating: 0, count: drafts), noiseScale: 0)
            let scores = confidenceHead.scoreEdges(poolFeatures: feats)
            let pickedRel = argMax(scores, axis: -1).reshaped(1, drafts, 1)
            let chosen = takeAlong(topIDs.reshaped(1, drafts, k), pickedRel, axis: -1).reshaped(1, drafts)
            return (vocabMap.map { $0.take(chosen, axis: 0) } ?? chosen, chosen)
        }
        if sampler is ArgMaxSampler {
            let local = argMax(logits, axis: -1).reshaped(batch, drafts)
            return (vocabMap.map { $0.take(local, axis: 0) } ?? local, local)
        }
        var pickedLocal: [MLXArray] = []
        pickedLocal.reserveCapacity(drafts)
        for step in 0 ..< drafts {
            pickedLocal.append(sampler.sample(logits: logits[0..., step, 0...]).reshaped(batch, 1))
        }
        let local = concatenated(pickedLocal, axis: 1)
        return (vocabMap.map { $0.take(local, axis: 0) } ?? local, local)
    }

    private func appendContextToState(_ raw: MLXArray, state: inout MTPDrafterState) {
        let added = Self.ensureRank3(raw)
        if let ring = state.cache.first as? DFlashRingKVCache {
            let startPos = ring.offset
            draftModel.ingestContext(auxHidden: added, startPos: startPos, ringCache: ring)
            state.nextPosition = ring.offset
            state.carryHidden = added[0..., (-1)..., 0...]
            return
        }
        let maxWindow = max(128, draftModel.config.blockSize * 16)
        let combined: MLXArray = if let existing = state.carryHidden {
            concatenated([existing, added], axis: 1)
        } else {
            added
        }
        let len = combined.dim(1)
        state.carryHidden = len > maxWindow ? combined[0..., (len - maxWindow)..., 0...] : combined
        state.nextPosition += added.dim(1)
    }

    static func ensureRank3(_ hidden: MLXArray) -> MLXArray {
        if hidden.ndim >= 3 { return hidden }
        if hidden.ndim == 2 { return hidden[.newAxis] }
        return hidden.reshaped(1, 1, -1)
    }

    private func normalizeKey(_ raw: String) -> String? {
        Self.normalizeDFlashPath(raw).map(Self.canonicalizeSelectorCodebookKey)
    }
}

extension DFlashSidecarAdapter {
    static func canonicalizeSelectorCodebookKey(_ key: String) -> String {
        switch key {
        case "candidate_selector.predecessor_codebook.weight": "candidate_selector.predecessor_codebook"
        case "candidate_selector.successor_codebook.weight": "candidate_selector.successor_codebook"
        default: key
        }
    }

    static func canonicalizeSelectorCodebookKeys(
        _ weights: [String: MLXArray]
    ) throws(MTPSidecarError) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (key, value) in weights.sorted(by: { $0.key < $1.key }) {
            let mapped = canonicalizeSelectorCodebookKey(key)
            guard out[mapped] == nil else {
                throw .malformed("Duplicate canonical DFlash tensor key \(mapped) from \(key)")
            }
            out[mapped] = value
        }
        return out
    }
}

extension DFlashSidecarAdapter: ConfidenceMTPDrafterModel {
    public func draftBlockWithConfidence(
        target: any LanguageModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState?,
        sampler: any LogitSampler
    ) -> (tokens: MLXArray, confidences: [Float]) {
        guard let io = makeTargetIO(for: target) else {
            preconditionFailure("DFlashSidecarAdapter requires target embeddings and logit head")
        }
        var active = state ?? makeState(parameters: nil)
        let (tokens, localIndices, logits, globalToLocal) = encodeAndSelectDraft(
            targetIO: io, input: input, state: &active, sampler: sampler
        )
        state = active
        let confs = Self.selectedTokenConfidences(
            tokens: tokens, localIndices: localIndices, logits: logits, globalToLocal: globalToLocal
        )
        return (tokens, confs)
    }

    func encodeAndSelectDraft(
        targetIO io: Qwen4SharedTargetIO,
        input: MTPDraftInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> (tokens: MLXArray, localIndices: MLXArray?, logits: MLXArray, globalToLocal: MLXArray?) {
        let drafts = max(1, min(draftModel.config.blockSize, input.blockSize - 1))
        let anchor = input.lastToken.ndim == 1 ? input.lastToken.reshaped(-1, 1) : input.lastToken
        let draftHidden: MLXArray
        if let ring = state.cache.first as? DFlashRingKVCache, ring.offset > 0 {
            draftHidden = draftModel.encodeDraftHiddenIncremental(
                anchorTokens: anchor,
                ringCache: ring,
                targetIO: io,
                queryOffset: ring.offset,
                draftCount: drafts
            )
        } else {
            let aux = state.carryHidden ?? Self.ensureRank3(input.lastHidden)
            let queryOffset = max(0, state.nextPosition - aux.dim(1))
            draftHidden = draftModel.encodeDraftHidden(
                anchorTokens: anchor, auxHidden: aux, targetIO: io, queryOffset: queryOffset, draftCount: drafts)
        }
        let projected = io.projectDraftLogits(draftHidden)
        let selected = selectTokens(
            anchor: anchor,
            draftHidden: draftHidden,
            logits: projected.logits,
            vocabMap: projected.shortlistToGlobal,
            sampler: sampler,
            drafts: drafts
        )
        let globalToLocal = projected.shortlistToGlobal != nil ? io.shortlist?.globalToShortlistArray : nil
        return (selected.tokens, selected.localIndices, projected.logits, globalToLocal)
    }

    static func selectedTokenConfidences(
        tokens: MLXArray,
        localIndices: MLXArray? = nil,
        logits: MLXArray,
        globalToLocal: MLXArray? = nil
    ) -> [Float] {
        guard logits.size > 0, tokens.size > 0 else { return [] }
        let rows2D = logits.ndim >= 3 ? logits[0] : (logits.ndim == 2 ? logits : logits.reshaped(1, -1))
        let count = min(rows2D.dim(0), tokens.flattened().size)
        guard count > 0 else { return [] }
        let f32 = rows2D[0 ..< count, 0...].asType(.float32)
        let rowMax = MLX.max(f32, axis: -1, keepDims: true)
        let shifted = f32 - rowMax
        let denom = MLX.sum(MLX.exp(shifted), axis: -1)
        let localIdx: MLXArray
        if let localIndices {
            localIdx = localIndices.flattened()[0 ..< count].asType(.int32)
        } else if let globalToLocal {
            let flatTokens = tokens.flattened()[0 ..< count].asType(.int32)
            let fullVocab = Int32(globalToLocal.dim(0))
            let inRange = (flatTokens .>= Int32(0)) .&& (flatTokens .< fullVocab)
            let safeGlobal = MLX.where(inRange, flatTokens, MLXArray(Int32(0)))
            let mapped = globalToLocal.take(safeGlobal, axis: 0).asType(.int32)
            localIdx = MLX.where(inRange, mapped, MLXArray(Int32(-1)))
        } else {
            localIdx = tokens.flattened()[0 ..< count].asType(.int32)
        }
        let vocab = rows2D.dim(1)
        let valid = (localIdx .>= Int32(0)) .&& (localIdx .< Int32(vocab))
        let safeIdx = MLX.where(valid, localIdx, MLXArray(Int32(0))).reshaped(count, 1)
        let pickedShift = takeAlong(shifted, safeIdx, axis: -1).reshaped(count)
        let gathered = MLX.exp(pickedShift) / denom
        let masked = MLX.where(valid, gathered, MLXArray(Float(0.0)))
        eval(masked)
        return masked.asArray(Float.self).map { $0.isFinite ? min(max($0, 0.0), 1.0) : 0.0 }
    }
}

extension DFlashSidecarAdapter {
    static func loadFromSubdirectory(
        _ directory: URL,
        target: any LanguageModel,
        useSmallM: Bool = false
    ) throws -> (drafter: any MTPDrafterModel, source: URL)? {
        let subdirs = target is Inkling2Model ? ["speculator"] : ["dflash_draft", "speculator"]
        for sub in subdirs {
            let subDir = directory.appending(component: sub)
            if let loaded = try loadFromDirectory(
                subDir, rootDir: directory, target: target, quantizeUnquantized: false, useSmallM: useSmallM
            ) {
                return loaded
            }
        }
        return nil
    }

    static func loadFromDirectory(
        _ subDir: URL,
        rootDir: URL,
        target: any LanguageModel,
        draftVocabURL: URL? = nil,
        quantizeUnquantized: Bool = true,
        useSmallM: Bool = false
    ) throws -> (drafter: any MTPDrafterModel, source: URL)? {
        let configURL = subDir.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else { return nil }
        let shards = ModelFitAnalyzer.safetensorsShards(in: subDir)
        guard let firstShard = shards.first else { return nil }
        let data: Data
        do {
            data = try HubPathContainment.readContainedFile(
                configURL, under: rootDir, maxBytes: DFlash2GlimmerLoader.maxConfigBytes
            )
        } catch {
            throw MTPSidecarError.malformed(error.localizedDescription)
        }
        let parsed = try parseDFlashConfig(data: data, directory: rootDir, target: target, subdirName: subDir.lastPathComponent)
        let macaqManifest = try MACaQNativeLoader.manifest(in: subDir)
        let draft = DFlash2DraftModel(parsed.config)
        if !quantizeUnquantized, macaqManifest == nil, parsed.config.loadTimeQuantBits != nil {
            _ = draft.quantizeDraftLayersAtLoad()
        }
        var rawWeights: [String: MLXArray] = [:]
        for shard in shards {
            guard HubPathContainment.isContainedOrHubBlob(shard, under: rootDir) else {
                throw MTPSidecarError.malformed("DFlash shard \(shard.lastPathComponent) escapes snapshot root")
            }
            for (k, v) in try loadArrays(url: shard).sorted(by: { $0.key < $1.key }) {
                if rawWeights[k] != nil {
                    throw MTPSidecarError.malformed("Duplicate raw DFlash tensor key \(k)")
                }
                rawWeights[k] = v
            }
        }
        let enableSmallM = useSmallM && BasaltEnvironment.processValues["BASALT_DISABLE_SMALLM_KERNEL"] != "1"
        let prefixRows = BasaltEnvironment.processValues["BASALT_DFLASH_DRAFT_PREFIX_ROWS"].flatMap(Int.init).flatMap { $0 > 0 ? $0 : nil }
        let baseTarget = (target as? DFlashAuxTargetModel)?.inner ?? target
        let shortlist = draftVocabURL.flatMap { Self.loadShortlist(from: $0, target: baseTarget, requantizeBits: 8) }
            ?? Self.loadShortlistIfPresent(subDir: subDir, rootDir: rootDir, target: baseTarget)
            ?? prefixRows.flatMap { try? DraftShortlistBuilder.build(fromModel: baseTarget, prefixRows: $0) }
        if enableSmallM, let shortlistHead = shortlist?.draftHead {
            SmallMQuantizedLinear.install(in: shortlistHead)
        }
        let tiedSmallMHead = enableSmallM ? Self.makeTiedSmallMHead(for: target) : nil
        let adapter = DFlashSidecarAdapter(
            draftModel: draft,
            targetHiddenSize: parsed.config.targetHiddenSize,
            confidenceHead: parsed.confidenceConfig.flatMap { loadConfidenceHead(config: $0, weights: rawWeights) },
            shortlist: shortlist,
            tiedSmallMHead: tiedSmallMHead
        )
        let weights = castFloat32NormWeights(
            try Self.canonicalizeSelectorCodebookKeys(try adapter.sanitizeChecked(weights: rawWeights))
        )
        try adapter.applyDraftWeights(
            weights,
            manifest: macaqManifest,
            to: draft,
            quantizeUnquantized: quantizeUnquantized,
            config: parsed.config
        )
        eval(draft)
        attachTargetConfiguration(parsed.config, to: target)
        if enableSmallM {
            SmallMQuantizedLinear.install(in: target)
            SmallMQuantizedLinear.install(in: draft)
        }
        let nativeRewind = (target as? any SpeculativeCacheRewindModel)?.maximumNativeTargetCacheRewind ?? 0
        draft.setDraftCap(nativeRewind > 0 ? min(draft.config.blockSize, nativeRewind) : max(7, draft.config.blockSize))
        let blockCap: Int? = nativeRewind > 0 ? min(draft.config.blockSize, nativeRewind + 1) : nil
        return (GreedyDraftingMTPDrafter(adapter, maximumBlockSize: blockCap), shards.count == 1 ? firstShard : subDir)
    }

    private static func makeTiedSmallMHead(for target: any LanguageModel) -> SmallMQuantizedLinear? {
        let baseModel = (target as? DFlashAuxTargetModel)?.inner ?? target
        var foundEmbed: QuantizedEmbedding?
        for (name, module) in baseModel.namedModules() {
            if name.hasSuffix("lm_head") { return nil }
            if foundEmbed == nil, name.hasSuffix("embed_tokens") || name.hasSuffix("embeddings"), let qEmb = module as? QuantizedEmbedding {
                foundEmbed = qEmb
            }
        }
        guard let qEmb = foundEmbed, qEmb.mode == .affine, qEmb.bits == 4, let biases = qEmb.biases else {
            return nil
        }
        let proxy = QuantizedLinear(
            weight: qEmb.weight, bias: nil, scales: qEmb.scales, biases: biases,
            groupSize: qEmb.groupSize, bits: qEmb.bits, mode: .affine
        )
        guard SmallMQuantizedMatmul.fits(proxy) else { return nil }
        return SmallMQuantizedLinear(replacing: proxy)
    }

    private static func castFloat32NormWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights
        for (key, value) in weights where value.dtype == .float32 {
            if key.hasSuffix("norm.weight") || key.contains("layernorm") {
                out[key] = value.asType(.bfloat16)
            }
        }
        return out
    }
}

extension DFlashSidecarAdapter {
    static func attachTargetConfiguration(_ config: DFlash2Config, to target: any LanguageModel) {
        let baseTarget = (target as? DFlashAuxTargetModel)?.inner ?? target
        if let q4 = baseTarget as? Qwen4Model { q4.dflashTargetLayerIds = config.targetLayerIds }
        if let q4Exp = baseTarget as? Qwen4ExpModel {
            q4Exp.dflashTargetLayerIds = config.targetLayerIds
            q4Exp.dflashTapStyle = config.tapStyle
        }
        if let ink = baseTarget as? Inkling2Model { ink.dflashTargetLayerIds = config.targetLayerIds }
        if let nemotron = baseTarget as? NemotronLightningModel {
            nemotron.dflashTargetLayerIds = config.targetLayerIds
            nemotron.dflashTapStyle = config.tapStyle
        }
        if let glimmer = baseTarget as? MuseGlimmerTextModel {
            glimmer.dflashTargetLayerIds = config.targetLayerIds
            glimmer.dflashTapStyle = config.tapStyle
        }
    }

    private static func parseDFlashConfig(
        data: Data, directory: URL, target: any LanguageModel, subdirName: String
    ) throws -> (config: DFlash2Config, confidenceConfig: UzuConfidenceHeadConfig?) {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw MTPSidecarError.malformed("\(subdirName)/config.json is not a JSON object")
        }
        guard DFlash2GlimmerLoader.isDFlash2DraftJSON(root) else {
            throw MTPSidecarError.malformed("\(subdirName)/config.json is not a DFlash2 draft configuration")
        }
        let dflashDict = (root["dflash_config"] as? [String: Any])
            ?? (root["draft_config"] as? [String: Any])
            ?? root
        let hidden = try firstExactInt([(dflashDict, "hidden_size"), (dflashDict, "model_dim"), (root, "hidden_size")])
            ?? inferredTargetHiddenSize(target, directory: directory)
        let layers = try firstExactInt([(dflashDict, "num_hidden_layers"), (dflashDict, "num_draft_layers"), (root, "num_hidden_layers")])
            ?? (dflashDict["layer_configs"] as? [Any])?.count ?? 1
        let heads = try firstExactInt([(dflashDict, "num_attention_heads"), (root, "num_attention_heads")]) ?? max(1, hidden / 64)
        let kvHeads = try firstExactInt([(dflashDict, "num_key_value_heads"), (root, "num_key_value_heads")]) ?? heads
        let blockSize = try firstExactInt([(dflashDict, "block_size"), (root, "block_size")]) ?? 8
        let maskTokenId = try firstExactInt([(dflashDict, "mask_token_id"), (root, "mask_token_id")]) ?? 0
        do {
            try DFlash2GlimmerLoader.validateDimensions(
                hidden: hidden, layers: layers, heads: heads, block: blockSize, mask: maskTokenId, path: "\(subdirName)/config.json"
            )
        } catch { throw MTPSidecarError.malformed(error.localizedDescription) }
        let intermediate = try firstExactInt([(dflashDict, "intermediate_size"), (dflashDict, "hidden_dim"), (root, "intermediate_size")])
            ?? (hidden * 2)
        let targetGeo = DFlash2TargetGeometry.from(target: target)
        let layerIds = try parsedTargetLayerIds(dflashDict: dflashDict, root: root, targetLayers: targetGeo?.numLayers)
        var cfg = DFlash2Config(
            hiddenSize: hidden, numHiddenLayers: layers, numAttentionHeads: heads,
            blockSize: blockSize, maskTokenId: maskTokenId, targetLayerIds: layerIds)
        cfg.targetHiddenSize = try firstExactInt([(dflashDict, "target_hidden_size"), (root, "target_hidden_size")]) ?? inferredTargetHiddenSize(target, directory: directory)
        cfg.numKeyValueHeads = kvHeads
        cfg.intermediateSize = intermediate
        do {
            try DFlash2GlimmerLoader.applyMLXOptionalFields(&cfg, dflash: dflashDict, root: root, path: "\(subdirName)/config.json")
            try DFlash2GlimmerLoader.validateGeometry(cfg, targetGeometry: targetGeo, path: "\(subdirName)/config.json")
        } catch {
            throw MTPSidecarError.malformed(error.localizedDescription)
        }
        let confidenceCfg: UzuConfidenceHeadConfig? = if let rawConf = root["confidence_head_config"],
            let confData = try? JSONSerialization.data(withJSONObject: rawConf) {
            try? JSONDecoder().decode(UzuConfidenceHeadConfig.self, from: confData)
        } else { nil }
        return (cfg, confidenceCfg)
    }

    private static func parsedTargetLayerIds(
        dflashDict: [String: Any], root: [String: Any], targetLayers: Int?
    ) throws(MTPSidecarError) -> [Int] {
        do {
            let hasExplicit = (dflashDict["target_layer_ids"] != nil && !(dflashDict["target_layer_ids"] is NSNull))
                || (root["target_layer_ids"] != nil && !(root["target_layer_ids"] is NSNull))
            let raw = hasExplicit
                ? try DFlash2GlimmerLoader.reqJSONIntArray([(dflashDict, "target_layer_ids"), (root, "target_layer_ids")], "target_layer_ids", "config.json")
                : [0]
            return try DFlash2TapNormalization.validateHFTaps(raw, targetLayerCount: targetLayers)
        } catch {
            throw .malformed(error.localizedDescription)
        }
    }

    private static func inferredTargetHiddenSize(_ target: any LanguageModel, directory: URL) -> Int {
        let baseTarget = (target as? DFlashAuxTargetModel)?.inner ?? target
        if let q4 = baseTarget as? Qwen4Model { return q4.configuration.hiddenSize }
        if let q4Exp = baseTarget as? Qwen4ExpModel { return q4Exp.configuration.base.hiddenSize }
        if let ink = baseTarget as? Inkling2Model { return ink.config.hiddenSize }
        if let nemotron = baseTarget as? NemotronLightningModel { return nemotron.configuration.hiddenSize }
        if let glimmer = baseTarget as? MuseGlimmerTextModel { return glimmer.configuration.hiddenSize }
        for (name, module) in baseTarget.namedModules() where name.hasSuffix("embed_tokens") || name.hasSuffix("embeddings") {
            if let qEmb = module as? QuantizedEmbedding {
                let packedDim = qEmb.weight.dim(-1)
                return (packedDim * 32) / max(1, qEmb.bits)
            }
            if let ggufEmb = module as? GGUFEmbedding {
                return ggufEmb.dimensions
            }
            if let emb = module as? Embedding {
                return emb.weight.dim(-1)
            }
        }
        if let cfg = ModelCache.config(at: directory) {
            if let text = cfg["text_config"] as? [String: Any], let h = text["hidden_size"] as? Int { return h }
            if let h = cfg["hidden_size"] as? Int { return h }
        }
        return 64
    }

    private static func loadConfidenceHead(config: UzuConfidenceHeadConfig, weights: [String: MLXArray]) -> UzuConfidenceHead? {
        guard let ew = weights["confidence_head.entry.weight"] ?? weights["confidence_head.entryWeights"],
              let eb = weights["confidence_head.entry.bias"] ?? weights["confidence_head.entryBiases"],
              let rw = weights["confidence_head.readout.weight"] ?? weights["confidence_head.readoutWeights"],
              let rb = weights["confidence_head.readout.bias"] ?? weights["confidence_head.readoutBias"]
        else { return nil }
        return UzuConfidenceHead(config: config, entryWeights: ew, entryBiases: eb, readoutWeights: rw, readoutBias: rb)
    }
}
