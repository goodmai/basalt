import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

extension DFlashSidecarAdapter {
    public func beginRequest(
        tokenIDs: [Int],
        resume: Int,
        state: inout MTPDrafterState,
        stash: DFlash2LineageStash
    ) -> DFlashLineageRestoreOutcome? {
        guard let ring = state.cache.first as? DFlashRingKVCache else { return nil }
        let outcome = stash.beginRequest(
            tokenIDs: tokenIDs,
            resume: resume,
            ringCache: ring
        ) { rows, fromPos in
            draftModel.projectContextRowsFromHiddenNorm(rows, startPos: fromPos, ringCache: ring)
        }
        state.nextPosition = ring.offset
        return outcome
    }

    static func applyWave7DFlashConfigFields(
        _ cfg: inout DFlash2Config,
        dflashDict: [String: Any],
        root: [String: Any]
    ) throws(MTPSidecarError) {
        let tapRaw = (dflashDict["tap_style"] as? String)
            ?? (dflashDict["tap"] as? String)
            ?? (root["tap_style"] as? String)
        if let tapRaw {
            if tapRaw == "block-input" || tapRaw == "block_input" {
                cfg.tapStyle = .blockInput
            } else if let style = DFlashTapStyle(rawValue: tapRaw) {
                cfg.tapStyle = style
            }
        }
        if let causal = try firstExactBool([(dflashDict, "causal_within_block"), (root, "causal_within_block")]) {
            cfg.causalWithinBlock = causal
        }
        if let convGroup = try firstExactInt([(dflashDict, "conv_group"), (dflashDict, "conv_group_size")]) {
            guard convGroup >= 1 else { throw .malformed("conv_group must be >= 1") }
            cfg.convGroupSize = convGroup
            cfg.useDynamicConv = true
        }
        if let useConv = try firstExactBool([(dflashDict, "use_dynamic_conv")]) {
            cfg.useDynamicConv = useConv
        }
        try applyRingWindowAndLayerTypes(&cfg, dflashDict: dflashDict, root: root)
        try applyCandidateSelectorFields(&cfg, dflashDict: dflashDict, root: root)
    }

    private static let supportedLayerTypes: Set<String> = ["sliding_attention", "full_attention"]
    private static let maxSupportedBlockSize = 1024

    private static func applyRingWindowAndLayerTypes(
        _ cfg: inout DFlash2Config,
        dflashDict: [String: Any],
        root: [String: Any]
    ) throws(MTPSidecarError) {
        let rawBlockSize = try firstExactInt([(dflashDict, "block_size"), (root, "block_size")]) ?? cfg.blockSize
        guard rawBlockSize >= 1, rawBlockSize <= maxSupportedBlockSize else {
            throw .malformed("block_size must be in 1...\(maxSupportedBlockSize)")
        }
        cfg.blockSize = rawBlockSize
        let hasExplicitWindow = try applyWindowField(&cfg, dflashDict: dflashDict, root: root)
        try applyRingSizeField(&cfg, dflashDict: dflashDict, root: root, hasExplicitWindow: hasExplicitWindow)
        try validateRingGeometry(cfg)
        if let layerTypes = try parseOptionalLayerTypes(dflashDict: dflashDict, root: root, expectedLayers: cfg.numHiddenLayers) {
            cfg.layerTypes = layerTypes
        }
    }

    private static func applyWindowField(
        _ cfg: inout DFlash2Config,
        dflashDict: [String: Any],
        root: [String: Any]
    ) throws(MTPSidecarError) -> Bool {
        let useSliding = try firstExactBool([(dflashDict, "use_sliding_window"), (root, "use_sliding_window")])
        let explicitWindow = try firstExactInt([
            (dflashDict, "attention_window"), (dflashDict, "window"), (root, "attention_window"),
        ])
        let slidingWindow = try firstExactInt([(dflashDict, "sliding_window"), (root, "sliding_window")])
        let maxWindow = DFlashRingKVCache.maxRingSize - 1
        let resolved = explicitWindow ?? (useSliding != false ? slidingWindow : nil)
        guard let window = resolved else { return false }
        guard window >= 1, window <= maxWindow else {
            throw .malformed("attention_window must be in 1...\(maxWindow)")
        }
        cfg.attentionWindow = window
        return true
    }

    private static func applyRingSizeField(
        _ cfg: inout DFlash2Config,
        dflashDict: [String: Any],
        root: [String: Any],
        hasExplicitWindow: Bool
    ) throws(MTPSidecarError) {
        let maxRing = DFlashRingKVCache.maxRingSize
        if let ringSize = try firstExactInt([(dflashDict, "ring_size"), (root, "ring_size")]) {
            guard ringSize >= 2, ringSize <= maxRing else {
                throw .malformed("ring_size must be in 2...\(maxRing)")
            }
            if hasExplicitWindow {
                guard ringSize > cfg.attentionWindow else {
                    throw .malformed("ring_size (\(ringSize)) must exceed attention_window (\(cfg.attentionWindow))")
                }
            } else {
                cfg.attentionWindow = min(cfg.attentionWindow, ringSize - 1)
            }
            cfg.ringSize = ringSize
            return
        }
        let reserve = max(16, cfg.blockSize)
        let (needed, overflow) = cfg.attentionWindow.addingReportingOverflow(reserve)
        guard !overflow, needed <= maxRing else {
            throw .malformed("attention_window + reserve exceeds maximum ring_size \(maxRing)")
        }
        cfg.ringSize = max(cfg.ringSize, needed)
    }

    private static func validateRingGeometry(_ cfg: DFlash2Config) throws(MTPSidecarError) {
        guard cfg.ringSize > cfg.attentionWindow, cfg.ringSize <= DFlashRingKVCache.maxRingSize else {
            throw .malformed("ring_size (\(cfg.ringSize)) is inconsistent with attention_window (\(cfg.attentionWindow))")
        }
        let kvHeads = max(1, cfg.numKeyValueHeads)
        let headDim = max(1, cfg.headDimOverride ?? (cfg.hiddenSize / max(1, cfg.numAttentionHeads)))
        let p1 = cfg.ringSize.multipliedReportingOverflow(by: kvHeads)
        let p2 = p1.partialValue.multipliedReportingOverflow(by: headDim)
        let p3 = cfg.ringSize.multipliedReportingOverflow(by: max(1, cfg.hiddenSize))
        guard !p1.overflow, !p2.overflow, !p3.overflow,
              p2.partialValue <= Int(Int32.max),
              p3.partialValue <= Int(Int32.max) else {
            throw .malformed("ring_size exceeds MLX tensor dimension bounds")
        }
    }
}

extension DFlashSidecarAdapter {
    private static func parseOptionalLayerTypes(
        dflashDict: [String: Any],
        root: [String: Any],
        expectedLayers: Int
    ) throws(MTPSidecarError) -> [String]? {
        let raw = dflashDict["layer_types"] ?? root["layer_types"]
        guard let raw, !(raw is NSNull) else { return nil }
        guard let list = raw as? [Any] else {
            throw .malformed("layer_types must be an array of strings")
        }
        guard list.count == expectedLayers else {
            throw .malformed("layer_types count \(list.count) must match num_hidden_layers \(expectedLayers)")
        }
        var out: [String] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard let kind = item as? String, supportedLayerTypes.contains(kind) else {
                throw .malformed("layer_types entries must be 'sliding_attention' or 'full_attention'")
            }
            out.append(kind)
        }
        return out
    }

    private static func applyCandidateSelectorFields(
        _ cfg: inout DFlash2Config,
        dflashDict: [String: Any],
        root: [String: Any]
    ) throws(MTPSidecarError) {
        let explicit = try firstExactBool([(dflashDict, "use_candidate_selector"), (root, "use_candidate_selector")])
        if explicit == false {
            cfg.useCandidateSelector = false
            return
        }
        let selectorRank = try firstExactInt([(dflashDict, "selector_rank"), (root, "selector_rank")])
        let selectorTopK = try firstExactInt([(dflashDict, "selector_top_k"), (root, "selector_top_k")])
        let selectorVocab = try firstExactInt([
            (dflashDict, "selector_vocab_size"),
            (dflashDict, "draft_vocab_size"),
            (root, "draft_vocab_size"),
            (root, "vocab_size"),
        ])
        guard explicit == true || selectorRank != nil || selectorTopK != nil else { return }
        guard let rank = selectorRank, let vocab = selectorVocab else {
            throw .malformed("candidate_selector requires exact selector_rank and selector_vocab_size/draft_vocab_size")
        }
        let topK = selectorTopK ?? cfg.selectorTopK
        try DFlash2CandidateSelector.validateSpec(
            rank: rank,
            vocabSize: vocab,
            topK: topK,
            hiddenSize: cfg.hiddenSize
        )
        cfg.selectorRank = rank
        cfg.selectorTopK = topK
        cfg.selectorVocabSize = vocab
        cfg.useCandidateSelector = true
    }

    static func firstExactInt(_ sources: [([String: Any], String)]) throws(MTPSidecarError) -> Int? {
        for (dict, key) in sources {
            if let value = try parseOptionalExactInt(dict, key: key) {
                return value
            }
        }
        return nil
    }

    private static func firstExactBool(_ sources: [([String: Any], String)]) throws(MTPSidecarError) -> Bool? {
        for (dict, key) in sources {
            if let value = try parseOptionalExactBool(dict, key: key) {
                return value
            }
        }
        return nil
    }

    private static func parseOptionalExactInt(_ dict: [String: Any], key: String) throws(MTPSidecarError) -> Int? {
        guard let raw = dict[key], !(raw is NSNull) else { return nil }
        guard let num = raw as? NSNumber,
              CFGetTypeID(num) != CFBooleanGetTypeID(),
              !CFNumberIsFloatType(num) else {
            throw .malformed("Field \(key) must be an exact integer")
        }
        var value: Int64 = 0
        guard CFNumberGetValue(num, .sInt64Type, &value), let exact = Int(exactly: value) else {
            throw .malformed("Field \(key) must fit in Int")
        }
        return exact
    }

    private static func parseOptionalExactBool(_ dict: [String: Any], key: String) throws(MTPSidecarError) -> Bool? {
        guard let raw = dict[key], !(raw is NSNull) else { return nil }
        guard let num = raw as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else {
            throw .malformed("Field \(key) must be a boolean")
        }
        return num.boolValue
    }
}

extension DFlashSidecarAdapter {
    static func loadShortlistIfPresent(
        subDir: URL,
        rootDir: URL,
        target: any LanguageModel,
        requantizeBits: Int? = 8
    ) -> DraftShortlistVocabulary? {
        let candidates = [
            subDir.appending(component: "draft_vocab.bin"),
            rootDir.appending(component: "draft_vocab.bin"),
        ]
        guard let binURL = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            return nil
        }
        return loadShortlist(from: binURL, target: target, requantizeBits: requantizeBits)
    }

    static func loadShortlist(
        from binURL: URL,
        target: any LanguageModel,
        requantizeBits: Int? = 8
    ) -> DraftShortlistVocabulary? {
        let headSlot = target.namedModules().first { $0.0.hasSuffix("lm_head") && $0.1 is Linear }?.1 as? Linear
        let embedSlot = target.namedModules().first { $0.0.hasSuffix("embed_tokens") && $0.1 is Embedding }?.1 as? Embedding
        if let headSlot {
            guard let mask = try? DraftShortlistMask.loadBinaryUInt32(url: binURL, vocabSize: headSlot.weight.dim(0)),
                  let shortlist = try? DraftShortlistVocabulary(head: headSlot, mask: mask, sourcePath: binURL.path) else {
                return nil
            }
            if let bits = requantizeBits {
                let alreadyCompact = (shortlist.draftHead as? QuantizedLinear).map { $0.bits <= bits } ?? false
                if !alreadyCompact, let req = try? shortlist.requantizedHead(bits: bits, groupSize: 32) {
                    return req
                }
            }
            return shortlist
        }
        if let embedSlot {
            guard let mask = try? DraftShortlistMask.loadBinaryUInt32(url: binURL, vocabSize: embedSlot.weight.dim(0)),
                  let shortlist = try? DraftShortlistVocabulary(embedding: embedSlot, mask: mask, sourcePath: binURL.path) else {
                return nil
            }
            if let bits = requantizeBits {
                let alreadyCompact = (shortlist.draftHead as? QuantizedLinear).map { $0.bits <= bits } ?? false
                if !alreadyCompact, let req = try? shortlist.requantizedHead(bits: bits, groupSize: 32) {
                    return req
                }
            }
            return shortlist
        }
        return nil
    }
}
