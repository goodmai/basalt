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
        if let causal = (dflashDict["causal_within_block"] as? Bool) ?? (root["causal_within_block"] as? Bool) {
            cfg.causalWithinBlock = causal
        }
        if let convGroup = (dflashDict["conv_group"] as? Int) ?? (dflashDict["conv_group_size"] as? Int) {
            cfg.convGroupSize = max(1, convGroup)
            cfg.useDynamicConv = true
        }
        if let useConv = dflashDict["use_dynamic_conv"] as? Bool {
            cfg.useDynamicConv = useConv
        }
        let useSliding = (dflashDict["use_sliding_window"] as? Bool) ?? (root["use_sliding_window"] as? Bool)
        let explicitWindow = (dflashDict["attention_window"] as? Int)
            ?? (dflashDict["window"] as? Int)
            ?? (root["attention_window"] as? Int)
        let slidingWindow = (dflashDict["sliding_window"] as? Int) ?? (root["sliding_window"] as? Int)
        if let window = explicitWindow {
            cfg.attentionWindow = max(1, window)
        } else if useSliding != false, let slidingWindow, slidingWindow > 0 {
            cfg.attentionWindow = slidingWindow
        }
        if let ringSize = (dflashDict["ring_size"] as? Int) ?? (root["ring_size"] as? Int) {
            cfg.ringSize = max(2, ringSize)
        } else {
            cfg.ringSize = max(cfg.ringSize, cfg.attentionWindow + max(16, cfg.blockSize))
        }
        if let layerTypes = (dflashDict["layer_types"] as? [String]) ?? (root["layer_types"] as? [String]) {
            cfg.layerTypes = layerTypes
        }
        try applyCandidateSelectorFields(&cfg, dflashDict: dflashDict, root: root)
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

    private static func firstExactInt(_ sources: [([String: Any], String)]) throws(MTPSidecarError) -> Int? {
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
