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
    ) {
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
        if let window = (dflashDict["attention_window"] as? Int) ?? (dflashDict["window"] as? Int) {
            cfg.attentionWindow = max(1, window)
        }
        if let ringSize = dflashDict["ring_size"] as? Int {
            cfg.ringSize = max(2, ringSize)
        }
    }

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
