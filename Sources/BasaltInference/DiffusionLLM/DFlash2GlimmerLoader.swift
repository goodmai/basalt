import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public enum DFlash2GlimmerLoader {
    public static let maxHiddenSize = 65_536, maxIntermediateSize = 262_144, maxHiddenLayers = 128
    public static let maxAttentionHeads = 512, maxHeadDim = 1024, maxBlockSize = 1024
    public static let maxConfigBytes = 4 * 1024 * 1024, maxSingleTensorBytes = 512 * 1024 * 1024
    public static let maxDraftFileBytes: Int64 = 16 * 1024 * 1024 * 1024

    private static let draftArchitectures: Set<String> = ["DFlash2DraftModel", "MuseGlimmerAssistantModel"]
    private static let supportedLayerTypes: Set<String> = ["sliding_attention", "full_attention"]

    public static func isDFlash2DraftJSON(_ root: [String: Any]) -> Bool {
        if let archs = root["architectures"] as? [String], archs.contains(where: { draftArchitectures.contains($0) }) { return true }
        return root["dflash_config"] is [String: Any] || root["draft_config"] is [String: Any]
    }

    public static func parseMLXConfig(
        data: Data, targetGeometry: DFlash2TargetGeometry?, path: String = "config.json"
    ) throws(BasaltError) -> DFlash2Config {
        let obj: Any
        do { obj = try JSONSerialization.jsonObject(with: data) } catch {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid JSON: \(error.localizedDescription)")
        }
        guard let root = obj as? [String: Any], isDFlash2DraftJSON(root) else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected DFlash2DraftModel or dflash_config")
        }
        let dflash = (root["dflash_config"] as? [String: Any]) ?? (root["draft_config"] as? [String: Any]) ?? root
        let hidden = try reqJSONInt([(dflash, "hidden_size"), (dflash, "model_dim"), (root, "hidden_size")], "hidden_size", path)
        let layers = try reqJSONInt([(dflash, "num_hidden_layers"), (dflash, "num_draft_layers"), (root, "num_hidden_layers")], "num_hidden_layers", path)
        let heads = try reqJSONInt([(dflash, "num_attention_heads"), (root, "num_attention_heads")], "num_attention_heads", path)
        let kvHeads = try optJSONInt([(dflash, "num_key_value_heads"), (root, "num_key_value_heads")], path) ?? heads
        let inter = try reqJSONInt([(dflash, "intermediate_size"), (dflash, "hidden_dim"), (root, "intermediate_size")], "intermediate_size", path)
        let block = try reqJSONInt([(dflash, "block_size"), (root, "block_size")], "block_size", path)
        let mask = try reqJSONInt([(dflash, "mask_token_id"), (root, "mask_token_id")], "mask_token_id", path)
        let declaredLayers = try optJSONInt([(dflash, "num_target_layers"), (root, "num_target_layers")], path)
        if let declaredLayers, let actual = targetGeometry?.numLayers, declaredLayers != actual {
            throw .modelConfigurationInvalid(path: path, reason: "num_target_layers \(declaredLayers) != \(actual)")
        }
        let rawTaps = try reqJSONIntArray([(dflash, "target_layer_ids"), (root, "target_layer_ids")], "target_layer_ids", path)
        let taps = try DFlash2TapNormalization.validateHFTaps(rawTaps, targetLayerCount: targetGeometry?.numLayers ?? declaredLayers, path: path)
        try validateDimensions(hidden: hidden, layers: layers, heads: heads, block: block, mask: mask, path: path)
        var cfg = DFlash2Config(hiddenSize: hidden, numHiddenLayers: layers, numAttentionHeads: heads, blockSize: block, maskTokenId: mask, targetLayerIds: taps)
        cfg.targetHiddenSize = try optJSONInt([(dflash, "target_hidden_size"), (root, "target_hidden_size")], path) ?? targetGeometry?.hiddenSize ?? hidden
        (cfg.numKeyValueHeads, cfg.intermediateSize) = (kvHeads, inter)
        try applyMLXOptionalFields(&cfg, dflash: dflash, root: root, path: path)
        try validateGeometry(cfg, targetGeometry: targetGeometry, path: path)
        return cfg
    }

    public static func validateGeometry(_ cfg: DFlash2Config, targetGeometry: DFlash2TargetGeometry?, path: String) throws(BasaltError) {
        try validateDimensions(
            hidden: cfg.hiddenSize, layers: cfg.numHiddenLayers, heads: cfg.numAttentionHeads,
            block: cfg.blockSize, mask: cfg.maskTokenId, path: path
        )
        let ok = (1 ... maxHiddenSize).contains(cfg.targetHiddenSize) && (1 ... maxIntermediateSize).contains(cfg.intermediateSize)
            && (1 ... cfg.numAttentionHeads).contains(cfg.numKeyValueHeads) && cfg.numAttentionHeads.isMultiple(of: cfg.numKeyValueHeads)
        guard ok else { throw .modelConfigurationInvalid(path: path, reason: "DFlash2 geometry out of bounds") }
        let hd = cfg.headDimOverride ?? (cfg.hiddenSize / cfg.numAttentionHeads)
        guard (2 ... maxHeadDim).contains(hd), hd.isMultiple(of: 2),
              cfg.rmsNormEps.isFinite, cfg.rmsNormEps > 0, cfg.ropeTheta.isFinite, cfg.ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid DFlash2 head_dim/eps/rope_theta")
        }
        let qProd = cfg.numAttentionHeads.multipliedReportingOverflow(by: hd)
        let fcProd = cfg.targetHiddenSize.multipliedReportingOverflow(by: cfg.auxFeatureCount)
        guard !qProd.overflow, !fcProd.overflow, fcProd.partialValue <= maxHiddenSize * DFlash2TapNormalization.maxTargetTaps else {
            throw .modelConfigurationInvalid(path: path, reason: "DFlash2 projection dimensions overflow")
        }
        try validateTargetAndExtras(cfg, targetGeometry: targetGeometry, path: path)
    }

    private static func validateTargetAndExtras(_ cfg: DFlash2Config, targetGeometry: DFlash2TargetGeometry?, path: String) throws(BasaltError) {
        if let targetGeometry {
            guard cfg.targetHiddenSize == targetGeometry.hiddenSize else {
                throw .modelConfigurationInvalid(path: path, reason: "target_hidden_size \(cfg.targetHiddenSize) != \(targetGeometry.hiddenSize)")
            }
            if let vocab = targetGeometry.vocabSize, cfg.maskTokenId >= vocab {
                throw .modelConfigurationInvalid(path: path, reason: "mask_token_id \(cfg.maskTokenId) >= vocab \(vocab)")
            }
        }
        if cfg.useDynamicConv, (cfg.convGroupSize < 1 || !cfg.hiddenSize.isMultiple(of: cfg.convGroupSize)) {
            throw .modelConfigurationInvalid(path: path, reason: "hidden_size not divisible by conv_group_size")
        }
        if cfg.useCandidateSelector {
            do { try DFlash2CandidateSelector.validateSpec(rank: cfg.selectorRank, vocabSize: cfg.selectorVocabSize, topK: cfg.selectorTopK, hiddenSize: cfg.hiddenSize) }
            catch { throw .modelConfigurationInvalid(path: path, reason: error.localizedDescription) }
        }
        let hd = cfg.headDimOverride ?? (cfg.hiddenSize / cfg.numAttentionHeads)
        let r1 = cfg.ringSize.multipliedReportingOverflow(by: cfg.numKeyValueHeads)
        let r2 = r1.partialValue.multipliedReportingOverflow(by: hd)
        let r3 = cfg.ringSize.multipliedReportingOverflow(by: cfg.hiddenSize)
        guard cfg.ringSize > cfg.attentionWindow, cfg.ringSize <= DFlashRingKVCache.maxRingSize,
              !r1.overflow, !r2.overflow, !r3.overflow, r2.partialValue <= Int(Int32.max), r3.partialValue <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(path: path, reason: "DFlash2 ring_size/attention_window invalid")
        }
    }
}

extension DFlash2GlimmerLoader {
    static func applyMLXOptionalFields(_ cfg: inout DFlash2Config, dflash: [String: Any], root: [String: Any], path: String) throws(BasaltError) {
        if let hd = try optJSONInt([(dflash, "head_dim"), (root, "head_dim")], path) { cfg.headDimOverride = hd }
        else if !cfg.hiddenSize.isMultiple(of: cfg.numAttentionHeads) {
            throw .modelConfigurationInvalid(path: path, reason: "Explicit head_dim required when hidden_size % heads != 0")
        }
        if let eps = try optJSONFloat([(dflash, "rms_norm_eps"), (root, "rms_norm_eps")], path) { cfg.rmsNormEps = eps }
        let rope = (dflash["rope_parameters"] as? [String: Any]) ?? (root["rope_parameters"] as? [String: Any])
        if let theta = try optJSONFloat([(dflash, "rope_theta"), (root, "rope_theta")] + (rope.map { [($0, "rope_theta")] } ?? []), path) { cfg.ropeTheta = theta }
        if let tap = (dflash["tap_style"] as? String) ?? (dflash["tap"] as? String) ?? (root["tap_style"] as? String) {
            if tap == "block-input" || tap == "block_input" { cfg.tapStyle = .blockInput }
            else if tap == "output" { cfg.tapStyle = .output }
            else { throw .modelConfigurationInvalid(path: path, reason: "Unsupported tap_style '\(tap)'") }
        }
        if let causal = try optJSONBool([(dflash, "causal_within_block"), (root, "causal_within_block"), (dflash, "is_causal"), (root, "is_causal")], path) {
            cfg.causalWithinBlock = causal
        }
        if let k = try optJSONInt([(dflash, "conv_kernel_size"), (root, "conv_kernel_size")], path), k != 2 {
            throw .modelConfigurationInvalid(path: path, reason: "Unsupported conv_kernel_size \(k)")
        }
        let useConv = try optJSONBool([(dflash, "use_dynamic_conv"), (root, "use_dynamic_conv")], path)
        if let grp = try optJSONInt([(dflash, "conv_group_size"), (dflash, "conv_group"), (root, "conv_group_size")], path) {
            (cfg.convGroupSize, cfg.useDynamicConv) = (grp, useConv ?? true)
        } else if let useConv { cfg.useDynamicConv = useConv }
        try applyMLXWindowAndSelector(&cfg, dflash: dflash, root: root, path: path)
    }

    private static func applyMLXWindowAndSelector(_ cfg: inout DFlash2Config, dflash: [String: Any], root: [String: Any], path: String) throws(BasaltError) {
        let useSWA = try optJSONBool([(dflash, "use_sliding_window"), (root, "use_sliding_window")], path)
        var win = try optJSONInt([(dflash, "attention_window"), (dflash, "window"), (root, "attention_window")], path)
        if win == nil, useSWA != false {
            win = try optJSONInt([(dflash, "sliding_window"), (root, "sliding_window")], path)
        }
        if let win {
            guard win >= 1, win < DFlashRingKVCache.maxRingSize else { throw .modelConfigurationInvalid(path: path, reason: "Invalid window \(win)") }
            cfg.attentionWindow = win
        }
        if let ring = try optJSONInt([(dflash, "ring_size"), (root, "ring_size")], path) {
            guard ring >= 2, ring <= DFlashRingKVCache.maxRingSize else { throw .modelConfigurationInvalid(path: path, reason: "Invalid ring_size \(ring)") }
            if win == nil { cfg.attentionWindow = min(cfg.attentionWindow, ring - 1) }
            cfg.ringSize = ring
        } else if let win {
            try reserveWindow(&cfg, window: win, path: path)
        }
        if let rawTypes = dflash["layer_types"] ?? root["layer_types"], !(rawTypes is NSNull) {
            guard let list = rawTypes as? [String], list.count == cfg.numHiddenLayers, list.allSatisfy({ supportedLayerTypes.contains($0) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid layer_types")
            }
            cfg.layerTypes = list
        }
        try applyMLXSelector(&cfg, dflash: dflash, root: root, path: path)
    }

    private static func applyMLXSelector(_ cfg: inout DFlash2Config, dflash: [String: Any], root: [String: Any], path: String) throws(BasaltError) {
        let explicit = try optJSONBool([(dflash, "use_candidate_selector"), (root, "use_candidate_selector")], path)
        if explicit == false { cfg.useCandidateSelector = false; return }
        let rank = try optJSONInt([(dflash, "selector_rank"), (root, "selector_rank")], path)
        let topK = try optJSONInt([(dflash, "selector_top_k"), (root, "selector_top_k")], path)
        guard explicit == true || rank != nil || topK != nil else { return }
        let vocab = try optJSONInt([(dflash, "selector_vocab_size"), (dflash, "draft_vocab_size"), (root, "draft_vocab_size"), (root, "vocab_size")], path)
        guard let rank, let vocab else { throw .modelConfigurationInvalid(path: path, reason: "selector requires rank and vocab") }
        (cfg.selectorRank, cfg.selectorTopK, cfg.selectorVocabSize, cfg.useCandidateSelector) = (rank, topK ?? cfg.selectorTopK, vocab, true)
    }
}

extension DFlash2GlimmerLoader {
    private static let ggufGlobalMap: [String: String] = [
        "fc.weight": "fc.weight", "enc.output_norm.weight": "hidden_norm.weight", "output_norm.weight": "norm.weight",
        "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
        "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
        "selector_successor.weight": "candidate_selector.successor_codebook",
    ]
    private static let ggufLayerMap: [String: String] = [
        "attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight", "ffn_down.weight": "mlp.down_proj.weight",
        "attn_conv_base": "attention_conv.base_kernel", "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
        "ffn_conv_base": "mlp_conv.base_kernel", "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
    ]

    public static func mapGGUFTensorName(_ raw: String) -> String? {
        if let mapped = ggufGlobalMap[raw] { return mapped }
        let parts = raw.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let idx = Int(parts[1]), idx >= 0, String(idx) == parts[1],
              let suffix = ggufLayerMap[String(parts[2])] else { return nil }
        return "layers.\(idx).\(suffix)"
    }

    public static func parseGGUFConfig(
        metadata: [String: GGUFValue], tensors: [GGUFTensor], targetGeometry: DFlash2TargetGeometry?, path: String = "dflash.gguf"
    ) throws(BasaltError) -> DFlash2Config {
        guard case .string("dflash") = metadata["general.architecture"] else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF general.architecture must be 'dflash'")
        }
        let layers = try reqGGUFInt(metadata, "dflash.block_count", path)
        let hidden = try reqGGUFInt(metadata, "dflash.embedding_length", path)
        let inter = try reqGGUFInt(metadata, "dflash.feed_forward_length", path)
        let heads = try reqGGUFInt(metadata, "dflash.attention.head_count", path)
        let kvHeads = try optGGUFInt(metadata, "dflash.attention.head_count_kv", path) ?? heads
        let block = try reqGGUFInt(metadata, "dflash.block_size", path)
        let mask = try reqGGUFInt(metadata, "tokenizer.ggml.mask_token_id", path)
        let taps = try DFlash2TapNormalization.normalizeGGUFTaps(try reqGGUFIntArray(metadata, "dflash.target_layers", path), targetLayerCount: targetGeometry?.numLayers, path: path)
        try validateDimensions(hidden: hidden, layers: layers, heads: heads, block: block, mask: mask, path: path)
        var cfg = DFlash2Config(hiddenSize: hidden, numHiddenLayers: layers, numAttentionHeads: heads, blockSize: block, maskTokenId: mask, targetLayerIds: taps)
        (cfg.numKeyValueHeads, cfg.intermediateSize, cfg.tapStyle) = (kvHeads, inter, .blockInput)
        try applyGGUFMeta(&cfg, metadata: metadata, tensors: tensors, targetGeometry: targetGeometry, path: path)
        try validateGeometry(cfg, targetGeometry: targetGeometry, path: path)
        return cfg
    }

    private static func applyGGUFMeta(
        _ cfg: inout DFlash2Config, metadata: [String: GGUFValue], tensors: [GGUFTensor], targetGeometry: DFlash2TargetGeometry?, path: String
    ) throws(BasaltError) {
        if let keyLen = try optGGUFInt(metadata, "dflash.attention.key_length", path) {
            if let valLen = try optGGUFInt(metadata, "dflash.attention.value_length", path), valLen != keyLen {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF key_length != value_length")
            }
            cfg.headDimOverride = keyLen
        } else if !cfg.hiddenSize.isMultiple(of: cfg.numAttentionHeads) {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF key_length required")
        }
        if let cVal = metadata["dflash.attention.causal"] {
            guard case .bool(let c) = cVal else { throw .modelConfigurationInvalid(path: path, reason: "causal must be bool") }
            cfg.causalWithinBlock = c
        }
        if let theta = try optGGUFFloat(metadata, "dflash.rope.freq_base", path) { cfg.ropeTheta = theta }
        if let eps = try optGGUFFloat(metadata, "dflash.attention.layer_norm_rms_epsilon", path) { cfg.rmsNormEps = eps }
        if let k = try optGGUFInt(metadata, "dflash.conv_kernel_size", path), k != 2 { throw .modelConfigurationInvalid(path: path, reason: "Unsupported conv_kernel_size \(k)") }
        if let grp = try optGGUFInt(metadata, "dflash.conv_group_size", path) { (cfg.convGroupSize, cfg.useDynamicConv) = (grp, true) }
        try applyGGUFWindow(&cfg, metadata: metadata, path: path)
        try applyGGUFSelector(&cfg, metadata: metadata, tensors: tensors, targetGeometry: targetGeometry, path: path)
    }

    private static func applyGGUFWindow(_ cfg: inout DFlash2Config, metadata: [String: GGUFValue], path: String) throws(BasaltError) {
        if let win = try optGGUFInt(metadata, "dflash.attention.sliding_window", path) {
            guard win >= 1, win < DFlashRingKVCache.maxRingSize else { throw .modelConfigurationInvalid(path: path, reason: "Invalid window \(win)") }
            cfg.attentionWindow = win
            try reserveWindow(&cfg, window: win, path: path)
        }
        guard let pVal = metadata["dflash.attention.sliding_window_pattern"] else { return }
        guard case .array(let items) = pVal, items.count == cfg.numHiddenLayers else { throw .modelConfigurationInvalid(path: path, reason: "sliding_window_pattern length mismatch") }
        var types: [String] = []
        for item in items {
            guard case .bool(let isSWA) = item else { throw .modelConfigurationInvalid(path: path, reason: "sliding_window_pattern must be bools") }
            types.append(isSWA ? "sliding_attention" : "full_attention")
        }
        cfg.layerTypes = types
    }

    private static func applyGGUFSelector(
        _ cfg: inout DFlash2Config, metadata: [String: GGUFValue], tensors: [GGUFTensor], targetGeometry: DFlash2TargetGeometry?, path: String
    ) throws(BasaltError) {
        let rank = try optGGUFInt(metadata, "dflash.selector_rank", path), topK = try optGGUFInt(metadata, "dflash.selector_top_k", path)
        if rank != nil || topK != nil {
            let predV = tensors.first { $0.name == "selector_predecessor.weight" && $0.dims.count == 2 }?.dims[1]
            let tokV: Int? = if case .array(let toks) = metadata["tokenizer.ggml.tokens"], !toks.isEmpty { toks.count } else { nil }
            guard let rank, let vocab = predV ?? tokV else { throw .modelConfigurationInvalid(path: path, reason: "GGUF selector missing rank/vocab") }
            (cfg.selectorRank, cfg.selectorTopK, cfg.selectorVocabSize, cfg.useCandidateSelector) = (rank, topK ?? cfg.selectorTopK, vocab, true)
        }
        if let fc = tensors.first(where: { $0.name == "fc.weight" }), fc.dims.count == 2, fc.dims[0] > 0, fc.dims[0].isMultiple(of: cfg.auxFeatureCount) {
            cfg.targetHiddenSize = fc.dims[0] / cfg.auxFeatureCount
        } else if let targetGeometry { cfg.targetHiddenSize = targetGeometry.hiddenSize }
    }

    private static func ggufIntValue(_ raw: GGUFValue, _ key: String, _ path: String) throws(BasaltError) -> Int {
        switch raw {
        case .uint(let u): guard let v = Int(exactly: u) else { throw .modelConfigurationInvalid(path: path, reason: "GGUF '\(key)' overflow") }; return v
        case .int(let i): guard let v = Int(exactly: i) else { throw .modelConfigurationInvalid(path: path, reason: "GGUF '\(key)' overflow") }; return v
        default: throw .modelConfigurationInvalid(path: path, reason: "GGUF '\(key)' must be integer")
        }
    }
    private static func optGGUFInt(_ m: [String: GGUFValue], _ k: String, _ p: String) throws(BasaltError) -> Int? {
        guard let raw = m[k] else { return nil }; return try ggufIntValue(raw, k, p)
    }
    private static func reqGGUFInt(_ m: [String: GGUFValue], _ k: String, _ p: String) throws(BasaltError) -> Int {
        guard let v = try optGGUFInt(m, k, p) else { throw .modelConfigurationInvalid(path: p, reason: "Missing GGUF '\(k)'") }
        return v
    }
    private static func reqGGUFIntArray(_ m: [String: GGUFValue], _ k: String, _ p: String) throws(BasaltError) -> [Int] {
        guard case .array(let items) = m[k] else { throw .modelConfigurationInvalid(path: p, reason: "Missing GGUF array '\(k)'") }
        var out: [Int] = []
        for item in items { out.append(try ggufIntValue(item, k, p)) }
        return out
    }
    private static func optGGUFFloat(_ m: [String: GGUFValue], _ k: String, _ p: String) throws(BasaltError) -> Float? {
        guard let raw = m[k] else { return nil }
        guard case .float(let d) = raw, d.isFinite, d > 0, Float(d).isFinite, Float(d) > 0 else {
            throw .modelConfigurationInvalid(path: p, reason: "GGUF '\(k)' must be finite positive float")
        }
        return Float(d)
    }
}

extension DFlash2GlimmerLoader {
    public static func loadFromGGUF(
        url: URL, rootDir: URL? = nil, target: any LanguageModel, useSmallM: Bool = false
    ) throws(BasaltError) -> (drafter: any MTPDrafterModel, source: URL) {
        let verified = try verifiedRegularFileWithSize(url, rootDir: rootDir, minBytes: 24).url
        let gguf = try GGUFFile(url: verified)
        guard gguf.gyroTrellisTensors.isEmpty, gguf.ikLlamaTensors.isEmpty else {
            throw .weightsCorrupted(path: url.path, reason: "Unsupported trellis/ik_llama tensors in DFlash GGUF")
        }
        let cfg = try parseGGUFConfig(metadata: gguf.metadata, tensors: gguf.tensors, targetGeometry: DFlash2TargetGeometry.from(target: target), path: url.path)
        let entries = try validateGGUFTensors(gguf.tensors, config: cfg, path: url.path)
        let draft = DFlash2DraftModel(cfg)
        try installNativeProjections(entries, in: draft)
        let decoded = try decodeGGUFWeights(gguf: gguf, entries: entries, config: cfg)
        if let pQ4 = decoded.predQ4, let sQ4 = decoded.succQ4, let sel = draft.candidateSelector {
            sel.setQ4Codebooks(predecessorQ4: pQ4, successorQ4: sQ4)
        }
        do {
            try MTPSidecar.validateQuantizedWeights(in: draft, weights: decoded.weights)
            FlintModel.quantizeModulesMatchingPackedWeights(in: draft, weights: decoded.weights)
            try draft.update(parameters: ModuleParameters.unflattened(decoded.weights), verify: [.all])
        } catch { throw .weightsCorrupted(path: url.path, reason: "DFlash2 GGUF apply failed: \(error.localizedDescription)") }
        eval(draft)
        Stream.defaultStream.synchronize()
        return finalizeDrafter(draft: draft, source: url, target: target, useSmallM: useSmallM)
    }

    static func validateGGUFTensors(_ tensors: [GGUFTensor], config: DFlash2Config, path: String) throws(BasaltError) -> [(tensor: GGUFTensor, mapped: String)] {
        let shapes = expectedGGUFShapes(config)
        var rawSeen = Set<String>(), mappedSeen = Set<String>(), result: [(GGUFTensor, String)] = [], total: Int64 = 0
        for tensor in tensors {
            guard rawSeen.insert(tensor.name).inserted else { throw .weightsCorrupted(path: path, reason: "Duplicate GGUF tensor '\(tensor.name)'") }
            guard let mapped = mapGGUFTensorName(tensor.name) else { throw .weightsCorrupted(path: path, reason: "Unsupported GGUF tensor '\(tensor.name)'") }
            guard mappedSeen.insert(mapped).inserted else { throw .weightsCorrupted(path: path, reason: "Duplicate mapped tensor '\(mapped)'") }
            guard tensor.byteCount > 0, tensor.byteCount <= maxSingleTensorBytes else { throw .weightsCorrupted(path: path, reason: "Tensor '\(tensor.name)' exceeds cap") }
            let (next, ov) = total.addingReportingOverflow(Int64(tensor.byteCount))
            guard !ov, next <= maxDraftFileBytes else { throw .weightsCorrupted(path: path, reason: "GGUF total bytes exceed cap") }
            total = next
            try checkGGUFShape(tensor, mapped: mapped, shapes: shapes, config: config, path: path)
            result.append((tensor, mapped))
        }
        guard mappedSeen.contains("fc.weight") else { throw .weightsCorrupted(path: path, reason: "Missing fc.weight") }
        return result
    }

    private static func expectedGGUFShapes(_ cfg: DFlash2Config) -> (global: [String: [Int]], layer: [String: [Int]]) {
        let (h, hd) = (cfg.hiddenSize, cfg.toLayerConfig().headDim)
        let (qDim, kvDim) = (cfg.numAttentionHeads * hd, cfg.numKeyValueHeads * hd)
        let global: [String: [Int]] = [
            "fc.weight": [cfg.targetHiddenSize * cfg.auxFeatureCount, h], "hidden_norm.weight": [h], "norm.weight": [h],
            "candidate_selector.predecessor_codebook": cfg.useCandidateSelector ? [cfg.selectorRank, cfg.selectorVocabSize] : [],
            "candidate_selector.successor_codebook": cfg.useCandidateSelector ? [cfg.selectorRank, cfg.selectorVocabSize] : [],
            "candidate_selector.hidden_projection.weight": cfg.useCandidateSelector ? [h, cfg.selectorRank] : [],
        ]
        let convProj = cfg.useDynamicConv ? [h, 4 * (h / cfg.convGroupSize)] : []
        let layer: [String: [Int]] = [
            "self_attn.q_proj.weight": [h, qDim], "self_attn.k_proj.weight": [h, kvDim], "self_attn.v_proj.weight": [h, kvDim],
            "self_attn.o_proj.weight": [qDim, h], "mlp.gate_proj.weight": [h, cfg.intermediateSize], "mlp.up_proj.weight": [h, cfg.intermediateSize],
            "mlp.down_proj.weight": [cfg.intermediateSize, h], "self_attn.q_norm.weight": [hd], "self_attn.k_norm.weight": [hd],
            "input_layernorm.weight": [h], "post_attention_layernorm.weight": [h],
            "attention_conv.kernel_projection.weight": convProj, "mlp_conv.kernel_projection.weight": convProj,
        ]
        return (global, layer)
    }

    private static func checkGGUFShape(
        _ tensor: GGUFTensor, mapped: String, shapes: (global: [String: [Int]], layer: [String: [Int]]), config: DFlash2Config, path: String
    ) throws(BasaltError) {
        if let exp = shapes.global[mapped] {
            guard tensor.dims == exp else { throw .modelConfigurationInvalid(path: path, reason: "GGUF '\(tensor.name)' shape \(tensor.dims) != \(exp)") }
            return
        }
        let parts = mapped.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "layers", let idx = Int(parts[1]), (0 ..< config.numHiddenLayers).contains(idx) else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF layer out of range in '\(tensor.name)'")
        }
        let suffix = String(parts[2])
        if suffix.hasSuffix(".base_kernel") {
            let h = config.hiddenSize
            guard config.useDynamicConv, tensor.dims == [h, 2, 2] || tensor.dims == [h, 2, 2, 1] else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid conv_base shape \(tensor.dims)")
            }
            return
        }
        if let exp = shapes.layer[suffix], tensor.dims != exp {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF '\(tensor.name)' shape \(tensor.dims) != \(exp)")
        }
    }

    static func usesRawQ4Codebooks(_ entries: [(tensor: GGUFTensor, mapped: String)], config: DFlash2Config) -> Bool {
        entries.first { $0.mapped == "candidate_selector.predecessor_codebook" }?.tensor.type == .q4_0
            && entries.first { $0.mapped == "candidate_selector.successor_codebook" }?.tensor.type == .q4_0
            && config.selectorRank.isMultiple(of: 32)
    }

    private static func decodeGGUFWeights(
        gguf: GGUFFile, entries: [(tensor: GGUFTensor, mapped: String)], config: DFlash2Config
    ) throws(BasaltError) -> (weights: [String: MLXArray], predQ4: MLXArray?, succQ4: MLXArray?) {
        var weights: [String: MLXArray] = [:], predQ4: MLXArray?, succQ4: MLXArray?
        let rawQ4 = usesRawQ4Codebooks(entries, config: config)
        for (tensor, mapped) in entries {
            if rawQ4 && (mapped == "candidate_selector.predecessor_codebook" || mapped == "candidate_selector.successor_codebook") {
                let raw = MLXArray(Array(gguf.payload(tensor)), [config.selectorVocabSize, (config.selectorRank / 32) * 18])
                weights[mapped] = raw
                if mapped.hasSuffix("predecessor_codebook") { predQ4 = raw } else { succQ4 = raw }
                continue
            }
            if tensor.dims.count == 2, mapped.hasSuffix(".weight"), tensor.rowLength.isMultiple(of: 32),
               let packed = try packQuantizedGGUF(gguf: gguf, tensor: tensor, mapped: mapped) {
                for (k, v) in packed { weights[k] = v }
                continue
            }
            weights[mapped] = decodeGGUFDense(gguf: gguf, tensor: tensor, mapped: mapped)
        }
        return (weights, predQ4, succQ4)
    }

    private static func packQuantizedGGUF(gguf: GGUFFile, tensor: GGUFTensor, mapped: String) throws(BasaltError) -> [String: MLXArray]? {
        if usesNativeProjection(tensor, mapped: mapped) {
            let shape = [tensor.dims[1], tensor.byteCount / tensor.dims[1]]
            return [mapped: MLXArray(gguf.payload(tensor), shape, dtype: .uint8)]
        }
        let base = String(mapped.dropLast(".weight".count))
        if tensor.type == .q4_0 {
            let q4 = DFlash2PackLoader.convertQ4_0ToAffine4Bit(slice: gguf.payload(tensor), rows: tensor.dims[1], cols: tensor.dims[0], scaleDType: .bfloat16)
            return ["\(base).weight": q4.weight, "\(base).scales": q4.scales, "\(base).biases": q4.biases]
        }
        if tensor.type == .q8_0 {
            let q8 = try MTPSidecar.packGGUFQ8_0ToMLX(gguf.payload(tensor), dims: tensor.dims)
            return ["\(base).weight": q8.weight, "\(base).scales": q8.scales, "\(base).biases": q8.biases]
        }
        return nil
    }

    private static func decodeGGUFDense(gguf: GGUFFile, tensor: GGUFTensor, mapped: String) -> MLXArray {
        let dims = tensor.dims.count == 4 && tensor.dims[3] == 1 ? Array(tensor.dims.prefix(3)) : tensor.dims
        let shape = dims.count == 1 ? [tensor.count] : Array(dims.reversed())
        switch tensor.type {
        case .bf16: return MLXArray(gguf.payload(tensor), shape, dtype: .bfloat16)
        case .f16: return MLXArray(gguf.payload(tensor), shape, dtype: .float16).asType(.bfloat16)
        case .f32: let arr = MLXArray(gguf.payload(tensor), shape, dtype: .float32); return mapped.hasSuffix(".base_kernel") ? arr : arr.asType(.bfloat16)
        default: return MLXArray(gguf.floats(tensor), shape).asType(.bfloat16)
        }
    }
}

extension DFlash2GlimmerLoader {
    public static func loadFromMLXDirectory(
        _ directory: URL, rootDir: URL? = nil, target: any LanguageModel, draftVocabURL: URL? = nil, useSmallM: Bool = false
    ) throws(BasaltError) -> (drafter: any MTPDrafterModel, source: URL) {
        let root = rootDir ?? directory
        let cfgURL = directory.appending(component: "config.json")
        let cfgData = try HubPathContainment.readContainedFile(cfgURL, under: root, maxBytes: maxConfigBytes)
        let cfg = try parseMLXConfig(data: cfgData, targetGeometry: DFlash2TargetGeometry.from(target: target), path: cfgURL.path)
        try preflightMLXShards(in: directory, rootDir: root, config: cfg)
        do {
            guard let loaded = try DFlashSidecarAdapter.loadFromDirectory(
                directory, rootDir: root, target: target, draftVocabURL: draftVocabURL, quantizeUnquantized: false, useSmallM: useSmallM
            ) else { throw BasaltError.modelConfigurationInvalid(path: directory.path, reason: "Missing config.json or safetensors shards") }
            return loaded
        } catch let basalt as BasaltError { throw basalt }
        catch { throw .weightsCorrupted(path: directory.path, reason: error.localizedDescription) }
    }

    public static func loadExplicitDrafter(
        path rawPath: String, target: any LanguageModel, useSmallM: Bool = false, cacheRoot: URL = ModelCache.root
    ) throws(BasaltError) -> (drafter: any MTPDrafterModel, source: URL) {
        let source = try resolveExplicitSource(rawPath, cacheRoot: cacheRoot)
        return try source.load(target: target, useSmallM: useSmallM)
    }

    static func resolveExplicitSource(_ rawPath: String, cacheRoot: URL) throws(BasaltError) -> GlimmerDraftSource {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0") else { throw .modelConfigurationInvalid(path: rawPath, reason: "Explicit draft path is empty") }
        let expanded = (trimmed as NSString).expandingTildeInPath
        let (resolved, isDir): (URL, Bool)
        if PosixIO.lstat(path: expanded) != nil {
            var dirFlag: ObjCBool = false; _ = FileManager.default.fileExists(atPath: expanded, isDirectory: &dirFlag)
            (resolved, isDir) = (URL(fileURLWithPath: expanded), dirFlag.boolValue)
        } else if let cached = resolveCachedGlimmerHFRepo(trimmed, cacheRoot: cacheRoot) {
            (resolved, isDir) = (cached, true)
        } else { throw .modelConfigurationInvalid(path: trimmed, reason: "Explicit DFlash2 draft '\(trimmed)' not found") }
        if isDir {
            if let gguf = discoverGGUFSidecar(in: resolved) { return .gguf(gguf, root: resolved) }
            return .mlx(resolved, root: resolved)
        }
        guard resolved.pathExtension.lowercased() == "gguf" else { throw .modelConfigurationInvalid(path: resolved.path, reason: "Explicit draft file must be .gguf or MLX directory") }
        return .gguf(resolved, root: nil)
    }

    static func resolveCachedGlimmerHFRepo(_ repoID: String, cacheRoot: URL = ModelCache.root) -> URL? {
        let parts = repoID.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." && !$0.contains("\0") }) else { return nil }
        if let mlxSnap = DFlash2PackLoader.resolveCachedHFRepo(repoID, cacheRoot: cacheRoot),
           HubPathContainment.isContainedOrHubBlob(mlxSnap.appending(component: "config.json"), under: mlxSnap) { return mlxSnap }
        let preferred = ModelCache.cacheDir(for: repoID, root: cacheRoot)
        if discoverGGUFSidecar(in: preferred) != nil { return preferred }
        let snaps = cacheRoot.appending(path: "models--\(parts[0])--\(parts[1])/snapshots")
        guard let entries = try? FileManager.default.contentsOfDirectory(at: snaps, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { return nil }
        return entries.sorted { $0.lastPathComponent > $1.lastPathComponent }.first { discoverGGUFSidecar(in: $0) != nil }
    }

    static func discoverGGUFSidecar(in directory: URL) -> URL? {
        guard ModelFitAnalyzer.isDirectory(at: directory),
              let items = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else { return nil }
        return items.filter {
            let n = $0.lastPathComponent.lowercased()
            return n.hasPrefix("dflash") && n.hasSuffix(".gguf") && HubPathContainment.isContainedOrHubBlob($0, under: directory)
        }.sorted { lhs, rhs in
            let r: (String) -> (Int, String) = { n in let l = n.lowercased(); return (l.contains("q4_0") ? 0 : (l.contains("q8_0") ? 1 : (l.contains("bf16") ? 2 : 3)), l) }
            return r(lhs.lastPathComponent) < r(rhs.lastPathComponent)
        }.first
    }
}

extension DFlash2GlimmerLoader {
    private static func preflightMLXShards(in directory: URL, rootDir: URL, config: DFlash2Config) throws(BasaltError) {
        let shards = try resolvedMLXShards(in: directory, rootDir: rootDir)
        var rawKeys = Set<String>(), canonKeys = Set<String>(), total: Int64 = 0
        for shard in shards {
            let (resolved, size) = try verifiedRegularFileWithSize(shard, rootDir: rootDir, minBytes: 8)
            guard case .success(let hdr) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else {
                throw .weightsCorrupted(path: shard.path, reason: "Malformed safetensors header")
            }
            for (k, info) in hdr.tensors {
                guard rawKeys.insert(k).inserted else { throw .weightsCorrupted(path: shard.path, reason: "Duplicate key '\(k)'") }
                if let s = DFlashSidecarAdapter.normalizeDFlashPath(k) {
                    let c = DFlashSidecarAdapter.canonicalizeSelectorCodebookKey(s)
                    guard canonKeys.insert(c).inserted else { throw .weightsCorrupted(path: shard.path, reason: "Duplicate canonical key '\(c)'") }
                    if (c == "candidate_selector.predecessor_codebook" || c == "candidate_selector.successor_codebook")
                        && (!config.useCandidateSelector || info.shape != [config.selectorVocabSize, config.selectorRank]) {
                        throw .modelConfigurationInvalid(path: shard.path, reason: "Codebook '\(k)' shape \(info.shape) invalid")
                    }
                }
                guard info.byteSpan <= maxSingleTensorBytes else { throw .weightsCorrupted(path: shard.path, reason: "Tensor '\(k)' exceeds cap") }
                let (next, ov) = total.addingReportingOverflow(Int64(info.byteSpan))
                guard !ov, next <= maxDraftFileBytes else { throw .weightsCorrupted(path: shard.path, reason: "Total safetensors bytes exceed cap") }
                total = next
            }
        }
    }

    static func resolvedMLXShards(in directory: URL, rootDir: URL) throws(BasaltError) -> [URL] {
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        if PosixIO.lstat(path: indexURL.path) != nil {
            let data = try HubPathContainment.readContainedFile(indexURL, under: rootDir, maxBytes: ModelFitAnalyzer.maxIndexFileBytes)
            guard let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let map = json["weight_map"] as? [String: String], !map.isEmpty else {
                throw .modelConfigurationInvalid(path: indexURL.path, reason: "Malformed model.safetensors.index.json")
            }
            var urls: [URL] = []
            for name in Set(map.values).sorted() {
                guard ModelFitAnalyzer.isPrimarySafetensorsShardName(name) else {
                    throw .modelConfigurationInvalid(path: indexURL.path, reason: "Unsafe shard '\(name)'")
                }
                urls.append(directory.appending(component: name))
            }
            return urls
        }
        let shards = ModelFitAnalyzer.safetensorsShards(in: directory)
        guard !shards.isEmpty, DFlash2PackLoader.isCompleteUnindexedShardSet(shards.map(\.lastPathComponent)) else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "Missing or incomplete safetensors shards")
        }
        return shards
    }

    static func verifiedRegularFileWithSize(_ url: URL, rootDir: URL?, minBytes: Int64) throws(BasaltError) -> (url: URL, size: Int64) {
        let checkRoot = rootDir ?? (!HubPathContainment.hubBlobsDirectories(for: url.deletingLastPathComponent()).isEmpty ? url.deletingLastPathComponent() : nil)
        let openPath: String
        if let checkRoot {
            guard HubPathContainment.isContainedOrHubBlob(url, under: checkRoot), let c = HubPathContainment.canonicalPath(url.path) else {
                throw .modelConfigurationInvalid(path: url.path, reason: "Draft path escapes snapshot root")
            }
            openPath = c
        } else { openPath = url.path }
        let desc = try PosixIO.openRegularReadOnly(path: openPath, allowSymlinks: false)
        let size = try desc.stat().st_size
        desc.close()
        guard size >= minBytes, size <= maxDraftFileBytes else { throw .modelConfigurationInvalid(path: url.path, reason: "Draft file size \(size) outside bounds") }
        return (URL(fileURLWithPath: openPath), size)
    }

    private static func finalizeDrafter(
        draft: DFlash2DraftModel, source: URL, target: any LanguageModel, useSmallM: Bool
    ) -> (drafter: any MTPDrafterModel, source: URL) {
        let adapter = DFlashSidecarAdapter(draftModel: draft, targetHiddenSize: draft.config.targetHiddenSize)
        DFlashSidecarAdapter.attachTargetConfiguration(draft.config, to: target)
        if useSmallM && BasaltEnvironment.processValues["BASALT_DISABLE_SMALLM_KERNEL"] != "1" {
            SmallMQuantizedLinear.install(in: target)
            SmallMQuantizedLinear.install(in: draft)
        }
        let rewind = (target as? any SpeculativeCacheRewindModel)?.maximumNativeTargetCacheRewind ?? 0
        draft.setDraftCap(rewind > 0 ? min(draft.config.blockSize, rewind) : max(7, draft.config.blockSize))
        return (GreedyDraftingMTPDrafter(adapter, maximumBlockSize: rewind > 0 ? min(draft.config.blockSize, rewind + 1) : nil), source)
    }
}
