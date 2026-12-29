import Foundation

public enum HYV4FlashQuantGroup: String, Codable, Sendable, Equatable, CaseIterable {
    case linearFP8Block128
    case moeInt4Group128
    case draftFP8BlockDFly
    case dflyLogitCorrectionInt4
    case preservedFP16OrFP32
    case engramStreamedTable
}

public struct HYV4FlashTensorHeaderSpec: Sendable, Equatable {
    public var name: String
    public var dtype: String
    public var shape: [Int]
    public var byteSize: Int64

    public init(name: String, dtype: String, shape: [Int], byteSize: Int64) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.byteSize = byteSize
    }
}

public struct HYV4FlashSliceAuditReport: Sendable, Equatable {
    public var totalTensors: Int = 0
    public var matchedTensors: Int = 0
    public var violations: [String] = []
    public var engramTotalBytes: Int64 = 0
    public var backboneTotalBytes: Int64 = 0
    public var dflyTotalBytes: Int64 = 0
    public var visionTotalBytes: Int64 = 0
    public var passed: Bool = true

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

public enum HYV4FlashConverterPolicyCore: Sendable {
    private static let protectedSubstrings: [String] = [
        "hc_attn_layer", "hc_mlp_layer", "hc_attn", "hc_mlp", "hc_head",
        "hc_base", "hc_fn", "hc_scale", "hc_pre",
        "learnable_sink_param", "learnable_sink",
        "engram_layer", "multi_head_embedding",
        "lm_head", "embed_tokens", "shared_head",
        "compressed_indexer", "e_score_correction_bias",
        "confidence_head", "mtp_fusion", "vision_tower",
    ]

    private static let tensorSuffixes: [String] = [
        ".weight_packed", ".weight_scale", ".weight_shape", ".global_scale",
        ".weight", ".scales", ".biases", ".bias",
    ]

    private static let dflyFP8Targets: Set<String> = [
        "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj",
        "self_attn.linear_gate", "self_attn.o_proj", "self_attn.q_b_proj",
    ]

    private static let dflyLCInt4Suffixes: [String] = [
        ".logit_correction.gate_proj", ".logit_correction.up_proj",
        ".logit_correction.down_proj", ".logit_correction.out_proj",
    ]

    private static let backboneFP8Targets: Set<String> = [
        "self_attn.linear_gate", "self_attn.o_proj", "self_attn.q_b_proj",
    ]

    private static let stackedMoERest: Set<String> = [
        "mlp.experts.gate_up_proj", "mlp.experts.down_proj",
        "mlp.experts.gate_up_proj_packed", "mlp.experts.gate_up_proj_scale",
        "mlp.experts.down_proj_packed", "mlp.experts.down_proj_scale",
    ]

    public static func isProtectedWeightKey(_ path: String) -> Bool {
        let lower = path.lowercased()
        if lower == "vit" || lower.hasPrefix("vit.") || lower.contains(".vit.")
            || lower.hasPrefix("visual.") || lower.contains(".visual.") {
            return true
        }
        if protectedSubstrings.contains(where: { lower.contains($0) }) { return true }
        let parts = stripTensorSuffix(lower).split(separator: ".")
        if parts.contains("router") || parts.contains("engram") { return true }
        return zip(parts, parts.dropFirst()).contains { ($0 == "mlp" || $0 == "moe") && $1 == "gate" }
    }

    public static func isBareStackedExpertKey(_ key: String) -> Bool {
        let parts = key.split(separator: ".")
        guard parts.count >= 2, parts[parts.count - 2] == "experts", let leaf = parts.last else {
            return false
        }
        return leaf == "gate_up_proj" || leaf == "down_proj"
            || leaf == "gate_up_proj_packed" || leaf == "down_proj_packed"
    }

    public static func classifyCompressedTensorsGroup(for key: String) -> HYV4FlashQuantGroup {
        let lower = key.lowercased()
        if lower.contains("multi_head_embedding") { return .engramStreamedTable }
        let stem = stripTensorSuffix(lower)
        if stem.contains("dfly_layers.") || stem.hasPrefix("dfly.") { return classifyDFlyGroup(stem: stem) }
        if stem.hasPrefix("vit.") || stem.hasPrefix("visual.") || stem.contains(".vit.")
            || stem == "lm_head" || stem.hasSuffix(".lm_head") || stem.contains("shared_head.head") {
            return .preservedFP16OrFP32
        }
        guard let parsed = parseIndexedSegment(in: stem, anchor: "layers") else {
            return .preservedFP16OrFP32
        }
        return classifyBackboneLayerGroup(layerIndex: parsed.index, rest: parsed.rest)
    }

    public static func classifyGGUFSidecar(filename: String) -> String? {
        let base = filename.split(whereSeparator: { $0 == "/" || $0 == "\\" }).last.map { String($0).lowercased() }
            ?? filename.lowercased()
        let isGGUF = base.hasSuffix(".gguf")
        if isGGUF && base.contains("mmproj") { return "vision_mmproj" }
        if isGGUF && base.contains("dfly") { return "dfly_drafter" }
        if base.contains("engram") { return "engram_table" }
        return nil
    }

    private static func classifyDFlyGroup(stem: String) -> HYV4FlashQuantGroup {
        if dflyLCInt4Suffixes.contains(where: { stem.hasSuffix($0) }) { return .dflyLogitCorrectionInt4 }
        if stem.hasSuffix("dfly_layers.lm_head") { return .draftFP8BlockDFly }
        guard let parsed = parseIndexedSegment(in: stem, anchor: "dfly_layers") else {
            return .preservedFP16OrFP32
        }
        return dflyFP8Targets.contains(parsed.rest) ? .draftFP8BlockDFly : .preservedFP16OrFP32
    }

    private static func classifyBackboneLayerGroup(layerIndex: Int, rest: String) -> HYV4FlashQuantGroup {
        if layerIndex == 42 { return .preservedFP16OrFP32 }
        if layerIndex > 0 && backboneFP8Targets.contains(rest) { return .linearFP8Block128 }
        if stackedMoERest.contains(rest) { return .moeInt4Group128 }
        if let exp = parseIndexedSegment(in: rest, anchor: "experts"),
           exp.rest == "down_proj" || exp.rest == "gate_proj" || exp.rest == "up_proj" {
            return .moeInt4Group128
        }
        return .preservedFP16OrFP32
    }

    static func stripTensorSuffix(_ lower: String) -> String {
        for suffix in tensorSuffixes where lower.hasSuffix(suffix) {
            return String(lower.dropLast(suffix.count))
        }
        return lower
    }

    static func parseIndexedSegment(in path: String, anchor: String) -> (index: Int, rest: String)? {
        let parts = path.split(separator: ".")
        guard let pos = parts.firstIndex(of: Substring(anchor)),
              pos + 2 < parts.count, let idx = Int(parts[pos + 1]) else { return nil }
        return (idx, parts[(pos + 2)...].joined(separator: "."))
    }
}

extension HYV4FlashConverterPolicyCore {
    public static func auditSafetensorsHeaders(
        _ headers: [HYV4FlashTensorHeaderSpec],
        config: HYV4FlashConfiguration
    ) -> HYV4FlashSliceAuditReport {
        var report = HYV4FlashSliceAuditReport()
        report.totalTensors = headers.count
        guard !headers.isEmpty else {
            report.violations = ["no safetensors headers provided"]
            report.passed = false
            return report
        }
        for header in headers {
            accumulateSubsystemBytes(header, into: &report)
            let before = report.violations.count
            verifyByteSizeAndDType(header, violations: &report.violations)
            let matched = verifyTensorContract(header, config: config, violations: &report.violations)
            if matched && report.violations.count == before { report.matchedTensors += 1 }
        }
        report.passed = report.violations.isEmpty
        return report
    }

    private static func accumulateSubsystemBytes(
        _ header: HYV4FlashTensorHeaderSpec,
        into report: inout HYV4FlashSliceAuditReport
    ) {
        let bytes = max(Int64(0), header.byteSize)
        let lower = header.name.lowercased()
        if lower.contains(".engram_layer.") || lower.contains("multi_head_embedding") {
            report.engramTotalBytes += bytes
        } else if lower.hasPrefix("vit.") || lower.hasPrefix("visual.") || lower.contains(".vision_tower.") {
            report.visionTotalBytes += bytes
        } else if lower.hasPrefix("dfly.") || lower.hasPrefix("dfly_layers.") || lower.contains(".dfly_layers.") {
            report.dflyTotalBytes += bytes
        } else {
            report.backboneTotalBytes += bytes
        }
    }

    private static func verifyByteSizeAndDType(
        _ header: HYV4FlashTensorHeaderSpec,
        violations: inout [String]
    ) {
        guard let width = dtypeByteWidth(header.dtype) else {
            violations.append("unsupported dtype '\(header.dtype)' for \(header.name)")
            return
        }
        guard header.byteSize > 0, header.shape.allSatisfy({ $0 > 0 }) else {
            violations.append("non-positive shape \(header.shape) or byteSize \(header.byteSize) for \(header.name)")
            return
        }
        var elements: Int64 = 1
        for dim in header.shape {
            let (next, overflow) = elements.multipliedReportingOverflow(by: Int64(dim))
            guard !overflow else {
                violations.append("shape element count overflow \(header.shape) for \(header.name)")
                return
            }
            elements = next
        }
        let (expectedBytes, byteOverflow) = elements.multipliedReportingOverflow(by: width)
        if byteOverflow || expectedBytes != header.byteSize {
            violations.append("byteSize mismatch for \(header.name): header=\(header.byteSize) expected=\(expectedBytes)")
        }
    }

    private static func dtypeByteWidth(_ raw: String) -> Int64? {
        switch raw.uppercased() {
        case "F64", "I64", "U64": 8
        case "F32", "I32", "U32": 4
        case "F16", "BF16", "I16", "U16": 2
        case "F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL": 1
        default: nil
        }
    }

    private static func verifyTensorContract(
        _ header: HYV4FlashTensorHeaderSpec,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        let name = header.name
        if name.hasPrefix("dfly.") || name.hasPrefix("model.dfly_layers.") || name.hasPrefix("dfly_layers.") {
            return verifyDFlyTensor(header, config: config, violations: &violations)
        }
        if name.hasPrefix("vit.") || name.hasPrefix("visual.") {
            return verifyVisionTensor(header, config: config, violations: &violations)
        }
        if let parsed = parseIndexedSegment(in: name, anchor: "layers") {
            return verifyBackboneLayer(header, layerIndex: parsed.index, rest: parsed.rest, config: config, violations: &violations)
        }
        return verifyTopLevelTensor(header, config: config, violations: &violations)
    }

    static func checkShape(_ header: HYV4FlashTensorHeaderSpec, expected: [Int], violations: inout [String]) {
        if header.shape != expected {
            violations.append("shape mismatch for \(header.name): got \(header.shape), expected \(expected)")
        }
    }

    static func ceilDiv(_ value: Int, _ divisor: Int) -> Int {
        divisor > 0 ? (value + divisor - 1) / divisor : value
    }
}

extension HYV4FlashConverterPolicyCore {
    private static func verifyTopLevelTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        let expected: [String: [Int]] = [
            "model.embed_tokens.weight": [config.vocabSize, config.hiddenSize],
            "lm_head.weight": [config.vocabSize, config.hiddenSize],
            "model.norm.weight": [config.hiddenSize],
            "model.hc_head.hc_head_base": [config.hcMult],
            "model.hc_head.hc_head_fn": [config.hcMult, config.hcMult * config.hiddenSize],
            "model.hc_head.hc_head_scale": [1],
        ]
        guard let shape = expected[header.name] else { return false }
        checkShape(header, expected: shape, violations: &violations)
        return true
    }

    private static func verifyDFlyTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        if let parsed = parseIndexedSegment(in: header.name, anchor: "dfly_layers") {
            if let dfly = config.dflyConfig, !(0 ..< dfly.numLayers).contains(parsed.index) {
                violations.append("dfly layer index \(parsed.index) out of bounds 0..<\(dfly.numLayers) for \(header.name)")
                return true
            }
            let hidden = config.hiddenSize
            var expected: [String: [Int]] = [
                "input_layernorm.weight": [hidden],
                "post_attention_layernorm.weight": [hidden],
            ]
            if let dfly = config.dflyConfig {
                expected["mlp.gate_proj.weight"] = [dfly.intermediateSize, hidden]
                expected["mlp.up_proj.weight"] = [dfly.intermediateSize, hidden]
                expected["mlp.down_proj.weight"] = [hidden, dfly.intermediateSize]
            }
            if let shape = expected[parsed.rest] {
                checkShape(header, expected: shape, violations: &violations)
                return true
            }
            return verifyProjection(
                header, rest: parsed.rest, heads: config.numAttentionHeads, config: config, violations: &violations
            )
        }
        guard (1 ... Int(Int32.max) / 2).contains(config.hiddenSize),
              (0 ... Int(Int32.max)).contains(config.dflyConfig?.logitCorrectionRank ?? 0) else {
            violations.append("invalid draft geometry for \(header.name)")
            return false
        }
        let shapes = draftHeadShapes(config)
        guard let shape = shapes.first(where: { header.name.hasSuffix("." + $0.key) })?.value else { return false }
        checkShape(header, expected: shape, violations: &violations)
        return true
    }

    private static func draftHeadShapes(_ config: HYV4FlashConfiguration) -> [String: [Int]] {
        let hidden = config.hiddenSize
        let draft = config.dflyConfig ?? HYV4FlashDFlyConfig()
        let width = draft.logitCorrectionIntermediateSize ?? hidden
        let rank = draft.enableLogitCorrection && draft.logitCorrectionNumSlots > 0 ? draft.logitCorrectionRank : 0
        let confidence = hidden + (draft.confidenceHeadWithLC ? rank : 0)
        return [
            "confidence_head.proj.weight": [1, confidence],
            "confidence_head.proj.bias": [1],
            "final_norm.weight": [hidden],
            "logit_correction.hidden_norm.weight": [hidden],
            "logit_correction.embed_norm.weight": [hidden],
            "logit_correction.down_proj.weight": [rank, width],
            "logit_correction.gate_proj.weight": [width, 2 * hidden],
            "logit_correction.up_proj.weight": [width, 2 * hidden],
            "logit_correction.out_proj.weight": [config.vocabSize, rank],
            "logit_correction.slot_scale": [draft.logitCorrectionNumSlots],
            "mtp_fusion.eh_proj.weight": [hidden, 2 * hidden],
            "mtp_fusion.enorm.weight": [hidden],
            "mtp_fusion.hnorm.weight": [hidden],
            "mtp_fusion.gate": [hidden],
            "mtp_fusion.gate1": [hidden],
            "mtp_fusion.gate2": [hidden],
        ]
    }

    private static func verifyVisionTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        guard let vis = config.visionConfig else { return false }
        if header.name.hasSuffix("patch_embedding.weight") {
            let oihw = [vis.hiddenSize, 3, vis.patchSize, vis.patchSize]
            let ohwi = [vis.hiddenSize, vis.patchSize, vis.patchSize, 3]
            if header.shape != oihw && header.shape != ohwi {
                violations.append("vision patch_embedding shape \(header.shape) matches neither OIHW \(oihw) nor OHWI \(ohwi)")
            }
            return true
        }
        if let parsed = parseIndexedSegment(in: header.name, anchor: "layers")
            ?? parseIndexedSegment(in: header.name, anchor: "blocks") {
            if !(0 ..< vis.numHiddenLayers).contains(parsed.index) {
                violations.append("vision layer index \(parsed.index) out of bounds 0..<\(vis.numHiddenLayers) for \(header.name)")
            }
            return true
        }
        return false
    }
}

extension HYV4FlashConverterPolicyCore {
    private static func verifyBackboneLayer(
        _ header: HYV4FlashTensorHeaderSpec,
        layerIndex: Int,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        guard (0 ..< config.numHiddenLayers).contains(layerIndex) else {
            violations.append("backbone layer index \(layerIndex) out of bounds 0..<\(config.numHiddenLayers) for \(header.name)")
            return true
        }
        if rest.hasPrefix("engram_layer.") {
            return verifyEngramTensor(header, layerIndex: layerIndex, rest: rest, config: config, violations: &violations)
        }
        if rest.hasPrefix("self_attn.") {
            return verifyAttentionTensor(header, layerIndex: layerIndex, rest: rest, config: config, violations: &violations)
        }
        if rest.hasPrefix("hc_attn_layer.") || rest.hasPrefix("hc_mlp_layer.") {
            return verifyIHCTensor(header, rest: rest, config: config, violations: &violations)
        }
        if rest.hasPrefix("mlp.") {
            return verifyMLPTensor(header, layerIndex: layerIndex, rest: rest, config: config, violations: &violations)
        }
        if rest == "input_layernorm.weight" || rest == "post_attention_layernorm.weight" {
            checkShape(header, expected: [config.hiddenSize], violations: &violations)
            return true
        }
        return false
    }

    private static func verifyEngramTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        layerIndex: Int,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        guard config.hasEngram(atLayer: layerIndex) else {
            let hint = config.engram?.rawLayerIDs.contains(layerIndex) == true
                ? " (1-based engram_layer_ids mismatch vs 0-based layer index)"
                : ""
            violations.append("engram_layer at 0-based layer \(layerIndex) is not configured\(hint): \(header.name)")
            return true
        }
        if rest == "engram_layer.multi_head_embedding.embedding.weight" {
            let expectedSub = config.engram.map { max(1, $0.nEmbedPerNgram / max(1, $0.nHeadPerNgram)) }
            if header.shape.count != 2 || (expectedSub != nil && header.shape[1] != expectedSub) {
                violations.append("engram embedding shape \(header.shape) mismatches subDim \(expectedSub ?? 0) for \(header.name)")
            }
        } else if rest == "engram_layer.value_proj.weight" || (rest.hasPrefix("engram_layer.key_projs.") && rest.hasSuffix(".weight")) {
            let expectedIn = config.engram.map { max(1, $0.maxNgramSize - 1) * $0.nEmbedPerNgram }
            if header.shape.count != 2 || header.shape[0] != config.hiddenSize
                || (expectedIn != nil && header.shape[1] != expectedIn) {
                violations.append("engram projection shape \(header.shape) expected [\(config.hiddenSize), \(expectedIn ?? 0)] for \(header.name)")
            }
        }
        return true
    }

    private static func verifyAttentionTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        layerIndex: Int,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        let heads = config.headsForLayer(layerIndex)
        if rest.hasPrefix("self_attn.compressed_indexer.") {
            if config.attentionTier(forLayer: layerIndex) != .deepseekSparseAttention {
                violations.append("compressed_indexer present on SWA layer \(layerIndex): \(header.name)")
            } else if rest == "self_attn.compressed_indexer.query_projection.weight", let ci = config.compressedIndexer {
                checkShape(header, expected: [ci.numHeads * ci.headDim, config.qLoraRank], violations: &violations)
            }
            return true
        }
        return verifyProjection(header, rest: rest, heads: heads, config: config, violations: &violations)
    }

    private static func verifyProjection(
        _ header: HYV4FlashTensorHeaderSpec,
        rest: String,
        heads: Int,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        let qkDim = config.qkNopeHeadDim + config.qkRopeHeadDim
        let expected: [String: [Int]] = [
            "self_attn.q_a_layernorm.weight": [config.qLoraRank],
            "self_attn.kv_a_layernorm.weight": [config.kvLoraRank],
            "self_attn.post_proj_norm.weight": [config.hiddenSize],
            "self_attn.q_a_proj.weight": [config.qLoraRank, config.hiddenSize],
            "self_attn.q_b_proj.weight": [heads * qkDim, config.qLoraRank],
            "self_attn.kv_a_proj_with_mqa.weight": [config.kvLoraRank + config.qkRopeHeadDim, config.hiddenSize],
            "self_attn.kv_b_proj.weight": [heads * (config.qkNopeHeadDim + config.vHeadDim), config.kvLoraRank],
            "self_attn.o_proj.weight": [config.hiddenSize, heads * config.vHeadDim],
            "self_attn.linear_gate.weight": [heads * config.vHeadDim, config.hiddenSize],
            "self_attn.learnable_sink_param": [heads],
            "self_attn.q_b_proj.weight_scale": [ceilDiv(heads * qkDim, 128), ceilDiv(config.qLoraRank, 128)],
            "self_attn.o_proj.weight_scale": [ceilDiv(config.hiddenSize, 128), ceilDiv(heads * config.vHeadDim, 128)],
            "self_attn.linear_gate.weight_scale": [ceilDiv(heads * config.vHeadDim, 128), ceilDiv(config.hiddenSize, 128)],
        ]
        guard let shape = expected[rest] else { return false }
        checkShape(header, expected: shape, violations: &violations)
        return true
    }

    private static func verifyIHCTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        if rest.hasSuffix(".hc_base") { checkShape(header, expected: [2 * config.hcMult], violations: &violations); return true }
        if rest.hasSuffix(".hc_fn") { checkShape(header, expected: [2 * config.hcMult, config.hcMult * config.hiddenSize], violations: &violations); return true }
        if rest.hasSuffix(".hc_scale") { checkShape(header, expected: [2], violations: &violations); return true }
        return false
    }
}

extension HYV4FlashConverterPolicyCore {
    private static func verifyMLPTensor(
        _ header: HYV4FlashTensorHeaderSpec,
        layerIndex: Int,
        rest: String,
        config: HYV4FlashConfiguration,
        violations: inout [String]
    ) -> Bool {
        if !config.isMoELayer(layerIndex) {
            if rest.contains("experts.") {
                violations.append("MoE experts tensor present on dense layer \(layerIndex): \(header.name)")
                return true
            }
            let dense: [String: [Int]] = [
                "mlp.gate_proj.weight": [config.intermediateSize, config.hiddenSize],
                "mlp.up_proj.weight": [config.intermediateSize, config.hiddenSize],
                "mlp.down_proj.weight": [config.hiddenSize, config.intermediateSize],
            ]
            guard let shape = dense[rest] else { return false }
            checkShape(header, expected: shape, violations: &violations)
            return true
        }
        let e = config.nRoutedExperts, inter = config.moeIntermediateSize, latent = config.moeLatentSize
        let sharedInter = max(1, config.nSharedExperts) * inter
        let moe: [String: [Int]] = [
            "mlp.experts.gate_up_proj": [e, 2 * inter, latent],
            "mlp.experts.down_proj": [e, latent, inter],
            "mlp.experts.gate_up_proj_packed": [e, 2 * inter, latent / 8],
            "mlp.experts.down_proj_packed": [e, latent, inter / 8],
            "mlp.experts.gate_up_proj_scale": [e, 2 * inter, ceilDiv(latent, 128)],
            "mlp.experts.down_proj_scale": [e, latent, ceilDiv(inter, 128)],
            "mlp.routed_expert_down_proj.weight": [latent, config.hiddenSize],
            "mlp.routed_expert_up_proj.weight": [config.hiddenSize, latent],
            "mlp.gate.weight": [e, config.hiddenSize],
            "mlp.gate.e_score_correction_bias": [e],
            "mlp.shared_experts.gate_proj.weight": [sharedInter, config.hiddenSize],
            "mlp.shared_experts.up_proj.weight": [sharedInter, config.hiddenSize],
            "mlp.shared_experts.down_proj.weight": [config.hiddenSize, sharedInter],
        ]
        guard let shape = moe[rest] else { return false }
        if (rest == "mlp.experts.gate_up_proj_packed" && !latent.isMultiple(of: 8))
            || (rest == "mlp.experts.down_proj_packed" && !inter.isMultiple(of: 8)) {
            violations.append("INT4 packed expert dimension not divisible by 8 for \(header.name)")
            return true
        }
        checkShape(header, expected: shape, violations: &violations)
        return true
    }
}
