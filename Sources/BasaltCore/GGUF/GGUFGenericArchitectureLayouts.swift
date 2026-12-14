import Foundation

public enum GGUFGenericArchitecture: String, Sendable, CaseIterable, Equatable, Codable {
    case llama
    case qwen2
    case qwen3
    case gemma4
    case qwen3vl

    public var defaultPrefix: String {
        switch self {
        case .llama, .qwen2, .qwen3, .gemma4: "model."
        case .qwen3vl: "language_model.model."
        }
    }

    public static func resolve(architecture: String?, metadata: [String: GGUFValue] = [:]) -> GGUFGenericArchitecture? {
        let raw: String?
        if let architecture, !architecture.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            raw = architecture
        } else if case .string(let arch) = metadata["general.architecture"] {
            raw = arch
        } else {
            raw = nil
        }
        guard let normalized = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !normalized.isEmpty else {
            return nil
        }
        return aliasMap[normalized]
    }

    private static let aliasMap: [String: GGUFGenericArchitecture] = [
        "llama": .llama,
        "llama3": .llama,
        "mistral": .llama,
        "mixtral": .llama,
        "qwen2": .qwen2,
        "qwen2_moe": .qwen2,
        "qwen2moe": .qwen2,
        "qwen3": .qwen3,
        "qwen3_moe": .qwen3,
        "qwen3moe": .qwen3,
        "gemma4": .gemma4,
        "gemma4_text": .gemma4,
        "gemma4_moe": .gemma4,
        "gemma4_unified": .gemma4,
        "gemma4_unified_text": .gemma4,
        "qwen3vl": .qwen3vl,
        "qwen3_vl": .qwen3vl,
        "qwen3vl_moe": .qwen3vl,
        "qwen3_vl_moe": .qwen3vl,
    ]
}

extension GGUFTensorPlan {
    public static func bits(for type: GGUFLegacyOrTernaryType, rank: Int) -> Int? {
        guard rank == 2 || rank == 3 else { return nil }
        switch type {
        case .q4_1: return 4
        case .q5_0, .q5_1: return 6
        case .tq1_0, .tq2_0: return 2
        }
    }
}

public enum GGUFGenericArchitectureLayouts {
    public static func layout(
        for architecture: GGUFGenericArchitecture,
        prefix: String? = nil
    ) -> any GGUFTensorLayout {
        let effectivePrefix = prefix ?? architecture.defaultPrefix
        return switch architecture {
        case .llama: GGUFLlamaLayout(prefix: effectivePrefix)
        case .qwen2: GGUFQwen2Layout(prefix: effectivePrefix)
        case .qwen3: GGUFQwen3Layout(prefix: effectivePrefix)
        case .gemma4: GGUFGemma4Layout(prefix: effectivePrefix)
        case .qwen3vl: GGUFQwen3VLLayout(prefix: effectivePrefix)
        }
    }

    public static func layout(
        architecture: String?,
        metadata: [String: GGUFValue] = [:],
        prefix: String? = nil
    ) -> (any GGUFTensorLayout)? {
        guard let resolved = GGUFGenericArchitecture.resolve(architecture: architecture, metadata: metadata) else {
            return nil
        }
        return layout(for: resolved, prefix: prefix)
    }
}

enum GGUFGenericBlockMapper {
    static let standardBlockNames: [String: String] = [
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q.bias": "self_attn.q_proj.bias",
        "attn_k.bias": "self_attn.k_proj.bias",
        "attn_v.bias": "self_attn.v_proj.bias",
        "attn_output.bias": "self_attn.o_proj.bias",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight",
        "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
        "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
    ]

    static let sharedExpertNames: [String: String] = [
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    ]

    static let qkNormNames: [String: String] = [
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
    ]

    static let defaultUnquantizedSuffixes: Set<String> = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
    ]

    static func headPrefix(for prefix: String) -> String {
        prefix.hasSuffix("model.") ? String(prefix.dropLast("model.".count)) : prefix
    }

    static func planGlobal(_ tensor: GGUFTensor, prefix: String, bits: Int?) -> GGUFTensorPlan? {
        switch tensor.name {
        case "token_embd.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "embed_tokens.weight", transform: .none, bits: bits)
        case "output_norm.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "norm.weight", transform: .none, bits: nil)
        case "output.weight":
            return GGUFTensorPlan(source: tensor.name, target: headPrefix(for: prefix) + "lm_head.weight", transform: .none, bits: bits)
        default:
            return nil
        }
    }

    static func planBlock(
        _ tensor: GGUFTensor,
        prefix: String,
        table: [String: String],
        unquantizedSuffixes: Set<String> = defaultUnquantizedSuffixes,
        allowIndexedExperts: Bool = true
    ) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        let parts = tensor.name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let block = Int(parts[1]), block >= 0 else { return nil }
        let suffix = String(parts[2])
        if let targetSuffix = table[suffix] {
            let unquantized = tensor.dims.count == 1 || unquantizedSuffixes.contains(targetSuffix)
            return GGUFTensorPlan(
                source: tensor.name,
                target: "\(prefix)layers.\(block).\(targetSuffix)",
                transform: .none,
                bits: unquantized ? nil : bits
            )
        }
        guard allowIndexedExperts else { return nil }
        return planIndexedExpert(tensor, prefix: prefix, block: block, suffix: suffix, bits: bits)
    }

    private static func planIndexedExpert(
        _ tensor: GGUFTensor,
        prefix: String,
        block: Int,
        suffix: String,
        bits: Int?
    ) -> GGUFTensorPlan? {
        let pieces = suffix.split(separator: ".")
        guard pieces.count == 3, pieces[2] == "weight", let expert = Int(pieces[1]), expert >= 0 else { return nil }
        let proj: String
        switch pieces[0] {
        case "ffn_gate": proj = "gate_proj"
        case "ffn_up": proj = "up_proj"
        case "ffn_down": proj = "down_proj"
        default: return nil
        }
        return GGUFTensorPlan(
            source: tensor.name,
            target: "\(prefix)layers.\(block).mlp.experts.\(expert).\(proj).weight",
            transform: .none,
            bits: bits
        )
    }
}

public struct GGUFLlamaLayout: GGUFTensorLayout, Equatable {
    public let prefix: String

    public init(prefix: String = "model.") {
        self.prefix = prefix
    }

    public var valueHeads: Int { 0 }
    public var valueHeadDim: Int { 0 }
    public func tiledToGrouped(_ headDim: Int) -> [Int] { [] }

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        if let global = GGUFGenericBlockMapper.planGlobal(tensor, prefix: prefix, bits: bits) {
            return global
        }
        return GGUFGenericBlockMapper.planBlock(tensor, prefix: prefix, table: GGUFGenericBlockMapper.standardBlockNames)
    }
}

public struct GGUFQwen2Layout: GGUFTensorLayout, Equatable {
    public let prefix: String

    static let blockNames: [String: String] = GGUFGenericBlockMapper.standardBlockNames
        .merging(GGUFGenericBlockMapper.sharedExpertNames) { _, new in new }

    public init(prefix: String = "model.") {
        self.prefix = prefix
    }

    public var valueHeads: Int { 0 }
    public var valueHeadDim: Int { 0 }
    public func tiledToGrouped(_ headDim: Int) -> [Int] { [] }

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        if let global = GGUFGenericBlockMapper.planGlobal(tensor, prefix: prefix, bits: bits) {
            return global
        }
        return GGUFGenericBlockMapper.planBlock(tensor, prefix: prefix, table: Self.blockNames)
    }
}

public struct GGUFQwen3Layout: GGUFTensorLayout, Equatable {
    public let prefix: String

    static let blockNames: [String: String] = GGUFGenericBlockMapper.standardBlockNames
        .merging(GGUFGenericBlockMapper.qkNormNames) { _, new in new }
        .merging(GGUFGenericBlockMapper.sharedExpertNames) { _, new in new }

    public init(prefix: String = "model.") {
        self.prefix = prefix
    }

    public var valueHeads: Int { 0 }
    public var valueHeadDim: Int { 0 }
    public func tiledToGrouped(_ headDim: Int) -> [Int] { [] }

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        if let global = GGUFGenericBlockMapper.planGlobal(tensor, prefix: prefix, bits: bits) {
            return global
        }
        return GGUFGenericBlockMapper.planBlock(tensor, prefix: prefix, table: Self.blockNames)
    }
}

public struct GGUFGemma4Layout: GGUFTensorLayout, Equatable {
    public let prefix: String

    public init(prefix: String = "model.") {
        self.prefix = prefix
    }

    public var valueHeads: Int { 0 }
    public var valueHeadDim: Int { 0 }
    public func tiledToGrouped(_ headDim: Int) -> [Int] { [] }

    static let blockNames: [String: String] = [
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "attn_post_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "pre_feedforward_layernorm.weight",
        "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        "ffn_post_norm.weight": "post_feedforward_layernorm.weight",
        "post_ffw_norm_1.weight": "post_feedforward_layernorm_1.weight",
        "ffn_post_norm_1.weight": "post_feedforward_layernorm_1.weight",
        "post_ffw_norm_2.weight": "post_feedforward_layernorm_2.weight",
        "ffn_post_norm_2.weight": "post_feedforward_layernorm_2.weight",
        "pre_ffw_norm_2.weight": "pre_feedforward_layernorm_2.weight",
        "ffn_pre_norm_2.weight": "pre_feedforward_layernorm_2.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "ffn_gate_inp.weight": "router.proj.weight",
        "ffn_gate_inp.scale": "router.scale",
        "exp_probs_b.bias": "router.per_expert_scale",
        "ffn_gate_exps.weight": "experts.switch_glu.gate_proj.weight",
        "ffn_up_exps.weight": "experts.switch_glu.up_proj.weight",
        "ffn_down_exps.weight": "experts.switch_glu.down_proj.weight",
        "per_layer_inp_gate.weight": "per_layer_input_gate.weight",
        "per_layer_proj.weight": "per_layer_projection.weight",
        "per_layer_post_norm.weight": "post_per_layer_input_norm.weight",
        "layer_scalar": "layer_scalar",
        "layer_scalar.weight": "layer_scalar",
    ]

    static let unquantizedSuffixes: Set<String> = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "post_feedforward_layernorm_2.weight",
        "pre_feedforward_layernorm_2.weight",
        "post_per_layer_input_norm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "router.proj.weight",
        "router.scale",
        "router.per_expert_scale",
        "layer_scalar",
    ]

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        if let global = GGUFGenericBlockMapper.planGlobal(tensor, prefix: prefix, bits: bits) {
            return global
        }
        switch tensor.name {
        case "per_layer_token_embd.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "embed_tokens_per_layer.weight", transform: .none, bits: bits)
        case "per_layer_model_proj.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "per_layer_model_projection.weight", transform: .none, bits: bits)
        case "per_layer_proj_norm.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "per_layer_projection_norm.weight", transform: .none, bits: nil)
        default:
            return GGUFGenericBlockMapper.planBlock(
                tensor,
                prefix: prefix,
                table: Self.blockNames,
                unquantizedSuffixes: Self.unquantizedSuffixes,
                allowIndexedExperts: false
            )
        }
    }
}

public struct GGUFQwen3VLLayout: GGUFTensorLayout, Equatable {
    public let prefix: String
    public let visionPrefix: String

    public init(prefix: String = "language_model.model.", visionPrefix: String = "vision_tower.") {
        self.prefix = prefix
        self.visionPrefix = visionPrefix
    }

    public var valueHeads: Int { 0 }
    public var valueHeadDim: Int { 0 }
    public func tiledToGrouped(_ headDim: Int) -> [Int] { [] }

    static let visionGlobalNames: [String: String] = [
        "v.patch_embd.weight": "patch_embed.proj.weight",
        "v.patch_embd.bias": "patch_embed.proj.bias",
        "v.patch_embed.weight": "patch_embed.proj.weight",
        "v.patch_embed.bias": "patch_embed.proj.bias",
        "v.position_embd.weight": "pos_embed.weight",
        "mm.0.weight": "merger.linear_fc1.weight",
        "mm.0.bias": "merger.linear_fc1.bias",
        "mm.2.weight": "merger.linear_fc2.weight",
        "mm.2.bias": "merger.linear_fc2.bias",
        "mm.norm.weight": "merger.norm.weight",
        "mm.norm.bias": "merger.norm.bias",
    ]

    static let visionBlockNames: [String: String] = [
        "ln1.weight": "norm1.weight",
        "ln1.bias": "norm1.bias",
        "ln2.weight": "norm2.weight",
        "ln2.bias": "norm2.bias",
        "attn_qkv.weight": "attn.qkv.weight",
        "attn_qkv.bias": "attn.qkv.bias",
        "attn_out.weight": "attn.proj.weight",
        "attn_out.bias": "attn.proj.bias",
        "ffn_up.weight": "mlp.linear_fc1.weight",
        "ffn_up.bias": "mlp.linear_fc1.bias",
        "ffn_down.weight": "mlp.linear_fc2.weight",
        "ffn_down.bias": "mlp.linear_fc2.bias",
    ]

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        if let global = GGUFGenericBlockMapper.planGlobal(tensor, prefix: prefix, bits: bits) {
            return global
        }
        if let visionTarget = Self.visionGlobalNames[tensor.name] {
            let unquantized = tensor.dims.count == 1 || visionTarget.contains(".norm.")
            return GGUFTensorPlan(source: tensor.name, target: visionPrefix + visionTarget, transform: .none, bits: unquantized ? nil : bits)
        }
        if tensor.name.hasPrefix("v.blk.") {
            let parts = tensor.name.split(separator: ".", maxSplits: 3)
            guard parts.count == 4, let block = Int(parts[2]), block >= 0,
                  let targetSuffix = Self.visionBlockNames[String(parts[3])] else { return nil }
            let unquantized = tensor.dims.count == 1 || targetSuffix.hasPrefix("norm")
            return GGUFTensorPlan(
                source: tensor.name,
                target: "\(visionPrefix)blocks.\(block).\(targetSuffix)",
                transform: .none,
                bits: unquantized ? nil : bits
            )
        }
        return GGUFGenericBlockMapper.planBlock(tensor, prefix: prefix, table: GGUFQwen3Layout.blockNames)
    }
}
