import Foundation

public struct GGUFQwen4ExpLayout: GGUFTensorLayout, Equatable {
    public static let modelType = "qwen4_exp"
    public static let latentModelType = "qwen4_exp_latent"
    public static let ggufArchitectures: Set<String> = ["qwen4exp", "qwen4_exp", "qwen4-exp", "edge0", "qwen4_edge"]

    public let valueHeads: Int
    public let valueHeadDim: Int
    public let keyHeads: Int
    public let keyHeadDim: Int
    public let fullAttentionInterval: Int
    public let prefix: String

    public init(
        keyHeads: Int = 16,
        valueHeads: Int = 32,
        keyHeadDim: Int = 128,
        valueHeadDim: Int = 128,
        fullAttentionInterval: Int = 4,
        prefix: String = "model."
    ) {
        self.keyHeads = keyHeads
        self.valueHeads = valueHeads
        self.keyHeadDim = keyHeadDim
        self.valueHeadDim = valueHeadDim
        self.fullAttentionInterval = fullAttentionInterval
        self.prefix = prefix
    }

    public var qkChannels: Int {
        guard keyHeads > 0, keyHeadDim > 0 else { return 0 }
        return keyHeads * keyHeadDim * 2
    }

    public var headPrefix: String {
        prefix.hasSuffix("model.") ? String(prefix.dropLast("model.".count)) : prefix
    }

    public func isLinearLayer(_ layerIndex: Int) -> Bool {
        guard fullAttentionInterval > 0 else { return true }
        return (layerIndex + 1) % fullAttentionInterval != 0
    }

    public func tiledToGrouped(_ headDim: Int) -> [Int] {
        guard valueHeads > 0, headDim > 0 else { return [] }
        let total = valueHeads * headDim
        guard total <= 1_048_576 else { return [] }
        return Array(0 ..< total)
    }

    public func plan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        if let global = globalPlan(tensor) { return global }
        let parts = tensor.name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let block = Int(parts[1]), block >= 0 else {
            return nil
        }
        let suffix = String(parts[2])
        guard let targetSuffix = resolveSuffix(suffix, isLinear: isLinearLayer(block)) else {
            return nil
        }
        let transform: GGUFTensorPlan.Transform = switch targetSuffix {
        case "linear_attn.conv1d.weight": .convChannels(from: qkChannels)
        case "linear_attn.A_log": .logOfNegated
        default: .none
        }
        let unquantized = tensor.dims.count == 1 || Self.unquantizedSuffixes.contains(targetSuffix)
        let bits = unquantized ? nil : GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        return GGUFTensorPlan(
            source: tensor.name,
            target: "\(prefix)layers.\(block).\(targetSuffix)",
            transform: transform,
            bits: bits
        )
    }

    private func globalPlan(_ tensor: GGUFTensor) -> GGUFTensorPlan? {
        let bits = GGUFTensorPlan.bits(for: tensor.type, rank: tensor.dims.count)
        switch tensor.name {
        case "token_embd.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "embed_tokens.weight", transform: .none, bits: bits)
        case "output.weight":
            return GGUFTensorPlan(source: tensor.name, target: headPrefix + "lm_head.weight", transform: .none, bits: bits)
        case "hc_out_norm.weight", "output_norm.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "hyper_connection_mixer.hc_norm.weight", transform: .none, bits: nil)
        case "hc_out_down.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "hyper_connection_mixer.input_mix_weight_down.weight", transform: .none, bits: bits)
        case "hc_out_up.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "hyper_connection_mixer.input_mix_weight_up.weight", transform: .none, bits: bits)
        default:
            return nil
        }
    }

    private func resolveSuffix(_ suffix: String, isLinear: Bool) -> String? {
        if let shared = Self.sharedNames[suffix] { return shared }
        return isLinear ? Self.linearNames[suffix] : Self.indexedNames[suffix]
    }
}

extension GGUFQwen4ExpLayout {
    static let sharedNames: [String: String] = [
        "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
        "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
        "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
        "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight",
        "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
        "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
        "ple_proj.weight": "ple.ple_proj.weight",
        "ple_norm.weight": "ple.ple_norm.weight",
    ]

    static let linearNames: [String: String] = [
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
    ]

    static let indexedNames: [String: String] = [
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "indexer.qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
        "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
        "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    ]

    static let unquantizedSuffixes: Set<String> = [
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
        "linear_attn.conv1d.weight",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "linear_attn.norm.weight",
        "attn_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
        "ple.ple_norm.weight",
    ]
}
