import Foundation

public struct GGUFQwen4ExpLayout: GGUFTensorLayout, Equatable {
    public static let modelType = "qwen4_exp"
    public static let latentModelType = "qwen4_exp_latent"
    public static let ggufArchitectures: Set<String> = [
        "qwen4exp", "qwen4_exp", "qwen4-exp", "edge0", "qwen4_edge",
        "qwen4moe", "qwen4_moe", "qwen4-moe", "qwen4_moe_text", "qwen4moe_text",
    ]

    public let valueHeads: Int
    public let valueHeadDim: Int
    public let keyHeads: Int
    public let keyHeadDim: Int
    public let fullAttentionInterval: Int
    public let prefix: String
    public private(set) var hcCount: Int
    public private(set) var hcLowrank: Int
    public private(set) var hiddenLayers: Int?
    public private(set) var firstPLELayer: Int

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
        self.hcCount = 4
        self.hcLowrank = 256
        self.hiddenLayers = nil
        self.firstPLELayer = 0
    }

    public func withHiddenLayers(_ count: Int?) -> Self {
        var copy = self
        copy.hiddenLayers = count
        return copy
    }

    public func withFirstPLELayer(_ layerIndex: Int) -> Self {
        var copy = self
        copy.firstPLELayer = max(0, layerIndex)
        return copy
    }

    public func withHyperConnection(count: Int, lowrank: Int) -> Self {
        var copy = self
        copy.hcCount = max(1, count)
        copy.hcLowrank = max(1, lowrank)
        return copy
    }

    public var qkChannels: Int {
        guard keyHeads > 0, keyHeadDim > 0 else { return 0 }
        return keyHeads * keyHeadDim * 2
    }

    public var valueChannels: Int {
        guard valueHeads > 0, valueHeadDim > 0 else { return 0 }
        return valueHeads * valueHeadDim
    }

    public var convDim: Int {
        qkChannels + valueChannels
    }

    public var headPrefix: String {
        prefix.hasSuffix("model.") ? String(prefix.dropLast("model.".count)) : prefix
    }

    public static func matches(architecture: String? = nil, metadata: [String: GGUFValue] = [:]) -> Bool {
        if let raw = architecture?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty {
            return ggufArchitectures.contains(raw)
        }
        if case .string(let arch) = metadata["general.architecture"] {
            return ggufArchitectures.contains(arch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
        }
        return false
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
        if let hiddenLayers, block >= hiddenLayers { return nil }
        let suffix = String(parts[2])
        guard let targetSuffix = resolveSuffix(suffix, isLinear: isLinearLayer(block)) else {
            return nil
        }
        let transform: GGUFTensorPlan.Transform = switch targetSuffix {
        case "linear_attn.conv1d.weight": .convChannels(from: qkChannels)
        case "ple.conv1d.weight": .convChannels(from: 0)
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
        case "hc_out_norm.weight", "output_hc_norm.weight", "output_norm.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "hyper_connection_mixer.hc_norm.weight", transform: .none, bits: nil)
        case "hc_out_down.weight", "output_hc_down.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "hyper_connection_mixer.input_mix_weight_down.weight", transform: .none, bits: bits)
        case "hc_out_up.weight", "output_hc_up.weight":
            return GGUFTensorPlan(source: tensor.name, target: prefix + "hyper_connection_mixer.input_mix_weight_up.weight", transform: .none, bits: bits)
        case "per_layer_token_embd.weight":
            return GGUFTensorPlan(
                source: tensor.name,
                target: "\(prefix)layers.\(firstPLELayer).ple.ple_embedding.ngram_embedding.weight",
                transform: .none,
                bits: nil)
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
    package static let sharedNames: [String: String] = [
        "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
        "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_down_inject.weight": "attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight.weight",
        "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_down_inject.weight": "mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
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
        "ple_conv1d.weight": "ple.conv1d.weight",
        "ple_key.weight": "ple.key_proj.weight",
        "ple_value.weight": "ple.value_proj.weight",
        "ple_norm_conv.weight": "ple.norm_conv.weight",
        "ple_norm_key.weight": "ple.norm_key.weight",
        "ple_norm_query.weight": "ple.norm_query.weight",
    ]

    package static let linearNames: [String: String] = [
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_qkv_gate.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_beta_alpha.weight": "linear_attn.in_proj_b.weight",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
    ]

    package static let indexedNames: [String: String] = [
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "indexer.qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
        "indexer.q_proj.weight": "self_attn.indexer.index_qk_proj.weight",
        "indexer.k_proj.weight": "self_attn.indexer.index_qk_proj.weight",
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
        "ple.conv1d.weight",
        "ple.norm_conv.weight",
        "ple.norm_key.weight",
        "ple.norm_query.weight",
    ]
}

public enum PLEConvKernelWeightPlan: Sendable, Equatable {
    case fileF16
    case narrowF32
    case narrowBF16
    case unsupported

    public static func plan(for type: GGMLType) -> PLEConvKernelWeightPlan {
        switch type {
        case .f16: .fileF16
        case .f32: .narrowF32
        case .bf16: .narrowBF16
        default: .unsupported
        }
    }

    public static func elementCount(for type: GGMLType, byteCount: Int) -> Int {
        guard byteCount >= 0 else { return 0 }
        return switch plan(for: type) {
        case .fileF16, .narrowBF16: byteCount / 2
        case .narrowF32: byteCount / 4
        case .unsupported: 0
        }
    }

    public static func bf16BitsToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    public static func f32ToF16BitsRNE(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xff)
        let mant = bits & 0x007f_ffff
        if exp == 255 {
            return mant == 0 ? (sign | 0x7c00) : (sign | 0x7e00 | UInt16(mant >> 13))
        }
        let unbiased = exp - 127
        if unbiased > 15 {
            return sign | 0x7c00
        }
        if unbiased < -24 {
            return sign
        }
        if unbiased < -14 {
            let full = mant | 0x0080_0000
            let shift = -14 - unbiased + 13
            let rounded = roundShiftRightEven(full, by: shift)
            return sign | UInt16(rounded)
        }
        let newExp = unbiased + 15
        let rounded = roundShiftRightEven(mant, by: 13)
        if rounded >= 0x0400 {
            let nextExp = newExp + 1
            return nextExp >= 31 ? (sign | 0x7c00) : (sign | UInt16(nextExp << 10))
        }
        return sign | UInt16(newExp << 10) | UInt16(rounded)
    }

    private static func roundShiftRightEven(_ value: UInt32, by shift: Int) -> UInt32 {
        let truncated = value >> shift
        let halfBit = UInt32(1) << (shift - 1)
        let rem = value & ((UInt32(1) << shift) - 1)
        if rem > halfBit || (rem == halfBit && (truncated & 1) != 0) {
            return truncated + 1
        }
        return truncated
    }

    public static func narrowToF16Bits(type: GGMLType, raw: RawSpan, count: Int) throws(BasaltError) -> [UInt16] {
        let resolved = plan(for: type)
        guard resolved != .unsupported else {
            throw .modelConfigurationInvalid(
                path: "ple_conv1d.weight",
                reason: "unsupported PLE conv1d kernel weight type \(type.name); expected F16, F32, or BF16"
            )
        }
        let neededBytes = count * (resolved == .narrowF32 ? 4 : 2)
        guard count >= 0, raw.byteCount >= neededBytes else {
            throw .modelConfigurationInvalid(
                path: "ple_conv1d.weight",
                reason: "PLE conv1d weight byte length \(raw.byteCount) < required \(neededBytes)"
            )
        }
        var out = [UInt16](repeating: 0, count: count)
        switch resolved {
        case .fileF16:
            for i in 0 ..< count {
                out[i] = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
            }
        case .narrowF32:
            for i in 0 ..< count {
                let rawBits = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
                out[i] = f32ToF16BitsRNE(Float(bitPattern: rawBits))
            }
        case .narrowBF16:
            for i in 0 ..< count {
                let bf16 = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
                out[i] = f32ToF16BitsRNE(bf16BitsToF32(bf16))
            }
        case .unsupported:
            break
        }
        return out
    }
}

extension GGUFQwen4ExpLayout {
    public func validatedPLEConvWeight(_ tensor: GGUFTensor) throws(BasaltError) -> PLEConvKernelWeightPlan {
        let resolved = PLEConvKernelWeightPlan.plan(for: tensor.type)
        guard resolved != .unsupported else {
            throw .modelConfigurationInvalid(
                path: tensor.name,
                reason: "unsupported ple_conv1d.weight dtype \(tensor.type.name); expected F16, F32, or BF16"
            )
        }
        return resolved
    }
}
