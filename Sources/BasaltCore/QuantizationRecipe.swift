import Foundation

public enum QuantizationRecipe: String, Sendable, CaseIterable, Codable, Equatable {
    case rtn
    case sinq
    case asinq = "a-sinq"
    case moeRW = "moe-rw"
    case loftq
    case qpissa
    case irQLoRA = "ir-qlora"
    case autoRound = "autoround"
    case omniQuant = "omniquant"
    case spinQuant = "spinquant"

    public var isQuantAligned: Bool {
        switch self {
        case .loftq, .qpissa, .irQLoRA: true
        case .rtn, .sinq, .asinq, .moeRW, .autoRound, .omniQuant, .spinQuant: false
        }
    }

    public var isPTQRecipe: Bool {
        switch self {
        case .autoRound, .omniQuant, .spinQuant: true
        case .rtn, .sinq, .asinq, .moeRW, .loftq, .qpissa, .irQLoRA: false
        }
    }

    public static func ptqRecipe(from raw: String?) -> QuantizationRecipe? {
        guard let name = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              let recipe = QuantizationRecipe(rawValue: name),
              recipe.isPTQRecipe else { return nil }
        return recipe
    }

    public var emitsInitialAdapter: Bool {
        isQuantAligned
    }

    public var displayTitle: String {
        switch self {
        case .rtn: "RTN"
        case .sinq: "SINQ"
        case .asinq: "A-SINQ"
        case .moeRW: "MoE-RW"
        case .loftq: "LoftQ"
        case .qpissa: "QPiSSA"
        case .irQLoRA: "IR-QLoRA"
        case .autoRound: "AutoRound"
        case .omniQuant: "OmniQuant"
        case .spinQuant: "SpinQuant"
        }
    }

    public func supports(target: QuantizationTarget) -> Bool {
        if target == .d4s4 || target == .hiFloat4 { return self == .rtn }
        if target == .nvfp4 { return self == .rtn || isQuantAligned || isPTQRecipe }
        if case .tfq = target { return self == .rtn || self == .sinq }
        switch target {
        case .fp8, .mxfp8, .mxfp6, .ggufKQuant: return self == .rtn
        default: break
        }
        guard isQuantAligned || isPTQRecipe else { return true }
        switch target {
        case .affine, .mixed, .mxfp4, .nvfp4, .nf4:
            return true
        case .denseBF16, .denseFP16, .gaugeRoPE, .tucker3dGaugeRoPE,
             .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2, .macaqMXFP4, .macaqMoEBudget,
             .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .d4s4,
             .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4,
             .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6, .ggufKQuant:
            return false
        }
    }
}

extension QuantizationTarget {
    public var supportsZeroDequant: Bool {
        switch self {
        case .affine, .mixed: true
        case .denseBF16, .denseFP16, .gaugeRoPE, .tucker3dGaugeRoPE,
             .mxfp4, .nvfp4, .nf4,
             .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2, .macaqMXFP4, .macaqMoEBudget,
             .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .d4s4,
             .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4,
             .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6, .ggufKQuant:
            false
        }
    }
}
