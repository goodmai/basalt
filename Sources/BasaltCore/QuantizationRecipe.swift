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
        switch target {
        case .denseBF16, .denseFP16, .d4s4, .hiFloat4, .fp8, .mxfp8, .mxfp6, .ggufKQuant:
            self == .rtn
        case .nvfp4:
            self == .rtn || isQuantAligned || isPTQRecipe
        case .tfq:
            self == .rtn || self == .sinq
        case .affine, .mixed, .mxfp4, .nf4:
            true
        case .gaugeRoPE, .tucker3dGaugeRoPE,
             .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2,
             .macaqMXFP4, .macaqMoEBudget, .flatQuant, .lirQuant, .qtip, .qtipBudget,
             .gsqRCO, .ggufQ2_0, .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4,
             .strataSK:
            !isQuantAligned && !isPTQRecipe
        }
    }
}

extension QuantizationTarget {
    public var supportsBSLTContainer: Bool {
        switch self {
        case .denseBF16, .denseFP16, .affine, .mixed, .mxfp4, .nvfp4, .nf4,
             .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2,
             .macaqMXFP4, .macaqMoEBudget, .flatQuant, .lirQuant:
            true
        case .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .ggufKQuant, .d4s4, .gaugeRoPE, .tucker3dGaugeRoPE,
             .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4,
             .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6:
            false
        }
    }

    public func supports(container: ModelContainerFormat) -> Bool {
        switch container {
        case .safetensors:
            true
        case .bslt:
            supportsBSLTContainer
        case .strata:
            switch self {
            case .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6, .ggufKQuant:
                false
            case .denseBF16, .denseFP16, .affine, .mixed, .mxfp4, .nvfp4, .nf4,
                 .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2,
                 .macaqMXFP4, .macaqMoEBudget, .flatQuant, .lirQuant,
                 .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .d4s4, .gaugeRoPE, .tucker3dGaugeRoPE,
                 .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4, .strataSK:
                true
            }
        }
    }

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
