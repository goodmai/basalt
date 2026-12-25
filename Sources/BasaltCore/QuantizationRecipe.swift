import Foundation

public enum QuantizationRecipe: String, Sendable, CaseIterable, Codable, Equatable {
    case rtn
    case sinq
    case asinq = "a-sinq"
    case moeRW = "moe-rw"
    case loftq
    case qpissa
    case irQLoRA = "ir-qlora"

    public var isQuantAligned: Bool {
        switch self {
        case .loftq, .qpissa, .irQLoRA: true
        case .rtn, .sinq, .asinq, .moeRW: false
        }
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
        }
    }

    public func supports(target: QuantizationTarget) -> Bool {
        if target == .d4s4 || target == .hiFloat4 { return self == .rtn }
        if case .tfq = target { return self == .rtn || self == .sinq }
        switch target {
        case .fp8, .mxfp8, .mxfp6: return self == .rtn
        default: break
        }
        guard isQuantAligned else { return true }
        switch target {
        case .affine, .mixed, .mxfp4, .nvfp4, .nf4:
            return true
        case .denseBF16, .denseFP16, .gaugeRoPE, .tucker3dGaugeRoPE,
             .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqMXFP4, .macaqMoEBudget,
             .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .d4s4,
             .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4,
             .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6:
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
             .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqMXFP4, .macaqMoEBudget,
             .flatQuant, .lirQuant, .qtip, .qtipBudget, .gsqRCO, .ggufQ2_0, .d4s4,
             .lamqTrellis, .lamqRowTrellis05, .lamqLloydMax, .lamqNested4,
             .strataSK, .hiFloat4, .tfq, .fp8, .mxfp8, .mxfp6:
            false
        }
    }
}
