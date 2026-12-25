import Foundation

public enum GGUFKQuantPreset: String, Sendable, CaseIterable, Codable, Equatable {
    case q8_0 = "q8_0"
    case q4_k_m = "q4_k_m"
    case q5_k_m = "q5_k_m"
    case q6_k = "q6_k"
    case iq4_xs = "iq4_xs"

    public var specString: String { "gguf:\(rawValue)" }

    public var suggestedTag: String {
        "GGUF-\(displayTitle)"
    }

    public var displayTitle: String {
        switch self {
        case .q8_0: "Q8_0"
        case .q4_k_m: "Q4_K_M"
        case .q5_k_m: "Q5_K_M"
        case .q6_k: "Q6_K"
        case .iq4_xs: "IQ4_XS"
        }
    }

    public var profile: GGUFKQuantProfile {
        switch self {
        case .q8_0: .q8_0
        case .q4_k_m: .q4_K_M
        case .q5_k_m: .q5_K_M
        case .q6_k: .q6_K
        case .iq4_xs: .iq4_XS
        }
    }

    public var generalFileType: UInt32 {
        switch self {
        case .q8_0: 7
        case .q4_k_m: 15
        case .q5_k_m: 17
        case .q6_k: 18
        case .iq4_xs: 30
        }
    }

    public var effectiveBitsPerWeight: Double {
        switch self {
        case .q8_0: 8.5
        case .q4_k_m: 4.8
        case .q5_k_m: 5.7
        case .q6_k: 6.5625
        case .iq4_xs: 4.25
        }
    }
}

extension QuantizationTarget {
    static func parseGGUFKQuant(head: String, parts: [String]) -> QuantizationTarget? {
        guard head == "gguf", parts.count == 2, let preset = GGUFKQuantPreset(rawValue: parts[1]) else {
            return nil
        }
        return .ggufKQuant(preset)
    }
}
