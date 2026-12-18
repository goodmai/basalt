import Foundation

public struct StrataTurnkeyPreset: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let tier: ComposeMemoryTier
    public let primaryModel: String
    public let estimatedPeakGB: Double
    public let kvQuantMode: String
    public let mtpSpeculate: Bool
    public let zeroCJKDraft: Bool
    public var strmMaskPath: String? = nil
    public var envOverrides: [String: String] = [:]
    public let badges: [String]

    public func toComposeSpecialist() -> V22ComposeSpecialist {
        var variables = envOverrides
        variables["STRATA_KV_QUANT"] = kvQuantMode
        variables["STRATA_ZERO_CJK_DRAFT"] = zeroCJKDraft ? "1" : "0"
        let envYAML = variables
            .sorted { $0.key < $1.key }
            .map { "  \($0.key.lowercased()): \"\($0.value)\"" }
            .joined(separator: "\n")
        return V22ComposeSpecialist(
            id: id,
            tier: tier,
            archetype: .moeFrontier,
            primaryModel: primaryModel,
            estimatedPeakGB: estimatedPeakGB,
            badges: badges,
            yaml: """
                version: "2.2"
                name: \(id)
                memory: auto
                variables:
                \(envYAML)
                models:
                  chat:
                    source: \(primaryModel)\(mtpSpeculate ? "\n    speculative:\n      mode: mtp" : "")
                pipeline:
                  answer: chat
                """
        )
    }
}

public enum StrataPresetCatalog {
    public static let allPresets: [StrataTurnkeyPreset] = [
        StrataTurnkeyPreset(
            id: "strata-qwen4-gsq-iq3xxs-metal",
            title: "Qwen4 GSQ IQ3_XXS Metal",
            tier: .gb48,
            primaryModel: "ISTA-DASLab/Qwen3.8-Flash-Next-IQ3_XXS-GGUF",
            estimatedPeakGB: 29.8,
            kvQuantMode: "q8_0",
            mtpSpeculate: true,
            zeroCJKDraft: true,
            strmMaskPath: "mask_reap_10.strm",
            envOverrides: [
                "STRATA_EXPERT_Q4M": "1",
                "STRATA_KV_QUANT": "q8_0",
                "STRATA_MTP_SPEC": "1",
                "STRATA_ZERO_CJK_DRAFT": "1",
                "STRATA_STRM_MASK": "mask_reap_10.strm",
            ],
            badges: ["Strata", "IQ3_XXS", "MTP", "Zero-CJK", "STRM"]
        ),
        StrataTurnkeyPreset(
            id: "strata-qwen4-looped-metal",
            title: "Qwen4 Looped Metal",
            tier: .gb36,
            primaryModel: "ISTA-DASLab/Qwen3.8-Flash-Next-Q2_0-GGUF",
            estimatedPeakGB: 21.4,
            kvQuantMode: "q8_0",
            mtpSpeculate: true,
            zeroCJKDraft: false,
            strmMaskPath: nil,
            envOverrides: [
                "STRATA_LOOP_REPEAT_MIN": "1",
                "STRATA_LOOP_REPEAT_MAX": "4",
                "STRATA_LOOP_GDN_FP16": "1",
                "STRATA_MTP_SPEC": "1",
            ],
            badges: ["Strata", "Looped", "GDN-FP16", "MTP"]
        ),
        StrataTurnkeyPreset(
            id: "strata-qwen4-nvfp4-ple-metal",
            title: "Qwen4 NVFP4 + PLE Metal",
            tier: .gb64,
            primaryModel: "nvidia/Qwen3.8-Flash-Next-NVFP4",
            estimatedPeakGB: 44.2,
            kvQuantMode: "q8_0",
            mtpSpeculate: true,
            zeroCJKDraft: true,
            strmMaskPath: nil,
            envOverrides: [
                "STRATA_PREFILL_NVFP4": "w4a8",
                "STRATA_NVFP4_PLE_TABLE": "1",
                "STRATA_MTP_SPEC": "1",
            ],
            badges: ["Strata", "NVFP4", "W4A8", "PLE"]
        ),
    ]

    public static let composeSpecialists: [V22ComposeSpecialist] = allPresets.map { $0.toComposeSpecialist() }

    public static func preset(id: String) -> StrataTurnkeyPreset? {
        allPresets.first { $0.id == id }
    }
}
