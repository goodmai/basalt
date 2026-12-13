import Foundation

extension ControlTokenCatalog {
    public static let harmony: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<|start|>", family: .harmony, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|end|>", family: .harmony, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|message|>", family: .harmony, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|channel|>", family: .harmony, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|constrain|>", family: .harmony, kind: .toolMarkup),
        ControlTokenEntry(token: "<|return|>", family: .harmony, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|call|>", family: .harmony, kind: .toolMarkup),
        ControlTokenEntry(token: "Reasoning: low", family: .harmony, kind: .thinkingDirective, requiresWordBoundary: true),
        ControlTokenEntry(token: "Reasoning: medium", family: .harmony, kind: .thinkingDirective, requiresWordBoundary: true),
        ControlTokenEntry(token: "Reasoning: high", family: .harmony, kind: .thinkingDirective, requiresWordBoundary: true),
    ]

    public static let deepseek: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<｜begin▁of▁sentence｜>", family: .deepseek, kind: .specialControl),
        ControlTokenEntry(token: "<｜end▁of▁sentence｜>", family: .deepseek, kind: .turnDelimiter),
        ControlTokenEntry(token: "<｜User｜>", family: .deepseek, kind: .turnDelimiter),
        ControlTokenEntry(token: "<｜Assistant｜>", family: .deepseek, kind: .turnDelimiter),
        ControlTokenEntry(token: "<｜tool▁calls▁begin｜>", family: .deepseek, kind: .toolMarkup),
        ControlTokenEntry(token: "<｜tool▁calls▁end｜>", family: .deepseek, kind: .toolMarkup),
        ControlTokenEntry(token: "<｜tool▁outputs▁begin｜>", family: .deepseek, kind: .toolMarkup),
        ControlTokenEntry(token: "<｜tool▁outputs▁end｜>", family: .deepseek, kind: .toolMarkup),
        ControlTokenEntry(token: "<｜fim▁begin｜>", family: .deepseek, kind: .fimInfill),
        ControlTokenEntry(token: "<｜fim▁hole｜>", family: .deepseek, kind: .fimInfill),
        ControlTokenEntry(token: "<｜fim▁end｜>", family: .deepseek, kind: .fimInfill),
        ControlTokenEntry(token: "<think>", family: .deepseek, kind: .thinkingDirective),
        ControlTokenEntry(token: "</think>", family: .deepseek, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|im_middle|>", family: .deepseek, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_user|>", family: .deepseek, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_assistant|>", family: .deepseek, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|tool_calls_section_begin|>", family: .deepseek, kind: .toolMarkup),
        ControlTokenEntry(token: "<|tool_calls_section_end|>", family: .deepseek, kind: .toolMarkup),
    ]

    public static let glm: [ControlTokenEntry] = [
        ControlTokenEntry(token: "[gMASK]", family: .glm, kind: .specialControl),
        ControlTokenEntry(token: "<sop>", family: .glm, kind: .specialControl),
        ControlTokenEntry(token: "<|system|>", family: .glm, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|user|>", family: .glm, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|assistant|>", family: .glm, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|observation|>", family: .glm, kind: .toolMarkup),
        ControlTokenEntry(token: "<|begin_of_box|>", family: .glm, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|end_of_box|>", family: .glm, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<think>", family: .glm, kind: .thinkingDirective),
        ControlTokenEntry(token: "</think>", family: .glm, kind: .thinkingDirective),
    ]

    public static let llama: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<|begin_of_text|>", family: .llama, kind: .specialControl),
        ControlTokenEntry(token: "<|end_of_text|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|header_start|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|header_end|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|eot|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|eom|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|start_header_id|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|end_header_id|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|eot_id|>", family: .llama, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|python_tag|>", family: .llama, kind: .toolMarkup),
        ControlTokenEntry(token: "<|image|>", family: .llama, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|patch|>", family: .llama, kind: .mediaPlaceholder),
    ]

    public static let mistral: [ControlTokenEntry] = [
        ControlTokenEntry(token: "[INST]", family: .mistral, kind: .turnDelimiter),
        ControlTokenEntry(token: "[/INST]", family: .mistral, kind: .turnDelimiter),
        ControlTokenEntry(token: "[TOOL_CALLS]", family: .mistral, kind: .toolMarkup),
        ControlTokenEntry(token: "[TOOL_RESULTS]", family: .mistral, kind: .toolMarkup),
        ControlTokenEntry(token: "[/TOOL_RESULTS]", family: .mistral, kind: .toolMarkup),
        ControlTokenEntry(token: "[THINK]", family: .mistral, kind: .thinkingDirective),
        ControlTokenEntry(token: "[/THINK]", family: .mistral, kind: .thinkingDirective),
        ControlTokenEntry(token: "[PREFIX]", family: .mistral, kind: .fimInfill),
        ControlTokenEntry(token: "[MIDDLE]", family: .mistral, kind: .fimInfill),
        ControlTokenEntry(token: "[SUFFIX]", family: .mistral, kind: .fimInfill),
    ]

    public static let cohere: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<|START_OF_TURN_TOKEN|>", family: .cohere, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|END_OF_TURN_TOKEN|>", family: .cohere, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|SYSTEM_TOKEN|>", family: .cohere, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|USER_TOKEN|>", family: .cohere, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|CHATBOT_TOKEN|>", family: .cohere, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|START_THINKING|>", family: .cohere, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|END_THINKING|>", family: .cohere, kind: .thinkingDirective),
        ControlTokenEntry(token: "<|START_ACTION|>", family: .cohere, kind: .toolMarkup),
        ControlTokenEntry(token: "<|END_ACTION|>", family: .cohere, kind: .toolMarkup),
    ]

    public static let granite: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<|start_of_role|>", family: .granite, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|end_of_role|>", family: .granite, kind: .turnDelimiter),
        ControlTokenEntry(token: "<doctag>", family: .granite, kind: .mediaPlaceholder),
        ControlTokenEntry(token: "<|fim_prefix|>", family: .granite, kind: .fimInfill),
        ControlTokenEntry(token: "<|fim_middle|>", family: .granite, kind: .fimInfill),
        ControlTokenEntry(token: "<|fim_suffix|>", family: .granite, kind: .fimInfill),
    ]

    public static let nemotron: [ControlTokenEntry] = [
        ControlTokenEntry(token: "<extra_id_0>", family: .nemotron, kind: .turnDelimiter),
        ControlTokenEntry(token: "<extra_id_1>", family: .nemotron, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|startoftext|>", family: .nemotron, kind: .specialControl),
        ControlTokenEntry(token: "<|end|>", family: .nemotron, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_start|>", family: .nemotron, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|im_end|>", family: .nemotron, kind: .turnDelimiter),
        ControlTokenEntry(token: "<|tool_call_start|>", family: .nemotron, kind: .toolMarkup),
        ControlTokenEntry(token: "<|tool_call_end|>", family: .nemotron, kind: .toolMarkup),
        ControlTokenEntry(token: "<think>", family: .nemotron, kind: .thinkingDirective),
        ControlTokenEntry(token: "</think>", family: .nemotron, kind: .thinkingDirective),
    ]

    public static let multimodalSpeech: [ControlTokenEntry] = [
        ControlTokenEntry(token: "[MASK]", family: .multimodalSpeech, kind: .diffusionMask, familyScopedOnly: true),
        ControlTokenEntry(token: "<|mdm_mask|>", family: .multimodalSpeech, kind: .diffusionMask),
        ControlTokenEntry(token: "<|startoftranscript|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|transcribe|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|translate|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|notimestamps|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|audio_bos|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|audio_eos|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|pnc|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "<|itn|>", family: .multimodalSpeech, kind: .audioControl),
        ControlTokenEntry(token: "[CLS]", family: .multimodalSpeech, kind: .specialControl, familyScopedOnly: true),
        ControlTokenEntry(token: "[SEP]", family: .multimodalSpeech, kind: .specialControl, familyScopedOnly: true),
    ]
}

extension ControlTokenCatalog {
    private static let familyTable: [ControlTokenFamily: [ControlTokenEntry]] = [
        .gemma: gemma,
        .qwen: qwen,
        .alice: alice,
        .gigaChat: gigaChat,
        .harmony: harmony,
        .deepseek: deepseek,
        .glm: glm,
        .llama: llama,
        .mistral: mistral,
        .cohere: cohere,
        .granite: granite,
        .nemotron: nemotron,
        .multimodalSpeech: multimodalSpeech,
    ]

    private static let fimTable: [ControlTokenFamily: FIMTokenTriplet] = [
        .qwen: FIMTokenTriplet(prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>"),
        .deepseek: FIMTokenTriplet(prefix: "<｜fim▁begin｜>", suffix: "<｜fim▁end｜>", middle: "<｜fim▁hole｜>"),
        .mistral: FIMTokenTriplet(prefix: "[PREFIX]", suffix: "[SUFFIX]", middle: "[MIDDLE]"),
        .granite: FIMTokenTriplet(prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>"),
    ]

    private static let knownFIMTriplets: [FIMTokenTriplet] = [
        FIMTokenTriplet(prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>"),
        FIMTokenTriplet(prefix: "<｜fim▁begin｜>", suffix: "<｜fim▁end｜>", middle: "<｜fim▁hole｜>"),
        FIMTokenTriplet(prefix: "[PREFIX]", suffix: "[SUFFIX]", middle: "[MIDDLE]"),
    ]

    private static let reasoningModes: [ControlTokenFamily: String] = [
        .harmony: "harmony_effort",
        .qwen: "qwen_switch",
        .gemma: "gemma_channel",
        .mistral: "mistral_think",
        .deepseek: "deepseek_think",
        .glm: "glm_think",
        .alice: "alice_cot",
        .gigaChat: "gigachat_think",
        .cohere: "cohere_thinking",
        .nemotron: "nemotron_think",
    ]

    static func rawEntries(for family: ControlTokenFamily) -> [ControlTokenEntry] {
        familyTable[family] ?? []
    }

    public static func fimTriplet(for family: ControlTokenFamily) -> FIMTokenTriplet? {
        fimTable[family]
    }

    public static func fimTriplet(in tokens: Set<String>) -> FIMTokenTriplet? {
        for triplet in knownFIMTriplets {
            if tokens.contains(triplet.prefix), tokens.contains(triplet.suffix), tokens.contains(triplet.middle) {
                return triplet
            }
        }
        return nil
    }

    public static func reasoningMode(for family: ControlTokenFamily, tokens: Set<String> = []) -> String {
        if let mode = reasoningModes[family] {
            return mode
        }
        if tokens.contains("<think>") { return "tag_think" }
        if tokens.contains("[THINK]") { return "mistral_think" }
        if tokens.contains("[COT_START]") { return "alice_cot" }
        return "none"
    }
}
