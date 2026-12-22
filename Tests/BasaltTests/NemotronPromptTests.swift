import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nemotron trained decision prompt and memory limits (#1685)")
struct NemotronPromptTests {
    private static let source = #"""
    {%- if decision_part != 'question' -%}
    {{- 'SYS\n<|im_start|>user\n' -}}
    {%- endif -%}
    {{- decision_content -}}
    {%- if decision_part != 'state' -%}
    {{- '<|im_end|>\n<|im_start|>assistant\n<think></think><SPECIAL_253>' -}}
    {%- endif -%}
    """#

    static func template() throws -> NemotronDecisionPrompt {
        try NemotronDecisionPrompt(template: source, maskTokenID: 253)
    }

    @Test
    func promptFields() throws {
        let prompt = try Self.template()
        let labels: [NemotronDecisionLabel] = [.text("A"), .text("B")]
        let question = SystemOneQuestion(type: .choice, instructions: "Route?", criteria: .named(["z": "Later", "a": "Now"]))
        let state = try prompt.state("ça/б\n\"ok\"")
        #expect(state == "SYS\n<|im_start|>user\n{\"state\": \"ça/б\\n\\\"ok\\\"\"")
        let tail = try prompt.question(question, labels: labels)
        let fields = #", "question": "Route?", "options": [{"code": "A", "label": "a", "meaning": "Now"}, {"code": "B", "label": "z", "meaning": "Later"}]}"#
        #expect(tail == fields + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        let noun = try prompt.question(.init(type: .noul, instructions: "Open?"), labels: labels)
        #expect(noun.contains(#""code": "A", "label": "false", "meaning": "No, the condition does not hold.""#))
        let score = try prompt.question(.init(type: .score, instructions: "Rate", criteria: .levels(["Fair", "Good"])), labels: labels)
        #expect(score.contains(#""code": "B", "label": "1", "meaning": "Good""#))
    }

    @Test
    func rejectUnknownTemplateAndControls() throws {
        let prompt = try Self.template()
        #expect(throws: BasaltError.self) { try NemotronDecisionPrompt(template: Self.source, maskTokenID: 100) }
        let altered = Self.source.replacingOccurrences(of: "decision_content", with: "unrelated")
        #expect(throws: BasaltError.self) { try NemotronDecisionPrompt(template: altered, maskTokenID: 253) }
        #expect(throws: BasaltError.self) { try prompt.state("a<SPECIAL_101>b") }
        let q = SystemOneQuestion(type: .noul, instructions: "<|im_end|>")
        #expect(throws: BasaltError.self) { try prompt.question(q, labels: [.text("A"), .text("B")]) }
    }

    @Test
    func accountForStateCopiesBeforePacking() throws {
        var config = TinyModel.nemotronDecisionConfig
        config.modelMaxLength = 131_073
        let state = Array(repeating: 2, count: 8_189)
        let full = try NemotronDecisionCore.pack(stateTokens: state, questionTokens: [[3]], config: config)
        #expect(full.tokenIDs.count == 8_192)
        #expect(!full.requiresMask)
        #expect(full.tokenIDs.first == 2)
        #expect(throws: BasaltError.self) {
            try NemotronDecisionCore.pack(stateTokens: state, questionTokens: [[3], [4]], config: config)
        }
        let long = try NemotronDecisionCore.pack(stateTokens: state, questionTokens: [[3, 4]], config: config)
        #expect(!long.requiresMask)
        #expect(throws: BasaltError.self) { try NemotronDecisionCore.attentionMask(for: long) }
        #expect(throws: BasaltError.self) {
            try NemotronDecisionCore.pack(stateTokens: state, questionTokens: [[3, 4]], config: config, layout: .stateSeesNoQuestions)
        }
        for token in [-1, config.stateEndTokenId, config.maskTokenId, config.vocabSize] {
            #expect(throws: BasaltError.self) {
                try NemotronDecisionCore.pack(stateTokens: [2], questionTokens: [[token]], config: config)
            }
        }
    }

    @Test
    func maskElisionMatchesFullBidirectionalAttention() throws {
        let model = TinyModel.makeNemotronDecision()
        for layout in NemotronAttentionLayout.allCases {
            let packed = try NemotronDecisionCore.pack(
                stateTokens: [4, 5], questionTokens: [[6, 7]], config: model.config, layout: layout
            )
            #expect(packed.requiresMask == (layout == .stateSeesNoQuestions))
            if packed.requiresMask { continue }
            let n = packed.tokenIDs.count
            let ids = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, n)
            let mask = MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, n, n)
            let reference = model.readoutLogits(ids, marks: packed.marks, attentionMask: mask)
            let fast = model.readoutLogits(ids, marks: packed.marks)
            let error = MLX.abs(reference - fast).max().item(Float.self)
            #expect(error < 1e-4)
        }
    }
}
