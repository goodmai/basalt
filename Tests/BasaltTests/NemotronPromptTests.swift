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
        let labels = ["A", "B"]
        let question = SystemOneQuestion(type: .choice, instructions: "Route?", criteria: .named(["z": "Later", "a": "Now"]))
        let state = try prompt.state("ça/б\n\"ok\"")
        #expect(state == "SYS\n<|im_start|>user\n{\"state\": \"ça/б\\n\\\"ok\\\"\"")
        let tail = try prompt.question(question, codes: labels)
        let fields = #", "question": "Route?", "options": [{"code": "A", "label": "a", "meaning": "Now"}, {"code": "B", "label": "z", "meaning": "Later"}]}"#
        #expect(tail == fields + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        let noun = try prompt.question(.init(type: .noul, instructions: "Open?"), codes: labels)
        #expect(noun.contains(#""code": "A", "label": "false", "meaning": "No, the condition does not hold.""#))
        let score = try prompt.question(.init(type: .score, instructions: "Rate", criteria: .levels(["Fair", "Good"])), codes: labels)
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
        #expect(throws: BasaltError.self) { try prompt.question(q, codes: ["A", "B"]) }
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
        let model = try TinyModel.makeNemotronDecision()
        for layout in NemotronAttentionLayout.allCases {
            let packed = try NemotronDecisionCore.pack(
                stateTokens: [4, 5], questionTokens: [[6, 7]], config: model.config, layout: layout
            )
            #expect(packed.requiresMask == (layout == .stateSeesNoQuestions))
            if packed.requiresMask { continue }
            let n = packed.tokenIDs.count
            let ids = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, n)
            let mask = MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, n, n)
            let reference = try model.readoutLogits(ids, marks: packed.marks, attentionMask: mask)
            let fast = try model.readoutLogits(ids, marks: packed.marks)
            let error = MLX.abs(reference - fast).max().item(Float.self)
            #expect(error < 1e-4)
        }
    }
}

extension NemotronPromptTests {
    @Test
    func boundedTemplateFile() throws {
        let manager = FileManager.default
        let outer = manager.temporaryDirectory.appending(component: UUID().uuidString)
        let model = outer.appending(component: "snapshot")
        try manager.createDirectory(at: model, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: outer) }
        let file = model.appending(component: "decision_template.jinja")
        let data = Data(Self.source.utf8)
        #expect(throws: BasaltError.self) { try NemotronDecisionPrompt.load(from: model, maskTokenID: 253) }
        for bytes in [Data([0xC0, 0x80]), data + Data(repeating: 32, count: 16_385)] {
            try bytes.write(to: file)
            #expect(throws: BasaltError.self) { try NemotronDecisionPrompt.load(from: model, maskTokenID: 253) }
        }
        try data.write(to: file)
        let prompt = try NemotronDecisionPrompt.load(from: model, maskTokenID: 253)
        #expect(prompt.maskTokenID == 253)
        let outside = outer.appending(component: "outside")
        try manager.moveItem(at: file, to: outside)
        try manager.createSymbolicLink(at: file, withDestinationURL: outside)
        #expect(throws: BasaltError.self) { try NemotronDecisionPrompt.load(from: model, maskTokenID: 253) }
    }

    @Test
    func numericLabelsUseTokenText() throws {
        let q = SystemOneQuestion(type: .noul, instructions: "Open?")
        let manifest = NemotronDecisionManifest(labels: [.noul: [.id(32), .text("B")]])
        let tokenizer = ByteTokenizer()
        let labels = try NemotronDecisionEngine.resolveLabelIDs(
            question: q, manifest: manifest, tokenizer: tokenizer, vocabSize: 256, modelID: "tiny"
        )
        let first = try #require(tokenizer.convertIdToToken(32))
        #expect(labels.ids == [32, 66])
        #expect(labels.codes == [first, "B"])
        let rendered = try Self.template().question(q, codes: labels.codes)
        #expect(rendered.contains("\"code\": \"\(first)\""))
        #expect(!rendered.contains("\"code\": 32"))
    }

    @Test
    func rejectReadoutMismatch() async throws {
        let engine = NemotronDecisionEngine(
            model: try TinyModel.makeNemotronDecision(), tokenizer: ByteTokenizer(),
            prompt: try Self.template(), manifest: .init(labels: [.noul: [.id(1), .id(2)]])
        )
        let request = SystemOneRequest(state: "ready", questions: ["ok": .init(type: .noul, instructions: "OK?")])
        let error = await #expect(throws: BasaltError.self) { try await engine.decide(request) }
        #expect(error?.localizedDescription.contains("mismatched decision readout token") == true)
    }

    @Test(arguments: NemotronAttentionLayout.allCases)
    func capCandidatesBeforeResolvingMissingLabels(_ layout: NemotronAttentionLayout) async throws {
        let options = Dictionary(uniqueKeysWithValues: (0 ..< 205).map { (String($0), "Option \($0)") })
        let q = SystemOneQuestion(type: .choice, instructions: "Pick", criteria: .named(options))
        let questions = Dictionary(uniqueKeysWithValues: (0 ..< 5).map { (String($0), q) })
        let engine = NemotronDecisionEngine(
            model: try TinyModel.makeNemotronDecision(), tokenizer: ByteTokenizer(),
            prompt: try Self.template(), layout: layout
        )
        let error = await #expect(throws: BasaltError.self) {
            try await engine.decide(SystemOneRequest(state: "ready", questions: questions))
        }
        #expect(error?.localizedDescription.contains("1024 candidates") == true)
    }
}
