import Foundation

public struct NemotronDecisionPrompt: Sendable {
    private let prefix: String
    private let suffix: String
    package let maskTokenID: Int

    package static func load(from directory: URL, maskTokenID: Int) throws(BasaltError) -> Self {
        let url = directory.appending(component: "decision_template.jinja")
        let bytes = try HubPathContainment.readContainedFile(url, under: directory, maxBytes: 16_384)
        guard let text = String(data: bytes, encoding: .utf8) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "expected a UTF-8 decision template")
        }
        return try Self(template: text, maskTokenID: maskTokenID)
    }

    public init(template: String, maskTokenID: Int) throws(BasaltError) {
        let rows = template.trimmingCharacters(in: .whitespacesAndNewlines).components(separatedBy: "\n")
        let end = "{%- endif -%}"
        let marker = "<SPECIAL_\(maskTokenID)>"
        guard rows.count == 7,
              rows[0] == "{%- if decision_part != 'question' -%}",
              let header = Self.literal(rows[1]), rows[2] == end,
              rows[3] == "{{- decision_content -}}",
              rows[4] == "{%- if decision_part != 'state' -%}",
              let tail = Self.literal(rows[5]), rows[6] == end,
              tail.hasSuffix(marker) else {
            throw .modelConfigurationInvalid(path: "decision_template.jinja", reason: "unsupported decision template or readout marker")
        }
        prefix = header
        suffix = String(tail.dropLast(marker.count))
        self.maskTokenID = maskTokenID
    }

    private static func literal(_ row: String) -> String? {
        let open = "{{- '"
        let close = "' -}}"
        guard row.hasPrefix(open), row.hasSuffix(close), row.count >= open.count + close.count else { return nil }
        let value = String(row.dropFirst(open.count).dropLast(close.count)).replacingOccurrences(of: "\\n", with: "\n")
        return value.contains(where: { "'\\{}".contains($0) }) ? nil : value
    }

    package func state(_ text: String) throws(BasaltError) -> String {
        try prefix + "{\"state\": " + Self.json(text)
    }

    package func question(_ value: SystemOneQuestion, labels: [NemotronDecisionLabel]) throws(BasaltError) -> String {
        let (keys, descriptions) = SystemOneCore.options(value)
        let meanings = value.type == .noul && value.criteria == nil
            ? ["No, the condition does not hold.", "Yes, the condition holds."]
            : descriptions
        guard labels.count >= keys.count else {
            throw .invalidRequestStructure(details: "nemotron decision: insufficient option labels")
        }
        let questionText = try Self.json(value.instructions)
        var options: [String] = []
        var remaining = 1_048_576
        for i in keys.indices {
            let code = try Self.json(labels[i])
            let label = try Self.json(keys[i])
            let meaning = try Self.json(meanings[i])
            remaining -= code.utf8.count + label.utf8.count + meaning.utf8.count
            guard remaining >= 0 else { throw .invalidRequestStructure(details: "nemotron decision: options too large") }
            options.append("{\"code\": \(code), \"label\": \(label), \"meaning\": \(meaning)}")
        }
        return ", \"question\": \(questionText), \"options\": [" + options.joined(separator: ", ") + "]}" + suffix
    }

    private static func json(_ value: some Encodable) throws(BasaltError) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        guard let data = try? encoder.encode(value), data.count <= 1_048_576 else {
            throw .invalidRequestStructure(details: "nemotron decision: invalid or oversized field")
        }
        let text = String(decoding: data, as: UTF8.self)
        guard !text.contains("<|im_start|>"), !text.contains("<|im_end|>"), !text.contains("<SPECIAL_") else {
            throw .invalidRequestStructure(details: "nemotron decision: reserved control token in field")
        }
        return text
    }
}

extension NemotronDecisionCore {
    package static let maxDenseTokens = 8_192

    package static func needsMask(layout: NemotronAttentionLayout, questions: Int) -> Bool {
        questions > 1 || layout == .stateSeesNoQuestions
    }

    package static func tokenLimit(
        config: NemotronDecisionConfig, layout: NemotronAttentionLayout, questions: Int
    ) -> Int {
        let cap = needsMask(layout: layout, questions: questions) ? maxDenseTokens : 131_072
        return min(cap, config.effectiveMaxLength)
    }

    static func validateSegments(
        state: [Int], questions: [[Int]], config: NemotronDecisionConfig, layout: NemotronAttentionLayout
    ) throws(BasaltError) {
        let limit = tokenLimit(config: config, layout: layout, questions: questions.count)
        guard (1 ... SystemOneCore.maxQuestions).contains(questions.count), limit > 0 else {
            throw .invalidRequestStructure(details: "nemotron decision: invalid question count or token limit")
        }
        let copies = layout == .stateSeesOwnQuestion ? questions.count : 1
        guard state.count < limit, state.count + 1 <= limit / copies else {
            throw .contextLengthExceeded(maxTokens: limit, requested: max(limit + 1, state.count))
        }
        var used = (state.count + 1) * copies
        try validateContent(state, config: config)
        for question in questions {
            guard question.count < limit - used else {
                throw .contextLengthExceeded(maxTokens: limit, requested: max(limit + 1, question.count))
            }
            used += question.count + 1
            try validateContent(question, config: config)
        }
    }

    private static func validateContent(_ tokens: [Int], config: NemotronDecisionConfig) throws(BasaltError) {
        let end = config.stateEndTokenId
        let mask = config.maskTokenId
        let vocabulary = 0 ..< max(0, config.vocabSize)
        guard config.vocabSize <= Int(Int32.max), end != mask, vocabulary.contains(end), vocabulary.contains(mask),
              tokens.allSatisfy({ vocabulary.contains($0) && $0 != mask && $0 != end }) else {
            throw .invalidRequestStructure(details: "nemotron decision: reserved or out-of-range token")
        }
    }
}
