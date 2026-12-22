import Foundation

package struct ComposeBlockCompletion: Codable, Equatable, Sendable {
    package struct Query: Codable, Sendable {
        package let yaml: String
        package let cursor: Int

        package static func decode(_ data: Data) -> Self? {
            guard let query = OrderedJSON.decodeExact(Self.self, from: data),
                  case .scalar(let token)? = OrderedJSON.parse(data, keeping: ["cursor"])?["cursor"],
                  token == String(query.cursor) else { return nil }
            return query
        }

        package init(yaml: String, cursor: Int) {
            (self.yaml, self.cursor) = (yaml, cursor)
        }
    }

    package let start: Int
    package let end: Int
    package let digest: String
    package let candidates: [String]

    package init?(_ query: Query) {
        let text = query.yaml
        guard text.utf8.count <= 256 << 10, let cursor = Self.index(query.cursor, in: text),
              !text.unicodeScalars.contains(where: { $0 != "\n" && CharacterSet.newlines.contains($0) })
        else { return nil }
        let tail = text[cursor...].prefix(while: { !$0.isNewline })
        guard tail.utf8.count <= 512 else { return nil }
        let prefix = text[..<cursor]
        let line = prefix.lastIndex(where: \.isNewline).map { prefix.index(after: $0) } ?? text.startIndex
        let current = prefix[line...]
        guard current.utf8.count <= 512, !current.contains("\t"), !current.contains("#") else { return nil }
        var context = BlockCompletionContext()
        for row in prefix[..<line].split(separator: "\n") {
            guard context.consume(row) else { return nil }
        }
        let body = current.drop(while: { $0 == " " })
        let indent = current.utf8.count - body.utf8.count
        context.checkFollowingKeys(text[tail.endIndex...])
        let matches = context.suggestions(indent: indent, body: body, tail: tail)
        guard !matches.isEmpty else { return nil }
        start = query.cursor - body.utf16.count
        end = query.cursor
        digest = CanonicalManifestDigest.sha256Hex(of: Data(text.utf8))
        candidates = Array(matches.prefix(12))
    }

    package func accepting(_ candidate: String, for query: Query) -> String? {
        guard query.cursor == end, candidates.contains(candidate), Self(query) == self,
              let lower = Self.index(start, in: query.yaml),
              let upper = Self.index(end, in: query.yaml) else { return nil }
        let next = query.yaml.replacingCharacters(in: lower..<upper, with: candidate)
        return next.utf8.count <= 256 << 10 ? next : nil
    }

    package static func index(_ offset: Int, in text: String) -> String.Index? {
        guard offset >= 0, offset <= text.utf16.count else { return nil }
        let position = text.utf16.index(text.utf16.startIndex, offsetBy: offset)
        return String.Index(position, within: text)
    }
}

private struct BlockCompletionContext {
    private var section = ""
    private var group = ""
    private var isStepList = false
    private var step: String?
    private var stepType = ""
    private var fieldCount = 0
    private var thinkingSlot = false
    private var models: [String] = []
    private var steps: [String] = []

    static func matches(_ text: String, _ prefix: Substring) -> Bool {
        if text.hasPrefix(prefix) { return true }
        return !prefix.contains("\"") && text.filter { $0 != "\"" }.hasPrefix(prefix)
    }

    mutating func consume(_ row: Substring) -> Bool {
        let content = row.drop(while: { $0 == " " })
        if content.isEmpty || content.first == "#" { return true }
        let indent = row.utf8.count - content.utf8.count
        guard indent <= 8, indent.isMultiple(of: 2), !content.contains("\t"),
              let visible = BlockSyntaxLimits.visible(content) else { return false }
        let body = visible.trimmingCharacters(in: CharacterSet(charactersIn: " "))
        observe(body[...], indent: indent)
        return true
    }

    private mutating func observe(_ body: Substring, indent: Int) {
        if indent <= 6 {
            step = nil
            stepType = ""
            fieldCount = 0
            thinkingSlot = false
        }
        if indent <= 4 { isStepList = false }
        if indent == 0 {
            section = String(body)
            group = ""
        } else if indent == 2 {
            group = String(body)
            if section == "models:", body.last == ":", let name = Self.identifier(body.dropLast()) {
                if models.count < 256 { models.append(name) }
            }
        } else if indent == 4 {
            isStepList = inDefault && body == "steps:"
        } else if indent == 6, isStepList, body.hasPrefix("- id: ") {
            step = Self.identifier(body.dropFirst(6))
            if let step, steps.count < 256 { steps.append(step) }
        } else if indent == 8, step != nil {
            observeField(body)
        }
    }

    private mutating func observeField(_ body: Substring) {
        fieldCount += 1
        thinkingSlot = fieldCount == 2 && stepType == "model" && body.hasPrefix("model: ")
            && Self.identifier(body.dropFirst(7)) != nil
        if body.hasPrefix("type: ") { stepType = Self.identifier(body.dropFirst(6)) ?? "" }
    }

    mutating func checkFollowingKeys(_ rows: Substring) {
        guard thinkingSlot else { return }
        for row in rows.split(separator: "\n") {
            let body = row.drop(while: { $0 == " " })
            if body.isEmpty || body.first == "#" { continue }
            let indent = row.utf8.count - body.utf8.count
            if indent <= 6 { return }
            guard indent == 8, ["out:", "needs:", "when:"].contains(where: { body.hasPrefix($0) }) else {
                thinkingSlot = false
                return
            }
        }
    }

    private var inDefault: Bool { section == "graphs:" && group == "default:" }

    private static func identifier(_ raw: Substring) -> String? {
        let id = raw.count >= 2 && raw.first == "\"" && raw.last == "\"" ? raw.dropFirst().dropLast() : raw
        guard !id.isEmpty, id.utf8.count <= 128,
              id.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) }) else { return nil }
        return String(id)
    }

}

private extension BlockCompletionContext {
    func suggestions(indent: Int, body: Substring, tail: Substring) -> [String] {
        let rest = tail.drop(while: { $0 == " " })
        if indent == 8, let step {
            if body.hasPrefix("needs: [") {
                return flow(body, tail, names: steps.filter { $0 != step })
            }
            if stepType == "decide" && body.hasPrefix("cascade: [") {
                return flow(body, tail, names: models)
            }
        }
        guard rest.isEmpty || (tail.first == " " && rest.first == "#") else { return [] }
        return options(indent: indent, body: body).filter { $0 != body && Self.matches($0, body) }
    }

    private func flow(_ body: Substring, _ rest: Substring, names: [String]) -> [String] {
        guard let open = body.firstIndex(of: "["), !body.contains("]") else { return [] }
        let available = Set(names)
        let items = body[body.index(after: open)...].split(separator: ",", omittingEmptySubsequences: false)
        guard let partial = items.last else { return [] }
        let prefix = partial.drop(while: { $0 == " " })
        let opening = body[..<prefix.startIndex]
        var used = Set<String>()
        for item in items.dropLast() {
            let trimmed = item.trimmingCharacters(in: CharacterSet(charactersIn: " "))
            guard let id = Self.identifier(trimmed[...]), available.contains(id), used.insert(id).inserted else { return [] }
        }
        let hasQuote = rest.first == "\""
        let suffix = hasQuote ? rest.dropFirst() : rest
        if hasQuote && (prefix.first != "\"" || suffix.isEmpty) { return [] }
        guard let closing = Self.closing(suffix, available, used: &used) else { return [] }
        var result: [String] = []
        for id in names where used.insert(id).inserted {
            let value = ComposeBlockYAMLEscaper.scalar(id)
            guard Self.matches(value, prefix) else { continue }
            let candidate = String(opening) + (hasQuote ? String(value.dropLast()) : value) + closing
            if candidate != body { result.append(candidate) }
            if result.count == 12 { break }
        }
        return result
    }

    private static func closing(_ rest: Substring, _ names: Set<String>, used: inout Set<String>) -> String? {
        guard !rest.isEmpty else { return "]" }
        guard let end = rest.firstIndex(of: "]") else { return nil }
        let tail = rest[rest.index(after: end)...]
        let note = tail.drop(while: { $0 == " " })
        guard note.isEmpty || (tail.first == " " && note.first == "#") else { return nil }
        let more = rest[..<end]
        if more.isEmpty { return "" }
        guard more.first == "," else { return nil }
        for item in more.dropFirst().split(separator: ",", omittingEmptySubsequences: false) {
            let trimmed = item.trimmingCharacters(in: CharacterSet(charactersIn: " "))
            guard let id = identifier(trimmed[...]), names.contains(id), used.insert(id).inserted else { return nil }
        }
        return ""
    }

    private func options(indent: Int, body: Substring) -> [String] {
        switch indent {
        case 0: return ["version: 3", "name: ", "models:", "graphs:", "variables:"]
        case 2 where section == "graphs:": return ["default:"]
        case 4 where section == "models:" && group.hasSuffix(":"): return ["source: "]
        case 4 where inDefault:
            return ["steps:", "output: "] + references("output", steps, body)
        case 6 where isStepList: return ["- id: "]
        case 8 where step != nil: return stepOptions(body)
        default: return []
        }
    }

    private func references(_ key: String, _ names: [String], _ body: Substring) -> [String] {
        guard body.hasPrefix(key + ":") else { return [] }
        var unique = Set<String>()
        var result: [String] = []
        for id in names where unique.insert(id).inserted {
            let quoted = ComposeBlockYAMLEscaper.scalar(id)
            let value = key == "output" || key == "model" ? quoted : "[\(quoted)]"
            let candidate = "\(key): \(value)"
            if Self.matches(candidate, body) { result.append(candidate) }
            if result.count == 12 { break }
        }
        return result
    }

    private func stepOptions(_ body: Substring) -> [String] {
        if body.hasPrefix("type:") {
            return ComposeBlockKind.allCases.filter { $0 != .output }.map { "type: \($0.composeStepType.rawValue)" }
        }
        let inputs = steps.filter { $0 != step }
        var result = stepType.isEmpty ? ["type: "] : []
        if !inputs.isEmpty { result += ["needs: "] + references("needs", inputs, body) }
        switch stepType {
        case "model":
            result += ["model: ", "out: text", "out: json"]
            if thinkingSlot { result += ["enable_thinking: false", "enable_thinking: true"] }
            result += references("model", models, body)
        case "decide": result += ["cascade: ", "out: decision"] + references("cascade", models, body)
        case "tool": result += ["tool: ", "out: json"]
        case "memory": result += ["store: ", "operation: lookup", "out: text"]
        case "approve": result += ["out: approval"]
        default: break
        }
        return result
    }
}
