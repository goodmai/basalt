import Foundation
@testable import BasaltCore
@testable import BasaltServer
@testable import BasaltUI

struct ToolReplay: Decodable, Sendable {
    let name: String
    let prompt: String
    let tool: String?
    let needles: [String]

    enum Verdict: String {
        case pass, cardinality, finish, function, malformed, arguments, content
    }

    private static let directory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "benchmarks/tool-replay")

    static func cases() throws -> [Self] {
        try JSONDecoder().decode([Self].self, from: Data(contentsOf: directory.appending(path: "cases.json")))
    }

    static func tools() throws -> String {
        try String(contentsOf: directory.appending(path: "tools.json"), encoding: .utf8)
    }

    func request(model: String, tools: String, thinking: Bool) throws -> String {
        let messages = try JSONEncoder().encode([["role": "user", "content": prompt]])
        let modelID = try JSONEncoder().encode(model)
        return """
        {"model":\(String(decoding: modelID, as: UTF8.self)),"messages":\(String(decoding: messages, as: UTF8.self)),
        "tools":\(tools),"temperature":0.0,"max_tokens":256,"seed":1,"chat_template_kwargs":{"enable_thinking":\(thinking)}}
        """
    }

    typealias Choice = OpenAIController.ChatCompletionResponse.Choice

    func score(_ choice: Choice) -> (legacy: Bool, strict: Verdict) {
        let message = choice.message
        let calls = message.toolCalls ?? []
        guard let tool else { return Self.control(choice) }
        guard let call = calls.first else { return (false, .cardinality) }
        guard choice.finishReason == "tool_calls" else { return (false, .finish) }
        guard call.function.name == tool else { return (false, .function) }
        guard let raw = call.function.arguments,
              case .object(let fields) = OrderedJSON.parse(Data(raw.utf8)) else { return (false, .malformed) }
        let preview = "\(tool)(\(String(raw.unicodeScalars.prefix(120))))".lowercased()
        let legacy = needles.allSatisfy { preview.contains($0.lowercased()) }
        guard calls.count == 1 else { return (legacy, .cardinality) }
        guard call.type == "function", let id = call.id, !id.isEmpty else { return (legacy, .function) }
        guard Set(fields.map(\.key)).count == fields.count else { return (legacy, .malformed) }
        let args = Dictionary(uniqueKeysWithValues: fields.map { ($0.key, $0.value) })
        return (legacy, Self.matches(tool, args) ? .pass : .arguments)
    }

    private static func control(_ choice: Choice) -> (Bool, Verdict) {
        let text = choice.message.content?.textValue ?? ""
        guard choice.message.toolCalls?.isEmpty != false else { return (false, .cardinality) }
        let legacy = choice.finishReason != "tool_calls" && !text.unicodeScalars.prefix(120).allSatisfy { $0.properties.isWhitespace }
        guard choice.finishReason == "stop" else { return (legacy, .finish) }
        return (legacy, text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? .content : .pass)
    }

    private static func matches(_ tool: String, _ args: [String: OrderedJSON]) -> Bool {
        let strings = args.compactMapValues { try? JSONDecoder().decode(String.self, from: Data($0.text.utf8)) }
        if tool == "read_file" {
            return args.count == 3 && strings == ["path": "Sources/App.swift"]
                && args["start_line"] == .scalar("1") && args["end_line"] == .scalar("20")
        }
        guard args.count == strings.count else { return false }
        return matchesStrings(tool, strings)
    }

    private static func matchesStrings(_ tool: String, _ args: [String: String]) -> Bool {
        switch tool {
        case "browser_navigate": return args == ["url": "https://example.com"] || args == ["url": "https://example.com/"]
        case "write_file": return args == ["path": "notes.txt", "content": "hello world"]
        case "edit_file":
            guard let old = args["target"], old.contains("8080") else { return false }
            return args == ["path": "config.swift", "target": old, "replacement": old.replacingOccurrences(of: "8080", with: "9090")]
        case "apply_diff": return args.count == 2 && args["path"] == "main.swift" && validPatch(args["unified_diff"] ?? "")
        case "grep_search": return ["Sources", "Sources/"].contains { args == ["pattern": "TODO", "path": $0] }
        case "list_dir": return ["Sources/BasaltCore", "Sources/BasaltCore/"].contains { args == ["path": $0] }
        case "run_command": return args == ["command": "git status"]
        case "web_search": return args.mapValues { $0.lowercased() } == ["query": "swift 6.4 span documentation"]
        default: return false
        }
    }

    private static func validPatch(_ patch: String) -> Bool {
        let hunks = DiffParser.parseUnifiedDiff(patch)
        guard hunks.count == 1, let hunk = hunks.first,
              ["main.swift", "a/main.swift"].contains(hunk.oldFile ?? ""),
              ["main.swift", "b/main.swift"].contains(hunk.newFile ?? ""),
              let counts = DiffParser.hunkCounts(hunk.header),
              counts.old == hunk.lines.count - 1, counts.new == counts.old else { return false }
        let deletions = hunk.lines.filter { $0.type == .deletion }
        let additions = hunk.lines.filter { $0.type == .addition }
        guard deletions.count == 1, additions.count == 1, let old = deletions.first?.text, old.contains("foo") else { return false }
        return additions.first?.text == old.replacingOccurrences(of: "foo", with: "bar")
    }
}
