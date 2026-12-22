import BasaltCore
import BasaltServer
import Foundation
import Testing
@testable import BasaltCLI

@Suite("Compose editor confirmations and YAML suggestions (#1674)")
struct ComposeEditorTests {
    private typealias Binding = ComposeDeploymentBook.Binding
    private typealias Completion = ComposeBlockCompletion

    private static func inventory(_ path: String = "/cache/pinned") throws -> ComposeReviewCache {
        let graph = ComposeBlockGraph(
            nodes: [ComposeBlockNode(id: "chat", kind: .model, label: "Chat", modelOrRef: "org/chat")], edges: []
        )
        let yaml = try graph.compileComposeV3YAML(name: "demo", distillation: nil)
        let spec = try ComposeHost.parse(ComposeApply(yaml: yaml))
        return try #require(ComposeReviewCache(spec, spec) { _ in
            .init(path: path, bytes: 42, neuralEngine: false)
        })
    }

    @Test("The host, operation, exact source, inventory and resolved revision must match")
    func binding() throws {
        var book = ComposeDeploymentBook()
        var other = ComposeDeploymentBook()
        let cached = try Self.inventory()
        let changed = try Self.inventory("/cache/replaced")
        let proposed = Binding.source("café", revision: "a")
        let issued = book.issue(proposed, inventory: cached)
        let token = try #require(issued)
        #expect(other.take(token)?.matches(proposed, inventory: cached) != true)
        #expect(book.take(token)?.matches(proposed, inventory: cached) == true)
        #expect(book.take(token)?.matches(proposed, inventory: cached) != true)
        for binding in [Binding.source("cafe\u{301}", revision: "a"), .source("café", revision: "b"), .rollback(UUID())] {
            let next = book.issue(proposed, inventory: cached)
            let mismatch = try #require(next)
            #expect(book.take(mismatch)?.matches(binding, inventory: cached) != true)
            #expect(book.take(mismatch)?.matches(proposed, inventory: cached) != true)
        }
        let staleTicket = book.issue(proposed, inventory: cached)
        let stale = try #require(staleTicket)
        #expect(book.take(stale)?.matches(proposed, inventory: changed) != true)
        #expect(book.issue(.rollback(UUID()), inventory: cached) == nil)
        #expect(try cached.path("org/chat") == "/cache/pinned")
        #expect(throws: BasaltError.self) { try cached.path("org/unknown") }
    }

    @Test("Expiration, eviction and degraded recovery invalidate outstanding tickets")
    func expiry() throws {
        var book = ComposeDeploymentBook()
        let cached = try Self.inventory()
        let binding = Binding.source("draft", revision: "version")
        let now = ContinuousClock.now
        var tokens: [String] = []
        for _ in 0...32 {
            let issued = book.issue(binding, inventory: cached, now: now)
            tokens.append(try #require(issued))
        }
        #expect(book.take(tokens[0], now: now)?.matches(binding, inventory: cached) != true)
        #expect(book.take(tokens[1], now: now.advanced(by: .seconds(299)))?.matches(binding, inventory: cached) == true)
        #expect(book.take(tokens[2], now: now.advanced(by: .seconds(300)))?.matches(binding, inventory: cached) != true)
        book.committed(UUID(), restoring: nil)
        #expect(book.take(tokens[3], now: now)?.matches(binding, inventory: cached) != true)
        let issuedTicket = book.issue(binding, inventory: cached)
        let ticket = try #require(issuedTicket)
        let generation = book.generation
        book.restorationFailed()
        #expect(book.degraded)
        #expect(book.generation != generation)
        #expect(book.take(ticket)?.matches(binding, inventory: cached) != true)
        #expect(book.issue(binding, inventory: cached) == nil)
    }

    @Test("Completion fills just one reference, respecting quoted entries, suffixes and comments")
    func inlineLists() throws {
        let head = """
        graphs:
          default:
            steps:
              - id: one
                type: model
              - id: two
                type: model
              - id: three
                type: model
              - id: current
                type: model
        """
        let start = head + "\n        needs: [\"one\", \"tw"
        let end = "\", three] # пример"
        let input = Completion.Query(yaml: start + end, cursor: start.utf16.count)
        let match = try #require(Completion(input))
        #expect(match.candidates == ["needs: [\"one\", \"two"])
        let replacement = try #require(match.candidates.first)
        #expect(match.accepting(replacement, for: input) == start + "o" + end)
        for tail in ["two, ", "two, missing", "two, two, ", ", ", "current", "unknown, "] {
            let text = head + "\n        needs: [" + tail
            let result = Completion(.init(yaml: text, cursor: text.utf16.count))
            if tail == "two, " {
                #expect(result?.candidates == ["needs: [two, \"one\"]", "needs: [two, \"three\"]"])
            } else {
                #expect(result == nil)
            }
        }
    }

    @Test("Root keys, model declarations, step types, dependencies and outputs are scoped to their mapping")
    func references() throws {
        let root = "version: 3\nname: \"облако 🌤\"\nmodels:\n  first:\n"
        let step = root + "    source: \"org/a\"\ngraphs:\n  default:\n    steps:\n      - id: \"one\"\n"
        let inputs = step + "        type: model\n"
        let next = inputs + "        model: \"first\"\n      - id: two\n        type: decide\n"
        try check("ver", "version: 3")
        try check(root + "    so", "source: ")
        try check(step + "        type: de", "type: decide")
        let withModel = inputs + "        model: \"first\"\n"
        try check(withModel + "        enable", "enable_thinking: false")
        try check(withModel + "        enable_thinking: t", "enable_thinking: true")
        let invalid = next + "        enable"
        #expect(Completion(.init(yaml: invalid, cursor: invalid.utf16.count)) == nil)
        try check(inputs + "        model: fi", "model: \"first\"")
        try check(next + "        cascade: [", "cascade: [\"first\"]")
        try check(next + "        needs: [", "needs: [\"one\"]")
        try check(next + "    output: t", "output: \"two\"")
        for text in [root + "    type:", next + "        model:", inputs + "        needs: ", next + "        needs: [two"] {
            #expect(Completion(.init(yaml: text, cursor: text.utf16.count)) == nil)
        }
    }

    @Test
    func directReplySlot() {
        let start = "graphs:\n  default:\n    steps:\n      - id: a\n        type: model\n"
        let model = start + "        model: a\n"
        let query = "        en"
        let cursor = (model + query).utf16.count
        let valid = model + query + "\n        out: text\n      - id: b\n        enable_thinking: false"
        #expect(Completion(.init(yaml: valid, cursor: cursor))?.candidates.count == 2)
        #expect(Completion(.init(yaml: start + query, cursor: (start + query).utf16.count)) == nil)
        for key in ["in: {task: x}", "in: {questions: [a]}", "enable_thinking: false", "model: b", "type: model"] {
            let line = "        " + key + "\n"
            let prior = model + line + query
            let later = model + query + "\n        # comment\n        out: text\n" + line
            #expect(Completion(.init(yaml: prior, cursor: prior.utf16.count)) == nil)
            #expect(Completion(.init(yaml: later, cursor: cursor)) == nil)
        }
        let after = model + "        out: text\n" + query
        #expect(Completion(.init(yaml: after, cursor: after.utf16.count)) == nil)
    }

    private func check(_ before: String, _ replacement: String) throws {
        let full = before + "\n# tail"
        let query = Completion.Query(yaml: full, cursor: before.utf16.count)
        let found = try #require(Completion(query))
        #expect(found.candidates.contains(replacement))
        let after = try #require(found.accepting(replacement, for: query))
        #expect(after.hasSuffix(replacement + "\n# tail"))
        #expect(after.prefix(3) == "ver")
        #expect(found.accepting(replacement, for: .init(yaml: before + "\n# edit", cursor: query.cursor)) == nil)
        #expect(found.accepting(replacement, for: .init(yaml: full, cursor: query.cursor - 1)) == nil)
        #expect(found.accepting("unrelated", for: query) == nil)
    }

    @Test("Invalid cursors, inline comments and unsupported contexts cannot edit the text")
    func cursorSafety() {
        let text = "🌊"
        for offset in [-1, 1, 3, Int.max] { #expect(Completion(.init(yaml: text, cursor: offset)) == nil) }
        for source in ["# version", "    # model", "\tgra", "name: \"graph", "name: |\n    ver"] {
            #expect(Completion(.init(yaml: source, cursor: source.utf16.count)) == nil)
        }
        let huge = String(repeating: "a", count: 256 << 10) + "\n"
        #expect(Completion(.init(yaml: huge, cursor: huge.utf16.count)) == nil)
        #expect(Completion(.init(yaml: "version: 2", cursor: 3)) == nil)
    }

    @Test("No more than twelve models are suggested, and whitespace is preserved")
    func suggestionLimit() throws {
        let models = (1...35).map { "  m\($0):\n    source: \"org/\($0)\"" }.joined(separator: "\n")
        let source = "models:\n\(models)\ngraphs:\n  default:\n    steps:\n      - id: a\n        type: model\n        model: "
        let query = Completion.Query(yaml: source, cursor: source.utf16.count)
        let row = try #require(Completion(query))
        #expect(row.candidates.count == 12)
        #expect(row.candidates.first == "model: \"m1\"")
        let choice = try #require(row.candidates.last)
        #expect(row.accepting(choice, for: query) == source + "\"m12\"")
    }
}

extension ComposeEditorTests {
    @Test("Unsupported syntax before the insertion point must not produce misleading suggestions")
    func ambiguous() throws {
        for prefix in ["name: >\n", "name: |\n", " \tfoo: 2\n", "a: \"open\n", "   a: a\n", "a:\r\n", "a:\u{2028}", "          id: invalid\n"] {
            let text = prefix + "gra"
            #expect(Completion(.init(yaml: text, cursor: text.utf16.count)) == nil)
        }
        let root = "version: 3\ngraphs: # one\n  default:  \n    steps:\n      - id: one\n        type: model\n"
        let second = root + "      - id: two\n        type: \"model\" # normal\n"
        let start = second + "      - id: three\n        type: model\n        needs: [\"on"
        for tail in ["\"", " \"]", "\",\ttwo]", "\",\u{a0}two]"] {
            #expect(Completion(.init(yaml: start + tail, cursor: start.utf16.count)) == nil)
        }
        let allowed = start + "\", two]"
        #expect(Completion(.init(yaml: allowed, cursor: start.utf16.count)) != nil)
        let text = start + "\"] # reviewed"
        let query = Completion.Query(yaml: text, cursor: start.utf16.count)
        let match = try #require(Completion(query))
        let candidate = try #require(match.candidates.first)
        #expect(match.accepting(candidate, for: query) == start + "e\"] # reviewed")
    }

    @Test("Cascades omit names on both sides, preserve comments and refuse malformed scalars")
    func flow() throws {
        let start = "models:\n  a:\n  b:\n  c:\ngraphs:\n  default:\n    steps:\n      - id: step\n        type: \"decide\"\n        cascade: [a, "
        let query = Completion.Query(yaml: start + ", \"c\"]  # keep", cursor: start.utf16.count)
        let match = try #require(Completion(query))
        #expect(match.candidates == ["cascade: [a, \"b\""])
        #expect(match.accepting("cascade: [a, \"b\"", for: query) == start + "\"b\", \"c\"]  # keep")
        for invalid in ["\ta", "\u{a0}a", "a\u{a0}", "a\t", "a, a"] {
            let text = start.replacingOccurrences(of: "[a,", with: "[\(invalid),")
            #expect(Completion(.init(yaml: text + "]", cursor: text.utf16.count)) == nil)
        }
        for tail in [", \tc]", ", \u{a0}c]", ", c\u{a0}]", ", c\t]", ", c, c]", "]\t# end"] {
            #expect(Completion(.init(yaml: start + tail, cursor: start.utf16.count)) == nil)
        }
    }

    @Test("A valid draft at the byte limit cannot grow on completion")
    func sizeLimit() throws {
        let text = "#" + String(repeating: "x", count: (256 << 10) - 5) + "\ngra"
        let query = Completion.Query(yaml: text, cursor: text.utf16.count)
        let completion = try #require(Completion(query))
        #expect(completion.accepting("graphs:", for: query) == nil)
    }

    @Test("A starting graph with unrepresentable fields cannot silently lose them")
    func unsupportedBase() throws {
        let yaml = try ComposeBlockGraph.starterTemplate.compileComposeV3YAML(name: "demo")
        let current = try ComposeHost.parse(ComposeApply(yaml: yaml))
        try #require(ComposeFile.editableGraph(current))
        var changed = current
        changed.models[current.answer]?.idleUnload = 45
        #expect(!ComposeFile.editableGraph(changed))
        changed = current
        changed.answer = ""
        #expect(!ComposeFile.editableGraph(changed))
        changed = current
        changed.answerAdapter = "unlisted"
        #expect(!ComposeFile.editableGraph(changed))
        changed = current
        changed.experimental.zeroCopyBody = true
        #expect(!ComposeFile.editableGraph(changed))
        changed = current
        changed.graphs["default"]?.steps[0].maxTokens = 55
        #expect(!ComposeFile.editableGraph(changed))
    }
}

extension ComposeEditorTests {
    @Test("An expired ticket cannot cause a still-valid confirmation to be evicted")
    func expiredBeforeEviction() throws {
        var book = ComposeDeploymentBook()
        let cached = try Self.inventory()
        let binding = Binding.source("draft", revision: "preview")
        let start = ContinuousClock.now
        let later = start.advanced(by: .seconds(200))
        let end = start.advanced(by: .seconds(300))
        let oldIssued = book.issue(binding, inventory: cached, now: start)
        let old = try #require(oldIssued)
        var live: [String] = []
        for _ in 0..<31 {
            let next = book.issue(binding, inventory: cached, now: later)
            live.append(try #require(next))
        }
        let newestIssued = book.issue(binding, inventory: cached, now: end)
        let newest = try #require(newestIssued)
        #expect(book.take(old, now: end) == nil)
        for token in live + [newest] {
            #expect(book.take(token, now: end)?.matches(binding, inventory: cached) == true)
        }
    }

    @Test("Registry hosts and bare model names cannot become cache-only Hugging Face references")
    func repositories() {
        for name in ["localhost", "LocalHost", "DOCKER.IO", "cr.hf.co", "registry.example.com", "localhost:5500"] {
            #expect(!ComposeReviewCache.isRepository(name + "/chat"))
        }
        #expect(!ComposeReviewCache.isRepository("chat"))
        #expect(ComposeReviewCache.isRepository("mlx-community/qwen3.local"))
    }

    @Test("The review includes timestamps, sizes, inodes and cache scope", TrainingScratch())
    func stamps() throws {
        let directory = try TrainingScratch.make()
        let config = directory.appending(component: "config.json")
        let shard = directory.appending(component: "model.safetensors")
        try Data("{}".utf8).write(to: config)
        try Data([1]).write(to: shard)
        let first = try #require(ComposeReviewCache.Entry.inspect(directory))
        #expect(first.bytes == 1)
        #expect(first.contents.count == 2)
        #expect(first == ComposeReviewCache.Entry.inspect(directory))
        try Data([2]).write(to: shard, options: .atomic)
        let second = try #require(ComposeReviewCache.Entry.inspect(directory))
        #expect(first != second)
        try Data().write(to: shard)
        #expect(ComposeReviewCache.Entry.inspect(directory) == nil)
        try Data([3]).write(to: shard)
        let outside = try TrainingScratch.make().appending(component: "config.json")
        try FileManager.default.moveItem(at: config, to: outside)
        try FileManager.default.createSymbolicLink(at: config, withDestinationURL: outside)
        #expect(ComposeReviewCache.Entry.inspect(directory) == nil)
    }

    @Test("Cache review excludes non-text decision bundles", TrainingScratch(),
          arguments: ["laya_decision.json", "openjev_config.json", SystemOneBankManifest.fileName])
    func rejectedBundles(_ marker: String) throws {
        let directory = try TrainingScratch.make()
        for file in ["config.json", "model.safetensors", "head.safetensors"] {
            try Data([1]).write(to: directory.appending(component: file))
        }
        try #require(ComposeReviewCache.Entry.inspect(directory) != nil)
        try Data([1]).write(to: directory.appending(component: marker))
        #expect(ComposeReviewCache.Entry.inspect(directory) == nil)
    }
}
