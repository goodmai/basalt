import Foundation
import BasaltCore

struct FrontierMathPromptItem: Sendable {
    var id: String
    var prompt: String
    var expected: String?
    var metadata: [String: String]
}

enum FrontierMathScoring {
    static func extractBoxed(_ text: String) -> String? {
        guard let range = text.range(of: "\\boxed{") else { return nil }
        var depth = 1
        var cursor = range.upperBound
        while cursor < text.endIndex && depth > 0 {
            let ch = text[cursor]
            if ch == "{" { depth += 1 }
            else if ch == "}" { depth -= 1 }
            if depth == 0 {
                return String(text[range.upperBound ..< cursor]).trimmingCharacters(in: .whitespacesAndNewlines)
            }
            cursor = text.index(after: cursor)
        }
        return nil
    }

    static func normalizedAnswer(_ text: String) -> String {
        let candidate = extractBoxed(text) ?? text
        let stripped = candidate
            .replacingOccurrences(of: "$", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return stripped.lowercased()
    }

    static func scoreText(response: String, expected: String?) -> (passed: Bool, score: Double) {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return (false, 0.0) }
        guard let expected, !expected.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return (true, 1.0)
        }
        let normExpected = normalizedAnswer(expected)
        let normResponse = normalizedAnswer(trimmed)
        let matched = normResponse == normExpected || trimmed.lowercased().contains(normExpected)
        return (matched, matched ? 1.0 : 0.0)
    }

    static func scoreLeanResponse(_ response: String) -> (passed: Bool, score: Double) {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return (false, 0.0) }
        let tokens = trimmed.split { !($0.isLetter || $0.isNumber || $0 == "_") }
        let hasSorry = tokens.contains { $0 == "sorry" }
        let hasProofCue = trimmed.contains("theorem ") || trimmed.contains("lemma ") || trimmed.contains("by")
        let passed = hasProofCue && !hasSorry
        return (passed, passed ? 1.0 : 0.0)
    }
}

enum FrontierMathAdapterRunner {
    static func execute(
        adapterID: String,
        items: [FrontierMathPromptItem],
        context: BenchmarkTaskContext,
        score: @Sendable (String, FrontierMathPromptItem) -> (passed: Bool, score: Double)
    ) async throws -> BenchmarkAdapterOutput {
        let maxTokens = max(16, context.task.params["max_tokens"]?.intValue ?? 1024)
        let limit = context.task.params["limit"]?.intValue
        let selected = limit.flatMap { $0 > 0 ? Array(items.prefix($0)) : nil } ?? items
        var samples: [BenchmarkSampleRecord] = []
        for item in selected {
            try Task.checkCancellation()
            let payload: [String: Any] = [
                "model": context.resolvedModelName,
                "messages": [["role": "user", "content": item.prompt]],
                "max_tokens": maxTokens,
                "temperature": context.temperature,
                "seed": context.seed,
            ]
            let (json, reply) = try await context.endpoint.postJSON("/v1/chat/completions", payload: payload)
            let answer = BenchmarkStats.extractChatContent(json)
            let usage = BenchmarkStats.extractUsage(json)
            let verdict = score(answer, item)
            var record = BenchmarkSampleRecord(
                id: item.id, adapter: adapterID, model: context.resolvedModelName,
                prompt: item.prompt, answer: answer, score: verdict.score
            )
            record.dataset = context.task.dataset
            record.expected = item.expected
            record.latencyMs = reply.totalMs
            record.ttftMs = reply.ttftMs
            record.promptTokens = usage.prompt
            record.completionTokens = usage.completion
            record.passed = verdict.passed
            record.metadata = item.metadata
            samples.append(record)
        }
        let accuracy = Double(samples.filter(\.passed).count) / Double(max(1, samples.count))
        let metrics: [String: Double] = [
            "accuracy": accuracy,
            "task_count": Double(samples.count),
            "p50_ms": BenchmarkStats.percentile(samples.map(\.latencyMs), 0.5),
        ]
        return BenchmarkAdapterOutput(samples: samples, metrics: metrics)
    }
}

public struct OpenAIMathAdapter: BenchmarkAdapter {
    public let id = "openai-math"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "OpenAI math manuscripts (CONTENTS.md), Lean 4 proofs, and reasoning traces adapter"

    public init() {}

    static let smokeTasks: [OpenAIMathTaskDescriptor] = [
        OpenAIMathTaskDescriptor(
            id: "openai-math-smoke-001",
            kind: .manuscript,
            title: "Sum of first n odd integers",
            prompt: "Compute the sum of the first 7 positive odd integers and place the integer in \\boxed{...}.",
            relativePath: "CONTENTS.md",
            expected: "49"
        ),
    ]

    public func loadTasks(from path: String?) throws -> [OpenAIMathTaskDescriptor] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeTasks
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            let loaded = try OpenAIMathParser.loadDirectory(at: url)
            guard !loaded.isEmpty else {
                throw BenchmarkError.invalidResponse("openai-math directory '\(url.path)' yielded zero tasks")
            }
            return loaded
        }
        let markdown = try FrontierMathFileIO.readUTF8(at: url, under: url.deletingLastPathComponent())
        let manuscripts = OpenAIMathParser.parseContentsMarkdown(markdown)
        guard !manuscripts.isEmpty else {
            throw BenchmarkError.invalidResponse("openai-math file '\(url.path)' contained no manuscript entries")
        }
        return manuscripts.map {
            OpenAIMathTaskDescriptor(
                id: "openai-math-\($0.number)",
                kind: .manuscript,
                title: $0.title,
                prompt: "Analyze manuscript \($0.number) (\($0.title)): \($0.summary)",
                relativePath: $0.preprintLinks.first
            )
        }
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let tasks = try loadTasks(from: context.task.dataset)
        let items = tasks.map { task in
            FrontierMathPromptItem(
                id: task.id,
                prompt: task.prompt,
                expected: task.expected,
                metadata: ["kind": task.kind.rawValue, "title": task.title]
            )
        }
        return try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, item in
            if item.metadata["kind"] == OpenAIMathTaskDescriptor.Kind.lean.rawValue {
                return FrontierMathScoring.scoreLeanResponse(answer)
            }
            return FrontierMathScoring.scoreText(response: answer, expected: item.expected)
        }
    }
}

public struct AnthropicFormalMathAdapter: BenchmarkAdapter {
    public let id = "anthropic-formal-math"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Anthropic Palomar Lean 4 formal-math and Fermat's Last Theorem benchmark adapter"

    public init() {}

    static let smokeManifests: [PalomarProjectManifest] = {
        var manifest = PalomarProjectManifest(
            id: "palomar-smoke",
            name: "NatAddZero",
            problem: "Prove `theorem nat_add_zero (n : Nat) : n + 0 = n := by` in Lean 4 without sorry.",
            status: "active",
            leanVersion: "v4.14.0"
        )
        manifest.theoremSignatures = ["theorem nat_add_zero (n : Nat) : n + 0 = n"]
        return [manifest]
    }()

    public func loadManifests(from path: String?) throws -> [PalomarProjectManifest] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeManifests
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            let manifests = try AnthropicFormalMathParser.loadDirectory(at: url)
            guard !manifests.isEmpty else {
                throw BenchmarkError.invalidResponse("anthropic-formal-math directory '\(url.path)' yielded zero manifests")
            }
            return manifests
        }
        let content = try FrontierMathFileIO.readUTF8(at: url, under: url.deletingLastPathComponent())
        if url.pathExtension.lowercased() == "md" {
            let rows = AnthropicFormalMathParser.parseReadmeProjects(content)
            guard !rows.isEmpty else {
                throw BenchmarkError.invalidResponse("README '\(url.path)' contained no project table rows")
            }
            return rows.map {
                var manifest = PalomarProjectManifest(
                    id: $0.name,
                    name: $0.name,
                    problem: $0.description.isEmpty ? $0.name : $0.description,
                    status: $0.status
                )
                manifest.challengeFile = $0.path
                return manifest
            }
        }
        return [AnthropicFormalMathParser.parseFormalizationYAML(content, fallbackID: url.deletingPathExtension().lastPathComponent)]
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let manifests = try loadManifests(from: context.task.dataset)
        let items = manifests.map { manifest -> FrontierMathPromptItem in
            let sigs = manifest.theoremSignatures.joined(separator: "\n")
            let prompt = sigs.isEmpty
                ? "Provide a complete Lean 4 proof (no sorry) for \(manifest.name): \(manifest.problem)"
                : "Provide a complete Lean 4 proof (no sorry) for \(manifest.name):\n\(sigs)"
            return FrontierMathPromptItem(
                id: manifest.id,
                prompt: prompt,
                expected: nil,
                metadata: ["status": manifest.status, "name": manifest.name]
            )
        }
        return try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, _ in
            FrontierMathScoring.scoreLeanResponse(answer)
        }
    }
}

public struct DeepMindIMOBenchAdapter: BenchmarkAdapter {
    public let id = "deepmind-imobench"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Google DeepMind superhuman IMO-AnswerBench, IMO-ProofBench, IMO-GradingBench & Aletheia adapter"

    public init() {}

    static let smokeRecords: [IMOBenchRecord] = [
        IMOBenchRecord(
            id: "imo-smoke-001",
            subset: .answerBench,
            problem: "Find the smallest positive integer n such that 2^n > 100. Put the answer in \\boxed{...}.",
            expectedAnswer: "7",
            source: "smoke"
        ),
    ]

    public func loadRecords(from path: String?) throws -> [IMOBenchRecord] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeRecords
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        let root = FrontierMathFileIO.isDirectoryNoFollow(at: url) ? url : url.deletingLastPathComponent()
        return try DeepMindIMOBenchParser.loadPath(at: url, under: root)
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let records = try loadRecords(from: context.task.dataset)
        let items = records.map { rec in
            FrontierMathPromptItem(
                id: rec.id,
                prompt: rec.problem,
                expected: rec.expectedAnswer ?? rec.grade,
                metadata: ["subset": rec.subset.rawValue]
            )
        }
        return try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, item in
            FrontierMathScoring.scoreText(response: answer, expected: item.expected)
        }
    }
}

public struct DeepMindAlphaEvolveAdapter: BenchmarkAdapter {
    public let id = "deepmind-alphaevolve"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Google DeepMind AlphaEvolve extremal bounds, matmul tensor rank, and formal-conjectures adapter"

    public init() {}

    static let smokeItems: [FrontierMathPromptItem] = [
        FrontierMathPromptItem(
            id: "alphaevolve-smoke-strassen",
            prompt: "State the Strassen bilinear multiplication rank for 2x2 matrix multiplication in \\boxed{...}.",
            expected: "7",
            metadata: ["kind": "tensor"]
        ),
    ]

    func loadPromptItems(from path: String?) throws -> [FrontierMathPromptItem] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeItems
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            let loaded = try DeepMindAlphaEvolveParser.loadDirectory(at: url)
            let items = buildItems(problems: loaded.problems, tensors: loaded.tensors, conjectures: loaded.conjectures)
            guard !items.isEmpty else {
                throw BenchmarkError.invalidResponse("deepmind-alphaevolve directory '\(url.path)' yielded zero tasks")
            }
            return items
        }
        let root = url.deletingLastPathComponent()
        if url.pathExtension.lowercased() == "lean" {
            let decls = DeepMindAlphaEvolveParser.parseFormalConjecturesLean(
                try FrontierMathFileIO.readUTF8(at: url, under: root), relativePath: url.lastPathComponent
            )
            return buildItems(problems: [], tensors: [], conjectures: decls)
        }
        let data = try FrontierMathFileIO.readRegularFile(at: url, under: root)
        let problems = try DeepMindAlphaEvolveParser.parseStatusJSON(data)
        return buildItems(problems: problems, tensors: [], conjectures: [])
    }

    private func buildItems(
        problems: [AlphaEvolveProblemStatus],
        tensors: [AlphaEvolveTensorSpec],
        conjectures: [FormalConjectureDecl]
    ) -> [FrontierMathPromptItem] {
        var items: [FrontierMathPromptItem] = []
        for problem in problems {
            let boundHint = problem.alphaEvolveBound ?? problem.bestKnownBound ?? "unknown"
            items.append(FrontierMathPromptItem(
                id: "ae-problem-\(problem.id)",
                prompt: "Analyze AlphaEvolve extremal problem '\(problem.name)' (status: \(problem.status), reference bound: \(boundHint)).",
                expected: problem.alphaEvolveBound,
                metadata: ["kind": "problem", "status": problem.status]
            ))
        }
        for tensor in tensors {
            items.append(FrontierMathPromptItem(
                id: "ae-tensor-\(tensor.id)",
                prompt: "Verify bilinear rank \(tensor.rank) decomposition for \(tensor.matrixShape) matrix multiplication.",
                expected: String(tensor.rank),
                metadata: ["kind": "tensor", "shape": tensor.matrixShape]
            ))
        }
        for decl in conjectures {
            items.append(FrontierMathPromptItem(
                id: "fc-\(decl.name)",
                prompt: "Prove or formalize this Lean 4 declaration without sorry:\n\(decl.signature)",
                expected: nil,
                metadata: ["kind": "conjecture", "decl_kind": decl.kind]
            ))
        }
        return items
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let items = try loadPromptItems(from: context.task.dataset)
        return try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, item in
            if item.metadata["kind"] == "conjecture" {
                return FrontierMathScoring.scoreLeanResponse(answer)
            }
            return FrontierMathScoring.scoreText(response: answer, expected: item.expected)
        }
    }
}
