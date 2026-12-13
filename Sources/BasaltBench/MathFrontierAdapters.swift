import Foundation
import BasaltCore

public struct PRM800KRecord: Sendable, Codable, Equatable {
    public enum Kind: String, Sendable, Codable, Equatable {
        case stepRating = "step_rating"
        case finalAnswer = "final_answer"
    }

    public var id: String
    public var kind: Kind
    public var problem: String
    public var stepText: String?
    public var expectedRating: Int?
    public var groundTruthAnswer: String?
    public var split: String?

    public init(id: String, kind: Kind, problem: String) {
        self.id = id
        self.kind = kind
        self.problem = problem
        self.stepText = nil
        self.expectedRating = nil
        self.groundTruthAnswer = nil
        self.split = nil
    }

    enum CodingKeys: String, CodingKey {
        case id, kind, problem, split
        case stepText = "step_text"
        case expectedRating = "expected_rating"
        case groundTruthAnswer = "ground_truth_answer"
    }
}

public enum OpenAIPRM800KParser {
    public static func parseJSONL(_ data: Data, split: String? = nil) throws -> [PRM800KRecord] {
        let text = String(decoding: data, as: UTF8.self)
        var records: [PRM800KRecord] = []
        for (idx, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            let obj = try FrontierMathFileIO.parseJSONObject(Data(line.utf8), label: "prm800k line \(idx + 1)")
            records += try decodeLine(obj, rowIndex: idx, split: split)
        }
        guard !records.isEmpty else {
            throw BenchmarkError.invalidResponse("prm800k JSONL yielded zero records")
        }
        return records
    }

    public static func loadPath(at url: URL, under root: URL? = nil) throws -> [PRM800KRecord] {
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            let effectiveRoot = root ?? url
            let files = try FrontierMathFileIO.listRegularFiles(in: url, under: effectiveRoot, extensions: ["jsonl", "json"])
            var all: [PRM800KRecord] = []
            for file in files {
                let data = try FrontierMathFileIO.readRegularFile(at: file, under: effectiveRoot)
                let split = file.deletingPathExtension().lastPathComponent
                all += try parseFileData(data, ext: file.pathExtension.lowercased(), split: split)
            }
            guard !all.isEmpty else {
                throw BenchmarkError.invalidResponse("prm800k directory '\(url.path)' yielded zero records")
            }
            return all
        }
        let data = try FrontierMathFileIO.readRegularFile(at: url, under: root)
        return try parseFileData(data, ext: url.pathExtension.lowercased(), split: url.deletingPathExtension().lastPathComponent)
    }

    private static func parseFileData(_ data: Data, ext: String, split: String?) throws -> [PRM800KRecord] {
        if ext == "json" {
            let raw: Any
            do {
                raw = try JSONSerialization.jsonObject(with: data, options: [])
            } catch {
                throw BenchmarkError.invalidResponse("prm800k JSON malformed: \(error.localizedDescription)")
            }
            if let list = raw as? [[String: Any]], !list.isEmpty {
                return try list.enumerated().flatMap { try decodeLine($0.element, rowIndex: $0.offset, split: split) }
            }
            if let obj = raw as? [String: Any] {
                return try decodeLine(obj, rowIndex: 0, split: split)
            }
            throw BenchmarkError.invalidResponse("prm800k JSON must be an object or non-empty array")
        }
        return try parseJSONL(data, split: split)
    }

    private static func decodeLine(_ obj: [String: Any], rowIndex: Int, split: String?) throws -> [PRM800KRecord] {
        let qObj = obj["question"] as? [String: Any]
        let problem = nonEmptyString(obj["problem"]) ?? nonEmptyString(qObj?["problem"]) ?? nonEmptyString(obj["question"])
        guard let problem else {
            throw BenchmarkError.invalidResponse("prm800k row \(rowIndex + 1) missing problem text")
        }
        let baseID = nonEmptyString(obj["id"]) ?? "prm800k-\(rowIndex)"
        let answer = nonEmptyString(obj["ground_truth_answer"])
            ?? nonEmptyString(obj["expected_answer"])
            ?? nonEmptyString(qObj?["ground_truth_answer"])
        var out = decodeNestedSteps(obj, baseID: baseID, problem: problem, answer: answer, split: split)
        if out.isEmpty, let step = nonEmptyString(obj["step"]) ?? nonEmptyString(obj["completion"]),
           let rating = intRating(obj["rating"] ?? obj["label"]) {
            var rec = PRM800KRecord(id: baseID, kind: .stepRating, problem: problem)
            rec.stepText = step
            rec.expectedRating = rating
            rec.groundTruthAnswer = answer
            rec.split = split
            out.append(rec)
        }
        if out.isEmpty, let answer {
            var rec = PRM800KRecord(id: baseID, kind: .finalAnswer, problem: problem)
            rec.groundTruthAnswer = answer
            rec.split = split
            out.append(rec)
        }
        guard !out.isEmpty else {
            throw BenchmarkError.invalidResponse("prm800k row '\(baseID)' has neither step ratings nor ground truth answer")
        }
        return out
    }

    private static func decodeNestedSteps(
        _ obj: [String: Any],
        baseID: String,
        problem: String,
        answer: String?,
        split: String?
    ) -> [PRM800KRecord] {
        guard let labelObj = obj["label"] as? [String: Any],
              let steps = labelObj["steps"] as? [[String: Any]] else {
            return []
        }
        var out: [PRM800KRecord] = []
        for (stepIdx, stepObj) in steps.enumerated() {
            let completions = (stepObj["completions"] as? [[String: Any]]) ?? []
            for (compIdx, comp) in completions.enumerated() {
                guard let text = nonEmptyString(comp["text"]),
                      let rating = intRating(comp["rating"]) else {
                    continue
                }
                var rec = PRM800KRecord(id: "\(baseID)-s\(stepIdx)-c\(compIdx)", kind: .stepRating, problem: problem)
                rec.stepText = text
                rec.expectedRating = rating
                rec.groundTruthAnswer = answer
                rec.split = split
                out.append(rec)
            }
        }
        return out
    }

    private static func nonEmptyString(_ raw: Any?) -> String? {
        guard let str = raw as? String else { return nil }
        let trimmed = str.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func intRating(_ raw: Any?) -> Int? {
        if let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() {
            let v = n.intValue
            return (-1 ... 1).contains(v) ? v : nil
        }
        if let s = raw as? String, let v = Int(s.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return (-1 ... 1).contains(v) ? v : nil
        }
        return nil
    }
}

public struct OpenAIPRM800KAdapter: BenchmarkAdapter {
    public let id = "openai-prm800k"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "OpenAI PRM800K step-level process supervision (+1/0/-1) and math grading adapter"

    public init() {}

    static let smokeRecords: [PRM800KRecord] = {
        var step = PRM800KRecord(id: "prm800k-smoke-step", kind: .stepRating, problem: "Solve 3x + 5 = 20 for x.")
        step.stepText = "Subtract 5 from both sides to get 3x = 15, then divide by 3 to get x = 5."
        step.expectedRating = 1
        step.groundTruthAnswer = "5"
        step.split = "smoke"
        var answer = PRM800KRecord(
            id: "prm800k-smoke-answer",
            kind: .finalAnswer,
            problem: "Compute 12 * 13 and place the answer in \\boxed{...}."
        )
        answer.groundTruthAnswer = "156"
        answer.split = "smoke"
        return [step, answer]
    }()

    public func loadRecords(from path: String?) throws -> [PRM800KRecord] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeRecords
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        let root = FrontierMathFileIO.isDirectoryNoFollow(at: url) ? url : url.deletingLastPathComponent()
        return try OpenAIPRM800KParser.loadPath(at: url, under: root)
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let records = try loadRecords(from: context.task.dataset)
        let byID = Dictionary(records.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        let items = records.map { rec in
            FrontierMathPromptItem(
                id: rec.id,
                prompt: buildPrompt(for: rec),
                expected: rec.kind == .stepRating ? rec.expectedRating.map(String.init) : rec.groundTruthAnswer,
                metadata: ["kind": rec.kind.rawValue, "split": rec.split ?? "default"]
            )
        }
        let output = try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, item in
            guard let rec = byID[item.id] else {
                return (false, 0.0)
            }
            if rec.kind == .stepRating, let expected = rec.expectedRating {
                let verdict = MathFrontierScoring.scorePRM800KStep(response: answer, expectedRating: expected)
                return (verdict.passed, verdict.score)
            }
            let verdict = MathFrontierScoring.scoreFinalAnswer(response: answer, expected: rec.groundTruthAnswer)
            return (verdict.passed, verdict.score)
        }
        var metrics = output.metrics
        let scores = output.samples.map(\.score)
        metrics["mean_score"] = scores.isEmpty ? 0.0 : scores.reduce(0.0, +) / Double(scores.count)
        metrics["step_count"] = Double(output.samples.filter { $0.metadata["kind"] == PRM800KRecord.Kind.stepRating.rawValue }.count)
        return BenchmarkAdapterOutput(samples: output.samples, metrics: metrics)
    }

    private func buildPrompt(for rec: PRM800KRecord) -> String {
        if rec.kind == .stepRating {
            return "Problem: \(rec.problem)\nCandidate Step: \(rec.stepText ?? "")\nRate this step as +1 (correct), 0 (neutral), or -1 (incorrect) in \\boxed{...}."
        }
        return "\(rec.problem)\nPut your final answer in \\boxed{...}."
    }
}

public struct FLTLeanModuleTask: Sendable, Codable, Equatable {
    public var id: String
    public var moduleName: String
    public var relativePath: String
    public var packageName: String?
    public var declarations: [String]
    public var hasSorry: Bool
    public var snippet: String

    public init(
        id: String,
        moduleName: String,
        relativePath: String,
        packageName: String? = nil,
        hasSorry: Bool = false
    ) {
        self.id = id
        self.moduleName = moduleName
        self.relativePath = relativePath
        self.packageName = packageName
        self.declarations = []
        self.hasSorry = hasSorry
        self.snippet = ""
    }

    enum CodingKeys: String, CodingKey {
        case id, declarations, snippet
        case moduleName = "module_name"
        case relativePath = "relative_path"
        case packageName = "package_name"
        case hasSorry = "has_sorry"
    }
}

public enum AnthropicFLTParser {
    public static func parseLakefileTOML(_ toml: String) -> String? {
        for rawLine in toml.split(whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard line.hasPrefix("name"), let eq = line.firstIndex(of: "=") else { continue }
            let value = String(line[line.index(after: eq)...])
                .trimmingCharacters(in: .whitespaces)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            if !value.isEmpty { return value }
        }
        return nil
    }

    public static func loadDirectory(at rootURL: URL) throws -> [FLTLeanModuleTask] {
        guard FrontierMathFileIO.isDirectoryNoFollow(at: rootURL) else {
            throw BenchmarkError.invalidResponse("Anthropic FLT root '\(rootURL.path)' must be a non-symlink directory")
        }
        let lakefileURL = rootURL.appendingPathComponent("lakefile.toml")
        var packageName: String?
        if FrontierMathFileIO.isRegularFileNoFollow(at: lakefileURL) {
            let toml = try FrontierMathFileIO.readUTF8(at: lakefileURL, under: rootURL)
            packageName = parseLakefileTOML(toml)
        }
        let fltDir = rootURL.appendingPathComponent("FLT")
        let scanRoot = FrontierMathFileIO.isDirectoryNoFollow(at: fltDir) ? fltDir : rootURL
        let leanFiles = try FrontierMathFileIO.listRegularFiles(in: scanRoot, under: rootURL, extensions: ["lean"])
        var tasks: [FLTLeanModuleTask] = []
        for file in leanFiles {
            let source = try FrontierMathFileIO.readUTF8(at: file, under: rootURL)
            let rel = OpenAIMathParser.relativePath(of: file, under: rootURL)
            let decls = AnthropicFormalMathParser.extractLeanTheorems(source)
            let tokens = source.split { !($0.isLetter || $0.isNumber || $0 == "_") }
            let hasSorry = tokens.contains { $0 == "sorry" }
            let moduleName = file.deletingPathExtension().lastPathComponent
            var task = FLTLeanModuleTask(
                id: "flt-\(moduleName.lowercased())",
                moduleName: moduleName,
                relativePath: rel,
                packageName: packageName,
                hasSorry: hasSorry
            )
            task.declarations = decls
            task.snippet = String(source.prefix(1600))
            tasks.append(task)
        }
        guard !tasks.isEmpty else {
            throw BenchmarkError.invalidResponse("anthropic-fermats-last-theorem directory '\(rootURL.path)' yielded zero Lean modules")
        }
        return tasks
    }
}

public struct AnthropicFLTAdapter: BenchmarkAdapter {
    public let id = "anthropic-fermats-last-theorem"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Anthropic Fermat's Last Theorem Lean 4 lakefile and FLT module verification adapter"

    public init() {}

    static let smokeTasks: [FLTLeanModuleTask] = {
        var task = FLTLeanModuleTask(
            id: "flt-smoke-001",
            moduleName: "BasicFLT",
            relativePath: "FLT/Basic.lean",
            packageName: "FLT",
            hasSorry: false
        )
        task.declarations = ["theorem flt_zero_case (n : Nat) : 0^n + 0^n = 0^n"]
        task.snippet = "theorem flt_zero_case (n : Nat) : 0^n + 0^n = 0^n := by sorry"
        return [task]
    }()

    public func loadTasks(from path: String?) throws -> [FLTLeanModuleTask] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeTasks
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            return try AnthropicFLTParser.loadDirectory(at: url)
        }
        let source = try FrontierMathFileIO.readUTF8(at: url, under: url.deletingLastPathComponent())
        let decls = AnthropicFormalMathParser.extractLeanTheorems(source)
        let moduleName = url.deletingPathExtension().lastPathComponent
        var task = FLTLeanModuleTask(
            id: "flt-\(moduleName.lowercased())",
            moduleName: moduleName,
            relativePath: url.lastPathComponent,
            hasSorry: source.contains("sorry")
        )
        task.declarations = decls
        task.snippet = String(source.prefix(1600))
        return [task]
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let tasks = try loadTasks(from: context.task.dataset)
        let items = tasks.map { task in
            let declList = task.declarations.isEmpty ? task.snippet : task.declarations.joined(separator: "\n")
            return FrontierMathPromptItem(
                id: task.id,
                prompt: "Provide a complete Lean 4 proof (no sorry or axiom) for FLT module \(task.moduleName) (\(task.relativePath)):\n\(declList)",
                expected: nil,
                metadata: ["module": task.moduleName, "package": task.packageName ?? "FLT"]
            )
        }
        return try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, _ in
            let verdict = MathFrontierScoring.scoreLean4Proof(answer)
            return (verdict.passed, verdict.score)
        }
    }
}

public struct AlphaGeometry2Problem: Sendable, Codable, Equatable {
    public var id: String
    public var constructions: String
    public var goalPredicate: String
    public var source: String

    public init(id: String, constructions: String, goalPredicate: String, source: String) {
        self.id = id
        self.constructions = constructions
        self.goalPredicate = goalPredicate
        self.source = source
    }

    enum CodingKeys: String, CodingKey {
        case id, constructions, source
        case goalPredicate = "goal_predicate"
    }
}

public enum DeepMindAlphaGeometry2Parser {
    public static func parseIMOAG30Text(_ text: String, source: String = "imo_ag_30.txt") throws -> [AlphaGeometry2Problem] {
        let lines = text.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && !$0.hasPrefix("#") }
        var problems: [AlphaGeometry2Problem] = []
        var pendingID: String?
        for line in lines {
            if let qMark = line.firstIndex(of: "?") {
                let lhs = String(line[..<qMark]).trimmingCharacters(in: .whitespacesAndNewlines)
                let rhs = String(line[line.index(after: qMark)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                guard !lhs.isEmpty, !rhs.isEmpty else {
                    throw BenchmarkError.invalidResponse("\(source): DDAR problem missing premises or goal around '?'")
                }
                let id = pendingID ?? "ag2-\(problems.count + 1)"
                problems.append(AlphaGeometry2Problem(id: id, constructions: lhs, goalPredicate: rhs, source: source))
                pendingID = nil
            } else {
                pendingID = line
            }
        }
        guard !problems.isEmpty else {
            throw BenchmarkError.invalidResponse("\(source): yielded zero AlphaGeometry2 DDAR problems")
        }
        return problems
    }

    public static func parseJSONL(_ data: Data, source: String = "ag2.jsonl") throws -> [AlphaGeometry2Problem] {
        let text = String(decoding: data, as: UTF8.self)
        var problems: [AlphaGeometry2Problem] = []
        for (idx, rawLine) in text.split(whereSeparator: \.isNewline).enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            let obj = try FrontierMathFileIO.parseJSONObject(Data(line.utf8), label: "alphageometry2 line \(idx + 1)")
            let id = (obj["id"] as? String) ?? "ag2-\(idx + 1)"
            guard let constructions = (obj["constructions"] as? String) ?? (obj["premises"] as? String),
                  let goal = (obj["goal"] as? String) ?? (obj["goal_predicate"] as? String),
                  !constructions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  !goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw BenchmarkError.invalidResponse("alphageometry2 row '\(id)' missing constructions or goal")
            }
            problems.append(AlphaGeometry2Problem(id: id, constructions: constructions, goalPredicate: goal, source: source))
        }
        guard !problems.isEmpty else {
            throw BenchmarkError.invalidResponse("alphageometry2 JSONL yielded zero records")
        }
        return problems
    }

    public static func loadPath(at url: URL, under root: URL? = nil) throws -> [AlphaGeometry2Problem] {
        if FrontierMathFileIO.isDirectoryNoFollow(at: url) {
            let effectiveRoot = root ?? url
            let files = try FrontierMathFileIO.listRegularFiles(in: url, under: effectiveRoot, extensions: ["txt", "jsonl"])
            var all: [AlphaGeometry2Problem] = []
            for file in files {
                let data = try FrontierMathFileIO.readRegularFile(at: file, under: effectiveRoot)
                let rel = OpenAIMathParser.relativePath(of: file, under: effectiveRoot)
                if file.pathExtension.lowercased() == "jsonl" {
                    all += try parseJSONL(data, source: rel)
                } else {
                    all += try parseIMOAG30Text(String(decoding: data, as: UTF8.self), source: rel)
                }
            }
            guard !all.isEmpty else {
                throw BenchmarkError.invalidResponse("alphageometry2 directory '\(url.path)' yielded zero problems")
            }
            return all
        }
        let data = try FrontierMathFileIO.readRegularFile(at: url, under: root)
        if url.pathExtension.lowercased() == "jsonl" {
            return try parseJSONL(data, source: url.lastPathComponent)
        }
        return try parseIMOAG30Text(String(decoding: data, as: UTF8.self), source: url.lastPathComponent)
    }
}

public struct DeepMindAlphaGeometry2Adapter: BenchmarkAdapter {
    public let id = "deepmind-alphageometry2"
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Google DeepMind AlphaGeometry2 imo_ag_30 and DDAR formal geometry proof adapter"

    public init() {}

    static let smokeProblems: [AlphaGeometry2Problem] = [
        AlphaGeometry2Problem(
            id: "ag2-smoke-midline",
            constructions: "a b c = triangle a b c; m = midpoint m a b; n = midpoint n a c",
            goalPredicate: "para m n b c",
            source: "smoke"
        ),
    ]

    public func loadProblems(from path: String?) throws -> [AlphaGeometry2Problem] {
        guard let path, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return Self.smokeProblems
        }
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded).standardizedFileURL
        let root = FrontierMathFileIO.isDirectoryNoFollow(at: url) ? url : url.deletingLastPathComponent()
        return try DeepMindAlphaGeometry2Parser.loadPath(at: url, under: root)
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        let problems = try loadProblems(from: context.task.dataset)
        let byID = Dictionary(problems.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        let items = problems.map { prob in
            FrontierMathPromptItem(
                id: prob.id,
                prompt: "Solve this AlphaGeometry2 DDAR problem (\(prob.id)):\nPremises: \(prob.constructions)\nGoal: \(prob.goalPredicate)",
                expected: prob.goalPredicate,
                metadata: ["source": prob.source, "goal": prob.goalPredicate]
            )
        }
        return try await FrontierMathAdapterRunner.execute(adapterID: id, items: items, context: context) { answer, item in
            let goal = byID[item.id]?.goalPredicate ?? item.expected
            let verdict = MathFrontierScoring.scoreGeometryDDAR(response: answer, goalPredicate: goal)
            return (verdict.passed, verdict.score)
        }
    }
}
