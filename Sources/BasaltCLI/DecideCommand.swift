import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct DecideCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decide",
        abstract: "Run single-pass bidirectional Nemotron Decision inference on a state and JSON questions"
    )

    @Option(name: .long, help: "Local model directory or cached Hugging Face repo ID")
    var model: String

    @Option(name: .long, help: "State text to evaluate")
    var state: String

    @Option(name: .long, help: "JSON object mapping question IDs to {type, instructions, criteria?}")
    var questions: String

    @Option(name: .long, help: "Packed attention layout: state_sees_own_question, state_sees_no_questions, or state_sees_all_questions")
    var layout: String = NemotronAttentionLayout.stateSeesOwnQuestion.rawValue

    func validate() throws {
        guard NemotronAttentionLayout(rawValue: layout) != nil else {
            let valid = NemotronAttentionLayout.allCases.map(\.rawValue).joined(separator: ", ")
            throw ValidationError("Invalid --layout '\(layout)'; expected one of: \(valid)")
        }
        guard !state.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--state cannot be empty")
        }
        guard Self.parseQuestions(questions) != nil else {
            throw ValidationError("--questions must be a JSON object mapping question IDs to {type, instructions, criteria?}")
        }
    }

    mutating func run() async throws {
        guard let parsedLayout = NemotronAttentionLayout(rawValue: layout),
              let parsedQuestions = Self.parseQuestions(questions) else {
            throw ValidationError("Invalid decide arguments")
        }
        let request = SystemOneRequest(state: state, questions: parsedQuestions)
        try SystemOneCore.validate(request)
        let directory = try Self.resolveDirectory(model)
        let engine = try await NemotronDecisionEngine(directory: directory, layout: parsedLayout)
        defer {
            await withTaskCancellationShield { await engine.unload() }
        }
        let response = try await engine.decide(request)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let output = try encoder.encode(response)
        print(String(decoding: output, as: UTF8.self))
    }

    static func parseQuestions(_ raw: String) -> [String: SystemOneQuestion]? {
        guard let data = raw.data(using: .utf8),
              let decoded = try? JSONDecoder().decode([String: SystemOneQuestion].self, from: data),
              !decoded.isEmpty else {
            return nil
        }
        return decoded
    }

    static func resolveDirectory(_ spec: String) throws -> URL {
        let expanded = (spec as NSString).expandingTildeInPath
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: expanded, isDirectory: &isDir), isDir.boolValue {
            return URL(fileURLWithPath: expanded)
        }
        if let cached = ModelCache.resolve(repoId: spec) {
            return cached
        }
        throw ValidationError("Model '\(spec)' is not a local directory or cached Hugging Face snapshot")
    }
}
