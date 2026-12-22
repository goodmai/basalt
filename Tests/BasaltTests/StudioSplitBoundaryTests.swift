@testable import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

@Suite("Studio preview and sealed-partition boundaries", .serialized, TrainingScratch())
struct StudioSplitBoundaryTests {
    private static let source = CorpusSourceEntry(id: "a", kind: .localJSONL, locator: "a.jsonl", weight: 1)

    private static func recipe(_ entries: [CorpusSourceEntry] = [source]) -> StudioTrainingRecipe {
        StudioTrainingRecipe(
            modelID: "owner/name:Q4", method: .lora,
            hyperparameters: StudioHyperparameters(
                learningRate: 1e-4, rank: 2, alpha: 6, steps: 2,
                batch: .init(size: 1, gradAccum: 1, evalEvery: 2, sequenceLength: 128)
            ), corpus: .init(entries: entries)
        )
    }

    private func corpus(_ lines: [String]) async throws -> StudioCorpus {
        let root = try TrainingScratch.make()
        try Data(lines.joined(separator: "\n").utf8).write(to: root.appending(component: Self.source.locator))
        return try await StudioCorpus.load(Self.recipe(), root: root)
    }

    private func plan(_ corpus: StudioCorpus) throws -> StudioPlan {
        try corpus.plan(session: "a", serverSessionID: "b", tokenizer: "c", vocabulary: 256) { record in
            let count = record.preassignedSplit == "test" ? 129 : 1
            return DistillRow(tokens: [record.prompt == "B" ? 2 : 1] + Array(repeating: 3, count: count), promptCount: 1)
        }
    }

    @Test("The held-out prompt shares an encoding with training even when its answer exceeds the limit", arguments: [false, true])
    func tokenAlias(reversed: Bool) async throws {
        let train = #"{"prompt":"A","target":"yes","split":"train"}"#
        let test = #"{"prompt":"Alias","target":"never","split":"test"}"#
        let inputs = try await corpus(reversed ? [test, train] : [train, test])
        let error = #expect(throws: BasaltError.self) { try plan(inputs) }
        guard case .invalidRequestStructure("studio_split_overlap")? = error else {
            Issue.record("The token collision must be diagnosed before splitting")
            return
        }
    }

    @Test("Only eligible examples contribute to preview and no validation data is fabricated")
    func trainingOnly() async throws {
        let inputs = try await corpus([
            #"{"prompt":"A","target":"yes","split":"train"}"#,
            #"{"prompt":"B","target":"held","split":"test"}"#,
            #"{"prompt":"B","target":"held again","split":"test"}"#
        ])
        let result = try plan(inputs)
        #expect(result.train.map(\.prompt) == ["A"])
        #expect(result.validation.isEmpty && result.inspection.validationCount == 0)
        #expect(result.inspection.filtered == 2 && result.inspection.duplicates == 0)
        #expect(result.inspection.histogram == [1, 0, 0, 0])
    }

    @Test("Normalized decimal shares round-trip unchanged")
    func decimals() throws {
        let entries = [0.1, 0.2, 0.3, 0.4].enumerated().map { index, weight in
            CorpusSourceEntry(id: "s\(index)", kind: .localJSONL, locator: "s\(index).jsonl", weight: weight)
        }
        let input = Self.recipe(entries)
        let normalized = try StudioCorpus(input)
        #expect(normalized.recipe == input)
        #expect(try StudioCorpus(normalized.recipe).recipe == normalized.recipe)
    }

    @Test("A corpus at exactly the byte boundary is admitted")
    func byteBoundary() async throws {
        let root = try TrainingScratch.make()
        let url = root.appending(component: Self.source.locator)
        let line = Data(#"{"prompt":"A","target":"yes","split":"train"}"#.utf8)
        var file = Data(repeating: 0x20, count: 16 * 1024 * 1024)
        file.replaceSubrange(0..<line.count, with: line)
        file[line.count] = 0x0A
        try file.write(to: url)
        let exact = try await StudioCorpus.load(Self.recipe(), root: root)
        #expect(exact.sources.first?.count == 1 && exact.malformed == 1)
    }

    @Test("Model names can carry tags without accepting path or credential components")
    func names() {
        #expect(StudioAdmission.validModel("owner/name:Q4"))
        let suffix = String(repeating: "a", count: 32)
        for id in ["", ":tag", "org/name:", "a/./b", "/tmp/file", "a/b/c", "org/hf_" + suffix,
                   "org/q:wandb_" + suffix, "AIza" + suffix, "org/ghp_" + suffix] {
            #expect(!StudioAdmission.validModel(id))
        }
    }
}
