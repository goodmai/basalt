@testable import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Studio uses the exact inspected local corpus and the loaded tokenizer", .serialized, TrainingScratch())
struct StudioCorpusTests {
    private static let identity = StudioRuntimeIdentity(serverSessionID: UUID().uuidString, modelID: "local", orchestratorEpoch: 1)

    private static func plan(_ engine: MLXInferenceEngine, _ recipe: StudioTrainingRecipe, root: URL) async throws -> StudioPlan {
        let inputs = try await StudioCorpus.load(recipe, root: root)
        return try await engine.prepareStudio(recipe, corpus: inputs, identity: identity, lease: nil)
    }

    private static func inspect(_ engine: MLXInferenceEngine, _ recipe: StudioTrainingRecipe, root: URL) async throws -> StudioInspection {
        let inputs = try await StudioCorpus.load(recipe, root: root)
        return try await engine.inspectStudio(recipe, corpus: inputs, identity: identity)
    }

    private static let source = CorpusSourceEntry(id: "a", kind: .localJSONL, locator: "a.jsonl", weight: 1)
    private static let hp = StudioHyperparameters(
        learningRate: 1e-4, rank: 2, alpha: 6, steps: 2, batch: .init(size: 1, gradAccum: 1, evalEvery: 2, sequenceLength: 128)
    )
    private static let lease = StepLease(enter: { 0 }, leave: { _ in })

    private static func recipe(
        _ entries: [CorpusSourceEntry] = [source], parameters: StudioHyperparameters = hp
    ) -> StudioTrainingRecipe {
        .init(modelID: "local", method: .lora, hyperparameters: parameters, corpus: .init(entries: entries))
    }

    private static func row(_ prompt: String) -> String {
        #"{"prompt":"\#(prompt)","target":"proof follows"}"#
    }

    private static func write(_ lines: [String], at root: URL, name: String = "a.jsonl") throws {
        try Data(lines.joined(separator: "\n").utf8).write(to: root.appending(component: name))
    }

    @Test("Duplicates precede the weighted allocation and the exact held-out members remain excluded")
    func weightedSplit() async throws {
        let root = try TrainingScratch.make()
        let engine = try await TinyModel.engine(.qwen3)
        var first = Self.source
        first.weight = 2
        let second = CorpusSourceEntry(id: "b", kind: .localJSONL, locator: "b.jsonl", weight: 1)
        let bad = #"{"prompt":"u","target":"x","target":"y"}"#
        try Self.write(["A", "B", "C", "D", "E"].map(Self.row) + ["{", bad, Self.row(String(repeating: "q", count: 160))], at: root)
        try Self.write(["A", "F", "G", "H", "I", "J"].map(Self.row), at: root, name: second.locator)
        let plan = try await Self.plan(engine, Self.recipe([first, second]), root: root)
        let preview = plan.inspection
        #expect(plan.train.map(\.prompt) == ["A", "F", "B", "C", "G", "D"])
        #expect(plan.validation.map(\.prompt) == ["E", "J"])
        #expect(preview.accepted == 8 && preview.trainCount == 6 && preview.validationCount == 2)
        #expect(preview.filtered == 3 && preview.malformed == 2 && preview.duplicates == 1)
        #expect(preview.histogram == [8, 0, 0, 0])
        #expect(preview.recipe.corpus.entries.map(\.weight) == [2.0 / 3.0, 1.0 / 3.0])
        #expect(try await Self.inspect(engine, preview.recipe, root: root) == preview)
        let json = String(decoding: try JSONEncoder().encode(preview), as: UTF8.self)
        #expect(!json.contains("proof follows") && !json.contains(root.path))
        try Self.write([Self.row("A")], at: root, name: second.locator)
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, preview.recipe, root: root) }
    }

    @Test("The histogram counts chat formatting at each bin edge and changes when the tokenizer merges pairs")
    func tokenizer() async throws {
        let root = try TrainingScratch.make()
        let engine = try await TinyModel.engine(.qwen3)
        var hp = Self.hp
        hp.sequenceLength = 4096
        let sizes = [128, 129, 512, 513, 2048, 2049]
        try Self.write(sizes.map { Self.row(String(repeating: "x", count: $0 - 1 - "proof follows".count)) }, at: root)
        let bins = try await Self.inspect(engine, Self.recipe(parameters: hp), root: root)
        #expect(bins.histogram == [1, 2, 2, 1])
        try Self.write(["A", "B", String(repeating: "ab", count: 70)].map(Self.row), at: root)
        let before = try await Self.inspect(engine, Self.recipe(), root: root)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "tiny-merged"), model: try TinyModel.make(.qwen3),
            processor: MergingInputProcessor(), tokenizer: MergingTokenizer()
        )
        await engine.attach(ModelContainer(context: context))
        let after = try await Self.inspect(engine, Self.recipe(), root: root)
        #expect(before.filtered == 1 && after.filtered == 0)
        #expect(before.tokenizerRevision != after.tokenizerRevision)
        #expect(before.fingerprint != after.fingerprint)
    }

    @Test("Lean SFT honours sealed families and excludes test, failed, sorry and non-SFT rows")
    func lean() async throws {
        let root = try TrainingScratch.make()
        let engine = try await TinyModel.engine(.qwen3)
        var entry = Self.source
        entry.kind = .leanMathRepo
        func row(_ name: String, _ split: String) -> String {
            #"{"prompt":"\#(name)","track":"verified_proof_sft","proof":"by exact h","has_sorry":false,"split":"\#(split)","problem_family_group":"\#(name)"}"#
        }
        try Self.write([
            row("A", "train"), row("B", "val"), row("C", "test"),
            row("D", "train").replacingOccurrences(of: "false", with: "true"),
            row("E", "train").replacingOccurrences(of: "verified_proof_sft", with: "conjecture_rlvr"),
            row("F", "train").replacingOccurrences(of: "false", with: #"false,"comparator_passed":false"#)
        ], at: root)
        let plan = try await Self.plan(engine, Self.recipe([entry]), root: root)
        #expect(plan.train.map(\.prompt) == ["A"] && plan.validation.map(\.prompt) == ["B"])
        #expect(plan.inspection.filtered == 4)
        try Self.write([row("A", "train"), row("B", "val"), row("A", "test")], at: root)
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe([entry]), root: root) }
    }
}

extension StudioCorpusTests {
    @Test("Invalid sources, unsupported algorithms, disabled deduplication and incompatible trainer options fail before reading")
    func validation() {
        for name in [".", "..", "/tmp/data.jsonl", "../data.jsonl", "a\\b.jsonl", "a\0b.jsonl", "data.txt", "a%2fb.jsonl"] {
            var entry = Self.source
            entry.locator = name
            #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([entry])) }
        }
        var remote = Self.source
        remote.kind = .hfDataset
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([remote])) }
        let mix = CorpusSourceMix(entries: [Self.source])
        let method = StudioTrainingRecipe(modelID: "local", method: .grpo, hyperparameters: Self.hp, corpus: mix)
        #expect(throws: BasaltError.self) { try StudioCorpus(method) }
        let raw = StudioTrainingRecipe(
            modelID: "local", method: .lora, hyperparameters: Self.hp, corpus: .init(entries: [Self.source], deduplicate: false)
        )
        #expect(throws: BasaltError.self) { try StudioCorpus(raw) }
        var hp = Self.hp
        hp.gradAccum = 2
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
        hp = Self.hp
        hp.evalEvery = 1
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
        hp = Self.hp
        hp.learningRate = Double.leastNonzeroMagnitude
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
        hp = Self.hp
        hp.steps = 10_001
        hp.evalEvery = hp.steps
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
        hp = Self.hp
        hp.rank = 64
        #expect(throws: Never.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
        hp.rank = 65
        let error = #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
        #expect(error?.errorDescription == "Invalid request: studio_unsupported_recipe")
        hp = Self.hp
        hp.sequenceLength = 32_769
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
    }

    @Test("Symbolic and hard links, FIFOs, directories and oversized inputs fail with a safe code")
    func files() async throws {
        let root = try TrainingScratch.make()
        let outside = try TrainingScratch.make()
        try Self.write(["A", "B"].map(Self.row), at: outside)
        let file = root.appending(component: Self.source.locator)
        let other = outside.appending(component: Self.source.locator)
        let manager = FileManager.default
        func rejected() async throws {
            let error = await #expect(throws: BasaltError.self) { try await StudioCorpus.load(Self.recipe(), root: root) }
            #expect(error?.errorDescription == "Invalid request: studio_invalid_corpus")
            try manager.removeItem(at: file)
        }
        try manager.createSymbolicLink(at: file, withDestinationURL: other)
        try await rejected()
        try manager.linkItem(at: other, to: file)
        try await rejected()
        try #require(Darwin.mkfifo(file.path, 0o600) == 0)
        try await rejected()
        try manager.createDirectory(at: file, withIntermediateDirectories: false)
        try await rejected()
        try Data().write(to: file)
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 16 * 1024 * 1024 + 1)
        try handle.close()
        try await rejected()
        #expect(manager.fileExists(atPath: other.path))
        let alias = root.appending(component: "alias")
        try manager.createSymbolicLink(at: alias, withDestinationURL: outside)
        await #expect(throws: BasaltError.self) { try await StudioCorpus.load(Self.recipe(), root: alias) }
        try Data(String(repeating: "{}\n", count: 50_001).utf8).write(to: file)
        try await rejected()
    }
}

extension StudioCorpusTests {
    @Test("Active interventions and deltas block admission, even a reverted delta invalidates the old preview")
    func baseModelOnly() async throws {
        let root = try TrainingScratch.make()
        try Self.write(["A", "B"].map(Self.row), at: root)
        let engine = try await WeightDeltaTests.engine()
        let preview = try await Self.inspect(engine, Self.recipe(), root: root)
        let change = try await engine.applyDelta(WeightDelta(tensor: WeightDeltaTests.norm, values: [0.25]))
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe(), root: root) }
        #expect(try await engine.undoDelta(change.id))
        #expect(await engine.modelModified == false)
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe(), root: root) }
        try await engine.undo(change.id)
        let after = try await Self.inspect(engine, Self.recipe(), root: root)
        #expect(after.fingerprint != preview.fingerprint)
    }

    @Test("A byte change even in rejected input, a new recipe or a new engine invalidates the inspected fingerprint")
    func staleStart() async throws {
        let root = try TrainingScratch.make()
        let staging = root.appending(component: "adapter")
        let engine = try await TinyModel.engine(.qwen3)
        let lines = ["A", "B", "C"].map(Self.row)
        try Self.write(lines + ["{"], at: root)
        let preview = try await Self.inspect(engine, Self.recipe(), root: root)
        func refused(
            _ target: MLXInferenceEngine, recipe: StudioTrainingRecipe, identity: StudioRuntimeIdentity? = nil
        ) async {
            let start = StudioStart(
                recipe: recipe, fingerprint: preview.fingerprint,
                requestID: UUID().uuidString, sessionID: preview.sessionID
            )
            let error = await #expect(throws: BasaltError.self) {
                try await target.runStudio(
                    start, root: root, identity: identity ?? Self.identity, staging: staging, lease: Self.lease
                ) { _, _ in
                    Issue.record("Training started with an obsolete preview")
                }
            }
            #expect(error?.errorDescription == "Invalid request: studio_stale_inspection")
            #expect(!FileManager.default.fileExists(atPath: staging.path))
        }
        var hp = Self.hp
        hp.alpha += 1
        await refused(engine, recipe: Self.recipe(parameters: hp))
        await refused(try await TinyModel.engine(.qwen3), recipe: preview.recipe)
        await refused(engine, recipe: preview.recipe, identity: .init(
            serverSessionID: preview.sessionID, modelID: "local", orchestratorEpoch: 2
        ))
        await refused(engine, recipe: preview.recipe, identity: .init(
            serverSessionID: UUID().uuidString, modelID: "local", orchestratorEpoch: 1
        ))
        try Self.write(lines + ["}"], at: root)
        await refused(engine, recipe: preview.recipe)
        try Self.write(lines + ["{"], at: root)
        await engine.attach(try TinyModel.container(.qwen3))
        await refused(engine, recipe: preview.recipe)
    }

    private actor Steps {
        private(set) var observed: [Int] = []
        func record(_ step: Int) { observed.append(step) }

        func enter(until error: BasaltError) throws(BasaltError) -> Int {
            guard observed.isEmpty else { throw error }
            return 1
        }
    }

    @Test("The two leased LoRA steps report loss, keep the base weights intact and stage only the inspected examples")
    func run() async throws {
        let root = try TrainingScratch.make()
        let staging = root.appending(component: "adapter")
        try Self.write(["A", "B", "C", "D"].map(Self.row), at: root)
        let engine = try await TinyModel.engine(.qwen3)
        let container = try #require(await engine.container)
        let before = await DistillTests.baseWeights(container)
        let plan = try await Self.plan(engine, Self.recipe(), root: root)
        let start = StudioStart(
            recipe: plan.inspection.recipe, fingerprint: plan.inspection.fingerprint,
            requestID: UUID().uuidString, sessionID: plan.inspection.sessionID
        )
        let steps = Steps()
        let file = root.appending(component: Self.source.locator)
        let lease = StepLease(enter: { () async throws(BasaltError) -> Int in
            if FileManager.default.fileExists(atPath: file.path) {
                do { try FileManager.default.removeItem(at: file) }
                catch { throw .inferenceError("fixture removal failed") }
            }
            return 0
        }, leave: { _ in })
        try await engine.runStudio(start, root: root, identity: Self.identity, staging: staging, lease: lease) { step, loss in
            #expect(loss.isFinite)
            await steps.record(step)
        }
        #expect(!FileManager.default.fileExists(atPath: file.path))
        #expect(await steps.observed == [1, 2])
        #expect(await DistillTests.baseWeights(container) == before)
        #expect(await engine.activeAdapter == nil)
        #expect(await engine.modelModified == false)
        let bytes = try Data(contentsOf: staging.appending(component: "adapter_provenance.json"))
        let saved = try JSONDecoder().decode(AdapterProvenance.self, from: bytes)
        #expect(saved.rowDigest == plan.rowDigest)
        #expect(saved.trainRows == 3 && saved.heldOutRows == 1)
        #expect(saved.method == .lora(rank: 2, scale: 3))
    }
}

extension StudioCorpusTests {
    private static func entry(_ id: String, _ weight: Double = 1) -> CorpusSourceEntry {
        .init(id: id, kind: .localJSONL, locator: id + ".jsonl", weight: weight)
    }

    @Test("Local names allow descriptive prefixes and reject paths, non-ASCII and token-shaped secrets")
    func names() throws {
        for name in ["hf_train", "sk-eval", "wandb_sft", "a.b", String(repeating: "x", count: 249)] {
            let entry = Self.entry(name)
            #expect(StudioCorpus.safeName(entry.locator))
            let inputs = try StudioCorpus(Self.recipe([entry]))
            #expect(inputs.recipe.corpus.entries == [entry])
        }
        let suffix = String(repeating: "x", count: 36)
        for name in ["", ".hidden", "a\u{0}b", "é", "a\u{301}", "sk-" + suffix, "hf_" + suffix,
                     "wandb_" + suffix, "nested-sk-" + suffix, String(repeating: "x", count: 256)] {
            #expect(!StudioCorpus.safeName(name))
            #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([Self.entry(name)])) }
        }
        for model in ["", "/tmp/local", "../local", "local/", "a/b/c", "bad\\path"] {
            let recipe = StudioTrainingRecipe(
                modelID: model, method: .lora, hyperparameters: Self.hp, corpus: .init(entries: [Self.source])
            )
            #expect(throws: BasaltError.self) { try StudioCorpus(recipe) }
        }
    }

    @Test("Source count, aliases, overflow-safe normalization, underflow and float conversion")
    func numericBounds() throws {
        let entries = (1...17).map { Self.entry("s\($0)") }
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([])) }
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(entries)) }
        let maximum = try StudioCorpus(Self.recipe(Array(entries.prefix(16))))
        #expect(maximum.recipe.corpus.entries.allSatisfy { $0.weight == 1.0 / 16 })
        var sameID = Self.entry("b")
        sameID.id = Self.source.id
        var sameFile = Self.entry("b")
        sameFile.locator = "A.jsonl"
        for duplicate in [sameID, sameFile, Self.source] {
            #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([Self.source, duplicate])) }
        }
        for value in [Double.nan, .infinity, -.infinity, 0, -0.0, -1] {
            #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([Self.source, Self.entry("b", value)])) }
        }
        let large = Self.entry("large", .greatestFiniteMagnitude)
        let tiny = Self.entry("small", .leastNonzeroMagnitude)
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe([large, tiny])) }
        for value in [Double.greatestFiniteMagnitude, .leastNonzeroMagnitude] {
            let inputs = try StudioCorpus(Self.recipe([Self.entry("a", value), Self.entry("b", value)]))
            #expect(inputs.recipe.corpus.entries.map(\.weight) == [0.5, 0.5])
        }
        let unequal = try StudioCorpus(Self.recipe([Self.entry("a", 19), Self.entry("b", 7), Self.entry("c", 1)]))
        #expect(try StudioCorpus(unequal.recipe).recipe == unequal.recipe)
        var hp = Self.hp
        hp.learningRate = Double(Float.leastNonzeroMagnitude)
        #expect(throws: BasaltError.self) { try StudioCorpus(Self.recipe(parameters: hp)) }
    }

    @Test("LF and CRLF terminators, trailing blanks and a second file respect the shared nonempty line limit")
    func exactLimit() async throws {
        let root = try TrainingScratch.make()
        let b = Self.entry("b")
        let recipe = Self.recipe([Self.source, b])
        let content = String(repeating: Self.row("A") + "\r\n", count: 50_000) + "\n\r\n\n"
        try Self.write([content], at: root)
        try Self.write(["\r\n\n\r\n"], at: root, name: b.locator)
        let exact = try await StudioCorpus.load(recipe, root: root)
        #expect(exact.sources.map(\.count) == [50_000, 0])
        #expect(exact.lineCount == 50_000 && exact.malformed == 0)
        try Self.write(["\r\n", Self.row("B")], at: root, name: b.locator)
        await #expect(throws: BasaltError.self) { try await StudioCorpus.load(recipe, root: root) }
    }

    @Test("The line limit excludes CRLF and the byte limit is shared across files")
    func byteLimits() async throws {
        let root = try TrainingScratch.make()
        let line = Self.row("A")
        let exact = line + String(repeating: " ", count: 128 * 1024 - line.utf8.count)
        try Self.write([exact + "\r", exact + " "], at: root)
        let loaded = try await StudioCorpus.load(Self.recipe(), root: root)
        #expect(loaded.lineCount == 2 && loaded.malformed == 1)
        #expect(loaded.sources[0].map(\.prompt) == ["A"])
        let second = Self.entry("b")
        let file = root.appending(component: second.locator)
        try Data().write(to: file)
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 16 * 1024 * 1024)
        try handle.close()
        await #expect(throws: BasaltError.self) {
            try await StudioCorpus.load(Self.recipe([Self.source, second]), root: root)
        }
    }

    @Test("System temporary alias works without following custom symlinks or traversing dot-dot")
    func rootValidation() async throws {
        let manager = FileManager.default
        let root = URL(fileURLWithPath: "/tmp/basalt-studio-\(UUID().uuidString)", isDirectory: true)
        try manager.createDirectory(at: root, withIntermediateDirectories: false)
        defer { #expect(throws: Never.self) { try manager.removeItem(at: root) } }
        try Self.write([Self.row("A")], at: root)
        let loaded = try await StudioCorpus.load(Self.recipe(), root: root)
        #expect(loaded.lineCount == 1)
        let alias = try TrainingScratch.make().appending(component: "alias")
        try manager.createSymbolicLink(at: alias, withDestinationURL: root.deletingLastPathComponent())
        let dot = URL(fileURLWithPath: root.path + "/../" + root.lastPathComponent, isDirectory: true)
        for invalid in [dot, alias.appending(component: root.lastPathComponent)] {
            await #expect(throws: BasaltError.self) { try await StudioCorpus.load(Self.recipe(), root: invalid) }
        }
    }
}

extension StudioCorpusTests {
    @Test("Local track metadata is opaque, explicit rows keep file order and aliases never cross partitions")
    func metadata() async throws {
        let root = try TrainingScratch.make()
        let engine = try await TinyModel.engine(.qwen3)
        try Self.write([
            #"{"prompt":"A","target":"yes","track":"verified_proof_sft"}"#,
            #"{"prompt":"B","completion":"yes","track":{"note":3},"split":"train"}"#,
            #"{"prompt":"C","answer":"yes","has_sorry":"other"}"#,
            #"{"prompt":"D","output":"yes","split":"validation"}"#,
            #"{"prompt":"E","target":"test","split":"test"}"#,
            #"{"prompt":"F","target":"x","answer":"y"}"#,
            #"{"prompt":"G","target":"x","tar\u0067et":"z"}"#
        ], at: root)
        let plan = try await Self.plan(engine, Self.recipe(), root: root)
        #expect(plan.train.map(\.prompt) == ["A", "B"])
        #expect(plan.validation.map(\.prompt) == ["C", "D"])
        #expect(plan.inspection.malformed == 2 && plan.inspection.filtered == 1)
        for alias in ["A", "\u{140}"] {
            try Self.write([
                #"{"prompt":"A","target":"x","split":"train"}"#,
                #"{"prompt":"\#(alias)","target":"y","split":"val"}"#,
                #"{"prompt":"B","target":"z","split":"val"}"#
            ], at: root)
            await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe(), root: root) }
        }
    }

    @Test("Lean requires a trimmed family and negative sorry flag while comparator results are optional and typed")
    func leanGates() async throws {
        let root = try TrainingScratch.make()
        var entry = Self.source
        entry.kind = .leanMathRepo
        let recipe = Self.recipe([entry])
        func row(_ prompt: String, _ family: String, _ split: String, _ flags: String) -> String {
            #"{"track":"verified_proof_sft","prompt":"\#(prompt)","proof":"by t","problem_family_group":"\#(family)","split":"\#(split)",\#(flags)}"#
        }
        let sorry = #""has_sorry":false"#
        let good = row("A", " family ", "train", sorry)
        try Self.write([
            good, row("B", "b", "val", sorry + #","comparator_passed":true"#),
            row("C", "c", "train", sorry + #","comparator_passed":false"#),
            row("D", "d", "train", #""comparator_passed":true"#),
            row("E", "e", "train", sorry + #","comparator_passed":"false""#),
            row("F", "  ", "train", sorry),
            row("G", "g", "train", sorry + #","comparator_passed":null"#)
        ], at: root)
        let accepted = try await StudioCorpus.load(recipe, root: root)
        #expect(accepted.sources[0].map(\.prompt) == ["A", "B", "G"])
        #expect(accepted.malformed == 3)
        try Self.write([good, row("B", "family", "test", sorry)], at: root)
        await #expect(throws: BasaltError.self) { try await StudioCorpus.load(recipe, root: root) }
    }

    @Test("Largest remainders and interleave ties use source order, quotas never round capacity up or admit zero")
    func quotas() async throws {
        let root = try TrainingScratch.make()
        let engine = try await TinyModel.engine(.qwen3)
        for key in ["a", "b", "c"] {
            try Self.write((0...3).map { Self.row(key + String($0)) }, at: root, name: key + ".jsonl")
        }
        let mix = Self.recipe([Self.entry("a", 2), Self.entry("b"), Self.entry("c")])
        let plan = try await Self.plan(engine, mix, root: root)
        #expect(plan.train.map(\.prompt) == ["a0", "b0", "a1", "c0", "b1", "a2"])
        #expect(plan.validation.map(\.prompt) == ["a3", "b3", "c3"])
        let boundary = Self.recipe([Self.entry("a", Double(0.75).nextUp), Self.entry("b", 0.25)])
        let below = try await Self.plan(engine, boundary, root: root)
        #expect(below.train.map(\.prompt) == ["a0", "b0", "a1"])
        let exact = Self.recipe([Self.entry("a", 0.75), Self.entry("b", 0.25)])
        let whole = try await Self.plan(engine, exact, root: root)
        #expect(whole.train.map(\.prompt) == ["a0", "a1", "b0", "a2"])
        let impossible = Self.recipe([Self.entry("a", 99), Self.entry("b")])
        await #expect(throws: BasaltError.self) { try await Self.plan(engine, impossible, root: root) }
    }

    @Test("Known vocabulary includes common tied-embedding names and skips visual tables")
    func vocabulary() throws {
        let model = try TinyModel.make(.qwen3)
        let named = (model as Module).namedModules()
        let table = try #require(SparseTokenRowAdapter.locateEmbedding(in: named)?.embedding)
        for key in ["embed_tokens", "word_embeddings", "tok_embeddings", "embeddings"] {
            let size = MLXInferenceEngine.knownVocabularySize(in: [("model." + key, table)])
            #expect(size == table.weight.shape.first)
        }
        #expect(MLXInferenceEngine.knownVocabularySize(in: [("vision.word_embeddings", table)]) == nil)
        #expect(MLXInferenceEngine.knownVocabularySize(in: []) == nil)
    }
}

extension StudioCorpusTests {
    @Test("An expired weight entry still blocks admission and removing it during undo cannot expose transient weights")
    func rollbackWindow() async throws {
        let root = try TrainingScratch.make()
        try Self.write(["A", "B"].map(Self.row), at: root)
        let engine = try await WeightDeltaTests.engine()
        _ = await engine.register(nil, description: "expired delta", lifetime: -1)
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe(), root: root) }
        #expect(await engine.overlays().isEmpty)
        _ = await engine.register(.ablateHead(layer: 0, head: 0), description: "expired intervention", lifetime: -1)
        _ = try await Self.inspect(engine, Self.recipe(), root: root)
        let live = await engine.register(.ablateHead(layer: 0, head: 0), description: "live", lifetime: nil)
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe(), root: root) }
        try await engine.undo(live.id)
        let change = try await engine.applyDelta(WeightDelta(tensor: WeightDeltaTests.norm, values: [0.25]))
        let (tensor, applied) = try #require(await engine.reserveDeltaUndo(change.id))
        _ = await engine.remove(change.id)
        #expect(await engine.overlays().isEmpty)
        #expect(await engine.modelModified)
        #expect(await engine.reserveDeltaUndo(change.id) == nil)
        await #expect(throws: BasaltError.self) { try await Self.inspect(engine, Self.recipe(), root: root) }
        await engine.returnStudioDelta(tensor, applied)
        #expect(try await engine.undoDelta(change.id))
        #expect(await engine.modelModified == false)
    }

    @Test("Lease-driven cancellation, model loss and busy survive the trainer without disclosing private errors")
    func trainerFailures() async throws {
        let root = try TrainingScratch.make()
        try Self.write(["A", "B"].map(Self.row), at: root)
        let engine = try await TinyModel.engine(.qwen3)
        let preview = try await Self.inspect(engine, Self.recipe(), root: root)
        let cases: [(BasaltError, BasaltError)] = [
            (.cancelled, .cancelled), (.modelNotLoaded, .modelNotLoaded),
            (.inferenceHardwareFailure(reason: "hardware"), .inferenceHardwareFailure(reason: "hardware")),
            (.modelSwitching(from: "a", to: "b"), .modelSwitching(from: "a", to: "b")),
            (.serverBusy(retryAfterSeconds: 7), .serverBusy(retryAfterSeconds: 7)),
            (.inferenceError(root.path), .inferenceError("studio_training_failed"))
        ]
        for (injected, expected) in cases {
            let start = StudioStart(
                recipe: preview.recipe, fingerprint: preview.fingerprint,
                requestID: UUID().uuidString, sessionID: preview.sessionID
            )
            let steps = Steps()
            let lease = StepLease(enter: { () async throws(BasaltError) -> Int in
                try await steps.enter(until: injected)
            }, leave: { ticket in await steps.record(ticket) })
            let staging = root.appending(component: start.requestID)
            let error = await #expect(throws: BasaltError.self) {
                try await engine.runStudio(start, root: root, identity: Self.identity, staging: staging, lease: lease) { _, _ in
                    Issue.record("Unexpected progress after the lease was refused")
                }
            }
            #expect(error?.errorDescription == expected.errorDescription)
            #expect(await steps.observed == [1])
            #expect(!FileManager.default.fileExists(atPath: staging.path))
        }
    }

    @Test("A model replacement during lease acquisition releases the exact ticket before any step")
    func racedLease() async throws {
        let root = try TrainingScratch.make()
        try Self.write(["A", "B"].map(Self.row), at: root)
        let engine = try await TinyModel.engine(.qwen3)
        let preview = try await Self.inspect(engine, Self.recipe(), root: root)
        let start = StudioStart(
            recipe: preview.recipe, fingerprint: preview.fingerprint,
            requestID: UUID().uuidString, sessionID: preview.sessionID
        )
        let next = try TinyModel.container(.qwen3)
        let steps = Steps()
        let lease = StepLease(enter: {
            await engine.attach(next)
            return 17
        }, leave: { ticket in await steps.record(ticket) })
        let staging = root.appending(component: start.requestID)
        let error = await #expect(throws: BasaltError.self) {
            try await engine.runStudio(start, root: root, identity: Self.identity, staging: staging, lease: lease) { _, _ in
                Issue.record("Unexpected progress after replacing the model")
            }
        }
        #expect(error?.errorDescription == BasaltError.modelNotLoaded.errorDescription)
        #expect(await steps.observed == [17])
        #expect(!FileManager.default.fileExists(atPath: staging.path))
    }
}

private extension MLXInferenceEngine {
    func returnStudioDelta(_ tensor: String, _ applied: AppliedDelta) {
        record(.learned(modelEpoch) { $0.deltas[tensor] = applied })
    }
}
