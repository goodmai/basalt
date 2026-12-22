import Darwin
import Foundation

package struct StudioCorpus: Sendable {
    package let input: StudioTrainingRecipe
    package let recipe: StudioTrainingRecipe
    package let request: CorpusTrainRequest
    package private(set) var digests: [String] = []
    package private(set) var sources: [[SpecializerRecord]] = []
    package private(set) var malformed = 0
    package private(set) var lineCount = 0
    private var families: [String: String] = [:]
    private var partitions: [String: String] = [:]

    init(_ input: StudioTrainingRecipe) throws(BasaltError) {
        self.input = input
        let hp = input.hyperparameters
        guard input.method == .lora, hp.rank <= 64, hp.gradAccum == 1, hp.evalEvery == hp.steps,
              hp.steps <= 10_000, hp.sequenceLength <= 32_768, input.corpus.deduplicate,
              (1...16).contains(input.corpus.entries.count) else {
            throw .invalidRequestStructure(details: "studio_unsupported_recipe")
        }
        let mix = try Self.effectiveMix(input)
        recipe = StudioTrainingRecipe(
            modelID: input.modelID, method: input.method, hyperparameters: hp, corpus: mix
        )
        var config = CorpusTrainRequest(corpus: CorpusSourceSpec(source: "studio"))
        config.rank = hp.rank
        let scale = try AdapterScalePolicy.resolveScale(rank: hp.rank, loraAlpha: Float(hp.alpha), useRSLoRA: false)
        config.method = .lora(rank: hp.rank, scale: scale)
        config.iterations = hp.steps
        config.batchSize = hp.batchSize
        config.learningRate = Float(hp.learningRate)
        guard config.learningRate.isNormal, config.learningRate > 0 else {
            throw .invalidRequestStructure(details: "studio_learning_rate")
        }
        config.maxSeqLen = hp.sequenceLength
        config.gradAccumSteps = hp.gradAccum
        config.checkpointEvery = 0
        config.applyOverlay = false
        request = config
    }

    private static func effectiveMix(_ input: StudioTrainingRecipe) throws(BasaltError) -> CorpusSourceMix {
        let normalized: CorpusSourceMix
        do {
            try input.hyperparameters.validate(for: input.method)
            normalized = try input.corpus.validatedAndNormalized()
        } catch {
            throw .invalidRequestStructure(details: "studio_invalid_recipe")
        }
        try validateSources(normalized.entries, model: input.modelID)
        let entries = input.corpus.entries
        guard entries.allSatisfy({ $0.weight <= 1 }), entries.count > 1 else { return normalized }
        let total = entries.reduce(0.0) { $0 + $1.weight }
        return abs(total - 1) <= 16 * Double.ulpOfOne ? input.corpus : normalized
    }

    private static func validateSources(_ entries: [CorpusSourceEntry], model: String) throws(BasaltError) {
        guard StudioAdmission.validModel(model),
              Set(entries.map(\.id)).count == entries.count,
              Set(entries.map { $0.locator.lowercased() }).count == entries.count else {
            throw .invalidRequestStructure(details: "studio_invalid_identifiers")
        }
        for entry in entries {
            guard entry.kind == .localJSONL || entry.kind == .leanMathRepo,
                  entry.weight.isFinite, entry.weight > 0, safeName(entry.id), safeName(entry.locator),
                  entry.locator.hasSuffix(".jsonl") else {
                throw .invalidRequestStructure(details: "studio_invalid_source")
            }
        }
    }

    package static func safeName(_ value: String) -> Bool {
        guard (1...255).contains(value.utf8.count), !value.hasPrefix("."),
              value.utf8.allSatisfy({ byte in
                  switch byte {
                  case 45, 46, 48...57, 65...90, 95, 97...122: true
                  default: false
                  }
              }) else { return false }
        return SecretRedactor.redact(value) == value
            && value.firstMatch(of: /(?:hf_|wandb_|AIza)[A-Za-z0-9_-]{20,}/) == nil
    }

    private static func openRoot(_ root: URL) throws(BasaltError) -> PosixFileDescriptor {
        let components = root.pathComponents
        guard root.isFileURL, components.first == "/", components.count > 1,
              !components.contains(".."), !components.contains("."), !root.path.utf8.contains(0) else {
            throw .invalidRequestStructure(details: "studio_invalid_root")
        }
        let aliases = ["tmp", "var"]
        let base = components.count > 2 && aliases.contains(components[1]) ? "/private" : "/"
        var directory = try PosixIO.openDirectory(path: base)
        for part in components.dropFirst() {
            guard !part.utf8.contains(47) else { throw .invalidRequestStructure(details: "studio_invalid_root") }
            let child = try PosixIO.openAt(
                directory: directory, name: part, flags: O_RDONLY | O_NONBLOCK | O_DIRECTORY
            )
            directory = child
        }
        return directory
    }

    @concurrent
    package static func load(_ input: StudioTrainingRecipe, root: URL) async throws(BasaltError) -> Self {
        var corpus = try Self(input)
        var remaining = 16 * 1024 * 1024
        do {
            let directory = try openRoot(root)
            for entry in corpus.recipe.corpus.entries {
                guard !Task.isCancelled else { throw BasaltError.cancelled }
                let file = try PosixIO.openAt(directory: directory, name: entry.locator, flags: O_RDONLY | O_NONBLOCK)
                let before = try StreamingShardStamp(file.rawValue)
                guard try file.stat().st_nlink == 1 else { throw BasaltError.invalidRequestStructure(details: "studio_file_alias") }
                let data = try file.readAll(maxBytes: remaining)
                guard try StreamingShardStamp(file.rawValue) == before else {
                    throw BasaltError.invalidRequestStructure(details: "studio_source_changed")
                }
                remaining -= data.count
                corpus.digests.append(CanonicalManifestDigest.sha256Hex(of: data))
                try corpus.append(data, kind: entry.kind)
            }
        } catch {
            throw Task.isCancelled ? .cancelled : .invalidRequestStructure(details: "studio_invalid_corpus")
        }
        corpus.families.removeAll()
        corpus.partitions.removeAll()
        return corpus
    }
}

extension StudioCorpus {
    private mutating func append(_ data: Data, kind: CorpusSourceKind) throws(BasaltError) {
        let bytes = data.span
        var offset = 0
        var records: [SpecializerRecord] = []
        while offset < bytes.count {
            guard !Task.isCancelled else { throw .cancelled }
            let start = offset
            let newline = JSONNesting.nextByte(0x0A, in: bytes, from: start) ?? bytes.count
            offset = newline + 1
            let end = newline > start && bytes[newline - 1] == 0x0D ? newline - 1 : newline
            guard start < end else { continue }
            guard lineCount < CorpusSourceSpec.rowCountRange.upperBound else {
                throw .invalidRequestStructure(details: "studio_row_limit")
            }
            lineCount += 1
            guard end - start <= 128 * 1024, let row = Self.fields(bytes.extracting(start..<end), kind: kind) else {
                malformed += 1
                continue
            }
            if let record = try parse(row, kind: kind) { records.append(record) }
        }
        sources.append(records)
    }

    private typealias Row = [String: String]

    private static let localKeys: Set<String> = [
        "prompt", "split", "system", "system_prompt", "target", "answer", "completion", "output"
    ]
    private static let leanKeys: Set<String> = [
        "prompt", "split", "system", "system_prompt", "track", "proof", "problem_family_group",
        "has_sorry", "comparator_passed"
    ]

    private static func fields(_ bytes: Span<UInt8>, kind: CorpusSourceKind) -> Row? {
        guard case .object(let members)? = OrderedJSON.parse(bytes) else { return nil }
        let included = kind == .leanMathRepo ? leanKeys : localKeys
        var keys: Set<String> = []
        var fields: Row = [:]
        for member in members {
            let key = member.key
            guard keys.insert(key).inserted else { return nil }
            guard included.contains(key), member.value != .scalar("null") else { continue }
            guard case .scalar(let token) = member.value else { return nil }
            if key == "has_sorry" || key == "comparator_passed" {
                guard token == "true" || token == "false" else { return nil }
                fields[key] = token
                continue
            }
            let utf8 = token.utf8Span
            guard let decoded = try? OrderedJSON.unescapeQuoted(utf8.span) else { return nil }
            fields[key] = decoded
        }
        return fields
    }

    private mutating func leanAnswer(_ row: Row, split: String?) throws(BasaltError) -> String? {
        guard let family = row["problem_family_group"]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !family.isEmpty, let split else {
            malformed += 1
            return nil
        }
        if let prior = families.updateValue(split, forKey: family), prior != split {
            throw .invalidRequestStructure(details: "studio_family_overlap")
        }
        guard row["track"] == "verified_proof_sft" else { return nil }
        guard let sorry = row["has_sorry"] else {
            malformed += 1
            return nil
        }
        guard sorry == "false",
              row["comparator_passed"] != "false" else { return nil }
        guard let proof = row["proof"] else {
            malformed += 1
            return nil
        }
        return proof
    }

    private mutating func parse(_ row: Row, kind: CorpusSourceKind) throws(BasaltError) -> SpecializerRecord? {
        let split = row["split"] == "validation" ? "val" : row["split"]
        guard let prompt = row["prompt"]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !prompt.isEmpty, split == nil || ["train", "val", "test"].contains(split ?? "") else {
            malformed += 1
            return nil
        }
        let answers: [String]
        if kind == .leanMathRepo {
            guard let proof = try leanAnswer(row, split: split) else { return nil }
            answers = [proof]
        } else {
            answers = ["target", "completion", "answer", "output"].compactMap { row[$0] }
        }
        guard answers.count == 1, let target = answers.first?.trimmingCharacters(in: .whitespacesAndNewlines),
              !target.isEmpty, row["system"] == nil || row["system_prompt"] == nil else {
            malformed += 1
            return nil
        }
        let partition = split ?? "automatic"
        if let existing = partitions.updateValue(partition, forKey: prompt), existing != partition {
            throw .invalidRequestStructure(details: "studio_split_overlap")
        }
        var record = SpecializerRecord(
            rowIndex: lineCount, prompt: prompt, target: target, systemPrompt: row["system_prompt"] ?? row["system"]
        )
        record.preassignedSplit = split
        return record
    }
}
