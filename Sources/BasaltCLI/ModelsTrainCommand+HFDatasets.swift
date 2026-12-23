import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct HFDatasetOptions: ParsableArguments {
    @Option(name: .long, help: "Optional Hugging Face dataset revision, branch, tag, or commit SHA")
    var revision: String?

    @Option(name: .long, help: "Leading rows to skip when fetching remote Hugging Face datasets (default: 0)")
    var offset: Int = 0

    @Option(name: .customLong("text-column"), help: "Override single-column text field name for raw CLM datasets")
    var textColumn: String?

    @Option(name: .customLong("prompt-column"), help: "Override prompt/input column name")
    var promptColumn: String?

    @Option(name: .customLong("response-column"), help: "Override response/output column name")
    var responseColumn: String?

    var columnMapping: CorpusColumnMapping? {
        guard textColumn != nil || promptColumn != nil || responseColumn != nil else { return nil }
        return CorpusColumnMapping(text: textColumn, prompt: promptColumn, response: responseColumn)
    }

    func validate() throws {
        guard offset >= 0 else {
            throw ValidationError("--offset must be >= 0")
        }
        if let revision, revision.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--revision cannot be empty")
        }
        do {
            try columnMapping?.validate(prefix: "train")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }
}

struct HFDatasetFetchContext: Sendable {
    var transport: any CorpusHTTPTransport = URLSessionCorpusTransport()
    var home: URL = FileManager.default.homeDirectoryForCurrentUser
    var environment: [String: String] = ProcessInfo.processInfo.environment

    static let live = HFDatasetFetchContext()
}

enum HFDatasetCLIResolver {
    static func isExplicitHuggingFaceRef(_ raw: String) -> Bool {
        raw.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("hf:")
    }

    static func makeSpec(
        source: String,
        subset: String? = nil,
        split: String? = nil,
        maxRows: Int = 512,
        includeReasoning: Bool = true,
        options: HFDatasetOptions? = nil
    ) -> CorpusSourceSpec {
        var spec = CorpusSourceSpec(
            source: source,
            subset: subset,
            split: split,
            maxRows: maxRows,
            includeReasoning: includeReasoning
        )
        spec.revision = options?.revision
        spec.offset = options?.offset ?? 0
        spec.columnMapping = options?.columnMapping
        return spec
    }

    static func resolvePathIfHF(
        _ raw: String,
        subset: String? = nil,
        split: String? = nil,
        maxRows: Int = 512,
        options: HFDatasetOptions? = nil,
        context: HFDatasetFetchContext = .live
    ) async throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard isExplicitHuggingFaceRef(trimmed) else { return raw }
        let spec = makeSpec(
            source: trimmed,
            subset: subset,
            split: split,
            maxRows: maxRows,
            includeReasoning: true,
            options: options
        )
        let fetched = try await HFDatasetStreamer.load(
            spec,
            transport: context.transport,
            home: context.home,
            environment: context.environment
        )
        guard let cacheFile = fetched.cacheFile else {
            throw ValidationError("Hugging Face dataset \(trimmed) did not produce a cached local .jsonl file")
        }
        return cacheFile.path
    }
}

extension TrainSubcommand {
    func makeCorpusSpec(dataset: String) -> CorpusSourceSpec {
        var corpus = HFDatasetCLIResolver.makeSpec(
            source: dataset,
            subset: subset,
            split: split,
            maxRows: maxRows,
            includeReasoning: includeReasoning,
            options: hfDatasetOptions
        )
        corpus.minPassRate = minPassRate
        corpus.seed = seed
        return corpus
    }

    func resolveTrainingInputPathIfHF(_ raw: String) async throws -> String {
        try await HFDatasetCLIResolver.resolvePathIfHF(
            raw,
            subset: subset,
            split: split,
            maxRows: maxRows,
            options: hfDatasetOptions
        )
    }
}
