import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct LongLoRACorpusRequest: Sendable {
    public var corpus: CorpusSourceSpec
    public var rank: Int = 16
    public var longLoRA: LongLoRAConfig
    public var learningRate: Float = 1e-4
    public var iterations: Int = 100
    public var maxSeqLen: Int = 2048
    public var output: String?

    public init(corpus: CorpusSourceSpec, longLoRA: LongLoRAConfig = LongLoRAConfig()) {
        self.corpus = corpus
        self.longLoRA = longLoRA
    }
}

public struct LongLoRACorpusReport: Sendable, Equatable {
    public let losses: [Float]
    public let keptRows: Int
    public let normParamsUnfrozen: Int
    public let embeddingParamsUnfrozen: Int
    public let loraParams: Int
    public let adapterDirectory: String
}

extension MLXInferenceEngine {
    public func trainLongLoRA(_ request: LongLoRACorpusRequest) async throws(BasaltError) -> LongLoRACorpusReport {
        guard let container else { throw .modelNotLoaded }
        try request.corpus.validate(prefix: "longlora")
        try request.longLoRA.validate(prefix: "longlora")
        guard Self.trainingRanks.contains(request.rank) else {
            throw .invalidRequestStructure(details: "longlora: rank must be in \(Self.trainingRanks)")
        }
        guard Self.trainingIterations.contains(request.iterations) else {
            throw .invalidRequestStructure(details: "longlora: iterations must be in \(Self.trainingIterations)")
        }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else {
            throw .invalidRequestStructure(details: "longlora: learningRate must be in (0, 1]")
        }
        let fetched = try await HFDatasetStreamer.load(
            request.corpus,
            transport: URLSessionCorpusTransport(),
            home: FileManager.default.homeDirectoryForCurrentUser,
            environment: ProcessInfo.processInfo.environment
        )
        let parsed = try NemotronRowMapper.parseJSONLines(fetched.jsonl)
        let split = try NemotronRowMapper.prepare(rows: parsed, spec: request.corpus, heldOutFraction: 0.1)
        let directory = try adapterDirectory(request.output)
        let markers = profile.thinkingMarkers
        return try await Self.labRun(container, "longlora train") { [request, split, markers, directory] context in
            let sequences = try Self.prepareLongLoRASequences(
                rows: split.train, maxSeqLen: request.maxSeqLen,
                includeReasoning: request.corpus.includeReasoning, markers: markers, context: context)
            let config = try Self.attachLoRA(to: context.model, rank: request.rank)
            defer { Self.detachLoRA(from: context.model) }
            let outcome = try LongLoRATrainer.train(
                model: context.model,
                sequences: sequences,
                config: request.longLoRA,
                learningRate: request.learningRate,
                steps: request.iterations
            )
            try Self.saveLongLoRAAdapter(config, model: context.model, to: directory)
            return LongLoRACorpusReport(
                losses: outcome.losses,
                keptRows: sequences.count,
                normParamsUnfrozen: outcome.normParamsUnfrozen,
                embeddingParamsUnfrozen: outcome.embeddingParamsUnfrozen,
                loraParams: outcome.loraParams,
                adapterDirectory: directory.path
            )
        }
    }

    private static func prepareLongLoRASequences(
        rows: [CorpusExample],
        maxSeqLen: Int,
        includeReasoning: Bool,
        markers: ThinkingMarkers,
        context: ModelContext
    ) throws -> [MLXArray] {
        var encoded: [MLXArray] = []
        for example in rows {
            let formatted = NemotronRowMapper.formatTarget(
                reasoning: example.reasoning, answer: example.answer, includeReasoning: includeReasoning, markers: markers)
            let thinking = opensThinking(formatted)
            let prompt = try labPrompt(messages: example.contextMessages, context.tokenizer, thinking: thinking)
            let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
            let tokens = prompt + context.tokenizer.encode(text: formatted, addSpecialTokens: false) + eos
            if tokens.count >= 2, tokens.count <= maxSeqLen {
                encoded.append(MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count))
            }
        }
        guard !encoded.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "longlora: no training sequences fit maxSeqLen \(maxSeqLen)")
        }
        return encoded
    }

    private static func saveLongLoRAAdapter(_ configuration: LoRAConfiguration, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            let allTrainable = model.trainableParameters().flattened()
            let loraOnly = Dictionary(uniqueKeysWithValues: allTrainable.filter { $0.0.hasSuffix(".lora_a") || $0.0.hasSuffix(".lora_b") })
            try MLX.save(arrays: loraOnly, url: directory.appending(component: "adapters.safetensors"))
            let extra = Dictionary(uniqueKeysWithValues: allTrainable.filter { !$0.0.hasSuffix(".lora_a") && !$0.0.hasSuffix(".lora_b") })
            if !extra.isEmpty {
                try MLX.save(arrays: extra, url: directory.appending(component: "longlora_extra.safetensors"))
            }
        }
    }
}
