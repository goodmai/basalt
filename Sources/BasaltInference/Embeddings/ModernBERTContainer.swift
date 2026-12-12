import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

public struct MaskedTokenPrediction: Sendable, Equatable {
    public let tokenId: Int
    public let token: String?
    public let logit: Float
    public let probability: Float
}

actor ModernBERTContainer {
    private struct PoolingConfigFile: Decodable {
        let wordEmbeddingDimension: Int?
        let poolingModeClsToken: Bool?
        let poolingModeMeanTokens: Bool?
        let poolingModeMaxTokens: Bool?
        let poolingModeLastToken: Bool?

        enum CodingKeys: String, CodingKey {
            case wordEmbeddingDimension = "word_embedding_dimension"
            case poolingModeClsToken = "pooling_mode_cls_token"
            case poolingModeMeanTokens = "pooling_mode_mean_tokens"
            case poolingModeMaxTokens = "pooling_mode_max_tokens"
            case poolingModeLastToken = "pooling_mode_lasttoken"
        }
    }

    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    let modelId: String
    let model: ModernBERTModel
    let tokenizer: (any MLXLMCommon.Tokenizer)?
    let poolingStrategy: ModernBERTPoolingStrategy
    let poolingDimension: Int?

    static func load(id: String, directory: URL) async throws(BasaltError) -> ModernBERTContainer {
        let resolvedDir = directory.resolvingSymlinksInPath()
        let configURL = resolvedDir.appending(path: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "could not read config.json: \(error.localizedDescription)")
        }
        let config = try ModernBERTConfiguration.decode(from: configData, path: configURL.path)
        let baseConfig = try VisionEmbeddingContainer.decodeBaseConfig(configData, path: configURL.path)
        let inspection = inspectCheckpointHeads(in: resolvedDir)
        let net = ModernBERTModel(
            config,
            includeMLMHead: inspection.hasMLMHead,
            untiedDecoder: inspection.hasUntiedDecoderWeight)
        try await VisionEmbeddingContainer.loadVerifiedWeights(
            directory: resolvedDir,
            model: net,
            modelId: id,
            baseConfig: baseConfig)
        let tokenizer = try await VisionEmbeddingContainer.loadTokenizerIfPresent(from: resolvedDir)
        let (strategy, dim) = resolvePooling(in: resolvedDir, config: config)
        return ModernBERTContainer(
            modelId: id,
            model: net,
            tokenizer: tokenizer,
            poolingStrategy: strategy,
            poolingDimension: dim)
    }

    private init(
        modelId: String,
        model: ModernBERTModel,
        tokenizer: (any MLXLMCommon.Tokenizer)?,
        poolingStrategy: ModernBERTPoolingStrategy,
        poolingDimension: Int?
    ) {
        self.modelId = modelId
        self.model = model
        self.tokenizer = tokenizer
        self.poolingStrategy = poolingStrategy
        self.poolingDimension = poolingDimension
    }

    func embed(
        _ inputs: [EmbeddingInput],
        dimensions: Int?,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> Embeddings {
        guard !inputs.isEmpty else {
            throw .invalidRequestStructure(details: "at least one input is required")
        }
        let tokens = try tokenizeInputs(inputs)
        var vectors = [[Float]](repeating: [], count: tokens.count)
        var pending = EmbeddingService.microBatches(tokens.map(\.count))
        while !pending.isEmpty {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            var batch = pending.removeFirst()
            if let gate, await !gate.idle(within: EmbeddingService.generationWait), batch.count > 1 {
                pending.insert(contentsOf: batch.dropFirst().map { [$0] }, at: 0)
                batch = [batch[0]]
            }
            let rows = try forwardBatch(batch.map { tokens[$0] }, dimensions: dimensions)
            for (row, idx) in batch.enumerated() {
                vectors[idx] = rows[row]
            }
        }
        let total = tokens.reduce(0) { $0 + $1.count }
        return Embeddings(vectors: vectors, promptTokens: total)
    }

    func predictMasked(tokens: [Int], maskPosition: Int, topK: Int = 5) throws(BasaltError) -> [MaskedTokenPrediction] {
        guard !tokens.isEmpty, maskPosition >= 0, maskPosition < tokens.count else {
            throw .invalidRequestStructure(details: "maskPosition \(maskPosition) is outside 0 ..< \(tokens.count)")
        }
        guard topK > 0 else {
            throw .invalidRequestStructure(details: "topK must be positive")
        }
        try validateTokenSequence(tokens)
        let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
        let logits = try model.predictMaskedLogits(ids, attentionMask: nil)
        let row = logits[0, maskPosition, 0...].asType(.float32)
        let probs = softmax(row, axis: -1)
        eval(row, probs)
        let rawLogits = row.asArray(Float.self)
        let rawProbs = probs.asArray(Float.self)
        let limit = min(topK, rawLogits.count)
        let ranked = rawLogits.indices.sorted {
            if rawLogits[$0] != rawLogits[$1] { return rawLogits[$0] > rawLogits[$1] }
            return $0 < $1
        }
        return ranked.prefix(limit).map { tokenId in
            MaskedTokenPrediction(
                tokenId: tokenId,
                token: tokenizer?.convertIdToToken(tokenId),
                logit: rawLogits[tokenId],
                probability: rawProbs[tokenId])
        }
    }
}

private extension ModernBERTContainer {
    func tokenizeInputs(_ inputs: [EmbeddingInput]) throws(BasaltError) -> [[Int]] {
        var tokens: [[Int]] = []
        tokens.reserveCapacity(inputs.count)
        var total = 0
        for input in inputs {
            let ids: [Int]
            switch input {
            case .text(let text):
                guard let tokenizer else {
                    throw .invalidRequestStructure(details: "'\(modelId)' was loaded without tokenizer files; send token IDs or include tokenizer.json")
                }
                ids = tokenizer.encode(text: text, addSpecialTokens: true)
            case .tokens(let raw):
                ids = raw
            case .image:
                throw .invalidRequestStructure(details: "ModernBERT '\(modelId)' accepts only text or token inputs, not images")
            }
            try validateTokenSequence(ids)
            total += ids.count
            tokens.append(ids)
        }
        guard total <= EmbeddingLimits.maxTokens else {
            throw .contextLengthExceeded(maxTokens: EmbeddingLimits.maxTokens, requested: total)
        }
        return tokens
    }

    func validateTokenSequence(_ ids: [Int]) throws(BasaltError) {
        guard !ids.isEmpty else {
            throw .invalidRequestStructure(details: "every input needs at least one token")
        }
        guard ids.count <= model.config.maxPositionEmbeddings else {
            throw .contextLengthExceeded(maxTokens: model.config.maxPositionEmbeddings, requested: ids.count)
        }
        let upper = model.config.vocabSize
        guard ids.allSatisfy({ $0 >= 0 && $0 < upper }) else {
            throw .invalidRequestStructure(details: "every token ID must be in 0 ..< \(upper)")
        }
    }

    func forwardBatch(_ batch: [[Int]], dimensions: Int?) throws(BasaltError) -> [[Float]] {
        let maxLen = batch.map(\.count).max() ?? 0
        let padId = (0 ..< model.config.vocabSize).contains(model.config.padTokenId) ? model.config.padTokenId : 0
        let ids = MLXArray(batch.flatMap { seq in
            seq + Array(repeating: padId, count: maxLen - seq.count)
        }.map(Int32.init), [batch.count, maxLen])
        let mask = MLXArray(batch.flatMap { seq in
            Array(repeating: Int32(1), count: seq.count) + Array(repeating: Int32(0), count: maxLen - seq.count)
        }, [batch.count, maxLen])
        let hidden = model.forward(ids, attentionMask: mask)
        var pooled = model.pool(hidden, attentionMask: mask, strategy: poolingStrategy)
        if let poolingDimension, poolingDimension < pooled.dim(1) {
            pooled = pooled[0..., ..<poolingDimension]
        }
        if let dimensions {
            guard dimensions > 0, dimensions <= pooled.dim(1) else {
                throw .invalidRequestStructure(details: "dimensions \(dimensions) must be in 1 ... \(pooled.dim(1))")
            }
            pooled = pooled[0..., ..<dimensions]
        }
        let width = pooled.dim(1)
        let normalized = pooled.asType(.float32).MLXEmbedders::l2Normalized()
        eval(normalized)
        let flat = normalized.asArray(Float.self)
        guard flat.allSatisfy(\.isFinite) else { throw .nonFiniteLogits }
        return (0 ..< batch.count).map { row in
            Array(flat[row * width ..< (row + 1) * width])
        }
    }

    static func resolvePooling(in directory: URL, config: ModernBERTConfiguration) -> (ModernBERTPoolingStrategy, Int?) {
        let url = directory.appending(components: "1_Pooling", "config.json")
        guard let data = try? Data(contentsOf: url),
              let parsed = try? JSONDecoder.json5().decode(PoolingConfigFile.self, from: data) else {
            return (config.defaultPoolingStrategy, nil)
        }
        let strategy: ModernBERTPoolingStrategy
        if parsed.poolingModeClsToken == true {
            strategy = .cls
        } else if parsed.poolingModeMeanTokens == true {
            strategy = .mean
        } else if parsed.poolingModeMaxTokens == true {
            strategy = .max
        } else if parsed.poolingModeLastToken == true {
            strategy = .last
        } else {
            strategy = config.defaultPoolingStrategy
        }
        return (strategy, parsed.wordEmbeddingDimension)
    }

    static func inspectCheckpointHeads(in directory: URL) -> (hasMLMHead: Bool, hasUntiedDecoderWeight: Bool) {
        let keys = checkpointTensorNames(in: directory)
        let hasHead = keys.contains("head.dense.weight") || keys.contains("model.head.dense.weight")
        let hasDecoderWeight = keys.contains("decoder.weight") || keys.contains("model.decoder.weight")
        return (hasHead, hasDecoderWeight)
    }

    static func checkpointTensorNames(in directory: URL) -> Set<String> {
        let indexURL = directory.appending(path: "model.safetensors.index.json")
        if let data = try? Data(contentsOf: indexURL),
           let index = try? JSONDecoder().decode(SafetensorsIndex.self, from: data),
           !index.weightMap.isEmpty {
            return Set(index.weightMap.keys)
        }
        let manager = FileManager.default
        let contents = (try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        var names: Set<String> = []
        for file in contents where file.pathExtension == "safetensors" {
            let resolved = file.resolvingSymlinksInPath()
            guard let attrs = try? manager.attributesOfItem(atPath: resolved.path),
                  let size = (attrs[.size] as? NSNumber)?.int64Value else {
                continue
            }
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                names.formUnion(header.tensors.keys)
            }
        }
        return names
    }
}
