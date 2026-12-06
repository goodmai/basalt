import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

enum VisionPreparedItem {
    case image(index: Int, prepared: PreparedVisionImage)
    case tokens(index: Int, ids: [Int])
}

actor VisionEmbeddingContainer {
    enum LoadedModel {
        case dinov3(DINOv3ViTModel)
        case siglip2(SigLIP2Model, textConfig: SigLIP2TextConfiguration, tokenizer: (any MLXLMCommon.Tokenizer)?)
        case siglip2Vision(SigLIP2VisionModel)
    }

    let modelId: String
    let preprocessor: VisionPreprocessorConfig
    let model: LoadedModel

    static func load(id: String, directory: URL) async throws(BasaltError) -> VisionEmbeddingContainer {
        let resolvedDir = directory.resolvingSymlinksInPath()
        let configURL = resolvedDir.appending(path: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "could not read config.json: \(error.localizedDescription)")
        }
        let rawObject: [String: Any]
        do {
            guard let parsed = try JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
                throw BasaltError.modelConfigurationInvalid(path: configURL.path, reason: "config.json must be a JSON object")
            }
            rawObject = parsed
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "invalid config.json: \(error.localizedDescription)")
        }
        let modelType = rawObject["model_type"] as? String ?? ""
        guard let kind = VisionEmbeddingModelKind.resolve(modelType: modelType) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "unsupported vision embedding model_type '\(modelType)'")
        }
        let tokenizer: (any MLXLMCommon.Tokenizer)?
        if kind.isDualEncoder {
            tokenizer = try await Self.loadTokenizerIfPresent(from: resolvedDir)
        } else {
            tokenizer = nil
        }
        return try VisionEmbeddingContainer(
            modelId: id,
            resolvedDirectory: resolvedDir,
            kind: kind,
            configData: configData,
            tokenizer: tokenizer)
    }

    private init(
        modelId: String,
        resolvedDirectory: URL,
        kind: VisionEmbeddingModelKind,
        configData: Data,
        tokenizer: (any MLXLMCommon.Tokenizer)?
    ) throws(BasaltError) {
        self.modelId = modelId
        let configPath = resolvedDirectory.appending(path: "config.json").path
        let baseConfig = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        switch kind {
        case .dinov3:
            let config = try Self.decodeDINOv3Config(configData, path: configPath)
            self.preprocessor = try VisionPreprocessorConfig.load(
                directory: resolvedDirectory,
                defaults: .defaultDINOv3(config))
            let net = DINOv3ViTModel(config)
            try Self.loadVerifiedWeights(directory: resolvedDirectory, model: net, modelId: modelId, baseConfig: baseConfig)
            self.model = .dinov3(net)
        case .siglip, .siglip2:
            let config = try SigLIP2Configuration.decode(from: configData, path: configPath, kind: kind)
            guard let textConfig = config.text else {
                throw .modelConfigurationInvalid(path: configPath, reason: "\(kind.rawValue) requires text_config")
            }
            self.preprocessor = try VisionPreprocessorConfig.load(
                directory: resolvedDirectory,
                defaults: .defaultSigLIP(config))
            let net = SigLIP2Model(vision: config.vision, text: textConfig)
            try Self.loadVerifiedWeights(directory: resolvedDirectory, model: net, modelId: modelId, baseConfig: baseConfig)
            self.model = .siglip2(net, textConfig: textConfig, tokenizer: tokenizer)
        case .siglipVision, .siglip2Vision:
            let config = try SigLIP2Configuration.decode(from: configData, path: configPath, kind: kind)
            self.preprocessor = try VisionPreprocessorConfig.load(
                directory: resolvedDirectory,
                defaults: .defaultSigLIP(config))
            let net = SigLIP2VisionModel(config.vision)
            try Self.loadVerifiedWeights(directory: resolvedDirectory, model: net, modelId: modelId, baseConfig: baseConfig)
            self.model = .siglip2Vision(net)
        }
    }

    func embed(
        _ inputs: [EmbeddingInput],
        dimensions: Int?,
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> Embeddings {
        guard !inputs.isEmpty else {
            throw .invalidRequestStructure(details: "at least one input is required")
        }
        if let dimensions {
            throw .invalidRequestStructure(details: "'\(modelId)' was not trained with Matryoshka representation learning, so it does not take \"dimensions\" (\(dimensions))")
        }
        let prepared = try prepareInputs(inputs)
        var vectors = [[Float]](repeating: [], count: inputs.count)
        let imageTokens = try await runImageBatches(prepared.images, yieldingTo: gate, into: &vectors)
        let textTokens = try await runTextBatches(prepared.texts, yieldingTo: gate, into: &vectors)
        return Embeddings(vectors: vectors, promptTokens: imageTokens + textTokens)
    }

    func similarity(
        images: [ImageInput],
        texts: [String],
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> ImageTextSimilarity {
        guard case .siglip2(let net, _, _) = model else {
            throw .invalidRequestStructure(details: "image-text similarity requires a dual-encoder model such as SigLIP 2; '\(modelId)' is vision-only")
        }
        guard !images.isEmpty, !texts.isEmpty else {
            throw .invalidRequestStructure(details: "similarity scoring requires at least one image and one text query")
        }
        var combined: [EmbeddingInput] = []
        combined.reserveCapacity(images.count + texts.count)
        for image in images { combined.append(.image(image)) }
        for text in texts { combined.append(.text(text)) }
        let embeddings = try await embed(combined, dimensions: nil, yieldingTo: gate)
        let imageVectors = Array(embeddings.vectors.prefix(images.count))
        let textVectors = Array(embeddings.vectors.suffix(texts.count))
        let scale = net.logitScale.asType(.float32).asArray(Float.self).first ?? 0
        let bias = net.logitBias.asType(.float32).asArray(Float.self).first ?? 0
        return SigLIP2Model.scoreSimilarity(
            imageVectors: imageVectors,
            textVectors: textVectors,
            logitScale: scale,
            logitBias: bias)
    }
}
