import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
import BasaltCore

extension VisionEmbeddingContainer {
    static func decodeDINOv3Config(_ data: Data, path: String) throws(BasaltError) -> DINOv3ViTConfiguration {
        let config: DINOv3ViTConfiguration
        do {
            config = try JSONDecoder.json5().decode(DINOv3ViTConfiguration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid DINOv3 config.json: \(error.localizedDescription)")
        }
        try config.validate(path: path)
        return config
    }

    static func loadTokenizerIfPresent(from directory: URL) async throws(BasaltError) -> (any MLXLMCommon.Tokenizer)? {
        let candidates = ["tokenizer.json", "tokenizer_config.json", "spiece.model", "tokenizer.model"]
        let hasTokenizer = candidates.contains {
            FileManager.default.fileExists(atPath: directory.appending(path: $0).path)
        }
        guard hasTokenizer else { return nil }
        do {
            return try await DefaultTokenizerLoader().load(from: directory)
        } catch {
            throw .modelConfigurationInvalid(path: directory.path, reason: "could not load tokenizer: \(error.localizedDescription)")
        }
    }

    static func loadVerifiedWeights(
        directory: URL,
        model: BaseLanguageModel,
        modelId: String,
        baseConfig: BaseConfiguration?
    ) throws(BasaltError) {
        let contents = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let hasWeights = contents.contains { $0.pathExtension == "safetensors" }
        guard hasWeights else {
            throw .weightsCorrupted(path: directory.path, reason: "no .safetensors weight files found for '\(modelId)'")
        }
        do {
            try MLXLMCommon.loadWeights(
                modelDirectory: directory,
                model: model,
                perLayerQuantization: baseConfig?.perLayerQuantization)
        } catch {
            throw .weightsCorrupted(path: directory.path, reason: "failed to load weights for '\(modelId)': \(error.localizedDescription)")
        }
        model.train(false)
        eval(model)
    }
}
