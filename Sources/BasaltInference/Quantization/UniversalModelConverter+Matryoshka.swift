import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    public static func extractMatryoshkaSubmodel(
        from sourceDir: URL,
        to outputDir: URL,
        granularityRaw: String
    ) throws(BasaltError) -> MatFormerConfiguration {
        let granularity = try MatFormerGranularity.parse(granularityRaw)
        let configURL = sourceDir.appending(component: "config.json")
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw .modelNotFound(identifier: "Missing config.json at \(sourceDir.path): \(error.localizedDescription)")
        }
        let parentConfig: MatFormerConfiguration
        do {
            parentConfig = try JSONDecoder.json5().decode(MatFormerConfiguration.self, from: configData).validated()
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription)
        }
        let sourceWeights = try loadMatryoshkaWeights(from: sourceDir)
        let extracted = try MatFormerModel.extractSubmodelWeights(
            sourceWeights,
            config: parentConfig,
            granularity: granularity
        )
        try writeMatryoshkaSubmodel(
            weights: extracted.weights,
            config: extracted.config,
            sourceDir: sourceDir,
            outputDir: outputDir
        )
        return extracted.config
    }

    private static func loadMatryoshkaWeights(from directory: URL) throws(BasaltError) -> [String: MLXArray] {
        let files: [URL]
        do {
            files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension.lowercased() == "safetensors" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
        } catch {
            throw .modelNotFound(identifier: "Failed to scan weights in \(directory.path): \(error.localizedDescription)")
        }
        guard !files.isEmpty else {
            throw .modelNotFound(identifier: "No .safetensors files found in \(directory.path)")
        }
        var weights: [String: MLXArray] = [:]
        for file in files {
            do {
                let loaded = try MLX.loadArrays(url: file)
                for (key, tensor) in loaded { weights[key] = tensor }
            } catch {
                throw .modelConfigurationInvalid(path: file.path, reason: error.localizedDescription)
            }
        }
        return weights
    }

    private static func writeMatryoshkaSubmodel(
        weights: [String: MLXArray],
        config: MatFormerConfiguration,
        sourceDir: URL,
        outputDir: URL
    ) throws(BasaltError) {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: outputDir, withIntermediateDirectories: true)
            try MLX.save(arrays: weights, url: outputDir.appending(component: "model.safetensors"))
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(config).write(to: outputDir.appending(component: "config.json"))
            for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja"] {
                let src = sourceDir.appending(component: name)
                let dst = outputDir.appending(component: name)
                if fm.fileExists(atPath: src.path), !fm.fileExists(atPath: dst.path) {
                    try fm.copyItem(at: src, to: dst)
                }
            }
        } catch {
            throw .inferenceError("Failed writing Matryoshka submodel to \(outputDir.path): \(error.localizedDescription)")
        }
    }
}
