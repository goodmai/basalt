import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    private static let sidecarFileNames = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ]

    public static func extractMatryoshkaSubmodel(
        from sourceDir: URL,
        to outputDir: URL,
        granularityRaw: String
    ) throws(BasaltError) -> MatFormerConfiguration {
        let granularity = try MatFormerGranularity.parse(granularityRaw)
        let resolvedDest = try validateDistinctOutputDirectory(sourceDir: sourceDir, outputDir: outputDir)
        let configURL = sourceDir.appending(component: "config.json")
        let (parentConfig, rawParentJSON) = try loadParentConfig(at: configURL)
        let quantMetadata = try parseMatryoshkaQuantizationMetadata(from: rawParentJSON, configPath: configURL.path)
        let sourceWeights = try loadMatryoshkaWeights(from: sourceDir)
        let extracted = try MatFormerModel.extractSubmodelWeights(
            sourceWeights,
            config: parentConfig,
            granularity: granularity
        )
        let childQuantMetadata = try validateAndFilterMatryoshkaQuantMetadata(
            quantMetadata,
            sourceWeights: sourceWeights,
            extractedWeights: extracted.weights,
            childConfig: extracted.config,
            configPath: configURL.path
        )
        try writeMatryoshkaSubmodelAtomically(
            weights: extracted.weights,
            config: extracted.config,
            quantizationMetadata: childQuantMetadata,
            sourceDir: sourceDir,
            destinationDir: resolvedDest
        )
        return extracted.config
    }

    private static func validateDistinctOutputDirectory(
        sourceDir: URL,
        outputDir: URL
    ) throws(BasaltError) -> URL {
        let fm = FileManager.default
        let canonicalSource = sourceDir.standardizedFileURL.resolvingSymlinksInPath()
        let canonicalDest = outputDir.standardizedFileURL.resolvingSymlinksInPath()
        let parentCanonical = outputDir.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
        let resolvedDest = parentCanonical.appending(component: outputDir.lastPathComponent)
        guard canonicalDest != canonicalSource,
              resolvedDest != canonicalSource,
              !fm.fileExists(atPath: canonicalDest.path),
              !fm.fileExists(atPath: resolvedDest.path),
              !fm.fileExists(atPath: outputDir.path)
        else {
            throw .modelConfigurationInvalid(
                path: outputDir.path,
                reason: "Matryoshka output directory must be a new path distinct from the source checkpoint."
            )
        }
        return resolvedDest
    }

    private static func loadParentConfig(
        at configURL: URL
    ) throws(BasaltError) -> (MatFormerConfiguration, [String: Any]) {
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw .modelNotFound(identifier: "Missing config.json at \(configURL.path): \(error.localizedDescription)")
        }
        let parentConfig: MatFormerConfiguration
        do {
            parentConfig = try JSONDecoder.json5().decode(MatFormerConfiguration.self, from: configData).validated()
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription)
        }
        guard let rawJSON = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "Invalid JSON object in config.json.")
        }
        return (parentConfig, rawJSON)
    }
}

extension UniversalModelConverter {
    private static func loadMatryoshkaWeights(from directory: URL) throws(BasaltError) -> [String: MLXArray] {
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        if manifest.isIndexDriven, let weightMap = manifest.weightMap {
            return try loadIndexedMatryoshkaWeights(manifest: manifest, weightMap: weightMap, directory: directory)
        }
        return try loadUnindexedMatryoshkaWeights(shardURLs: manifest.shardURLs, directory: directory)
    }

    private static func loadIndexedMatryoshkaWeights(
        manifest: SafetensorsIndexManifest,
        weightMap: [String: String],
        directory: URL
    ) throws(BasaltError) -> [String: MLXArray] {
        for url in manifest.shardURLs {
            guard ModelFitAnalyzer.isIndexedSafetensorsShardName(url.lastPathComponent) else {
                throw .modelConfigurationInvalid(
                    path: manifest.indexURL?.path ?? directory.path,
                    reason: "Invalid MatFormer indexed shard name '\(url.lastPathComponent)'."
                )
            }
        }
        let primaryShards = manifest.shardURLs.filter { ModelFitAnalyzer.isPrimarySafetensorsShardName($0.lastPathComponent) }
        guard !primaryShards.isEmpty else {
            throw .modelConfigurationInvalid(
                path: manifest.indexURL?.path ?? directory.path,
                reason: "MatFormer index references no primary .safetensors shards."
            )
        }
        let expectedByShard = manifest.allowedKeysByShard ?? [:]
        var weights: [String: MLXArray] = [:]
        for file in primaryShards {
            let shardName = file.lastPathComponent
            let expectedKeys = expectedByShard[shardName] ?? []
            let loaded = try loadShardArrays(at: file)
            for (key, tensor) in loaded {
                if let mappedShard = weightMap[key], mappedShard != shardName {
                    throw .modelConfigurationInvalid(
                        path: file.path,
                        reason: "Duplicate tensor in MatFormer source: '\(key)'."
                    )
                }
                guard expectedKeys.contains(key) else { continue }
                guard weights[key] == nil else {
                    throw .modelConfigurationInvalid(
                        path: file.path,
                        reason: "Duplicate tensor in MatFormer source: '\(key)'."
                    )
                }
                weights[key] = tensor
            }
            for expectedKey in expectedKeys.sorted() where weights[expectedKey] == nil {
                throw .modelConfigurationInvalid(
                    path: file.path,
                    reason: "Missing indexed tensor '\(expectedKey)' in \(shardName)."
                )
            }
        }
        return weights
    }

    private static func loadUnindexedMatryoshkaWeights(
        shardURLs: [URL],
        directory: URL
    ) throws(BasaltError) -> [String: MLXArray] {
        let primaryShards = shardURLs.filter { ModelFitAnalyzer.isPrimarySafetensorsShardName($0.lastPathComponent) }
        guard !primaryShards.isEmpty else {
            throw .modelNotFound(identifier: "No primary .safetensors files found in \(directory.path)")
        }
        var weights: [String: MLXArray] = [:]
        for file in primaryShards {
            let loaded = try loadShardArrays(at: file)
            for (key, tensor) in loaded {
                guard weights[key] == nil else {
                    throw .modelConfigurationInvalid(
                        path: file.path,
                        reason: "Duplicate tensor in MatFormer source: '\(key)'."
                    )
                }
                weights[key] = tensor
            }
        }
        return weights
    }

    private static func loadShardArrays(at file: URL) throws(BasaltError) -> [String: MLXArray] {
        do {
            return try MLX.loadArrays(url: file)
        } catch {
            throw .modelConfigurationInvalid(path: file.path, reason: error.localizedDescription)
        }
    }
}

extension UniversalModelConverter {
    private static func writeMatryoshkaSubmodelAtomically(
        weights: [String: MLXArray],
        config: MatFormerConfiguration,
        quantizationMetadata: [String: Any],
        sourceDir: URL,
        destinationDir: URL
    ) throws(BasaltError) {
        let fm = FileManager.default
        let parentDir = destinationDir.deletingLastPathComponent()
        let stagingDir = parentDir.appending(component: ".\(destinationDir.lastPathComponent).staging-\(UUID().uuidString)")
        var published = false
        defer {
            if !published {
                try? fm.removeItem(at: stagingDir)
            }
        }
        do {
            try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
            try fm.createDirectory(at: stagingDir, withIntermediateDirectories: false)
            try MLX.save(arrays: weights, url: stagingDir.appending(component: "model.safetensors"))
            let configData = try serializeChildConfig(config, quantizationMetadata: quantizationMetadata)
            try configData.write(to: stagingDir.appending(component: "config.json"), options: .atomic)
            for name in sidecarFileNames {
                let src = sourceDir.appending(component: name)
                let dst = stagingDir.appending(component: name)
                if fm.fileExists(atPath: src.path) {
                    try fm.copyItem(at: src, to: dst)
                }
            }
            try fm.moveItem(at: stagingDir, to: destinationDir)
            published = true
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("Failed writing Matryoshka submodel to \(destinationDir.path): \(error.localizedDescription)")
        }
    }

    private static func serializeChildConfig(
        _ config: MatFormerConfiguration,
        quantizationMetadata: [String: Any]
    ) throws(BasaltError) -> Data {
        do {
            let encoded = try JSONEncoder().encode(config)
            guard var dict = try JSONSerialization.jsonObject(with: encoded) as? [String: Any] else {
                throw BasaltError.inferenceError("Failed to encode child MatFormerConfiguration dictionary.")
            }
            for (key, value) in quantizationMetadata {
                dict[key] = value
            }
            return try JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("Failed serializing Matryoshka child config.json: \(error.localizedDescription)")
        }
    }
}
