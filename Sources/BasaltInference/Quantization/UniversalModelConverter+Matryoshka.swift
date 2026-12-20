import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    private static let supportedMatryoshkaQuantModes: Set<String> = ["affine", "mxfp4", "nvfp4"]
    private static let supportedMatryoshkaQuantBits: Set<Int> = [2, 3, 4, 5, 6, 8]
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
        let targetSlice = try parentConfig.resolveSlice(for: granularity)
        let childQuantMetadata = try validateAndFilterQuantizationMetadata(
            from: rawParentJSON,
            retainedLayers: targetSlice.depth,
            configPath: configURL.path
        )
        let sourceWeights = try loadMatryoshkaWeights(from: sourceDir)
        let hasPackedWeights = sourceWeights.keys.contains { $0.hasSuffix(".scales") }
        if hasPackedWeights && childQuantMetadata.isEmpty {
            throw .modelConfigurationInvalid(
                path: configURL.path,
                reason: "Quantized Matryoshka weights require valid quantization metadata in config.json."
            )
        }
        let extracted = try MatFormerModel.extractSubmodelWeights(
            sourceWeights,
            config: parentConfig,
            granularity: granularity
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
    private static func validateAndFilterQuantizationMetadata(
        from rawJSON: [String: Any],
        retainedLayers: Int,
        configPath: String
    ) throws(BasaltError) -> [String: Any] {
        var result: [String: Any] = [:]
        for key in ["quantization", "quantization_config"] {
            guard let section = rawJSON[key] else { continue }
            guard let dict = section as? [String: Any] else {
                throw .modelConfigurationInvalid(path: configPath, reason: "Expected dictionary for \(key).")
            }
            result[key] = try validateQuantizationSection(
                dict,
                retainedLayers: retainedLayers,
                configPath: configPath
            )
        }
        return result
    }

    private static func validateQuantizationSection(
        _ section: [String: Any],
        retainedLayers: Int,
        configPath: String
    ) throws(BasaltError) -> [String: Any] {
        if let method = (section["quant_method"] as? String)?.lowercased(),
           !supportedMatryoshkaQuantModes.contains(method)
        {
            throw .modelConfigurationInvalid(
                path: configPath,
                reason: "Unsupported Matryoshka quantization quant_method '\(method)'."
            )
        }
        try validateQuantizationSpec(section, path: configPath)
        var filtered: [String: Any] = [:]
        for (entryKey, value) in section {
            if let layerIdx = parseQuantLayerIndex(from: entryKey), layerIdx >= retainedLayers {
                continue
            }
            if let nested = value as? [String: Any] {
                try validateQuantizationSpec(nested, path: "\(configPath):\(entryKey)")
            }
            filtered[entryKey] = value
        }
        return filtered
    }

    private static func validateQuantizationSpec(
        _ spec: [String: Any],
        path: String
    ) throws(BasaltError) {
        if let mode = (spec["mode"] as? String)?.lowercased(),
           !supportedMatryoshkaQuantModes.contains(mode)
        {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "Unsupported Matryoshka quantization mode '\(mode)'."
            )
        }
        if let bits = spec["bits"] as? Int, !supportedMatryoshkaQuantBits.contains(bits) {
            throw .modelConfigurationInvalid(path: path, reason: "Unsupported Matryoshka quantization bits \(bits).")
        }
        if let gs = spec["group_size"] as? Int, gs <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid Matryoshka quantization group_size \(gs).")
        }
    }

    private static func parseQuantLayerIndex(from key: String) -> Int? {
        guard let range = key.range(of: "layers.") else { return nil }
        let rest = key[range.upperBound...]
        let token = rest.split(separator: ".", maxSplits: 1).first ?? rest
        return Int(token)
    }
}

extension UniversalModelConverter {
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
