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

public struct MatryoshkaSliceExportOptions: Codable, Equatable, Sendable {
    public static let maxLayerCount = 1 << 16

    public var layerCount: Int?
    public var keptLayers: [Int]?
    public var mlpWidthRatio: Double
    public var hiddenRatio: Double?
    public var kvHeadRatio: Double
    public var attentionHeadRatio: Double?

    enum CodingKeys: String, CodingKey {
        case layerCount = "layer_count"
        case keptLayers = "kept_layers"
        case mlpWidthRatio = "mlp_width_ratio"
        case hiddenRatio = "hidden_ratio"
        case kvHeadRatio = "kv_head_ratio"
        case attentionHeadRatio = "attention_head_ratio"
    }

    public init(
        layerCount: Int? = nil,
        keptLayers: [Int]? = nil,
        mlpWidthRatio: Double = 1.0,
        hiddenRatio: Double? = nil,
        kvHeadRatio: Double = 1.0,
        attentionHeadRatio: Double? = nil
    ) {
        self.layerCount = layerCount
        self.keptLayers = keptLayers
        self.mlpWidthRatio = mlpWidthRatio
        self.hiddenRatio = hiddenRatio
        self.kvHeadRatio = kvHeadRatio
        self.attentionHeadRatio = attentionHeadRatio
    }

    public func validated() throws(BasaltError) -> Self {
        if layerCount != nil && keptLayers != nil {
            throw .invalidRequestStructure(details: "Specify at most one of layerCount or keptLayers.")
        }
        if let count = layerCount {
            guard (1 ... Self.maxLayerCount).contains(count) else {
                throw .invalidRequestStructure(details: "layerCount must be in 1...\(Self.maxLayerCount), got \(count).")
            }
        }
        if let layers = keptLayers {
            try Self.validateKeptLayerIndices(layers)
        }
        try Self.validateRatio(mlpWidthRatio, label: "mlpWidthRatio")
        try Self.validateRatio(kvHeadRatio, label: "kvHeadRatio")
        if let ratio = hiddenRatio {
            try Self.validateRatio(ratio, label: "hiddenRatio")
        }
        if let ratio = attentionHeadRatio {
            try Self.validateRatio(ratio, label: "attentionHeadRatio")
        }
        return self
    }

    public func resolveRequest(against configuration: MatFormerConfiguration) throws(BasaltError) -> MatryoshkaSliceRequest {
        _ = try validated()
        let config = try configuration.validated()
        guard (1 ... Self.maxLayerCount).contains(config.numHiddenLayers),
              (1 ... Int(Int32.max)).contains(config.hiddenSize)
        else {
            throw .modelConfigurationInvalid(path: "matryoshka_slice", reason: "Model layer count or hidden size out of range.")
        }
        let resolvedLayers: [Int]?
        if let count = layerCount {
            guard count <= config.numHiddenLayers else {
                throw .invalidRequestStructure(details: "layerCount (\(count)) exceeds model num_hidden_layers (\(config.numHiddenLayers)).")
            }
            resolvedLayers = Array(0 ..< count)
        } else {
            resolvedLayers = keptLayers
        }
        let resolvedHidden: Int?
        if let ratio = hiddenRatio {
            resolvedHidden = try Self.resolveExactDimension(full: config.hiddenSize, ratio: ratio, label: "hiddenRatio")
        } else {
            resolvedHidden = nil
        }
        return MatryoshkaSliceRequest(
            mlpWidthRatio: mlpWidthRatio,
            keptLayers: resolvedLayers,
            kvHeadRatio: kvHeadRatio,
            hiddenDimSlice: resolvedHidden,
            attentionHeadRatio: attentionHeadRatio
        )
    }

    private static func validateKeptLayerIndices(_ layers: [Int]) throws(BasaltError) {
        guard !layers.isEmpty else {
            throw .invalidRequestStructure(details: "keptLayers must be non-empty.")
        }
        var previous = -1
        for index in layers {
            guard index >= 0, index < Self.maxLayerCount else {
                throw .invalidRequestStructure(details: "keptLayers index \(index) out of range 0..<\(Self.maxLayerCount).")
            }
            guard index > previous else {
                throw .invalidRequestStructure(details: "keptLayers must be strictly ascending without duplicates.")
            }
            previous = index
        }
    }

    private static func validateRatio(_ ratio: Double, label: String) throws(BasaltError) {
        guard ratio.isFinite, ratio > 0.0, ratio <= 1.0 else {
            throw .invalidRequestStructure(details: "\(label) must be finite and in (0, 1], got \(ratio).")
        }
    }

    private static func resolveExactDimension(full: Int, ratio: Double, label: String) throws(BasaltError) -> Int {
        let raw = Double(full) * ratio
        let rounded = raw.rounded()
        guard raw.isFinite, abs(raw - rounded) <= 1e-9,
              let dim = Int(exactly: rounded), dim >= 1, dim <= full
        else {
            throw .invalidRequestStructure(details: "\(label) (\(ratio)) does not produce an exact integer slice of \(full).")
        }
        return dim
    }
}

extension UniversalModelConverter {
    private static let maxMatryoshkaSliceConfigBytes = 16 * 1_048_576

    public static func exportMatryoshkaSlice(
        from sourceDir: URL,
        to outputDir: URL,
        request: MatryoshkaSliceRequest,
        policy: MatryoshkaSliceServePolicy = .default
    ) throws(BasaltError) -> MatryoshkaSliceExportResult {
        try MatryoshkaSliceExporter.export(
            from: sourceDir,
            to: outputDir,
            request: request,
            policy: policy
        )
    }

    public static func exportMatryoshkaSlice(
        from sourceDir: URL,
        to outputDir: URL,
        options: MatryoshkaSliceExportOptions,
        policy: MatryoshkaSliceServePolicy = .default
    ) throws(BasaltError) -> MatryoshkaSliceExportResult {
        let checked = try options.validated()
        let parentConfig = try loadContainedMatFormerConfig(from: sourceDir)
        let request = try checked.resolveRequest(against: parentConfig)
        return try MatryoshkaSliceExporter.export(
            from: sourceDir,
            to: outputDir,
            request: request,
            policy: policy
        )
    }

    private static func loadContainedMatFormerConfig(from sourceDir: URL) throws(BasaltError) -> MatFormerConfiguration {
        guard !sourceDir.path.isEmpty, !sourceDir.path.contains("\0") else {
            throw .invalidRequestStructure(details: "Source checkpoint directory path is invalid.")
        }
        let dirFD = try PosixIO.openDirectory(path: sourceDir.path, allowSymlinks: true)
        dirFD.close()
        guard let canonical = HubPathContainment.canonicalPath(sourceDir.path) else {
            throw .modelNotFound(identifier: sourceDir.path)
        }
        let sourceRoot = URL(fileURLWithPath: canonical)
        let configURL = sourceRoot.appending(component: "config.json")
        let data = try HubPathContainment.readContainedFile(
            configURL,
            under: sourceRoot,
            maxBytes: maxMatryoshkaSliceConfigBytes
        )
        let decoder = JSONDecoder()
        decoder.allowsJSON5 = true
        do {
            return try decoder.decode(MatFormerConfiguration.self, from: data).validated()
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription)
        }
    }
}
