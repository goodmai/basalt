import BasaltCore
import Foundation
import MLX

package struct UzuCheckpointSummary: Sendable, Equatable {
    package let isUzuFormat: Bool
    package let isD4S4Only: Bool
    package let formatLabel: String
    package let estimatedBPW: Double
    package let config: UzuLanguageModelConfig?
    package let specs: [String: UzuWeightMatrixSpec]
    package let tensorKeys: Set<String>
}

package enum UzuCheckpointReader {
    private struct ExportAccumulator {
        var writer: ShardWriter
        var summary = WeightConverter.Summary()
        var consumed: Set<String> = []
        var missing: Set<String> = []
    }

    package static func inspect(at directory: URL) throws(BasaltError) -> UzuCheckpointSummary? {
        let shards = UniversalSourceReader.shardNames(in: directory)
        let (metadata, tensorKeys) = try readAllSafetensorsMetadata(in: directory, shards: shards)
        let specs = try UzuCheckpointConfigDetector.parseMetadataSpecs(metadata)
        let cfgURL = UzuCheckpointConfigDetector.configFileURL(in: directory)
        let rawConfig = cfgURL.flatMap { UzuCheckpointConfigDetector.readContainedJSONData(at: $0, inside: directory) }
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let isUzuCfg = rawConfig.map(UzuCheckpointConfigDetector.isUzuConfig) ?? false
        let isD4S4Quant = isD4S4QuantConfig(rawConfig)
        guard isUzuCfg || !specs.isEmpty || isD4S4Quant else {
            return nil
        }
        let parsedCfg = isUzuCfg ? try UzuCheckpointConfigDetector.parseLanguageModelConfig(at: directory) : nil
        let d4s4Only = !specs.isEmpty && specs.values.allSatisfy(\.isD4S4) || (specs.isEmpty && isD4S4Quant)
        let formatLabel = d4s4Only ? "d4s4" : formatSummaryLabel(specs: specs)
        let bpw = estimateAverageBPW(specs: specs, fallback: d4s4Only ? 2.125 : 4.0)
        return UzuCheckpointSummary(
            isUzuFormat: true,
            isD4S4Only: d4s4Only,
            formatLabel: formatLabel,
            estimatedBPW: bpw,
            config: parsedCfg,
            specs: specs,
            tensorKeys: tensorKeys)
    }

    package static func detect(at directory: URL, bytes: Int64) throws(BasaltError) -> DetectedSourceCheckpoint? {
        guard let summary = try inspect(at: directory) else { return nil }
        return DetectedSourceCheckpoint(
            format: summary.formatLabel,
            effectiveBPW: summary.estimatedBPW,
            totalBytes: bytes,
            requiresCanonicalDecode: true)
    }

    private static func isD4S4QuantConfig(_ json: [String: Any]?) -> Bool {
        guard let json else { return false }
        let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any])
        let method = (quant?["quant_method"] as? String)?.lowercased()
        return method == "d4s4" || method == "lattice:d4"
    }

    private static func formatSummaryLabel(specs: [String: UzuWeightMatrixSpec]) -> String {
        if specs.values.contains(where: { if case .qtipGaussianExperts = $0 { true } else { false } }) {
            return "uzu:qtip-gaussian-experts"
        }
        if specs.values.contains(where: { if case .qtipGaussian = $0 { true } else { false } }) {
            return "uzu:qtip-gaussian"
        }
        if specs.values.contains(where: { if case .hybrid(_, _, .kronecker) = $0 { true } else { false } }) {
            return "uzu:qtip-gaussian"
        }
        if specs.values.contains(where: { if case .hybrid = $0 { true } else { false } }) {
            return "uzu:hybrid"
        }
        return "uzu"
    }

    private static func estimateAverageBPW(specs: [String: UzuWeightMatrixSpec], fallback: Double) -> Double {
        guard !specs.isEmpty else { return fallback }
        let sum = specs.values.reduce(0.0) { $0 + $1.estimatedBPW }
        return sum / Double(specs.count)
    }

    package static func readAllSafetensorsMetadata(
        in directory: URL,
        shards: [String]
    ) throws(BasaltError) -> (metadata: [String: String], tensorKeys: Set<String>) {
        var metadata: [String: String] = [:]
        var tensorKeys: Set<String> = []
        let fm = FileManager.default
        for name in shards {
            guard let url = UzuCheckpointConfigDetector.containedFileURL(directory.appending(component: name), inside: directory) else {
                throw .modelConfigurationInvalid(path: directory.appending(component: name).path, reason: "shard symlink escapes checkpoint root")
            }
            let size = (try? fm.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
            switch ModelInspector.readSafetensors(at: url, fileSize: size) {
            case .success(let header):
                for (k, v) in header.metadata { metadata[k] = v }
                for k in header.tensors.keys { tensorKeys.insert(k) }
            case .failure(let problem):
                throw .modelConfigurationInvalid(path: url.path, reason: problem.message)
            }
        }
        return (metadata, tensorKeys)
    }
}

extension UzuCheckpointReader {
    package static func exportCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        environment: BasaltEnvironment = .live,
        onStep: (@Sendable (String) -> Void)? = nil
    ) async throws -> WeightConverter.Summary {
        guard let inspection = try inspect(at: source) else {
            throw BasaltError.modelConfigurationInvalid(path: source.path, reason: "not an Uzu or Lalamo checkpoint")
        }
        try prepareOutputConfigAndSidecars(from: source, to: output, inspection: inspection, dtype: dtype)
        let shards = UniversalSourceReader.shardNames(in: source)
        guard !shards.isEmpty else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        var allArrays: [String: MLXArray] = [:]
        for shard in shards {
            let loaded = try loadArrays(url: source.appending(component: shard))
            for (k, v) in loaded { allArrays[k] = v }
        }
        var acc = ExportAccumulator(writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]))
        acc.summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        try decodeAllSpecMatrices(inspection: inspection, arrays: allArrays, dtype: dtype, acc: &acc)
        try passThroughRemainingTensors(inspection: inspection, arrays: allArrays, dtype: dtype, acc: &acc)
        try UzuUnreadTensorsAudit.verify(
            availableKeys: Set(allArrays.keys),
            consumedKeys: acc.consumed,
            expectedKeys: acc.missing,
            environment: environment,
            contextPath: source.path)
        acc.summary.shards = try acc.writer.finish()
        onStep?("canonical Uzu decode wrote \(acc.summary.outputTensors) tensor(s) in \(acc.summary.shards) shard(s)")
        return acc.summary
    }

    private static func prepareOutputConfigAndSidecars(
        from source: URL,
        to output: URL,
        inspection: UzuCheckpointSummary,
        dtype: DType
    ) throws {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        try copyUzuNonWeightSidecars(from: source, to: output)
        try synthesizeTokenizerConfigIfMissing(from: source, to: output)
        let dtypeName = dtype == .float16 ? "float16" : "bfloat16"
        var configObj: [String: Any]
        if let uzuCfg = inspection.config {
            configObj = UzuCheckpointConfigDetector.synthesizeHFConfig(from: uzuCfg, dtypeName: dtypeName)
        } else {
            configObj = try UniversalSourceReader.readConfigJSONObject(at: source, dtype: dtype)
            for key in UniversalSourceReader.customConfigKeys { configObj[key] = nil }
            configObj["torch_dtype"] = dtypeName
        }
        try JSONSerialization.data(withJSONObject: configObj, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
    }

    private static func copyUzuNonWeightSidecars(from source: URL, to output: URL) throws {
        let fm = FileManager.default
        for name in try fm.contentsOfDirectory(atPath: source.path) where !name.hasPrefix(".") {
            let lower = name.lowercased()
            guard lower != "config.json",
                  lower != "model_config.json",
                  !lower.hasSuffix(".safetensors"),
                  !lower.hasSuffix(".safetensors.index.json"),
                  !lower.hasSuffix(".gguf"),
                  !lower.hasSuffix(".bslt") else { continue }
            guard let file = UzuCheckpointConfigDetector.containedFileURL(source.appending(component: name), inside: source),
                  (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
            try fm.copyItem(at: file, to: output.appending(component: name))
        }
    }
}

extension UzuCheckpointReader {
    private static func decodeAllSpecMatrices(
        inspection: UzuCheckpointSummary,
        arrays: [String: MLXArray],
        dtype: DType,
        acc: inout ExportAccumulator
    ) throws {
        let expectedCols = inspection.config?.decoderConfig.transformerConfig.modelDim
        let family = UzuMiraiFamily.detect(from: inspection.config)
        for prefix in inspection.specs.keys.sorted() {
            if prefix.hasSuffix(".quantized"),
               inspection.specs.keys.contains(String(prefix.dropLast(".quantized".count))) {
                continue
            }
            guard let spec = inspection.specs[prefix] else { continue }
            let isEmbed = isEmbeddingPrefix(prefix)
            let decoded: MLXArray
            do {
                let request = UzuMatrixDecodeRequest(
                    spec: spec, prefix: prefix, expectedCols: expectedCols,
                    dtype: dtype, preserveInputOutputForEmbedding: isEmbed)
                decoded = try decodeSpecMatrix(request, arrays: arrays, consumed: &acc.consumed)
            } catch {
                if case .modelConfigurationInvalid(let path, _) = error, !arrays.keys.contains(path), path.contains(".") {
                    acc.missing.insert(path)
                }
                throw error
            }
            let outBase = canonicalOutputBase(for: prefix)
            var outDict = mapMiraiMatrix(base: outBase, decoded: decoded, config: inspection.config, family: family)
            let biasKey = prefix.hasSuffix(".weights")
                ? String(prefix.dropLast(".weights".count)) + ".biases"
                : (prefix.isEmpty ? "biases" : "\(prefix).biases")
            if let bias = arrays[biasKey] {
                acc.consumed.insert(biasKey)
                outDict["\(outBase).bias"] = bias.dtype.isFloatingPoint ? bias.asType(dtype) : bias
            }
            eval(Array(outDict.values))
            acc.summary.tensors += outDict.count
            acc.summary.outputTensors += outDict.count
            acc.summary.bytesAfter += outDict.values.reduce(0) { $0 + $1.nbytes }
            try acc.writer.add(outDict)
        }
    }

    private static func passThroughRemainingTensors(
        inspection: UzuCheckpointSummary,
        arrays: [String: MLXArray],
        dtype: DType,
        acc: inout ExportAccumulator
    ) throws {
        let layerCount = inspection.config?.decoderConfig.transformerConfig.layerConfigs.count
        let family = UzuMiraiFamily.detect(from: inspection.config)
        for key in arrays.keys.sorted() where !acc.consumed.contains(key) {
            guard isAllowedNonSpecTensor(key, layerCount: layerCount), let tensor = arrays[key] else {
                continue
            }
            acc.consumed.insert(key)
            let mapped: [String: MLXArray]
            if let mirai = mapMiraiPassThrough(key: key, tensor: tensor, family: family, dtype: dtype) {
                mapped = mirai
            } else {
                let casted = tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor
                mapped = [canonicalPassThroughKey(key): casted]
            }
            eval(Array(mapped.values))
            acc.summary.tensors += mapped.count
            acc.summary.outputTensors += mapped.count
            acc.summary.bytesAfter += mapped.values.reduce(0) { $0 + $1.nbytes }
            try acc.writer.add(mapped)
        }
    }

    private static func isAllowedNonSpecTensor(_ key: String, layerCount: Int?) -> Bool {
        if let layerCount, let layerIndex = extractTransformerLayerIndex(key), !(0 ..< layerCount).contains(layerIndex) {
            return false
        }
        let allowedSuffixes = [
            ".weight", ".bias", ".scales", ".biases", ".weights",
            ".sinks", ".gate_scales", ".alpha", ".beta", ".dt_bias", ".a_log", ".d_skip",
        ]
        let lower = key.lowercased()
        return allowedSuffixes.contains { lower.hasSuffix($0) }
    }

    private static func extractTransformerLayerIndex(_ key: String) -> Int? {
        let parts = key.split(separator: ".")
        guard let idx = parts.firstIndex(of: "layers"), idx + 1 < parts.count else { return nil }
        return Int(parts[idx + 1])
    }

    private static func isEmbeddingPrefix(_ prefix: String) -> Bool {
        let lower = prefix.lowercased()
        let isEmbed = lower.contains("embedding") || lower.contains("embed_tokens") || lower.contains("tok_embeddings")
        return isEmbed && !lower.contains("output_embedding") && !lower.contains("lm_head")
    }

    private static func canonicalOutputBase(for prefix: String) -> String {
        if prefix.isEmpty { return "model" }
        if prefix.hasSuffix(".weights") {
            return String(prefix.dropLast(".weights".count))
        }
        return prefix
    }

    private static func canonicalPassThroughKey(_ key: String) -> String {
        if key.hasSuffix(".weights") {
            return String(key.dropLast(".weights".count)) + ".weight"
        }
        if key.hasSuffix(".biases") {
            return String(key.dropLast(".biases".count)) + ".bias"
        }
        return key
    }
}
