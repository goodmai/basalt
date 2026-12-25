import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension DFlash2PackLoader {
    static func inferredHiddenSize(for target: any LanguageModel) -> Int? {
        let baseTarget = (target as? DFlashAuxTargetModel)?.inner ?? target
        if let q4Exp = baseTarget as? Qwen4ExpModel { return q4Exp.configuration.base.hiddenSize }
        if let q4 = baseTarget as? Qwen4Model { return q4.configuration.hiddenSize }
        if let ink = baseTarget as? Inkling2Model { return ink.config.hiddenSize }
        if let nemotron = baseTarget as? NemotronLightningModel { return nemotron.configuration.hiddenSize }
        for (name, module) in baseTarget.namedModules()
        where name.hasSuffix("embed_tokens") || name.hasSuffix(".embeddings") || name == "embeddings" {
            if let dim = embeddingHiddenSize(from: module) { return dim }
        }
        return nil
    }

    static func preflightPackMetadata(
        index: DF2PIndex,
        targetHiddenSize: Int,
        url: URL
    ) throws(BasaltError) {
        try DF2PPackValidator.preflightMetadata(index: index, targetHiddenSize: targetHiddenSize, url: url)
    }

    static func validatePackTensorsAndFC(
        index: DF2PIndex,
        config: DFlash2Config,
        targetHiddenSize: Int,
        dataCount: Int,
        url: URL
    ) throws(BasaltError) {
        try DF2PPackValidator.validate(
            index: index, config: config, targetHiddenSize: targetHiddenSize, dataCount: dataCount, url: url
        )
    }

    private static func embeddingHiddenSize(from module: Module) -> Int? {
        if let qEmb = module as? QuantizedEmbedding {
            let dim = (qEmb.weight.dim(-1) * 32) / max(1, qEmb.bits)
            return dim > 0 ? dim : nil
        }
        if let ggufEmb = module as? GGUFEmbedding {
            return ggufEmb.dimensions > 0 ? ggufEmb.dimensions : nil
        }
        if let emb = module as? Embedding {
            let dim = emb.weight.dim(-1)
            return dim > 0 ? dim : nil
        }
        return nil
    }
}

private enum DF2PPackValidator {
    static func preflightMetadata(
        index: DF2PIndex,
        targetHiddenSize: Int,
        url: URL
    ) throws(BasaltError) {
        guard targetHiddenSize > 0 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid target hidden_size=\(targetHiddenSize)")
        }
        let m = index.metadata
        let hidden = try positiveMetadataInt(m, key: "hidden", fallback: max(64, targetHiddenSize), url: url)
        let heads = try positiveMetadataInt(m, key: "heads", fallback: max(1, hidden / 128), url: url)
        let clampedHidden = max(heads, hidden)
        guard !clampedHidden.multipliedReportingOverflow(by: 2).overflow else {
            throw .modelConfigurationInvalid(path: url.path, reason: "DF2P hidden size \(clampedHidden) overflows DFlash2Config")
        }
        if m["inter"] == nil {
            guard !hidden.multipliedReportingOverflow(by: 3).overflow else {
                throw .modelConfigurationInvalid(path: url.path, reason: "DF2P hidden size \(hidden) overflows default intermediate size")
            }
        } else {
            _ = try positiveMetadataInt(m, key: "inter", fallback: 1, url: url)
        }
        _ = try positiveMetadataInt(m, key: "layers", fallback: 5, url: url)
        _ = try positiveMetadataInt(m, key: "kv_heads", fallback: heads, url: url)
        _ = try positiveMetadataInt(m, key: "block", fallback: 8, url: url)
        let window = try positiveMetadataInt(m, key: "window", fallback: 2048, url: url)
        guard !window.addingReportingOverflow(16).overflow else {
            throw .modelConfigurationInvalid(path: url.path, reason: "DF2P window \(window) overflows ring buffer size")
        }
    }

    static func validate(
        index: DF2PIndex,
        config: DFlash2Config,
        targetHiddenSize: Int,
        dataCount: Int,
        url: URL
    ) throws(BasaltError) {
        guard targetHiddenSize > 0 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid target hidden_size=\(targetHiddenSize)")
        }
        let (expectedCols, overflow) = targetHiddenSize.multipliedReportingOverflow(by: config.auxFeatureCount)
        guard !overflow, expectedCols > 0 else {
            throw .modelConfigurationInvalid(
                path: url.path,
                reason: "Overflow computing expected fc columns for target hidden_size=\(targetHiddenSize) and \(config.auxFeatureCount) taps"
            )
        }
        var fcEntries: [DF2PTensorEntry] = []
        var emittedKeys = Set<String>()
        for entry in index.tensors {
            try validateEntry(entry, dataBaseOffset: index.dataBaseOffset, dataCount: dataCount, url: url)
            for key in emittedOutputKeys(for: entry) {
                guard emittedKeys.insert(key).inserted else {
                    throw .weightsCorrupted(
                        path: url.path,
                        reason: "DF2P pack \(url.lastPathComponent) contains colliding output tensor key '\(key)'"
                    )
                }
            }
            if entry.name == "fc.weight" || entry.name == "fc" { fcEntries.append(entry) }
        }
        try validateFC(fcEntries, config: config, targetHiddenSize: targetHiddenSize, expectedCols: expectedCols, url: url)
        try DF2PGeometryValidator.validateLayersAndFFN(tensors: index.tensors, config: config, url: url)
    }

    private static func positiveMetadataInt(
        _ metadata: [String: String],
        key: String,
        fallback: Int,
        url: URL
    ) throws(BasaltError) -> Int {
        guard let raw = metadata[key], !raw.isEmpty else { return fallback }
        guard let value = Int(raw), value > 0 else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid DF2P metadata \(key)='\(raw)'")
        }
        return value
    }

    private static func emittedOutputKeys(for entry: DF2PTensorEntry) -> [String] {
        let isCodebook = entry.name == "candidate_selector.predecessor_codebook"
            || entry.name == "candidate_selector.successor_codebook"
        if entry.dtype == "q4_0", !isCodebook {
            let prefix = entry.name.hasSuffix(".weight") ? String(entry.name.dropLast(".weight".count)) : entry.name
            return ["\(prefix).weight", "\(prefix).scales", "\(prefix).biases"]
        }
        return [entry.name]
    }

    private static func validateFC(
        _ fcEntries: [DF2PTensorEntry],
        config: DFlash2Config,
        targetHiddenSize: Int,
        expectedCols: Int,
        url: URL
    ) throws(BasaltError) {
        guard fcEntries.count == 1 else {
            let reason = fcEntries.isEmpty
                ? "DF2P pack \(url.lastPathComponent) is missing required fc.weight tensor"
                : "DF2P pack \(url.lastPathComponent) contains duplicate fc tensor entries"
            throw .weightsCorrupted(path: url.path, reason: reason)
        }
        let fcEntry = fcEntries[0]
        if fcEntry.name == "fc", fcEntry.dtype != "q4_0" {
            throw .weightsCorrupted(path: url.path, reason: "DF2P alias 'fc' is only valid for q4_0 tensors")
        }
        guard fcEntry.rows == config.hiddenSize && fcEntry.cols == expectedCols else {
            throw .modelConfigurationInvalid(
                path: url.path,
                reason: "DF2P pack \(url.lastPathComponent) expects fc shape [\(fcEntry.rows), \(fcEntry.cols)], incompatible with target hidden_size=\(targetHiddenSize) and \(config.auxFeatureCount) taps (expected [\(config.hiddenSize), \(expectedCols)])"
            )
        }
    }

    private static func validateEntry(
        _ entry: DF2PTensorEntry,
        dataBaseOffset: Int,
        dataCount: Int,
        url: URL
    ) throws(BasaltError) {
        guard entry.rows > 0, entry.cols > 0, entry.offset >= 0, entry.bytes > 0 else {
            throw .weightsCorrupted(path: url.path, reason: "Invalid DF2P tensor metadata for \(entry.name)")
        }
        let (start, startOverflow) = dataBaseOffset.addingReportingOverflow(entry.offset)
        let (end, endOverflow) = start.addingReportingOverflow(entry.bytes)
        guard !startOverflow, !endOverflow, start >= dataBaseOffset, end <= dataCount else {
            throw .weightsCorrupted(path: url.path, reason: "Out-of-bounds tensor \(entry.name)")
        }
        let expectedBytes = try expectedTensorBytes(entry: entry, url: url)
        guard entry.bytes == expectedBytes else {
            throw .weightsCorrupted(
                path: url.path,
                reason: "DF2P tensor \(entry.name) byte length \(entry.bytes) does not match \(entry.dtype) shape [\(entry.rows), \(entry.cols)] (expected \(expectedBytes))"
            )
        }
    }

    private static func expectedTensorBytes(entry: DF2PTensorEntry, url: URL) throws(BasaltError) -> Int {
        switch entry.dtype {
        case "f32":
            return try checkedProduct(try checkedProduct(entry.rows, entry.cols, name: entry.name, url: url), 4, name: entry.name, url: url)
        case "bf16":
            return try checkedProduct(try checkedProduct(entry.rows, entry.cols, name: entry.name, url: url), 2, name: entry.name, url: url)
        case "q4_0":
            return try expectedQuantizedBytes(entry: entry, blockBytes: 18, url: url)
        case "q8_0":
            return try expectedQuantizedBytes(entry: entry, blockBytes: 34, url: url)
        default:
            throw .weightsCorrupted(path: entry.name, reason: "Unsupported DF2P tensor dtype \(entry.dtype)")
        }
    }

    private static func expectedQuantizedBytes(
        entry: DF2PTensorEntry,
        blockBytes: Int,
        url: URL
    ) throws(BasaltError) -> Int {
        guard entry.cols % 32 == 0 else {
            throw .weightsCorrupted(
                path: url.path,
                reason: "DF2P \(entry.dtype) tensor \(entry.name) width \(entry.cols) is not a multiple of 32"
            )
        }
        let blocks = try checkedProduct(entry.rows, entry.cols / 32, name: entry.name, url: url)
        return try checkedProduct(blocks, blockBytes, name: entry.name, url: url)
    }

    private static func checkedProduct(
        _ lhs: Int,
        _ rhs: Int,
        name: String,
        url: URL
    ) throws(BasaltError) -> Int {
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .weightsCorrupted(path: url.path, reason: "Overflow computing byte length for tensor \(name)")
        }
        return product
    }
}

private enum DF2PGeometryValidator {
    static func validateLayersAndFFN(
        tensors: [DF2PTensorEntry],
        config: DFlash2Config,
        url: URL
    ) throws(BasaltError) {
        var layerIndices = Set<Int>()
        var gateIndices = Set<Int>()
        for entry in tensors {
            let parts = entry.name.split(separator: ".", omittingEmptySubsequences: false)
            if parts.count >= 2, parts[0] == "layers", let idx = Int(parts[1]), String(idx) == parts[1] {
                layerIndices.insert(idx)
            }
            if let gateIdx = canonicalGateLayerIndex(parts: parts, dtype: entry.dtype) {
                guard gateIndices.insert(gateIdx).inserted else {
                    throw .modelConfigurationInvalid(
                        path: url.path,
                        reason: "DF2P pack \(url.lastPathComponent) contains duplicate gate_proj for layer \(gateIdx)"
                    )
                }
                guard entry.rows == config.intermediateSize && entry.cols == config.hiddenSize else {
                    throw .modelConfigurationInvalid(
                        path: url.path,
                        reason: "DF2P pack \(url.lastPathComponent) gate_proj shape [\(entry.rows), \(entry.cols)] does not match [\(config.intermediateSize), \(config.hiddenSize)]"
                    )
                }
            } else if entry.name.hasSuffix(".mlp.gate_proj.weight") || entry.name.hasSuffix(".mlp.gate_proj") {
                throw .modelConfigurationInvalid(
                    path: url.path,
                    reason: "DF2P pack \(url.lastPathComponent) contains non-canonical gate_proj key '\(entry.name)'"
                )
            }
        }
        guard config.numHiddenLayers > 0,
              layerIndices.count == config.numHiddenLayers,
              (0 ..< config.numHiddenLayers).allSatisfy({ layerIndices.contains($0) }) else {
            throw .modelConfigurationInvalid(
                path: url.path,
                reason: "DF2P pack \(url.lastPathComponent) declares \(config.numHiddenLayers) layers but indexed layer set has \(layerIndices.count)"
            )
        }
        guard gateIndices == layerIndices else {
            throw .modelConfigurationInvalid(
                path: url.path,
                reason: "DF2P pack \(url.lastPathComponent) gate_proj layer indices \(gateIndices.sorted()) do not match \(layerIndices.sorted())"
            )
        }
    }

    private static func canonicalGateLayerIndex(parts: [Substring], dtype: String) -> Int? {
        guard parts.count == 5 || (parts.count == 4 && dtype == "q4_0"),
              parts[0] == "layers",
              parts[2] == "mlp",
              parts[3] == "gate_proj",
              parts.count == 4 || parts[4] == "weight",
              let idx = Int(parts[1]),
              idx >= 0,
              String(idx) == parts[1] else {
            return nil
        }
        return idx
    }
}
