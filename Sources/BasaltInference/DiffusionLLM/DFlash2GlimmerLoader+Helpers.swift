import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct DFlash2TargetGeometry: Equatable, Sendable {
    public let hiddenSize: Int, numLayers: Int, vocabSize: Int?
    public init(hiddenSize: Int, numLayers: Int, vocabSize: Int? = nil) { (self.hiddenSize, self.numLayers, self.vocabSize) = (hiddenSize, numLayers, vocabSize) }

    public static func from(target: any LanguageModel) -> DFlash2TargetGeometry? {
        let base = (target as? DFlashAuxTargetModel)?.inner ?? target
        if let glimmer = base as? MuseGlimmerTextModel {
            return DFlash2TargetGeometry(hiddenSize: glimmer.configuration.hiddenSize, numLayers: glimmer.configuration.hiddenLayers, vocabSize: glimmer.vocabularySize)
        }
        guard let hidden = DFlash2PackLoader.inferredHiddenSize(for: base), hidden > 0 else { return nil }
        let layers = (base as? any KVCacheDimensionProvider).flatMap { $0.kvHeads.isEmpty ? nil : $0.kvHeads.count } ?? inferredLayerCount(in: base)
        guard layers > 0 else { return nil }
        return DFlash2TargetGeometry(hiddenSize: hidden, numLayers: layers, vocabSize: inferredVocabSize(in: base))
    }

    private static func inferredLayerCount(in model: Module) -> Int {
        var maxIndex = -1
        for (path, _) in model.namedModules() {
            let parts = path.split(separator: ".")
            for i in 0 ..< max(0, parts.count - 1) where parts[i] == "layers" {
                if let idx = Int(parts[i + 1]), idx > maxIndex { maxIndex = idx }
            }
        }
        return maxIndex + 1
    }

    private static func inferredVocabSize(in model: Module) -> Int? {
        for (name, module) in model.namedModules() where name.hasSuffix("embed_tokens") || name.hasSuffix(".embeddings") || name == "embeddings" {
            if let qEmb = module as? QuantizedEmbedding { return qEmb.weight.dim(0) }
            if let gEmb = module as? GGUFEmbedding { return gEmb.weight.dim(0) }
            if let emb = module as? Embedding { return emb.weight.dim(0) }
        }
        return nil
    }
}

public enum DFlash2TapNormalization {
    public static let maxTargetTaps = 64

    public static func normalizeGGUFTaps(_ rawLayerIds: [Int], targetLayerCount: Int?, path: String = "<gguf>") throws(BasaltError) -> [Int] {
        guard !rawLayerIds.isEmpty, rawLayerIds.count <= maxTargetTaps else {
            throw .modelConfigurationInvalid(path: path, reason: "dflash.target_layers count \(rawLayerIds.count) out of range")
        }
        var normalized: [Int] = []
        normalized.reserveCapacity(rawLayerIds.count)
        for raw in rawLayerIds {
            guard raw >= 1 else { throw .modelConfigurationInvalid(path: path, reason: "GGUF dflash.target_layers entry \(raw) must be >= 1") }
            normalized.append(raw - 1)
        }
        return try validateHFTaps(normalized, targetLayerCount: targetLayerCount, path: path)
    }

    public static func validateHFTaps(_ layerIds: [Int], targetLayerCount: Int?, path: String = "<config>") throws(BasaltError) -> [Int] {
        guard !layerIds.isEmpty, layerIds.count <= maxTargetTaps else {
            throw .modelConfigurationInvalid(path: path, reason: "target_layer_ids count \(layerIds.count) out of range")
        }
        if let targetLayerCount, targetLayerCount <= 0 { throw .modelConfigurationInvalid(path: path, reason: "target layer count must be positive") }
        var seen = Set<Int>()
        for id in layerIds {
            guard id >= 0 else { throw .modelConfigurationInvalid(path: path, reason: "negative target_layer_ids \(id)") }
            if let targetLayerCount, id >= targetLayerCount { throw .modelConfigurationInvalid(path: path, reason: "target_layer_ids \(id) >= \(targetLayerCount)") }
            guard seen.insert(id).inserted else { throw .modelConfigurationInvalid(path: path, reason: "duplicate target_layer_ids \(id)") }
        }
        return layerIds
    }
}

extension DFlash2GlimmerLoader {
    static func optJSONInt(_ sources: [([String: Any], String)], _ path: String) throws(BasaltError) -> Int? {
        for (dict, key) in sources { if let raw = dict[key], !(raw is NSNull) { return try exactNSInt(raw, key: key, path: path) } }
        return nil
    }
    static func reqJSONInt(_ sources: [([String: Any], String)], _ key: String, _ path: String) throws(BasaltError) -> Int {
        guard let v = try optJSONInt(sources, path) else { throw .modelConfigurationInvalid(path: path, reason: "Missing '\(key)'") }
        return v
    }
    static func reqJSONIntArray(_ sources: [([String: Any], String)], _ key: String, _ path: String) throws(BasaltError) -> [Int] {
        for (dict, k) in sources {
            guard let raw = dict[k], !(raw is NSNull) else { continue }
            guard let arr = raw as? [Any] else { throw .modelConfigurationInvalid(path: path, reason: "'\(key)' must be int array") }
            var out: [Int] = []
            for item in arr { out.append(try exactNSInt(item, key: key, path: path)) }
            return out
        }
        throw .modelConfigurationInvalid(path: path, reason: "Missing '\(key)'")
    }
    static func optJSONBool(_ sources: [([String: Any], String)], _ path: String) throws(BasaltError) -> Bool? {
        for (dict, key) in sources {
            guard let raw = dict[key], !(raw is NSNull) else { continue }
            guard let n = raw as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() else { throw .modelConfigurationInvalid(path: path, reason: "'\(key)' must be bool") }
            return n.boolValue
        }
        return nil
    }
    static func optJSONFloat(_ sources: [([String: Any], String)], _ path: String) throws(BasaltError) -> Float? {
        for (dict, key) in sources {
            guard let raw = dict[key], !(raw is NSNull) else { continue }
            guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.floatValue.isFinite, n.floatValue > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "'\(key)' must be finite positive number")
            }
            return n.floatValue
        }
        return nil
    }
    private static func exactNSInt(_ raw: Any, key: String, path: String) throws(BasaltError) -> Int {
        guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), !CFNumberIsFloatType(n) else {
            throw .modelConfigurationInvalid(path: path, reason: "'\(key)' must be exact integer")
        }
        var v: Int64 = 0
        guard CFNumberGetValue(n, .sInt64Type, &v), let exact = Int(exactly: v) else { throw .modelConfigurationInvalid(path: path, reason: "'\(key)' overflow") }
        return exact
    }
}

extension DFlash2GlimmerLoader {
    static func validateDimensions(
        hidden: Int, layers: Int, heads: Int, block: Int, mask: Int, path: String
    ) throws(BasaltError) {
        guard (1 ... maxAttentionHeads).contains(heads), hidden >= heads, hidden <= maxHiddenSize,
              (1 ... maxHiddenLayers).contains(layers), (1 ... maxBlockSize).contains(block),
              mask >= 0, Int32(exactly: mask) != nil else {
            throw .modelConfigurationInvalid(path: path, reason: "DFlash2 geometry out of bounds")
        }
    }

    static func reserveWindow(_ cfg: inout DFlash2Config, window: Int, path: String) throws(BasaltError) {
        let (needed, overflow) = window.addingReportingOverflow(max(16, cfg.blockSize))
        guard !overflow, needed <= DFlashRingKVCache.maxRingSize else {
            throw .modelConfigurationInvalid(path: path, reason: "window + reserve exceeds maxRingSize")
        }
        cfg.ringSize = max(cfg.ringSize, needed)
    }
}

extension DFlash2GlimmerLoader {
    static func usesNativeProjection(_ tensor: GGUFTensor, mapped: String) -> Bool {
        guard tensor.dims.count == 2, mapped.hasSuffix(".weight"),
              tensor.rowLength.isMultiple(of: tensor.type.block.elements) else { return false }
        switch tensor.type {
        case .q4K, .q6K, .iq4XS: return true
        default: return false
        }
    }

    static func installNativeProjections(
        _ entries: [(tensor: GGUFTensor, mapped: String)], in draft: DFlash2DraftModel
    ) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (tensor, mapped) in entries where usesNativeProjection(tensor, mapped: mapped) {
            let path = String(mapped.dropLast(".weight".count))
            let layer = GGUFLinear(type: tensor.type, outputs: tensor.dims[1], inputs: tensor.rowLength)
            updates.append((path, layer))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: draft)
    }
}
