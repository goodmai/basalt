import BasaltCore
import Foundation
import MLX
import MLXLMCommon

enum GlimmerDraftSource: Equatable, Sendable {
    case gguf(URL, root: URL?)
    case mlx(URL, root: URL)

    static func resolve(_ spec: EngineConfiguration, in directory: URL, cacheRoot: URL) throws(BasaltError) -> Self? {
        let pack = spec.dflashPackPath?.trimmingCharacters(in: .whitespacesAndNewlines)
        let model = spec.mtpModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let pack, let model, pack != model {
            throw .modelConfigurationInvalid(path: directory.path, reason: "Conflicting --dflash-pack and --mtp-model")
        }
        if let explicit = pack ?? model {
            return try DFlash2GlimmerLoader.resolveExplicitSource(explicit, cacheRoot: cacheRoot)
        }
        if let gguf = DFlash2GlimmerLoader.discoverGGUFSidecar(in: directory) {
            return .gguf(gguf, root: directory)
        }
        for sub in ["dflash_draft", "speculator"] {
            let url = directory.appending(component: sub)
            if PosixIO.lstat(path: url.appending(component: "config.json").path) != nil { return .mlx(url, root: directory) }
        }
        return nil
    }

    func load(target: any LanguageModel, useSmallM: Bool) throws(BasaltError) -> (drafter: any MTPDrafterModel, source: URL) {
        switch self {
        case .gguf(let url, let root):
            try DFlash2GlimmerLoader.loadFromGGUF(url: url, rootDir: root, target: target, useSmallM: useSmallM)
        case .mlx(let directory, let root):
            try DFlash2GlimmerLoader.loadFromMLXDirectory(directory, rootDir: root, target: target, useSmallM: useSmallM)
        }
    }
}

struct GlimmerDraftAdmission: Equatable, Sendable {
    let source: GlimmerDraftSource
    let weights: ByteCount
    let cache: ByteCount

    var reserved: ByteCount { CoResidentExpertBudget.saturatingAdd(weights, cache) }

    init(_ source: GlimmerDraftSource) throws(BasaltError) {
        self.source = source
        let config: DFlash2Config
        switch source {
        case .gguf(let url, let root):
            (config, weights) = try Self.ggufEstimate(url, root: root)
        case .mlx(let directory, let root):
            let url = directory.appending(component: "config.json")
            let data = try HubPathContainment.readContainedFile(url, under: root, maxBytes: DFlash2GlimmerLoader.maxConfigBytes)
            config = try DFlash2GlimmerLoader.parseMLXConfig(data: data, targetGeometry: nil, path: url.path)
            weights = try Self.mlxWeights(directory, root: root)
        }
        let dim = config.headDimOverride ?? (config.hiddenSize / config.numAttentionHeads)
        let full = config.layerTypes?.count(where: { $0 == "full_attention" }) ?? 0
        let rows = config.numHiddenLayers * config.ringSize + full * ModelFitAnalyzer.residentContextFloor
        let kv = rows * config.numKeyValueHeads * dim * 2 * MemoryLayout<Float>.stride
        let log = config.ringSize * config.hiddenSize * MemoryLayout<Float16>.stride
        cache = ByteCount(Int64(kv + log))
    }

    private static func mlxWeights(_ directory: URL, root: URL) throws(BasaltError) -> ByteCount {
        let shards = try DFlash2GlimmerLoader.resolvedMLXShards(in: directory, rootDir: root)
        var total: Int64 = 0
        for shard in shards {
            let size = try DFlash2GlimmerLoader.verifiedRegularFileWithSize(shard, rootDir: root, minBytes: 8).size
            guard size <= DFlash2GlimmerLoader.maxDraftFileBytes - total else {
                throw .weightsCorrupted(path: directory.path, reason: "Draft exceeds safetensors budget")
            }
            total += size
        }
        return ByteCount(total)
    }

    private static func ggufEstimate(_ url: URL, root: URL?) throws(BasaltError) -> (DFlash2Config, ByteCount) {
        let file = try DFlash2GlimmerLoader.verifiedRegularFileWithSize(url, rootDir: root, minBytes: 24)
        let gguf = try GGUFFile(url: file.url)
        let config = try DFlash2GlimmerLoader.parseGGUFConfig(
            metadata: gguf.metadata, tensors: gguf.tensors, targetGeometry: nil, path: url.path)
        let entries = try DFlash2GlimmerLoader.validateGGUFTensors(gguf.tensors, config: config, path: url.path)
        let rawQ4 = DFlash2GlimmerLoader.usesRawQ4Codebooks(entries, config: config)
        var total: Int64 = 0
        for (tensor, mapped) in entries {
            if (rawQ4 && mapped.hasSuffix("_codebook")) || DFlash2GlimmerLoader.usesNativeProjection(tensor, mapped: mapped) {
                total += Int64(tensor.byteCount)
            } else if tensor.dims.count == 2, mapped.hasSuffix(".weight"), tensor.rowLength.isMultiple(of: 32),
                      tensor.type == .q4_0 || tensor.type == .q8_0 {
                total += Int64(tensor.count / 32) * (tensor.type == .q4_0 ? 20 : 36)
            } else {
                total += Int64(tensor.count) * (mapped.hasSuffix(".base_kernel") && tensor.type == .f32 ? 4 : 2)
            }
        }
        return (config, ByteCount(total))
    }
}

extension MLXInferenceEngine {
    func glimmerAssistantPlan(source: URL, root: URL, workingSet: ByteCount?) -> MTPAssistantPlan {
        let skipped = MTPAssistantPlan(assistants: [], reserveBytes: .zero, skipDrafterLoad: true)
        do {
            guard let draft = try GlimmerDraftSource.resolve(configuration, in: source, cacheRoot: root) else { return skipped }
            let estimate = try GlimmerDraftAdmission(draft)
            let budget = workingSet ?? PromptCacheBudget.gpuWorkingSet()
            let active = workingSet == nil ? ByteCount(Int64(clamping: Memory.activeMemory)) : .zero
            let coResident = active >= CoResidentExpertBudget.minCoResidentBytes ? active : .zero
            let reserved = CoResidentExpertBudget.saturatingAdd(estimate.reserved, coResident)
            let kv = ModelFitAnalyzer.estimatedKVBytes(
                directory: source, kvPrecision: configuration.kvPrecision, kvZones: configuration.kvZones)
            guard budget > reserved, ModelFitAnalyzer.classifyDirectory(
                source, workingSetBudget: budget - reserved, kvBytes: kv
            ).fitLevel.fitsResident else {
                logger.warn("Muse Glimmer DFlash-2 needs \(formatRAMBytes(estimate.reserved.rawValue)) beyond target and KV. Insufficient working set, decoding plainly")
                return skipped
            }
            return MTPAssistantPlan(assistants: [], reserveBytes: estimate.reserved, skipDrafterLoad: false, glimmer: estimate)
        } catch {
            logger.warn("Muse Glimmer DFlash-2 admission failed: \(error.localizedDescription)")
            return skipped
        }
    }
}
