import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

private struct TFQ6NativeApplyState {
    let named: [String: Module]
    let tensorNameMap: [String: String]
    let moeManifest: [String: [String: TFQ6MoEManifestEntry]]
    var linearMap = [String: TFQ6Linear]()
    var moeBuckets = [String: [Int: (TFQ6ParsedShard, Int)]]()
    var expectedMoECounts = [String: Int]()
    var consumedAliases = Set<String>()
    var consumedMoEEntries = Set<String>()
}

extension TFQ6NativeLoader {
    @discardableResult
    package static func applyShards(_ shardURLs: [URL], to model: Module, directory: URL) throws -> Set<String> {
        let qMeta = ModelCache.config(at: directory)?["quantization"] as? [String: Any]
        let decoded = try TFQ6QuantMetadata.decode(from: qMeta, path: directory.path)
        var state = TFQ6NativeApplyState(
            named: Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first }),
            tensorNameMap: decoded.tensorNameMap,
            moeManifest: decoded.moeManifest
        )
        for url in shardURLs {
            let parsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: url, options: .mappedIfSafe), verifyChecksums: true)
            let shardName = url.lastPathComponent
            if shardName.hasPrefix("moe_L") || state.moeManifest[shardName] != nil {
                try collectMoEShardEntries(parsed: parsed, shardName: shardName, state: &state)
            } else {
                try collectDenseShardEntries(parsed: parsed, shardName: shardName, state: &state)
            }
        }
        try verifyApplyManifestCoverage(state: state, path: directory.path)
        var updates = [(String, Module)]()
        var covered = Set<String>()
        for (path, mod) in state.linearMap {
            updates.append((path, mod)); covered.insert(path)
        }
        for path in state.moeBuckets.keys.sorted() {
            guard let existing = state.named[path] as? SwitchLinear else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE target is missing or not a SwitchLinear")
            }
            guard let experts = state.moeBuckets[path] else { continue }
            if let declared = state.expectedMoECounts[path], experts.count != declared {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE expert count \(experts.count) != manifest \(declared)")
            }
            let sw = try buildSwitchLinear(from: experts, target: existing, path: path)
            updates.append((path, sw)); covered.insert(path)
        }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
            model.invalidateCompiledTraces()
        }
        return covered
    }

    private static func verifyApplyManifestCoverage(state: TFQ6NativeApplyState, path: String) throws {
        var missing = [String]()
        for shardName in state.moeManifest.keys.sorted() {
            for proj in (state.moeManifest[shardName] ?? [:]).keys.sorted()
                where !state.consumedMoEEntries.contains("\(shardName):\(proj)") {
                missing.append("\(shardName):\(proj)")
            }
        }
        for alias in state.tensorNameMap.keys.sorted() where !state.consumedAliases.contains(alias) {
            missing.append("alias:\(alias)")
        }
        guard missing.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: path, reason: "TFQ6 missing declared manifest/alias entries: \(missing.prefix(8).joined(separator: ", "))"
            )
        }
    }

    private static func collectDenseShardEntries(
        parsed: TFQ6ParsedShard, shardName: String, state: inout TFQ6NativeApplyState
    ) throws {
        for metaIdx in 0 ..< parsed.metas.count {
            let meta = parsed.metas[metaIdx]
            let rawName: String
            if let mapped = state.tensorNameMap[meta.name] {
                guard state.consumedAliases.insert(meta.name).inserted else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate alias \(meta.name)")
                }
                rawName = mapped
            } else {
                rawName = meta.name
            }
            guard let resolved = resolveModulePath(rawName, in: state.named) else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "unresolved TFQ6 tensor \(rawName)")
            }
            guard let existing = state.named[resolved] as? Linear else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "TFQ6 target \(resolved) is not a Linear module")
            }
            guard state.linearMap[resolved] == nil else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate TFQ6 target \(resolved)")
            }
            try validateLinearGeometry(meta: meta, target: existing, path: resolved)
            state.linearMap[resolved] = try buildLinear(from: parsed, metaIndex: metaIdx, bias: existing.bias)
        }
    }

    private static func collectMoEShardEntries(
        parsed: TFQ6ParsedShard, shardName: String, state: inout TFQ6NativeApplyState
    ) throws {
        guard let layerNum = parseMoELayerIndex(shardName) else {
            throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "invalid TFQ6 MoE shard filename")
        }
        let prefix = moeSwitchPrefix(in: state.named, layerNum: layerNum)
        let shardManifest = state.moeManifest[shardName] ?? [:]
        for (metaIdx, meta) in parsed.metas.enumerated() {
            if let (rawProj, expertIdx) = UniversalSourceReader.parseRawMoETensor(meta.name) {
                let entry = shardManifest[rawProj]
                let targetPath = try resolveMoETargetPath(
                    rawProj: rawProj, prefix: prefix, named: state.named, entry: entry, shardName: shardName
                )
                guard state.moeBuckets[targetPath]?[expertIdx] == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate MoE expert \(expertIdx) for \(targetPath)")
                }
                state.moeBuckets[targetPath, default: [:]][expertIdx] = (parsed, metaIdx)
                if let entry {
                    if let prev = state.expectedMoECounts[targetPath], prev != entry.numExperts {
                        throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "conflicting num_experts for \(targetPath)")
                    }
                    state.expectedMoECounts[targetPath] = entry.numExperts
                    state.consumedMoEEntries.insert("\(shardName):\(rawProj)")
                }
            } else if meta.name.hasPrefix("shared.") {
                let proj = String(meta.name.dropFirst("shared.".count))
                guard let resolved = resolveModulePath("model.layers.\(layerNum).mlp.shared_expert.\(proj)", in: state.named)
                    ?? resolveModulePath("model.layers.\(layerNum).mlp.shared_experts.\(proj)", in: state.named),
                      let existing = state.named[resolved] as? Linear else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "unresolved shared MoE tensor \(meta.name)")
                }
                guard state.linearMap[resolved] == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate shared MoE target \(resolved)")
                }
                try validateLinearGeometry(meta: meta, target: existing, path: resolved)
                state.linearMap[resolved] = try buildLinear(from: parsed, metaIndex: metaIdx, bias: existing.bias)
            } else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "unrecognized MoE tensor \(meta.name)")
            }
        }
    }
}
