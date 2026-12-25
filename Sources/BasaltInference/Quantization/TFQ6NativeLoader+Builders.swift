import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension TFQ6NativeLoader {
    @discardableResult
    package static func applyShards(_ shardURLs: [URL], to model: Module, directory: URL) throws -> Set<String> {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let qMeta = ModelCache.config(at: directory)?["quantization"] as? [String: Any]
        let tensorNameMap = qMeta?["tensor_name_map"] as? [String: String] ?? [:]
        let moeManifest = qMeta?["moe_manifest"] as? [String: [String: [String: Any]]] ?? [:]
        var linearMap = [String: TFQ6Linear]()
        var moeBuckets = [String: [Int: (TFQ6ParsedShard, Int)]]()
        for url in shardURLs {
            let parsed = try TFQ6ParsedShard.parse(data: Data(contentsOf: url, options: .mappedIfSafe), verifyChecksums: true)
            let shardName = url.lastPathComponent
            if shardName.hasPrefix("moe_L") || moeManifest[shardName] != nil {
                try collectMoEShardEntries(
                    parsed: parsed, shardName: shardName, named: named,
                    shardManifest: moeManifest[shardName] ?? [:],
                    linearMap: &linearMap, moeBuckets: &moeBuckets
                )
            } else {
                try collectDenseShardEntries(
                    parsed: parsed, shardName: shardName, named: named,
                    tensorNameMap: tensorNameMap, linearMap: &linearMap
                )
            }
        }
        var updates = [(String, Module)]()
        var covered = Set<String>()
        for (path, mod) in linearMap {
            updates.append((path, mod)); covered.insert(path)
        }
        for path in moeBuckets.keys.sorted() {
            guard let existing = named[path] as? SwitchLinear else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 MoE target is missing or not a SwitchLinear")
            }
            guard let experts = moeBuckets[path] else { continue }
            let sw = try buildSwitchLinear(from: experts, target: existing, path: path)
            updates.append((path, sw)); covered.insert(path)
        }
        if !updates.isEmpty {
            model.update(modules: ModuleChildren.unflattened(updates))
            model.invalidateCompiledTraces()
        }
        return covered
    }

    private static func collectDenseShardEntries(
        parsed: TFQ6ParsedShard, shardName: String, named: [String: Module],
        tensorNameMap: [String: String], linearMap: inout [String: TFQ6Linear]
    ) throws {
        for metaIdx in 0 ..< parsed.metas.count {
            let meta = parsed.metas[metaIdx]
            let rawName = tensorNameMap[meta.name] ?? meta.name
            guard let resolved = resolveModulePath(rawName, in: named) else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "unresolved TFQ6 tensor \(rawName)")
            }
            guard let existing = named[resolved] as? Linear else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "TFQ6 target \(resolved) is not a Linear module")
            }
            guard linearMap[resolved] == nil else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate TFQ6 target \(resolved)")
            }
            try validateLinearGeometry(meta: meta, target: existing, path: resolved)
            linearMap[resolved] = try buildLinear(from: parsed, metaIndex: metaIdx, bias: existing.bias)
        }
    }

    private static func collectMoEShardEntries(
        parsed: TFQ6ParsedShard, shardName: String, named: [String: Module],
        shardManifest: [String: [String: Any]],
        linearMap: inout [String: TFQ6Linear],
        moeBuckets: inout [String: [Int: (TFQ6ParsedShard, Int)]]
    ) throws {
        guard let layerNum = parseMoELayerIndex(shardName) else {
            throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "invalid TFQ6 MoE shard filename")
        }
        let prefix = moeSwitchPrefix(in: named, layerNum: layerNum)
        for (metaIdx, meta) in parsed.metas.enumerated() {
            if let (rawProj, expertIdx) = UniversalSourceReader.parseRawMoETensor(meta.name) {
                let targetPath = resolveMoETargetPath(rawProj: rawProj, prefix: prefix, named: named, shardManifest: shardManifest)
                guard moeBuckets[targetPath]?[expertIdx] == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate MoE expert \(expertIdx) for \(targetPath)")
                }
                moeBuckets[targetPath, default: [:]][expertIdx] = (parsed, metaIdx)
            } else if meta.name.hasPrefix("shared.") {
                let proj = String(meta.name.dropFirst("shared.".count))
                guard let resolved = resolveModulePath("model.layers.\(layerNum).mlp.shared_expert.\(proj)", in: named)
                    ?? resolveModulePath("model.layers.\(layerNum).mlp.shared_experts.\(proj)", in: named),
                      let existing = named[resolved] as? Linear else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "unresolved shared MoE tensor \(meta.name)")
                }
                guard linearMap[resolved] == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "duplicate shared MoE target \(resolved)")
                }
                try validateLinearGeometry(meta: meta, target: existing, path: resolved)
                linearMap[resolved] = try buildLinear(from: parsed, metaIndex: metaIdx, bias: existing.bias)
            } else {
                throw BasaltError.modelConfigurationInvalid(path: shardName, reason: "unrecognized MoE tensor \(meta.name)")
            }
        }
    }

    package static func resolveModulePath(_ raw: String, in named: [String: Module]) -> String? {
        if named[raw] != nil { return raw }
        let alt = raw.hasPrefix("language_model.")
            ? String(raw.dropFirst("language_model.".count))
            : "language_model.\(raw)"
        return named[alt] != nil ? alt : nil
    }

    package static func parseMoELayerIndex(_ filename: String) -> Int? {
        guard filename.hasPrefix("moe_L"), filename.hasSuffix(".tffp6") else { return nil }
        return Int(filename.dropFirst("moe_L".count).dropLast(".tffp6".count))
    }

    private static func moeSwitchPrefix(in named: [String: Module], layerNum: Int) -> String {
        let candidates = [
            "language_model.model.layers.\(layerNum).mlp.switch_mlp",
            "language_model.model.layers.\(layerNum).mlp.experts",
            "model.layers.\(layerNum).mlp.switch_mlp",
            "model.layers.\(layerNum).mlp.experts",
        ]
        for candidate in candidates where named["\(candidate).gate_proj"] != nil || named["\(candidate).up_proj"] != nil {
            return candidate
        }
        return "model.layers.\(layerNum).mlp.experts"
    }

    private static func resolveMoETargetPath(
        rawProj: String, prefix: String, named: [String: Module], shardManifest: [String: [String: Any]]
    ) -> String {
        if let base = shardManifest[rawProj]?["base"] as? String,
           let resolved = resolveModulePath(base, in: named) {
            return resolved
        }
        let mapped = switch rawProj {
        case "gate": "gate_proj"
        case "up": "up_proj"
        case "down": "down_proj"
        default: rawProj
        }
        return "\(prefix).\(mapped)"
    }
}
