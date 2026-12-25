import BasaltCore
import CoreFoundation
import Foundation

struct TFQ6MoEManifestEntry {
    let key: String
    let base: String
    let numExperts: Int
}

struct TFQ6QuantMetadata {
    let moeManifest: [String: [String: TFQ6MoEManifestEntry]]
    let tensorNameMap: [String: String]

    var isEmpty: Bool { moeManifest.isEmpty && tensorNameMap.isEmpty }

    static func decode(from qMeta: [String: Any]?, path: String) throws -> TFQ6QuantMetadata {
        let moe = try decodeMoEManifest(qMeta?["moe_manifest"], path: path)
        let aliases = try decodeTensorNameMap(qMeta?["tensor_name_map"], path: path)
        return TFQ6QuantMetadata(moeManifest: moe, tensorNameMap: aliases)
    }

    private static func decodeTensorNameMap(_ raw: Any?, path: String) throws -> [String: String] {
        guard let raw else { return [:] }
        guard let dict = raw as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 tensor_name_map must be an object")
        }
        var result = [String: String]()
        result.reserveCapacity(dict.count)
        for (alias, value) in dict {
            guard !alias.isEmpty, let target = value as? String, !target.isEmpty else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 malformed tensor_name_map entry \(alias)")
            }
            result[alias] = target
        }
        return result
    }

    private static func decodeMoEManifest(_ raw: Any?, path: String) throws -> [String: [String: TFQ6MoEManifestEntry]] {
        guard let raw else { return [:] }
        guard let shards = raw as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 moe_manifest must be an object")
        }
        var result = [String: [String: TFQ6MoEManifestEntry]]()
        var seenKeys = Set<String>()
        result.reserveCapacity(shards.count)
        for (shardName, shardValue) in shards {
            guard !shardName.isEmpty, let projs = shardValue as? [String: Any], !projs.isEmpty else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 malformed moe_manifest shard \(shardName)")
            }
            var parsedProjs = [String: TFQ6MoEManifestEntry]()
            parsedProjs.reserveCapacity(projs.count)
            for (proj, entryValue) in projs {
                let entry = try decodeMoEEntry(entryValue, shardName: shardName, proj: proj, path: path)
                guard seenKeys.insert(entry.key).inserted else {
                    throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 duplicate moe_manifest key \(entry.key)")
                }
                parsedProjs[proj] = entry
            }
            result[shardName] = parsedProjs
        }
        return result
    }

    private static func decodeMoEEntry(
        _ raw: Any, shardName: String, proj: String, path: String
    ) throws -> TFQ6MoEManifestEntry {
        guard !proj.isEmpty, let dict = raw as? [String: Any],
              let key = dict["key"] as? String, !key.isEmpty,
              let base = dict["base"] as? String, !base.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 malformed moe_manifest entry \(shardName):\(proj)")
        }
        guard key == "\(base).weight" else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 moe_manifest key/base mismatch for \(shardName):\(proj)")
        }
        guard let count = exactPositiveInt(dict["num_experts"]) else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "TFQ6 invalid num_experts for \(shardName):\(proj)")
        }
        return TFQ6MoEManifestEntry(key: key, base: base, numExperts: count)
    }

    private static func exactPositiveInt(_ raw: Any?) -> Int? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        guard !CFNumberIsFloatType(num) else { return nil }
        let val = num.intValue
        guard val > 0, NSNumber(value: val) == num else { return nil }
        return val
    }
}
