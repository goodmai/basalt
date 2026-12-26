import Foundation
import MLX
import BasaltCore

struct ShardCompanions {
    private let shardOf: [String: URL]
    private let duplicateKeys: Set<String>
    private var cached: (url: URL, arrays: [String: MLXArray])?

    init(shards: [URL], allowedKeysByShard: [String: Set<String>]? = nil) {
        var index: [String: URL] = [:]
        var dups: Set<String> = []
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else { continue }
            let allowed = allowedKeysByShard.map { $0[shard.lastPathComponent] ?? [] }
            for key in header.tensors.keys where allowed == nil || allowed!.contains(key) {
                if index[key] != nil {
                    dups.insert(key)
                } else {
                    index[key] = shard
                }
            }
        }
        shardOf = index
        duplicateKeys = dups
    }

    func validateNoDuplicateKeys(path: String) throws(BasaltError) {
        if let first = duplicateKeys.sorted().first {
            throw .modelConfigurationInvalid(path: path, reason: "duplicate tensor key '\(first)' across shards")
        }
    }

    mutating func tensor(_ key: String, in current: [String: MLXArray], shard: URL) throws -> MLXArray? {
        guard !duplicateKeys.contains(key) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "duplicate companion tensor '\(key)' across shards")
        }
        if let local = current[key] { return local }
        guard let other = shardOf[key], other != shard else { return nil }
        if cached?.url != other { cached = (other, try loadArrays(url: other)) }
        return cached?.arrays[key]
    }

    mutating func clearCache() {
        cached = nil
    }

    mutating func scope(_ keys: [String], over current: [String: MLXArray], shard: URL) throws -> [String: MLXArray] {
        var scope = current
        for key in keys where scope[key] == nil {
            if let found = try tensor(key, in: current, shard: shard) { scope[key] = found }
        }
        return scope
    }
}
