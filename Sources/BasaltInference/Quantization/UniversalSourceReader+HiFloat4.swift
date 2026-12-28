import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    private struct HiFloat4DecodeContext {
        let arrays: [String: MLXArray]
        let shardURL: URL
        let metaByBase: [String: HiFloat4TensorMeta]
        let dtype: DType
    }

    static func exportHiFloat4Shards(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        try QTIPNativeLoader.validateOutput(source: source, output: output)
        let shardList = shardNames(in: source)
        guard !shardList.isEmpty else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        let shardURLs = shardList.map { source.appending(component: $0) }
        let (metaByBase, resolvedURLs) = try loadHiFloat4Metadata(from: shardURLs, root: source)
        var completed = false
        defer {
            if !completed {
                let items = (try? FileManager.default.contentsOfDirectory(at: output, includingPropertiesForKeys: nil)) ?? []
                for item in items where item.lastPathComponent.hasPrefix("part-") || item.lastPathComponent == "config.json" {
                    try? FileManager.default.removeItem(at: item)
                }
            }
        }
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        var companions = ShardCompanions(shards: resolvedURLs)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        var decodedBases = Set<String>()
        for shardURL in resolvedURLs {
            try Task.checkCancellation()
            let arrays = try loadArrays(url: shardURL)
            let ctx = HiFloat4DecodeContext(arrays: arrays, shardURL: shardURL, metaByBase: metaByBase, dtype: dtype)
            for key in arrays.keys.sorted() where !isManagedHiFloat4ScaleKey(key, metaByBase: metaByBase) {
                try Task.checkCancellation()
                guard let tensor = arrays[key] else { continue }
                let (outKey, outTensor, consumed) = try decodeHiFloat4Entry(
                    key: key, tensor: tensor, context: ctx, companions: &companions
                )
                if consumed == 4 {
                    decodedBases.insert(String(key.dropLast(FisherQuantHiFloat4MLX.codesSuffix.count)))
                }
                eval(outTensor)
                summary.tensors += consumed
                summary.outputTensors += 1
                summary.bytesAfter += outTensor.nbytes
                try writer.add([outKey: outTensor])
            }
            companions.clearCache()
            Memory.clearCache()
        }
        guard decodedBases == Set(metaByBase.keys) else {
            let missing = Set(metaByBase.keys).subtracting(decodedBases).sorted().prefix(3).joined(separator: ", ")
            throw BasaltError.weightsCorrupted(path: source.path, reason: "missing HiFloat4 .codes tensors for: \(missing)")
        }
        summary.shards = try writer.finish()
        completed = true
        onStep?("canonical HiFloat4 decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private static func isManagedHiFloat4ScaleKey(_ key: String, metaByBase: [String: HiFloat4TensorMeta]) -> Bool {
        for suffix in [FisherQuantHiFloat4MLX.s0Suffix, FisherQuantHiFloat4MLX.s1Suffix, FisherQuantHiFloat4MLX.s2Suffix]
        where key.hasSuffix(suffix) {
            return metaByBase[String(key.dropLast(suffix.count))] != nil
        }
        return false
    }

    private static func loadHiFloat4Metadata(
        from shardURLs: [URL],
        root: URL
    ) throws(BasaltError) -> ([String: HiFloat4TensorMeta], [URL]) {
        var result: [String: HiFloat4TensorMeta] = [:]
        var resolvedURLs: [URL] = []
        resolvedURLs.reserveCapacity(shardURLs.count)
        let decoder = JSONDecoder()
        for url in shardURLs {
            guard !Task.isCancelled else { throw .modelConfigurationInvalid(path: url.path, reason: "decode cancelled") }
            guard HubPathContainment.isContainedOrHubBlob(url, under: root) else {
                throw .modelConfigurationInvalid(path: url.path, reason: "HiFloat4 shard symlink escapes checkpoint root")
            }
            let resolved = url.resolvingSymlinksInPath()
            resolvedURLs.append(resolved)
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else {
                throw .weightsCorrupted(path: url.path, reason: "unable to read HiFloat4 safetensors header")
            }
            for (k, rawJSON) in header.metadata where k.hasPrefix(FisherQuantHiFloat4MLX.metadataPrefix) {
                let base = String(k.dropFirst(FisherQuantHiFloat4MLX.metadataPrefix.count))
                guard let decoded = try? decoder.decode(HiFloat4TensorMeta.self, from: Data(rawJSON.utf8)) else {
                    throw .weightsCorrupted(path: url.path, reason: "invalid HiFloat4 metadata for \(base)")
                }
                if let previous = result[base], previous != decoded {
                    throw .weightsCorrupted(path: url.path, reason: "conflicting HiFloat4 metadata for \(base)")
                }
                try validateLayout(decoded.layout, key: base, shardPath: url.path)
                result[base] = decoded
            }
        }
        return (result, resolvedURLs)
    }

    private static func validateLayout(_ layout: HiFloat4Layout, key: String, shardPath: String) throws(BasaltError) {
        let cfg = HiFloat4Config(group1Size: layout.group1Size, group2Size: layout.group2Size)
        do throws(FisherQuantError) {
            let expected = try FisherQuantHiFloat4Core.paddedColumnCount(columns: layout.originalColumns, group1Size: cfg.group1Size)
            guard layout.experts > 0, layout.originalRows > 0, layout.group2Size > 0,
                  cfg.group1Size.isMultiple(of: cfg.group2Size), layout.paddedColumns == expected else {
                throw .corruptedPayload(reason: "layout mismatch for \(key)")
            }
        } catch {
            throw .weightsCorrupted(path: shardPath, reason: "invalid HiFloat4 layout for \(key): \(error.localizedDescription)")
        }
    }

    private static func decodeHiFloat4Entry(
        key: String,
        tensor: MLXArray,
        context: HiFloat4DecodeContext,
        companions: inout ShardCompanions
    ) throws -> (String, MLXArray, Int) {
        if key.hasSuffix(FisherQuantHiFloat4MLX.codesSuffix) {
            let base = String(key.dropLast(FisherQuantHiFloat4MLX.codesSuffix.count))
            guard let meta = context.metaByBase[base],
                  let s0 = try companions.tensor(base + FisherQuantHiFloat4MLX.s0Suffix, in: context.arrays, shard: context.shardURL),
                  let s1 = try companions.tensor(base + FisherQuantHiFloat4MLX.s1Suffix, in: context.arrays, shard: context.shardURL),
                  let s2 = try companions.tensor(base + FisherQuantHiFloat4MLX.s2Suffix, in: context.arrays, shard: context.shardURL) else {
                throw BasaltError.weightsCorrupted(path: context.shardURL.path, reason: "missing HiFloat4 companion tensors for \(base)")
            }
            let decoded: MLXArray
            do throws(FisherQuantError) {
                decoded = try FisherQuantHiFloat4MLX.decodeWeight(
                    codes: tensor, s0: s0, s1: s1, s2: s2, meta: meta, outputDType: context.dtype)
            } catch {
                throw BasaltError.weightsCorrupted(path: context.shardURL.path, reason: error.localizedDescription)
            }
            return (base + ".weight", decoded, 4)
        }
        return (key, tensor, 1)
    }
}
