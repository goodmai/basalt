import Foundation
import MLX
import MLXNN
import BasaltCore

package struct ImageStrictLoadReport: Sendable, Equatable {
    package let checkpointKeyCount: Int
    package let modelParameterCount: Int
    package let loadedParameterCount: Int
    package let transposedConv2dCount: Int
    package let componentPaths: [String]
}

package enum ImageStrictWeightLoader {
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    package static func loadStrict(
        directory: URL,
        into module: Module,
        vaeModule: Module? = nil,
        externalDecoderDirectory: URL? = nil,
        family: String
    ) throws(BasaltError) -> ImageStrictLoadReport {
        try installMACaQManifestIfPresent(in: directory, into: module)
        if let externalDecoderDirectory, let vaeModule {
            try installMACaQManifestIfPresent(in: externalDecoderDirectory, into: vaeModule)
        }
        let expectedAll = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        let (rawTensors, sourcePaths) = try collectComponentTensors(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            family: family
        )
        let (mapped, transposedCount) = try remapAndValidate(
            raw: rawTensors,
            expected: expectedAll,
            family: family,
            path: directory.path
        )
        try applyVerifiedParameters(
            expected: expectedAll,
            mapped: mapped,
            into: module,
            family: family,
            path: directory.path
        )
        return ImageStrictLoadReport(
            checkpointKeyCount: rawTensors.count,
            modelParameterCount: expectedAll.count,
            loadedParameterCount: mapped.count,
            transposedConv2dCount: transposedCount,
            componentPaths: sourcePaths
        )
    }

    private static func installMACaQManifestIfPresent(in directory: URL, into module: Module) throws(BasaltError) {
        let candidates = [directory.appending(component: "transformer"), directory]
        for candidate in candidates {
            if let manifest = try MACaQNativeLoader.manifest(in: candidate) {
                try MACaQNativeLoader.install(manifest.modules, in: module)
                return
            }
        }
    }

    private static func collectComponentTensors(
        directory: URL,
        externalDecoderDirectory: URL?,
        family: String
    ) throws(BasaltError) -> (tensors: [String: MLXArray], paths: [String]) {
        var combined: [String: MLXArray] = [:]
        var paths: [String] = []
        let hasRootWeights = hasCheckpointFiles(in: directory)
        let componentDirs: [(subpath: String, prefix: String)] = [
            ("transformer", ""),
            ("text_encoder", "text_enc."),
            ("text_encoder_2", "text_enc.t5."),
            ("vae", "vae."),
        ]
        var loadedAnyComponent = false
        if hasRootWeights {
            let (rootTensors, rootPath) = try loadDirectoryTensors(in: directory, family: family)
            try mergeWithoutDuplicates(rootTensors, prefix: "", into: &combined, family: family, sourcePath: rootPath)
            paths.append(rootPath)
            loadedAnyComponent = true
        }
        for (subpath, prefix) in componentDirs {
            if subpath == "vae" && externalDecoderDirectory != nil { continue }
            let compDir = directory.appending(component: subpath)
            guard hasCheckpointFiles(in: compDir) else { continue }
            let (compTensors, compPath) = try loadDirectoryTensors(in: compDir, family: family)
            let effectivePrefix = resolveComponentPrefix(subpath: subpath, defaultPrefix: prefix, keys: compTensors.keys)
            try mergeWithoutDuplicates(compTensors, prefix: effectivePrefix, into: &combined, family: family, sourcePath: compPath)
            paths.append(compPath)
            loadedAnyComponent = true
        }
        if let externalDecoderDirectory {
            let vaeDir = hasCheckpointFiles(in: externalDecoderDirectory.appending(component: "vae"))
                ? externalDecoderDirectory.appending(component: "vae")
                : externalDecoderDirectory
            let (vaeTensors, vaePath) = try loadDirectoryTensors(in: vaeDir, family: "\(family).vae")
            for key in combined.keys where key.hasPrefix("vae.") {
                combined.removeValue(forKey: key)
            }
            let vaePrefix = vaeTensors.keys.allSatisfy({ $0.hasPrefix("vae.") }) ? "" : "vae."
            try mergeWithoutDuplicates(vaeTensors, prefix: vaePrefix, into: &combined, family: "\(family).vae", sourcePath: vaePath)
            paths.append(vaePath)
            loadedAnyComponent = true
        }
        guard loadedAnyComponent, !combined.isEmpty else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "\(family): missing safetensors checkpoint (refusing random initialization)"
            )
        }
        return (combined, paths)
    }

    private static func resolveComponentPrefix<C: Collection>(
        subpath: String,
        defaultPrefix: String,
        keys: C
    ) -> String where C.Element == String {
        guard !defaultPrefix.isEmpty else { return "" }
        if keys.allSatisfy({ $0.hasPrefix(defaultPrefix) }) {
            return ""
        }
        if subpath == "text_encoder", keys.contains(where: { $0.hasPrefix("token_embedding.") || $0.hasPrefix("text_model.") }) {
            return "text_enc.clip."
        }
        if subpath == "text_encoder_2", keys.allSatisfy({ $0.hasPrefix("t5.") }) {
            return "text_enc."
        }
        return defaultPrefix
    }

    private static func mergeWithoutDuplicates(
        _ incoming: [String: MLXArray],
        prefix: String,
        into combined: inout [String: MLXArray],
        family: String,
        sourcePath: String
    ) throws(BasaltError) {
        for (rawKey, tensor) in incoming {
            let fullKey = prefix.isEmpty ? rawKey : (prefix + rawKey)
            guard combined[fullKey] == nil else {
                throw .weightsCorrupted(
                    path: sourcePath,
                    reason: "\(family): duplicate tensor key '\(fullKey)' across checkpoint shards"
                )
            }
            combined[fullKey] = tensor
        }
    }
}

extension ImageStrictWeightLoader {
    package static func isRegularFile(_ url: URL) -> Bool {
        let resolved = url.resolvingSymlinksInPath()
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: resolved.path, isDirectory: &isDir) && !isDir.boolValue
    }

    private static func hasCheckpointFiles(in directory: URL) -> Bool {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        for idxName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            if isRegularFile(directory.appending(component: idxName)) {
                return true
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        return entries.contains { $0.pathExtension.lowercased() == "safetensors" && isRegularFile($0) }
    }

    private static func loadDirectoryTensors(
        in directory: URL,
        family: String
    ) throws(BasaltError) -> (tensors: [String: MLXArray], sourcePath: String) {
        for indexName in ["model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"] {
            let indexURL = directory.appending(component: indexName)
            if isRegularFile(indexURL) {
                let tensors = try loadShardedIndex(at: indexURL, in: directory, family: family)
                return (tensors, indexURL.path)
            }
        }
        let entries = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let shards = entries
            .filter { $0.pathExtension.lowercased() == "safetensors" && isRegularFile($0) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shards.isEmpty else {
            throw .weightsCorrupted(
                path: directory.path,
                reason: "\(family): missing safetensors checkpoint (refusing random initialization)"
            )
        }
        var combined: [String: MLXArray] = [:]
        for shard in shards {
            let loaded = try loadSafetensorsFile(at: shard, family: family)
            try mergeWithoutDuplicates(loaded, prefix: "", into: &combined, family: family, sourcePath: shard.path)
        }
        return (combined, shards.count == 1 ? shards[0].path : directory.path)
    }

    private static func loadShardedIndex(
        at indexURL: URL,
        in directory: URL,
        family: String
    ) throws(BasaltError) -> [String: MLXArray] {
        let decoded: SafetensorsIndex
        do {
            let data = try Data(contentsOf: indexURL.resolvingSymlinksInPath())
            decoded = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
        } catch {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(family): invalid safetensors index: \(error.localizedDescription)")
        }
        let shardNames = Array(Set(decoded.weightMap.values)).sorted()
        guard !shardNames.isEmpty else {
            throw .weightsCorrupted(path: indexURL.path, reason: "\(family): safetensors index has empty weight_map")
        }
        for name in shardNames {
            guard !name.isEmpty, !name.contains("/"), !name.contains("\\"), !name.contains("..") else {
                throw .weightsCorrupted(path: indexURL.path, reason: "\(family): invalid shard filename '\(name)'")
            }
        }
        var combined: [String: MLXArray] = [:]
        for name in shardNames {
            let shardURL = directory.appending(component: name)
            let loaded = try loadSafetensorsFile(at: shardURL, family: family)
            try mergeWithoutDuplicates(loaded, prefix: "", into: &combined, family: family, sourcePath: indexURL.path)
        }
        return combined
    }

    private static func loadSafetensorsFile(
        at fileURL: URL,
        family: String
    ) throws(BasaltError) -> [String: MLXArray] {
        guard isRegularFile(fileURL) else {
            throw .weightsCorrupted(path: fileURL.path, reason: "\(family): missing safetensors file '\(fileURL.lastPathComponent)'")
        }
        do {
            return try MLX.loadArrays(url: fileURL)
        } catch {
            throw .weightsCorrupted(path: fileURL.path, reason: "\(family): failed to read safetensors: \(error.localizedDescription)")
        }
    }
}

extension ImageStrictWeightLoader {
    private static func remapAndValidate(
        raw: [String: MLXArray],
        expected: [String: MLXArray],
        family: String,
        path: String
    ) throws(BasaltError) -> (mapped: [String: MLXArray], transposedConv2dCount: Int) {
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        var transposedCount = 0
        for key in raw.keys.sorted() {
            if isIgnoredMetadataKey(key) { continue }
            guard let source = raw[key] else { continue }
            let targetKey = expected[key] != nil ? key : remapDiffusersKey(key)
            guard mapped[targetKey] == nil else {
                throw .weightsCorrupted(path: path, reason: "\(family): duplicate mapped tensor '\(targetKey)'")
            }
            if let target = expected[targetKey] {
                let (aligned, didTranspose) = alignConv2dIfNeeded(source, targetShape: target.shape, key: targetKey)
                if didTranspose { transposedCount += 1 }
                mapped[targetKey] = aligned
            } else {
                mapped[targetKey] = source
            }
        }
        return (mapped, transposedCount)
    }

    private static func applyVerifiedParameters(
        expected: [String: MLXArray],
        mapped: [String: MLXArray],
        into module: Module,
        family: String,
        path: String
    ) throws(BasaltError) {
        let expectedKeys = Set(expected.keys)
        let mappedKeys = Set(mapped.keys)
        let missing = expectedKeys.subtracting(mappedKeys)
        let extra = mappedKeys.subtracting(expectedKeys)
        guard missing.isEmpty && extra.isEmpty else {
            let missingList = missing.sorted().prefix(6).joined(separator: ", ")
            let extraList = extra.sorted().prefix(6).joined(separator: ", ")
            let detail = "missing=\(missing.count) [\(missingList)], extra=\(extra.count) [\(extraList)]"
            throw .weightsCorrupted(path: path, reason: "\(family): strict parameter mismatch: \(detail)")
        }
        var updates: [(String, MLXArray)] = []
        updates.reserveCapacity(expected.count)
        for key in expectedKeys.sorted() {
            guard let target = expected[key], let source = mapped[key] else { continue }
            guard target.shape == source.shape else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "\(family): shape mismatch for '\(key)': expected \(target.shape), got \(source.shape)"
                )
            }
            let converted = try castPreservingQuantized(source, targetDtype: target.dtype, key: key, family: family, path: path)
            updates.append((key, converted))
        }
        do {
            try module.update(parameters: ModuleParameters.unflattened(updates), verify: .all)
        } catch {
            throw .weightsCorrupted(path: path, reason: "\(family): strict parameter update failed: \(error.localizedDescription)")
        }
        eval(module)
    }

    private static func alignConv2dIfNeeded(
        _ tensor: MLXArray,
        targetShape: [Int],
        key: String
    ) -> (MLXArray, Bool) {
        guard key.hasSuffix(".weight"), tensor.ndim == 4, tensor.shape != targetShape else {
            return (tensor, false)
        }
        if [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)] == targetShape {
            return (tensor.transposed(0, 2, 3, 1), true)
        }
        return (tensor, false)
    }

    private static func castPreservingQuantized(
        _ source: MLXArray,
        targetDtype: DType,
        key: String,
        family: String,
        path: String
    ) throws(BasaltError) -> MLXArray {
        if source.dtype == targetDtype { return source }
        if targetDtype.isFloatingPoint && source.dtype.isFloatingPoint {
            return source.asType(targetDtype)
        }
        throw .weightsCorrupted(
            path: path,
            reason: "\(family): dtype mismatch for '\(key)': expected \(targetDtype), got \(source.dtype)"
        )
    }

    private static func isIgnoredMetadataKey(_ key: String) -> Bool {
        key.hasSuffix(".position_ids") || key.hasSuffix(".inv_freq") || key == "initted" || key == "step"
    }

    private static func remapDiffusersKey(_ key: String) -> String {
        let rules: [(from: String, to: String)] = [
            ("transformer_blocks.", "dual_blocks."),
            ("single_transformer_blocks.", "single_blocks."),
            ("context_embedder.", "text_enc.txt_in."),
            ("text_enc.model.", "text_enc."),
            ("text_enc.clip.text_model.embeddings.", "text_enc.clip."),
            ("text_enc.clip.text_model.encoder.", "text_enc.clip."),
            ("text_enc.clip.text_model.", "text_enc.clip."),
            ("text_enc.t5.encoder.block.", "text_enc.t5.blocks."),
            ("text_enc.t5.encoder.", "text_enc.t5."),
            ("vae.encoder.conv_in.", "vae.enc_conv_in."),
            ("vae.encoder.down_blocks.", "vae.down_blocks."),
            ("vae.encoder.conv_norm_out.", "vae.enc_norm_out."),
            ("vae.encoder.conv_out.", "vae.enc_conv_out."),
            ("vae.decoder.conv_in.", "vae.dec_conv_in."),
            ("vae.decoder.up_blocks.", "vae.up_blocks."),
            ("vae.decoder.conv_norm_out.", "vae.dec_norm_out."),
            ("vae.decoder.conv_out.", "vae.dec_conv_out."),
        ]
        var current = key
        for rule in rules where current.hasPrefix(rule.from) {
            current = rule.to + current.dropFirst(rule.from.count)
        }
        return current
    }
}
