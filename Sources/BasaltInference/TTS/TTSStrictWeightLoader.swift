import Darwin
import Foundation
import MLX
import MLXNN
import BasaltCore

package enum TTSStrictWeightLoader {
    private struct SafetensorsIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    package static func isRegularFile(_ url: URL) -> Bool {
        PosixIO.isRegularFile(path: url.path)
    }

    package static func loadSafetensors(
        at fileURL: URL,
        family: String
    ) throws(BasaltError) -> [String: MLXArray] {
        _ = try validateReadableRegularFile(at: fileURL, under: nil, family: family)
        do {
            return try MLX.loadArrays(url: fileURL)
        } catch {
            throw .weightsCorrupted(
                path: fileURL.path,
                reason: "\(family): failed to read safetensors: \(error.localizedDescription)"
            )
        }
    }

    package static func loadShardedIndex(
        at indexURL: URL,
        in directory: URL,
        family: String
    ) throws(BasaltError) -> [String: MLXArray] {
        let openIndexPath = try validateReadableRegularFile(at: indexURL, under: directory, family: family)
        let indexData: Data
        let decoded: SafetensorsIndex
        do {
            indexData = try PosixIO.readRegularFile(path: openIndexPath, maxBytes: 64 * 1024 * 1024)
            decoded = try JSONDecoder().decode(SafetensorsIndex.self, from: indexData)
        } catch {
            throw .weightsCorrupted(
                path: indexURL.path,
                reason: "\(family): invalid safetensors index: \(error.localizedDescription)"
            )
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
        let shardURLs = shardNames.map { directory.appending(component: $0) }
        for shardURL in shardURLs {
            _ = try validateReadableRegularFile(at: shardURL, under: directory, family: family)
        }
        return try mergeSafetensors(files: shardURLs, family: family, sourcePath: indexURL.path)
    }

    private static func validateReadableRegularFile(
        at url: URL,
        under directory: URL?,
        family: String
    ) throws(BasaltError) -> String {
        let path = url.path
        guard !path.isEmpty,
              !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .weightsCorrupted(path: path, reason: "\(family): invalid safetensors path")
        }
        var linfo = stat()
        guard Darwin.lstat(path, &linfo) == 0 else {
            throw .weightsCorrupted(path: path, reason: "\(family): missing safetensors file '\(url.lastPathComponent)'")
        }
        let mode = linfo.st_mode & S_IFMT
        let openPath: String
        if mode == S_IFLNK {
            let root = directory ?? url.deletingLastPathComponent()
            guard let resolved = resolveAllowedSymlinkTarget(url, under: root) else {
                throw .weightsCorrupted(path: path, reason: "\(family): safetensors symlink escapes checkpoint root")
            }
            openPath = resolved
        } else if mode == S_IFREG {
            openPath = path
        } else {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors path is not a regular file")
        }
        let fd = Darwin.open(openPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .weightsCorrupted(path: path, reason: "\(family): cannot open safetensors file '\(url.lastPathComponent)'")
        }
        defer { Darwin.close(fd) }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            throw .weightsCorrupted(path: path, reason: "\(family): safetensors path is not a regular file")
        }
        return openPath
    }

    private static func resolveAllowedSymlinkTarget(_ fileURL: URL, under root: URL) -> String? {
        if let contained = HubPathContainment.containedPath(fileURL, under: root) {
            return contained
        }
        guard HubPathContainment.hasRealIntermediateDirectories(fileURL, under: root),
              let resolved = HubPathContainment.canonicalPath(fileURL.path) else {
            return nil
        }
        var cursor = root.standardizedFileURL
        for _ in 0 ..< 2 {
            let parent = cursor.deletingLastPathComponent()
            if parent.path == cursor.path { break }
            let blobs = parent.appending(component: "blobs")
            var st = stat()
            if Darwin.lstat(blobs.path, &st) == 0,
               (st.st_mode & S_IFMT) == S_IFDIR,
               let canonicalBlobs = HubPathContainment.canonicalPath(blobs.path) {
                let prefix = canonicalBlobs.hasSuffix("/") ? canonicalBlobs : canonicalBlobs + "/"
                if resolved.hasPrefix(prefix) {
                    return resolved
                }
            }
            cursor = parent
        }
        return nil
    }

    package static func loadDirectoryTensors(
        in directory: URL,
        preferredSingleFiles: [String],
        allowMultiFileFallback: Bool,
        family: String
    ) throws(BasaltError) -> (tensors: [String: MLXArray], sourcePath: String) {
        let fm = FileManager.default
        let indexURL = directory.appending(component: "model.safetensors.index.json")
        if isRegularFile(indexURL) {
            let tensors = try loadShardedIndex(at: indexURL, in: directory, family: family)
            return (tensors, indexURL.path)
        }
        for name in preferredSingleFiles {
            let candidate = directory.appending(component: name)
            if isRegularFile(candidate) {
                let tensors = try loadSafetensors(at: candidate, family: family)
                return (tensors, candidate.path)
            }
        }
        if allowMultiFileFallback {
            let entries = (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
            let shards = entries
                .filter { $0.pathExtension.lowercased() == "safetensors" && isRegularFile($0) }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            if !shards.isEmpty {
                let tensors = try mergeSafetensors(files: shards, family: family, sourcePath: directory.path)
                return (tensors, directory.path)
            }
        }
        throw .weightsCorrupted(
            path: directory.path,
            reason: "\(family): missing safetensors checkpoint (refusing random initialization)"
        )
    }

    package static func mergeSafetensors(
        files: [URL],
        family: String,
        sourcePath: String
    ) throws(BasaltError) -> [String: MLXArray] {
        var combined: [String: MLXArray] = [:]
        for file in files {
            let shard = try loadSafetensors(at: file, family: family)
            for (key, value) in shard {
                guard combined[key] == nil else {
                    throw .weightsCorrupted(
                        path: sourcePath,
                        reason: "\(family): duplicate tensor key '\(key)' across checkpoint shards"
                    )
                }
                combined[key] = value
            }
        }
        return combined
    }
}

extension TTSStrictWeightLoader {
    package static func fuseWeightNorm(
        g: MLXArray,
        v: MLXArray,
        key: String,
        family: String,
        path: String
    ) throws(BasaltError) -> MLXArray {
        let g32 = g.asType(.float32)
        let v32 = v.asType(.float32)
        let compatible = g32.ndim == 0 || (
            g32.ndim == v32.ndim && zip(g32.shape, v32.shape).allSatisfy { $0 == 1 || $0 == $1 }
        )
        guard compatible else {
            throw .weightsCorrupted(
                path: path,
                reason: "\(family): incompatible weight_norm shapes for '\(key)': g=\(g32.shape), v=\(v32.shape)"
            )
        }
        guard v32.ndim > 0 else {
            return g32 * (v32 / maximum(abs(v32), MLXArray(Float(1e-12))))
        }
        let normAxes = weightNormAxes(gShape: g32.shape, vShape: v32.shape)
        let norm = maximum(
            sqrt(v32.square().sum(axes: normAxes, keepDims: true)),
            MLXArray(Float(1e-12))
        )
        return g32 * (v32 / norm)
    }

    private static func weightNormAxes(gShape: [Int], vShape: [Int]) -> [Int] {
        guard vShape.count > 1 else { return [0] }
        if gShape.count == vShape.count {
            let active = gShape.indices.filter { gShape[$0] > 1 }
            if active.count == 1, let dim = active.first {
                return (0 ..< vShape.count).filter { $0 != dim }
            }
        }
        return Array(1 ..< vShape.count)
    }

    package static func alignConvWeight(
        _ tensor: MLXArray,
        targetShape: [Int],
        isTransposedConv: Bool
    ) -> MLXArray {
        let f32 = tensor.asType(.float32)
        guard f32.ndim == 3, f32.shape != targetShape else { return f32 }
        if isTransposedConv, [f32.dim(1), f32.dim(2), f32.dim(0)] == targetShape {
            return f32.transposed(1, 2, 0)
        }
        if !isTransposedConv, [f32.dim(0), f32.dim(2), f32.dim(1)] == targetShape {
            return f32.transposed(0, 2, 1)
        }
        return f32
    }

    package static func applyStrictUpdates(
        expected: [String: MLXArray],
        mapped: [String: MLXArray],
        into model: Module,
        family: String,
        path: String
    ) throws(BasaltError) {
        let expectedKeys = Set(expected.keys)
        let mappedKeys = Set(mapped.keys)
        let missing = expectedKeys.subtracting(mappedKeys)
        let extra = mappedKeys.subtracting(expectedKeys)
        guard missing.isEmpty && extra.isEmpty else {
            let missingList = missing.sorted().prefix(5).joined(separator: ", ")
            let extraList = extra.sorted().prefix(5).joined(separator: ", ")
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
            let preserveDtype = !target.dtype.isFloatingPoint
                || !source.dtype.isFloatingPoint
                || key.hasSuffix(".scales")
                || key.hasSuffix(".biases")
                || key.hasSuffix(".global_scale")
            updates.append((key, preserveDtype ? source : source.asType(.float32)))
        }
        do {
            try model.update(parameters: ModuleParameters.unflattened(updates), verify: .all)
        } catch {
            throw .weightsCorrupted(
                path: path,
                reason: "\(family): strict update failed: \(error.localizedDescription)"
            )
        }
        eval(model)
    }
}
