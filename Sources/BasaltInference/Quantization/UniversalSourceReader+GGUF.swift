import BasaltCore
import Darwin
import Foundation
import MLX

extension UniversalSourceReader {
    static func detectGGUFIfPresent(at url: URL) throws(BasaltError) -> DetectedSourceCheckpoint? {
        guard let resolved = try GGUFSourceResolver.resolve(at: url) else { return nil }
        var totalBytes: Int64 = 0
        var headers: [GGUFHeaderInfo] = []
        headers.reserveCapacity(resolved.shardURLs.count)
        for index in resolved.shardURLs.indices {
            let (header, fileSize) = try GGUFHeaderValidator.readValidatedHeader(
                resolvedPath: resolved.resolvedShardPaths[index],
                displayPath: resolved.shardURLs[index].path
            )
            if resolved.isSingleFile, resolved.shardURLs.count == 1,
               let comfy = ComfyUIDiTGGUF.summarize(header: header) {
                return DetectedSourceCheckpoint(
                    format: "comfyui-gguf:\(comfy.family.rawValue)",
                    effectiveBPW: comfy.effectiveBitsPerWeight,
                    totalBytes: fileSize,
                    requiresCanonicalDecode: true
                )
            }
            let (nextTotal, overflow) = totalBytes.addingReportingOverflow(fileSize)
            guard !overflow else {
                throw .weightsCorrupted(path: resolved.displayURL.path, reason: "GGUF total byte size overflows")
            }
            totalBytes = nextTotal
            headers.append(header)
        }
        let bpw = GGUFHeaderValidator.weightedBPW(for: headers)
        return DetectedSourceCheckpoint(
            format: "gguf",
            effectiveBPW: bpw > 0 ? bpw : 4.5,
            totalBytes: totalBytes,
            requiresCanonicalDecode: true
        )
    }

    package static func readGGUFTensors(from source: URL, dtype: DType = .float32) throws -> [String: MLXArray] {
        let prepared = try GGUFDenseExporter.prepare(from: source, dtype: dtype)
        var tensors: [String: MLXArray] = [:]
        for file in prepared.files {
            let ctx = GGUFDenseExporter.DecodeContext(
                file: file, layout: prepared.layout, prefix: prepared.prefix, dtype: dtype
            )
            try GGUFDenseExporter.decodeFile(ctx) { key, array in
                guard tensors[key] == nil else {
                    throw BasaltError.weightsCorrupted(path: file.url.path, reason: "duplicate GGUF tensor '\(key)'")
                }
                eval(array)
                tensors[key] = array
            }
        }
        guard !tensors.isEmpty else {
            throw BasaltError.weightsCorrupted(path: source.path, reason: "GGUF source contains zero tensors")
        }
        return tensors
    }

    static func exportGGUFDense(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        try UniversalModelConverter.validateEmptyOrNewOutputDirectory(output, sourceURL: source)
        let prepared = try GGUFDenseExporter.prepare(from: source, dtype: dtype)
        let parent = output.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let stage = parent.appending(component: ".basalt-gguf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: stage, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700]
        )
        var published = false
        defer { if !published { try? FileManager.default.removeItem(at: stage) } }
        let summary = try writeGGUFDense(prepared, to: stage, dtype: dtype)
        try UniversalModelConverter.validateEmptyOrNewOutputDirectory(output, sourceURL: source)
        guard Darwin.rename(stage.path, output.path) == 0 else {
            throw BasaltError.invalidRequestStructure(details: "convert: cannot publish GGUF output at \(output.path) (errno \(errno))")
        }
        published = true
        onStep?("canonical GGUF decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private static func writeGGUFDense(
        _ prepared: GGUFDenseExporter.PreparedExport,
        to output: URL,
        dtype: DType
    ) throws -> WeightConverter.Summary {
        try GGUFDenseExporter.copySidecarsSafely(resolved: prepared.resolved, to: output)
        let configBytes = try JSONSerialization.data(withJSONObject: prepared.config, options: [.prettyPrinted, .sortedKeys])
        try configBytes.write(to: output.appending(component: "config.json"))
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(clamping: prepared.totalBytes)
        var emittedKeys: Set<String> = []
        for file in prepared.files {
            let ctx = GGUFDenseExporter.DecodeContext(
                file: file, layout: prepared.layout, prefix: prepared.prefix, dtype: dtype
            )
            try GGUFDenseExporter.decodeFile(ctx) { key, array in
                guard emittedKeys.insert(key).inserted else {
                    throw BasaltError.weightsCorrupted(path: file.url.path, reason: "duplicate GGUF tensor '\(key)'")
                }
                summary.tensors += 1
                summary.outputTensors += 1
                summary.bytesAfter += array.nbytes
                try writer.add([key: array])
            }
        }
        guard summary.outputTensors > 0 else {
            throw BasaltError.weightsCorrupted(path: prepared.resolved.displayURL.path, reason: "GGUF source contains zero tensors")
        }
        summary.shards = try writer.finish()
        return summary
    }
}

enum GGUFSourceResolver {
    struct ResolvedSource: Sendable {
        let displayURL: URL
        let shardURLs: [URL]
        let resolvedShardPaths: [String]
        let sidecarDirectory: URL
        let isSingleFile: Bool
    }

    static func resolve(at url: URL) throws(BasaltError) -> ResolvedSource? {
        let rawPath = url.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw .modelConfigurationInvalid(path: rawPath, reason: "unsafe GGUF source path")
        }
        if url.pathExtension.lowercased() == "gguf", !PosixIO.isDirectory(path: rawPath) {
            return try resolveSingleFile(url)
        }
        guard PosixIO.isDirectory(path: rawPath) else { return nil }
        return try resolveDirectory(url)
    }

    private static func resolveSingleFile(_ url: URL) throws(BasaltError) -> ResolvedSource {
        let parent = url.deletingLastPathComponent()
        guard HubPathContainment.isContainedOrHubBlob(url, under: parent),
              HubPathContainment.canonicalPath(url.path) != nil else {
            throw .modelConfigurationInvalid(path: url.path, reason: "GGUF file is missing or escapes parent directory")
        }
        let shards = try GGUFShardResolver.resolveSplitShardsChecked(from: url)
        let resolvedPaths = try canonicalizeContained(shards, under: parent)
        return ResolvedSource(
            displayURL: url, shardURLs: shards, resolvedShardPaths: resolvedPaths,
            sidecarDirectory: parent, isSingleFile: true
        )
    }

    private static func resolveDirectory(_ directory: URL) throws(BasaltError) -> ResolvedSource? {
        let ggufNames = GGUFCheckpointFiles.fileNames(in: directory, forServing: false)
        guard !ggufNames.isEmpty else { return nil }
        let selectedURLs = try selectDirectoryShards(in: directory, ggufNames: ggufNames)
        let resolvedPaths = try canonicalizeContained(selectedURLs, under: directory)
        return ResolvedSource(
            displayURL: directory, shardURLs: selectedURLs, resolvedShardPaths: resolvedPaths,
            sidecarDirectory: directory, isSingleFile: false
        )
    }

    static func servingFile(in directory: URL) throws(BasaltError) -> URL? {
        guard let file = try GGUFCheckpointFiles.singlePrimary(in: directory) else { return nil }
        guard try GGUFShardResolver.resolveSplitShardsChecked(from: file).count == 1 else {
            throw .modelConfigurationInvalid(path: file.path, reason: "direct serving requires a single GGUF file")
        }
        return file
    }

    private static func selectDirectoryShards(in directory: URL, ggufNames: [String]) throws(BasaltError) -> [URL] {
        let primary = ggufNames.filter(GGUFCheckpointFiles.isPrimary)
        let candidates = primary.isEmpty ? ggufNames : primary
        if let modelEntry = candidates.first(where: { $0.lowercased() == "model.gguf" }) {
            return [directory.appending(component: modelEntry)]
        }
        let split = try GGUFShardResolver.resolveSplitShardsChecked(from: directory.appending(component: candidates[0]))
        if split.count > 1, Set(candidates).isSubset(of: Set(split.map(\.lastPathComponent))) { return split }
        guard candidates.count == 1 else {
            throw .modelConfigurationInvalid(
                path: directory.path,
                reason: "multiple .gguf files found in \(directory.path); specify the .gguf file directly"
            )
        }
        return split
    }

    private static func canonicalizeContained(_ shards: [URL], under root: URL) throws(BasaltError) -> [String] {
        var resolved: [String] = []
        resolved.reserveCapacity(shards.count)
        for shard in shards {
            guard HubPathContainment.isContainedOrHubBlob(shard, under: root),
                  let canonical = HubPathContainment.canonicalPath(shard.path) else {
                throw .modelConfigurationInvalid(path: shard.path, reason: "GGUF file escapes checkpoint root")
            }
            resolved.append(canonical)
        }
        return resolved
    }
}
