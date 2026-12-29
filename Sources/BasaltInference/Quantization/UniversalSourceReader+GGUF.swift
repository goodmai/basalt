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

    private static let sidecarPrefixes = ["dflash", "mtp", "ple-", "mmproj"]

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
        let ggufNames = fileNames(in: directory, forServing: false)
        guard !ggufNames.isEmpty else { return nil }
        let selectedURLs = try selectDirectoryShards(in: directory, ggufNames: ggufNames)
        let resolvedPaths = try canonicalizeContained(selectedURLs, under: directory)
        return ResolvedSource(
            displayURL: directory, shardURLs: selectedURLs, resolvedShardPaths: resolvedPaths,
            sidecarDirectory: directory, isSingleFile: false
        )
    }

    static func servingFile(in directory: URL) throws(BasaltError) -> URL? {
        let names = fileNames(in: directory, forServing: true).filter(isPrimary)
        guard let name = names.first else { return nil }
        guard names.count == 1 else {
            throw .modelConfigurationInvalid(
                path: directory.path, reason: "multiple GGUF weights found, specify the .gguf file directly")
        }
        let file = directory.appending(component: name)
        guard try GGUFShardResolver.resolveSplitShardsChecked(from: file).count == 1 else {
            throw .modelConfigurationInvalid(path: file.path, reason: "direct serving requires a single GGUF file")
        }
        return file
    }

    private static func fileNames(in directory: URL, forServing: Bool) -> [String] {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { return [] }
        let names = entries.filter {
            !$0.hasPrefix(".") && $0.lowercased().hasSuffix(".gguf") && HubPathContainment.isSafePathComponent($0)
        }
        guard !names.isEmpty, !hasNonGGUFWeights(in: directory, entries: entries) else { return [] }
        if forServing, entries.contains(where: isNativeCheckpoint) { return [] }
        return names.sorted()
    }

    private static func isNativeCheckpoint(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.hasSuffix(".safetensors.index.json") || lower.hasSuffix(".weights") || lower.hasSuffix(".edge0")
    }

    private static func isPrimary(_ name: String) -> Bool {
        let lower = name.lowercased()
        return !sidecarPrefixes.contains(where: { lower.hasPrefix($0) })
    }

    private static func hasNonGGUFWeights(in directory: URL, entries: [String]) -> Bool {
        let blockingExts = [".safetensors", ".bslt", ".strata", ".tffp6"]
        for name in entries where !name.hasPrefix(".") {
            let lower = name.lowercased()
            if blockingExts.contains(where: { lower.hasSuffix($0) }) { return true }
        }
        for subName in ["transformer", "diffusion_models"] {
            let sub = directory.appending(component: subName)
            guard let subEntries = try? FileManager.default.contentsOfDirectory(atPath: sub.path) else { continue }
            if subEntries.contains(where: { !$0.hasPrefix(".") && $0.lowercased().hasSuffix(".safetensors") }) {
                return true
            }
        }
        return false
    }

    private static func selectDirectoryShards(in directory: URL, ggufNames: [String]) throws(BasaltError) -> [URL] {
        let primary = ggufNames.filter(isPrimary)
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

enum GGUFHeaderValidator {
    static let maxHeaderBytes = 16_777_216

    static func readValidatedHeader(
        resolvedPath: String,
        displayPath: String
    ) throws(BasaltError) -> (header: GGUFHeaderInfo, fileSize: Int64) {
        let fd = try PosixIO.openRegularReadOnly(path: resolvedPath, allowSymlinks: false)
        let fileSize = Int64(try fd.stat().st_size)
        guard fileSize >= 24 else {
            throw .weightsCorrupted(path: displayPath, reason: "GGUF file is empty or truncated (\(fileSize) bytes)")
        }
        let maxHeader = Int(min(fileSize, Int64(maxHeaderBytes)))
        var limit = min(maxHeader, 65_536)
        while true {
            guard let prefix = preadPrefix(fd: fd.rawValue, count: limit) else {
                throw .weightsCorrupted(path: displayPath, reason: "cannot read GGUF header")
            }
            do throws(BasaltError) {
                let header = try GGUFHeaderInfo.parse(from: prefix, fileSize: fileSize, path: displayPath)
                try validateTensors(header, fileSize: fileSize, path: displayPath)
                return (header, fileSize)
            } catch {
                if case .modelConfigurationInvalid(_, let reason) = error,
                   reason.contains("truncated"), limit < maxHeader {
                    limit = min(maxHeader, limit * 4)
                    continue
                }
                throw error
            }
        }
    }

    private static func preadPrefix(fd: Int32, count: Int) -> Data? {
        var buf = [UInt8](repeating: 0, count: count)
        var offset = 0
        while offset < count {
            let chunk = buf.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(fd, base.advanced(by: offset), count - offset, off_t(offset))
            }
            if chunk < 0, errno == EINTR { continue }
            if chunk < 0 { return nil }
            if chunk == 0 { break }
            offset += chunk
        }
        return offset > 0 ? Data(buf.prefix(offset)) : nil
    }

    private static func validateTensors(_ header: GGUFHeaderInfo, fileSize: Int64, path: String) throws(BasaltError) {
        guard !header.tensors.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "GGUF file contains zero tensors")
        }
        for tensor in header.tensors {
            let spec = try tensorSpec(for: tensor, path: path)
            let elements = try validatedElementCount(tensor, path: path)
            guard elements % Int64(spec.elements) == 0 else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) count \(elements) does not divide block \(spec.elements)")
            }
            let (packedBytes, ov1) = (elements / Int64(spec.elements)).multipliedReportingOverflow(by: Int64(spec.bytes))
            let (byteCount, ov2) = packedBytes.addingReportingOverflow(Int64(spec.trailing))
            let (endOffset, ov3) = tensor.byteOffset.addingReportingOverflow(byteCount)
            guard !ov1, !ov2, !ov3, tensor.byteOffset >= header.dataStartOffset, endOffset <= fileSize else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) payload exceeds GGUF file size \(fileSize)")
            }
        }
    }

    private static func validatedElementCount(_ tensor: GGUFRawTensorInfo, path: String) throws(BasaltError) -> Int64 {
        guard !tensor.dims.isEmpty else {
            throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) has empty dimensions")
        }
        let fields = tensor.name.split(separator: ".", maxSplits: 2)
        if fields.count == 3, fields[0] == "blk" {
            guard let index = Int(fields[1]), (0 ..< Int.max).contains(index) else {
                throw .weightsCorrupted(path: path, reason: "invalid GGUF block index in \(tensor.name)")
            }
        }
        var elements: Int64 = 1
        for dim in tensor.dims {
            guard dim > 0 else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) has non-positive dimension \(dim)")
            }
            let (prod, overflow) = elements.multipliedReportingOverflow(by: Int64(dim))
            guard !overflow else {
                throw .weightsCorrupted(path: path, reason: "tensor \(tensor.name) element count overflows")
            }
            elements = prod
        }
        return elements
    }

    private static func tensorSpec(
        for tensor: GGUFRawTensorInfo,
        path: String
    ) throws(BasaltError) -> (elements: Int, bytes: Int, trailing: Int) {
        if let type = tensor.ggmlType { return (type.block.elements, type.block.bytes, 0) }
        if let type = tensor.gyroTrellisType { return (type.block.elements, type.block.bytes, 0) }
        if let type = tensor.ikLlamaType { return (type.block.elements, type.block.bytes, type.trailingBytes) }
        throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) has unsupported GGML type \(tensor.rawType)")
    }

    static func weightedBPW(for headers: [GGUFHeaderInfo]) -> Double {
        var totalElements = 0.0
        var totalBits = 0.0
        for header in headers {
            for tensor in header.tensors {
                let count = Double(tensor.dims.reduce(1, *))
                let bpw = tensor.ggmlType?.bitsPerWeight
                    ?? tensor.gyroTrellisType?.bitsPerWeight
                    ?? tensor.ikLlamaType?.bitsPerWeight
                    ?? 4.5
                totalElements += count
                totalBits += count * bpw
            }
        }
        return totalElements > 0 ? totalBits / totalElements : 4.5
    }
}
