import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    package static func convertGGUFKQuantDirectory(
        request: ModelConversionRequest,
        preset: GGUFKQuantPreset,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void = { _ in }
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        let shardList = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shardList.isEmpty else {
            throw BasaltError.modelNotFound(identifier: sourceURL.path)
        }
        let resolvedShards = try GGUFKQuantExportHelper.resolveShards(sourceURL: sourceURL, shardNames: shardList)
        let configURL = sourceURL.appending(component: "config.json")
        let arch = try GGUFHFNameMapper.resolveArchitecture(configURL: configURL)
        _ = try GGUFHFNameMapper.tokenizerMetadata(sourceURL: sourceURL)
        let modelName = GGUFKQuantExportHelper.resolveModelName(sourceURL: sourceURL, outputId: request.outputId, preset: preset)
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        let ggufURL = outputURL.appending(component: "model.gguf")
        var completed = false
        defer { if !completed { try? FileManager.default.removeItem(at: ggufURL) } }
        let writer = try GGUFStreamingFileWriter(alignment: GGUFWriterCore.defaultAlignment, scratchDirectory: outputURL)
        try writer.setMetadata("general.architecture", .string(arch.ggufArch))
        try writer.setMetadata("general.name", .string(modelName))
        for entry in arch.metadata { try writer.setMetadata(entry.key, entry.value) }
        var seen: Set<String> = []
        var emittedDims: [String: [Int]] = [:]
        for (idx, shardURL) in resolvedShards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, resolvedShards.count),
                message: "GGUF \(preset.displayTitle) encoding shard \(idx + 1)/\(resolvedShards.count)"
            ))
            let arrays = try loadArrays(url: shardURL)
            for key in arrays.keys.sorted() {
                try Task.checkCancellation()
                guard let tensor = arrays[key] else { continue }
                guard seen.insert(key).inserted else {
                    throw BasaltError.modelConfigurationInvalid(path: shardURL.path, reason: "duplicate tensor '\(key)' across shards in GGUF export")
                }
                let ggufName = try GGUFHFNameMapper.mapTensorName(key, architecture: arch.ggufArch)
                let entry = try GGUFKQuantExportHelper.encodeTensor(hfKey: key, ggufName: ggufName, tensor: tensor, preset: preset)
                emittedDims[ggufName] = entry.dims
                try writer.appendTensor(entry)
            }
            Memory.clearCache()
        }
        try GGUFHFNameMapper.validateCompleteModel(arch: arch, emitted: emittedDims, configURL: configURL)
        let tokenizerMeta = try GGUFHFNameMapper.tokenizerMetadata(sourceURL: sourceURL, embeddingRows: emittedDims["token_embd.weight"]?[1])
        for entry in tokenizerMeta { try writer.setMetadata(entry.key, entry.value) }
        try writer.setMetadata("general.file_type", .uint(UInt64(GGUFHFNameMapper.fileType(emittedTypes: writer.emittedTypes))))
        let bytesWritten = try writer.finalize(to: ggufURL)
        try GGUFKQuantExportHelper.copySidecars(from: sourceURL, to: outputURL)
        completed = true
        return (1, bytesWritten)
    }
}

private enum GGUFKQuantExportHelper {
    static let skippedKeyFragments = [
        "norm",
        "layernorm",
        "token_embd",
        "output.weight",
        "output_norm",
    ]

    static func resolveModelName(sourceURL: URL, outputId: String, preset: GGUFKQuantPreset) -> String {
        let trimmedOut = outputId.trimmingCharacters(in: .whitespacesAndNewlines)
        let fallbackName = sourceURL.lastPathComponent.isEmpty ? "model" : sourceURL.lastPathComponent
        return trimmedOut.isEmpty ? "\(fallbackName)-\(preset.displayTitle)" : trimmedOut
    }

    static func resolveShards(sourceURL: URL, shardNames: [String]) throws(BasaltError) -> [URL] {
        var resolved: [URL] = []
        resolved.reserveCapacity(shardNames.count)
        for name in shardNames {
            let url = sourceURL.appending(component: name)
            guard HubPathContainment.isContainedOrHubBlob(url, under: sourceURL) else {
                throw .modelConfigurationInvalid(path: url.path, reason: "shard symlink escapes checkpoint root")
            }
            resolved.append(url.resolvingSymlinksInPath())
        }
        return resolved
    }

    static func copySidecars(from sourceURL: URL, to outputURL: URL) throws {
        try UniversalSourceReader.copyNonWeightSidecars(from: sourceURL, to: outputURL)
        let srcCfg = sourceURL.appending(component: "config.json").resolvingSymlinksInPath()
        let dstCfg = outputURL.appending(component: "config.json")
        let fm = FileManager.default
        if fm.fileExists(atPath: srcCfg.path), !fm.fileExists(atPath: dstCfg.path) {
            try fm.copyItem(at: srcCfg, to: dstCfg)
        }
    }

    static func encodeTensor(
        hfKey: String,
        ggufName: String,
        tensor: MLXArray,
        preset: GGUFKQuantPreset
    ) throws(BasaltError) -> GGUFWriterTensor {
        guard tensor.dtype.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: hfKey, reason: "GGUF export requires floating-point tensor, got \(tensor.dtype)")
        }
        guard (1 ... 4).contains(tensor.ndim), tensor.shape.allSatisfy({ $0 > 0 }) else {
            throw .modelConfigurationInvalid(path: hfKey, reason: "GGUF export requires positive rank 1...4 tensor, got \(tensor.shape)")
        }
        let shape = tensor.shape
        let ggufDims = shape.count == 1 ? shape : Array(shape.reversed())
        let floats = contiguous(tensor.asType(.float32)).asArray(Float.self)
        if let qType = eligibleQuantType(ggufName: ggufName, shape: shape, preset: preset),
           floats.allSatisfy({ $0.isFinite }) {
            let encoded = try GGUFKQuantEncoderCore.encode(floats, as: qType)
            return GGUFWriterTensor(name: ggufName, type: qType, dims: ggufDims, payload: encoded)
        }
        let keepF32 = (shape.count == 1 && tensor.dtype == .float32) || !floats.allSatisfy { Float16($0).isFinite }
        if keepF32 {
            return GGUFWriterTensor(name: ggufName, type: .f32, dims: ggufDims, payload: encodeFloat32LE(floats))
        }
        return GGUFWriterTensor(name: ggufName, type: .f16, dims: ggufDims, payload: encodeFloat16LE(floats))
    }

    static func eligibleQuantType(ggufName: String, shape: [Int], preset: GGUFKQuantPreset) -> GGMLType? {
        guard ggufName.hasSuffix(".weight"), shape.count == 2 else { return nil }
        let lower = ggufName.lowercased()
        if skippedKeyFragments.contains(where: { lower.contains($0) }) { return nil }
        let candidate = preset.profile.tensorType(forName: ggufName)
        guard shape[1].isMultiple(of: candidate.block.elements) else { return nil }
        return candidate
    }

    static func encodeFloat32LE(_ values: [Float]) -> Data {
        var bytes = [UInt8](repeating: 0, count: values.count * 4)
        for (i, v) in values.enumerated() {
            let le = v.bitPattern.littleEndian
            let off = i * 4
            bytes[off] = UInt8(truncatingIfNeeded: le)
            bytes[off + 1] = UInt8(truncatingIfNeeded: le >> 8)
            bytes[off + 2] = UInt8(truncatingIfNeeded: le >> 16)
            bytes[off + 3] = UInt8(truncatingIfNeeded: le >> 24)
        }
        return Data(bytes)
    }

    static func encodeFloat16LE(_ values: [Float]) -> Data {
        var bytes = [UInt8](repeating: 0, count: values.count * 2)
        for (i, v) in values.enumerated() {
            let le = Float16(v).bitPattern.littleEndian
            let off = i * 2
            bytes[off] = UInt8(truncatingIfNeeded: le)
            bytes[off + 1] = UInt8(truncatingIfNeeded: le >> 8)
        }
        return Data(bytes)
    }
}
