import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    static func executePackagedConversion(
        request: ModelConversionRequest,
        outputURL: URL,
        runBody: (URL) async throws -> ModelConversionResult
    ) async throws -> ModelConversionResult {
        let effectiveContainer = try preflightContainerAndOutput(request: request, outputURL: outputURL)
        let effectiveOut: URL
        var stageDir: URL?
        if effectiveContainer == .bslt || effectiveContainer == .strata {
            let stage = FileManager.default.temporaryDirectory.appending(path: "basalt-pkg-stage-\(UUID().uuidString)")
            stageDir = stage
            effectiveOut = stage
        } else {
            effectiveOut = outputURL
        }
        defer {
            if let stageDir { try? FileManager.default.removeItem(at: stageDir) }
        }
        return try await runBody(effectiveOut)
    }

    static func finalizePackagedOutputIfNeeded(
        stagedDir: URL,
        sourceURL: URL,
        to outputURL: URL,
        request: ModelConversionRequest,
        innerResult: ModelConversionResult,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) throws -> ModelConversionResult {
        let effectiveContainer = try effectiveContainerFormat(for: request, outputURL: outputURL)
        switch effectiveContainer {
        case .safetensors:
            return innerResult
        case .bslt:
            return try packageDirectoryAsBSLT(
                from: stagedDir, sourceURL: sourceURL, to: outputURL,
                request: request, innerResult: innerResult, onProgress: onProgress)
        case .strata:
            return try packageDirectoryAsStrata(
                from: stagedDir, sourceURL: sourceURL, to: outputURL,
                request: request, innerResult: innerResult, onProgress: onProgress)
        }
    }

    static func encodeStrataSKTarget(
        request: ModelConversionRequest,
        bpw: Double,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try validateStrataOutputDirectory(source: workingSource, output: outputURL)
        onProgress(.init(phase: "quantizing", completed: 2, total: 4, message: String(format: "Encoding Strata S_K (%.2f bpw + FWHT-128)", bpw)))
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        try UniversalSourceReader.copyNonWeightSidecars(from: workingSource, to: outputURL)
        try writeStrataConfigMetadata(from: workingSource, to: outputURL, bpw: bpw)
        let code = StrataSKContainerFile.selectSKCode(forBPW: bpw)
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var totalBytes: Int64 = 0
        for shard in UniversalSourceReader.shardNames(in: workingSource) {
            let arrays = try loadArrays(url: workingSource.appending(component: shard))
            try Task.checkCancellation()
            try StrataSKWeightValidator.validateShard(arrays)
            for key in arrays.keys.sorted() {
                guard let arr = arrays[key] else { continue }
                let encoded = request.containerFormat == .strata
                    ? arr
                    : encodeOrPassThroughStrataTensor(arr, key: key, code: code)
                eval(encoded)
                totalBytes += Int64(encoded.nbytes)
                try writer.add([key: encoded])
            }
        }
        let shards = try writer.finish()
        return (shards, totalBytes)
    }

    static func packageDirectoryAsStrata(
        from stagedDir: URL,
        sourceURL: URL,
        to outputURL: URL,
        request: ModelConversionRequest,
        innerResult: ModelConversionResult,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) throws -> ModelConversionResult {
        onProgress(.init(phase: "packaging_strata", completed: 4, total: 4, message: "Writing .strata v1.1 S_K container"))
        var arrays: [String: MLXArray] = [:]
        for shard in UniversalSourceReader.shardNames(in: stagedDir) {
            for (k, v) in try loadArrays(url: stagedDir.appending(component: shard)) {
                guard arrays.updateValue(v, forKey: k) == nil else {
                    throw BasaltError.weightsCorrupted(path: k, reason: "duplicate tensor across Strata shards")
                }
            }
        }
        let bpw = request.target.effectiveBitsPerWeight
        let code = StrataSKContainerFile.selectSKCode(forBPW: bpw)
        var trunkData = Data()
        var descriptors: [StrataSKTrunkTensorDescriptor] = []
        for name in arrays.keys.sorted() {
            guard let arr = arrays[name] else { continue }
            try Task.checkCancellation()
            let (payload, formatName, rotated) = try packTrunkTensor(arr, key: name, target: request.target, code: code)
            let desc = StrataSKTrunkTensorDescriptor(
                name: name, format: formatName, shape: arr.shape,
                offset: trunkData.count, bytes: payload.count, rotated: rotated)
            trunkData.append(payload)
            descriptors.append(desc)
        }
        let sidecars = collectStrataSidecars(stagedDir: stagedDir, sourceURL: sourceURL)
        let manifest = StrataSKManifest(
            architecture: nil, targetBPW: bpw, hasSxd: true, denseRot: true,
            trunkTensors: descriptors, sidecars: sidecars)
        let strataURL = try prepareStrataDestination(from: stagedDir, to: outputURL)
        try StrataSKContainerFile.write(manifest: manifest, trunkData: trunkData, to: strataURL)
        let fileSize = (try? FileManager.default.attributesOfItem(atPath: strataURL.resolvingSymlinksInPath().path)[.size] as? Int64) ?? Int64(trunkData.count)
        return ModelConversionResult(
            outputId: innerResult.outputId,
            bytesBefore: innerResult.bytesBefore,
            bytesAfter: fileSize,
            shards: 1,
            pvTune: innerResult.pvTune,
            audit: innerResult.audit)
    }
}
