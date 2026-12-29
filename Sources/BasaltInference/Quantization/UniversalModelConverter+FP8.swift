import BasaltCore
import Foundation
import MLX

package enum FP8ExportMode: String, Sendable, Equatable, CaseIterable {
    case fp8E4M3 = "fp8_e4m3"
    case fp8E5M2 = "fp8_e5m2"
    case mxfp8 = "mxfp8"

    package var format: FP8Format {
        switch self {
        case .fp8E4M3, .mxfp8: .e4m3fn
        case .fp8E5M2: .e5m2
        }
    }

    package var isMXFP8: Bool { self == .mxfp8 }

    package var quantMethodName: String {
        isMXFP8 ? "mxfp8" : "fp8"
    }

    package var effectiveBitsPerWeight: Double {
        isMXFP8 ? 8.25 : 8.0
    }
}

package struct FP8ExportRequest: Sendable, Equatable {
    package let mode: FP8ExportMode
    package let granularity: FP8ScaleGranularity
    package let sourceURL: URL
    package let outputURL: URL

    package init(
        mode: FP8ExportMode,
        granularity: FP8ScaleGranularity = .perChannel,
        sourceURL: URL,
        outputURL: URL
    ) {
        self.mode = mode
        self.granularity = granularity
        self.sourceURL = sourceURL
        self.outputURL = outputURL
    }
}

extension UniversalModelConverter {
    private static let fp8IgnoredKeyFragments = [
        "embed_tokens",
        "lm_head",
        "norm",
        "layernorm",
        "conv1d",
    ]

    package static func isEligibleForFP8Quantization(
        key: String,
        shape: [Int],
        dtype: DType,
        mode: FP8ExportMode
    ) -> Bool {
        guard key.hasSuffix(".weight"),
              (2 ... 3).contains(shape.count),
              shape.allSatisfy({ $0 > 0 }),
              dtype.isFloatingPoint else {
            return false
        }
        let lowered = key.lowercased()
        if fp8IgnoredKeyFragments.contains(where: { lowered.contains($0) }) {
            return false
        }
        if mode.isMXFP8 && !shape[shape.count - 1].isMultiple(of: FP8CodecCore.mxfp8BlockSize) {
            return false
        }
        return true
    }

    package static func buildFP8QuantizationConfig(
        mode: FP8ExportMode,
        granularity: FP8ScaleGranularity,
        ignoredModules: [String] = []
    ) -> [String: Any] {
        var config: [String: Any] = [
            "quant_method": mode.quantMethodName,
            "fmt": mode.format.hfFormatName,
            "activation_scheme": "dynamic",
            "bits": 8,
            "scale_granularity": mode.isMXFP8 ? "block32" : granularity.rawValue,
        ]
        if mode.isMXFP8 {
            config["mode"] = "mxfp8"
            config["group_size"] = FP8CodecCore.mxfp8BlockSize
            config["weight_block_size"] = [1, FP8CodecCore.mxfp8BlockSize]
        }
        if !ignoredModules.isEmpty {
            config["modules_to_not_convert"] = ignoredModules.sorted()
        }
        return config
    }

    package static func encodeFP8Weight(
        key: String,
        weight: MLXArray,
        mode: FP8ExportMode,
        granularity: FP8ScaleGranularity = .perChannel
    ) throws(BasaltError) -> (arrays: [String: MLXArray], quantized: Bool) {
        guard isEligibleForFP8Quantization(key: key, shape: weight.shape, dtype: weight.dtype, mode: mode) else {
            return ([key: weight], false)
        }
        let leading = Array(weight.shape.dropLast())
        let (rows, rowOverflow) = weight.ndim == 3
            ? weight.dim(0).multipliedReportingOverflow(by: weight.dim(1))
            : (partialValue: weight.dim(0), overflow: false)
        guard !rowOverflow else {
            throw .weightsCorrupted(path: key, reason: "FP8 tensor shape \(weight.shape) overflows row count")
        }
        let cols = weight.dim(-1)
        let host = contiguous(weight.asType(.float32)).asArray(Float.self)
        let stem = String(key.dropLast(".weight".count))
        do throws(FP8CodecError) {
            if mode.isMXFP8 {
                let q = try FP8CodecCore.quantizeMXFP8(host, rows: rows, cols: cols, format: mode.format)
                return ([
                    key: MLXArray(q.codes, weight.shape),
                    stem + ".weight_scale_inv": MLXArray(q.e8m0Scales, leading + [q.blocksPerRow]),
                ], true)
            }
            let q: FP8QuantizedMatrix = switch granularity {
            case .perTensor:
                try FP8CodecCore.quantizePerTensor(host, rows: rows, cols: cols, format: mode.format)
            case .perChannel:
                try FP8CodecCore.quantizePerChannel(host, rows: rows, cols: cols, format: mode.format)
            }
            let scaleShape = granularity == .perTensor ? [1] : leading + [1]
            return ([
                key: MLXArray(q.codes, weight.shape),
                stem + ".weight_scale": MLXArray(q.scales, scaleShape),
            ], true)
        } catch {
            throw .weightsCorrupted(path: key, reason: "FP8 encode failed: \(error)")
        }
    }

    package static func encodeFP8WeightsInMemory(
        _ weights: [String: MLXArray],
        mode: FP8ExportMode,
        granularity: FP8ScaleGranularity = .perChannel
    ) throws(BasaltError) -> (weights: [String: MLXArray], quantizedCount: Int, skippedKeys: [String]) {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count * 2)
        var quantizedCount = 0
        var skipped: [String] = []
        for key in weights.keys.sorted() {
            guard let tensor = weights[key] else { continue }
            let encoded = try encodeFP8Weight(key: key, weight: tensor, mode: mode, granularity: granularity)
            for (k, v) in encoded.arrays { out[k] = v }
            if encoded.quantized {
                quantizedCount += 1
            } else {
                skipped.append(key)
            }
        }
        return (out, quantizedCount, skipped)
    }
}

extension UniversalModelConverter {
    static func encodeFP8OrMXFP6Target(
        request: ModelConversionRequest,
        workingSource: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        switch request.target {
        case .fp8(let fmt, let gran):
            let req = FP8ExportRequest(mode: fmt == .e5m2 ? .fp8E5M2 : .fp8E4M3, granularity: gran, sourceURL: workingSource, outputURL: outputURL)
            return try await convertFP8Directory(request: req, onProgress: onProgress)
        case .mxfp8:
            let req = FP8ExportRequest(mode: .mxfp8, sourceURL: workingSource, outputURL: outputURL)
            return try await convertFP8Directory(request: req, onProgress: onProgress)
        case .mxfp6(let fmt):
            return try await convertMXFP6Directory(request: request, sourceURL: workingSource, outputURL: outputURL, format: fmt, onProgress: onProgress)
        default:
            throw BasaltError.invalidRequestStructure(details: "convert: unexpected non-FP8/MXFP6 target \(request.target.specString)")
        }
    }

    package static func convertFP8Directory(
        request: FP8ExportRequest,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void = { _ in }
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: request.sourceURL, output: request.outputURL)
        let shardList = UniversalSourceReader.shardNames(in: request.sourceURL)
        guard !shardList.isEmpty else {
            throw BasaltError.modelNotFound(identifier: request.sourceURL.path)
        }
        let resolvedShards = try resolveFP8Shards(sourceURL: request.sourceURL, shardNames: shardList)
        var completed = false
        defer {
            if !completed {
                let items = (try? FileManager.default.contentsOfDirectory(at: request.outputURL, includingPropertiesForKeys: nil)) ?? []
                for item in items where item.lastPathComponent.hasPrefix("part-") || item.lastPathComponent == "config.json" {
                    try? FileManager.default.removeItem(at: item)
                }
            }
        }
        let metadata = ["format": "mlx", "basalt_fp8_mode": request.mode.rawValue]
        var writer = ShardWriter(directory: request.outputURL, maxBytes: 5 << 30, metadata: metadata)
        var totalBytes: Int64 = 0
        var skipped: Set<String> = []
        try FileManager.default.createDirectory(at: request.outputURL, withIntermediateDirectories: true)
        for (idx, shardURL) in resolvedShards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, resolvedShards.count),
                message: "\(request.mode.rawValue) encoding shard \(idx + 1)/\(resolvedShards.count)"
            ))
            let arrays = try loadArrays(url: shardURL)
            for key in arrays.keys.sorted() {
                try Task.checkCancellation()
                guard let tensor = arrays[key] else { continue }
                let encoded = try encodeFP8Weight(key: key, weight: tensor, mode: request.mode, granularity: request.granularity)
                if !encoded.quantized && key.hasSuffix(".weight") {
                    skipped.insert(String(key.dropLast(".weight".count)))
                }
                for value in encoded.arrays.values { totalBytes += Int64(value.nbytes) }
                try writer.add(encoded.arrays)
            }
            Memory.clearCache()
        }
        let shardCount = try writer.finish()
        try writeFP8ConfigAndSidecars(request: request, ignoredModules: Array(skipped))
        completed = true
        let actualBytes = UniversalSourceReader.directoryWeightBytes(request.outputURL)
        return (shardCount, actualBytes > 0 ? actualBytes : totalBytes)
    }

    private static func resolveFP8Shards(
        sourceURL: URL,
        shardNames: [String]
    ) throws(BasaltError) -> [URL] {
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

    private static func writeFP8ConfigAndSidecars(
        request: FP8ExportRequest,
        ignoredModules: [String]
    ) throws {
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(
            from: request.sourceURL,
            to: request.outputURL,
            dtype: .bfloat16
        )
        let cfgURL = request.outputURL.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        json["quantization_config"] = buildFP8QuantizationConfig(
            mode: request.mode,
            granularity: request.granularity,
            ignoredModules: ignoredModules
        )
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: cfgURL)
    }
}
