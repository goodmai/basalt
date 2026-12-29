import BasaltCore
import Foundation
import MLX

package struct MXFP6TensorMeta: Codable, Sendable, Equatable {
    package let rows: Int
    package let cols: Int
    package let format: String
    package let originalDType: String
    package let experts: Int?

    package init(rows: Int, cols: Int, format: MXFP6Format, originalDType: String, experts: Int? = nil) {
        self.rows = rows
        self.cols = cols
        self.format = format.rawValue
        self.originalDType = originalDType
        self.experts = experts
    }
}

extension UniversalModelConverter {
    package static let mxfp6MetadataPrefix = "mxfp6."

    package static func isMXFP6EligibleWeight(
        key: String,
        shape: [Int],
        dtypeString: String
    ) -> Bool {
        guard key.hasSuffix(".weight"), (2 ... 3).contains(shape.count) else { return false }
        let upper = dtypeString.uppercased()
        guard upper == "F16" || upper == "BF16" || upper == "F32" else { return false }
        let lower = key.lowercased()
        let excluded = ["embed_tokens", "wte", "lm_head", "norm", "bias", "conv1d"]
        for token in excluded where lower.contains(token) {
            return false
        }
        return shape.allSatisfy { $0 > 0 } && shape[shape.count - 1].isMultiple(of: MXFP6Constants.blockSize)
    }

    package static func encodeMXFP6Tensor(
        baseKey: String,
        weight: MLXArray,
        format: MXFP6Format
    ) throws(MXFP6Error) -> [String: MLXArray] {
        guard (2 ... 3).contains(weight.ndim) else {
            let r = weight.ndim >= 1 ? weight.dim(0) : 0
            let c = weight.ndim >= 2 ? weight.dim(-1) : 0
            throw .invalidDimensions(rows: r, cols: c)
        }
        if weight.ndim == 2 {
            let buffers = try MXFP6MetalKernels.quantize(weight, format: format)
            return [
                baseKey + ".weight": buffers.packed,
                baseKey + ".scales": buffers.scales,
            ]
        }
        let (experts, rows, cols) = (weight.dim(0), weight.dim(1), weight.dim(2))
        let (flatRows, overflow) = experts.multipliedReportingOverflow(by: rows)
        guard experts > 0, rows > 0, !overflow else {
            throw .invalidDimensions(rows: rows, cols: cols)
        }
        let buffers = try MXFP6MetalKernels.quantize(weight.reshaped([flatRows, cols]), format: format)
        return [
            baseKey + ".weight": buffers.packed.reshaped([experts, rows, buffers.packedRowBytes]),
            baseKey + ".scales": buffers.scales.reshaped([experts, rows, buffers.numBlocksPerRow]),
        ]
    }

    static func convertMXFP6Directory(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        format: MXFP6Format,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        let shardList = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shardList.isEmpty else { throw BasaltError.modelNotFound(identifier: sourceURL.path) }
        if request.calibrationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false {
            throw BasaltError.invalidRequestStructure(
                details: "convert: calibration_text is not supported for \(format.specName):rtn")
        }
        let (specMetadata, sampleKeys, resolvedShards) = try buildMXFP6Metadata(
            sourceURL: sourceURL, shards: shardList, format: format
        )
        let provenance = CalibrationProvenance(
            backend: "mlx-cpu",
            device: "cpu",
            seed: 0,
            calibrationOrderSHA256: CalibrationProvenance.computeOrderSHA256(sampleIdentifiers: sampleKeys),
            recipeSpec: "\(format.specName):rtn"
        )
        var completed = false
        defer { if !completed { removePartialMXFP6Outputs(in: outputURL) } }
        try writeMXFP6ConfigAndSidecars(
            sourceURL: sourceURL, outputURL: outputURL, format: format, provenance: provenance
        )
        let (shardCount, totalBytes) = try writeMXFP6Shards(
            resolvedShards: resolvedShards,
            outputURL: outputURL,
            format: format,
            specMetadata: specMetadata,
            onProgress: onProgress
        )
        completed = true
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        return (shardCount, actualBytes > 0 ? actualBytes : totalBytes)
    }
}

extension UniversalModelConverter {
    fileprivate static func removePartialMXFP6Outputs(in outputURL: URL) {
        let items = (try? FileManager.default.contentsOfDirectory(
            at: outputURL, includingPropertiesForKeys: nil
        )) ?? []
        for item in items where item.lastPathComponent.hasPrefix("part-")
            || item.lastPathComponent == "config.json" {
            try? FileManager.default.removeItem(at: item)
        }
    }

    fileprivate static func writeMXFP6Shards(
        resolvedShards: [URL],
        outputURL: URL,
        format: MXFP6Format,
        specMetadata: [String: String],
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) throws -> (shards: Int, bytesAfter: Int64) {
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: specMetadata)
        var totalBytes: Int64 = 0
        for (idx, resolvedURL) in resolvedShards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, resolvedShards.count),
                message: "MXFP6 (\(format.rawValue)) encoding shard \(idx + 1)/\(resolvedShards.count)"
            ))
            let arrays = try loadArrays(url: resolvedURL)
            for key in arrays.keys.sorted() {
                try Task.checkCancellation()
                guard let tensor = arrays[key] else { continue }
                let out = try encodeMXFP6TensorIfEligible(
                    key: key, tensor: tensor, format: format, specMetadata: specMetadata
                )
                totalBytes += Int64(out.values.reduce(0) { $0 + $1.nbytes })
                try writer.add(out)
            }
            Memory.clearCache()
        }
        return (try writer.finish(), totalBytes)
    }

    fileprivate static func writeMXFP6ConfigAndSidecars(
        sourceURL: URL,
        outputURL: URL,
        format: MXFP6Format,
        provenance: CalibrationProvenance
    ) throws {
        try provenance.validate()
        let srcCfgURL = sourceURL.appending(component: "config.json")
        let srcDType = (try? Data(contentsOf: srcCfgURL))
            .flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any] }
            .flatMap {
                ($0["torch_dtype"] as? String)
                    ?? ($0["dtype"] as? String)
                    ?? (($0["text_config"] as? [String: Any])?["torch_dtype"] as? String)
            }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(
            from: sourceURL, to: outputURL, dtype: .bfloat16
        )
        let cfgURL = outputURL.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        if let srcDType { json["torch_dtype"] = srcDType }
        json["quantization"] = [
            "quant_method": format.configTag,
            "mode": format.configTag,
            "bits": 6,
            "group_size": MXFP6Constants.blockSize,
            "element_format": format.rawValue,
            "scale_dtype": "e8m0",
            "effective_bpw": MXFP6Constants.effectiveBitsPerWeight,
            "provenance": provenance.toJSONDictionary(),
        ]
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: cfgURL)
    }
}

extension UniversalModelConverter {
    fileprivate static func buildMXFP6Metadata(
        sourceURL: URL,
        shards: [String],
        format: MXFP6Format
    ) throws(BasaltError) -> ([String: String], [String], [URL]) {
        var meta: [String: String] = [
            "format": "mlx",
            "mxfp6.element_format": format.rawValue,
            "mxfp6.scale_dtype": "e8m0",
        ]
        var keys: [String] = []
        var resolvedShards: [URL] = []
        resolvedShards.reserveCapacity(shards.count)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for shard in shards {
            guard !Task.isCancelled else {
                throw .modelConfigurationInvalid(path: shard, reason: "conversion cancelled")
            }
            let shardURL = sourceURL.appending(component: shard)
            guard HubPathContainment.isContainedOrHubBlob(shardURL, under: sourceURL) else {
                throw .modelConfigurationInvalid(path: shardURL.path, reason: "shard symlink escapes checkpoint root")
            }
            let resolved = shardURL.resolvingSymlinksInPath()
            resolvedShards.append(resolved)
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else {
                throw .weightsCorrupted(path: shardURL.path, reason: "unable to read safetensors header")
            }
            for key in header.tensors.keys.sorted() {
                keys.append(key)
                if let entry = try mxfp6HeaderMeta(
                    key: key, info: header.tensors[key], format: format, encoder: encoder
                ) {
                    meta[entry.0] = entry.1
                }
            }
        }
        return (meta, keys.sorted(), resolvedShards)
    }

    private static func mxfp6HeaderMeta(
        key: String,
        info: ModelInspector.Tensor?,
        format: MXFP6Format,
        encoder: JSONEncoder
    ) throws(BasaltError) -> (String, String)? {
        guard let info,
              isMXFP6EligibleWeight(key: key, shape: info.shape, dtypeString: info.dtype) else {
            return nil
        }
        let base = String(key.dropLast(".weight".count))
        let is3D = info.shape.count == 3
        let tensorMeta = MXFP6TensorMeta(
            rows: is3D ? info.shape[1] : info.shape[0],
            cols: is3D ? info.shape[2] : info.shape[1],
            format: format,
            originalDType: normalizedMXFP6DType(info.dtype),
            experts: is3D ? info.shape[0] : nil
        )
        guard let encoded = try? encoder.encode(tensorMeta),
              let text = String(data: encoded, encoding: .utf8) else {
            throw .modelConfigurationInvalid(path: key, reason: "failed to encode MXFP6 metadata")
        }
        return (mxfp6MetadataPrefix + base, text)
    }

    private static func normalizedMXFP6DType(_ raw: String) -> String {
        switch raw.uppercased() {
        case "F16": "float16"
        case "F32": "float32"
        default: "bfloat16"
        }
    }

    private static func encodeMXFP6TensorIfEligible(
        key: String,
        tensor: MLXArray,
        format: MXFP6Format,
        specMetadata: [String: String]
    ) throws(BasaltError) -> [String: MLXArray] {
        guard key.hasSuffix(".weight") else { return [key: tensor] }
        let base = String(key.dropLast(".weight".count))
        guard specMetadata[mxfp6MetadataPrefix + base] != nil else {
            return [key: tensor]
        }
        do throws(MXFP6Error) {
            return try encodeMXFP6Tensor(baseKey: base, weight: tensor, format: format)
        } catch {
            throw .weightsCorrupted(path: key, reason: error.localizedDescription)
        }
    }
}
