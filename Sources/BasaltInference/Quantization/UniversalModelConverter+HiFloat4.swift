import BasaltCore
import Foundation
import MLX

extension UniversalModelConverter {
    static func convertHiFloat4Directory(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        let shardList = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shardList.isEmpty else {
            throw BasaltError.modelNotFound(identifier: sourceURL.path)
        }
        if request.calibrationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false {
            throw BasaltError.invalidRequestStructure(
                details: "convert: Fisher sensitivity calibration is not yet wired for hifloat4; omit calibration_text for hifloat4:rtn")
        }
        let (specMetadata, sampleKeys, resolvedShards) = try buildHiFloat4Metadata(sourceURL: sourceURL, shards: shardList)
        let provenance = CalibrationProvenance(
            backend: "mlx-cpu",
            device: "cpu",
            seed: 0,
            calibrationOrderSHA256: CalibrationProvenance.computeOrderSHA256(sampleIdentifiers: sampleKeys),
            recipeSpec: "hifloat4:rtn"
        )
        var completed = false
        defer {
            if !completed {
                let items = (try? FileManager.default.contentsOfDirectory(at: outputURL, includingPropertiesForKeys: nil)) ?? []
                for item in items where item.lastPathComponent.hasPrefix("part-") || item.lastPathComponent == "config.json" {
                    try? FileManager.default.removeItem(at: item)
                }
            }
        }
        try writeHiFloat4ConfigAndSidecars(sourceURL: sourceURL, outputURL: outputURL, provenance: provenance)
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: specMetadata)
        var totalBytes: Int64 = 0
        for (idx, resolvedURL) in resolvedShards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, resolvedShards.count),
                message: "HiFloat4 encoding shard \(idx + 1)/\(resolvedShards.count)"
            ))
            let arrays = try loadArrays(url: resolvedURL)
            for key in arrays.keys.sorted() {
                try Task.checkCancellation()
                guard let tensor = arrays[key] else { continue }
                let out = try encodeHiFloat4TensorIfEligible(key: key, tensor: tensor, specMetadata: specMetadata)
                totalBytes += Int64(out.values.reduce(0) { $0 + $1.nbytes })
                try writer.add(out)
            }
            Memory.clearCache()
        }
        let shardCount = try writer.finish()
        completed = true
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        return (shardCount, actualBytes > 0 ? actualBytes : totalBytes)
    }

    private static func writeHiFloat4ConfigAndSidecars(
        sourceURL: URL,
        outputURL: URL,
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
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: sourceURL, to: outputURL, dtype: .bfloat16)
        let cfgURL = outputURL.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        if let srcDType { json["torch_dtype"] = srcDType }
        json["quantization"] = [
            "quant_method": "hifloat4",
            "mode": "hifloat4",
            "bits": 4,
            "group1_size": HiFloat4Config.defaultGroup1Size,
            "group2_size": HiFloat4Config.defaultGroup2Size,
            "provenance": provenance.toJSONDictionary(),
        ]
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: cfgURL)
    }
}

extension UniversalModelConverter {
    fileprivate static func buildHiFloat4Metadata(
        sourceURL: URL,
        shards: [String]
    ) throws(BasaltError) -> ([String: String], [String], [URL]) {
        var meta: [String: String] = ["format": "mlx"]
        var keys: [String] = []
        var resolvedShards: [URL] = []
        resolvedShards.reserveCapacity(shards.count)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for shard in shards {
            guard !Task.isCancelled else { throw .modelConfigurationInvalid(path: shard, reason: "conversion cancelled") }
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
                if let entry = try encodeHeaderMetaIfEligible(key: key, info: header.tensors[key], encoder: encoder) {
                    meta[entry.0] = entry.1
                }
            }
        }
        return (meta, keys.sorted(), resolvedShards)
    }

    private static func encodeHeaderMetaIfEligible(
        key: String,
        info: ModelInspector.Tensor?,
        encoder: JSONEncoder
    ) throws(BasaltError) -> (String, String)? {
        guard let info,
              FisherQuantHiFloat4MLX.isEligibleWeight(key: key, shape: info.shape, dtypeString: info.dtype) else {
            return nil
        }
        let base = String(key.dropLast(".weight".count))
        let is3D = info.shape.count == 3
        let cols = is3D ? info.shape[2] : info.shape[1]
        let paddedCols: Int
        do throws(FisherQuantError) {
            paddedCols = try FisherQuantHiFloat4Core.paddedColumnCount(
                columns: cols, group1Size: HiFloat4Config.defaultGroup1Size)
        } catch {
            throw .modelConfigurationInvalid(path: key, reason: error.localizedDescription)
        }
        let layout = HiFloat4Layout(
            experts: is3D ? info.shape[0] : 1,
            originalRows: is3D ? info.shape[1] : info.shape[0],
            originalColumns: cols,
            paddedColumns: paddedCols,
            group1Size: HiFloat4Config.defaultGroup1Size,
            group2Size: HiFloat4Config.defaultGroup2Size
        )
        let tensorMeta = HiFloat4TensorMeta(layout: layout, originalDType: normalizedDTypeTag(info.dtype), is3D: is3D)
        guard let encoded = try? encoder.encode(tensorMeta),
              let text = String(data: encoded, encoding: .utf8) else {
            throw .modelConfigurationInvalid(path: key, reason: "failed to encode HiFloat4 metadata")
        }
        return (FisherQuantHiFloat4MLX.metadataPrefix + base, text)
    }

    private static func normalizedDTypeTag(_ raw: String) -> String {
        switch raw.uppercased() {
        case "F16": "float16"
        case "F32": "float32"
        default: "bfloat16"
        }
    }

    fileprivate static func encodeHiFloat4TensorIfEligible(
        key: String,
        tensor: MLXArray,
        specMetadata: [String: String]
    ) throws(BasaltError) -> [String: MLXArray] {
        guard key.hasSuffix(".weight") else { return [key: tensor] }
        let base = String(key.dropLast(".weight".count))
        guard specMetadata[FisherQuantHiFloat4MLX.metadataPrefix + base] != nil else {
            return [key: tensor]
        }
        do throws(FisherQuantError) {
            return try FisherQuantHiFloat4MLX.encodeWeight(baseKey: base, weight: tensor).arrays
        } catch {
            throw .weightsCorrupted(path: key, reason: error.localizedDescription)
        }
    }
}
