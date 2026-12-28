import BasaltCore
import Foundation
import MLX

package enum UzuD4S4Converter {
    package static func convertDirectory(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        let shards = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shards.isEmpty else {
            throw BasaltError.modelNotFound(identifier: sourceURL.path)
        }
        let specMetadata = try buildSpecMetadata(sourceURL: sourceURL, shards: shards)
        guard specMetadata.keys.contains(where: { $0.hasSuffix(".spec") }) else {
            throw BasaltError.modelConfigurationInvalid(
                path: sourceURL.path, reason: "D4S4 requires an eligible projection outside the embedding and output head")
        }
        try prepareConfigAndSidecars(sourceURL: sourceURL, outputURL: outputURL)
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: specMetadata)
        var totalBytes: Int64 = 0
        for (idx, shardName) in shards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, shards.count),
                message: "D4S4 encoding shard \(idx + 1)/\(shards.count)"))
            let arrays = try loadArrays(url: sourceURL.appending(component: shardName))
            for key in arrays.keys.sorted() {
                guard let tensor = arrays[key] else { continue }
                let out = try encodeTensorIfEligible(key: key, tensor: tensor, specMetadata: specMetadata)
                totalBytes += Int64(out.values.reduce(0) { $0 + $1.nbytes })
                try writer.add(out)
            }
        }
        let shardCount = try writer.finish()
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        return (shardCount, actualBytes > 0 ? actualBytes : totalBytes)
    }

    private static func prepareConfigAndSidecars(sourceURL: URL, outputURL: URL) throws {
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: sourceURL, to: outputURL, dtype: .bfloat16)
        let cfgURL = outputURL.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        json["quantization"] = [
            "quant_method": "d4s4",
            "values_per_code": D4S4Constants.valuesPerCode,
            "codebook_size": D4S4Constants.codebookSize,
            "columns_per_ladder_scale": D4S4Constants.columnsPerLadderScale,
            "ladder_size": D4S4Constants.ladderSize,
        ]
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: cfgURL)
    }

    private static func buildSpecMetadata(
        sourceURL: URL,
        shards: [String]
    ) throws(BasaltError) -> [String: String] {
        var meta: [String: String] = ["format": "mlx"]
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let fm = FileManager.default
        for shard in shards {
            guard let url = UzuCheckpointConfigDetector.containedFileURL(sourceURL.appending(component: shard), inside: sourceURL) else {
                throw .modelConfigurationInvalid(path: sourceURL.appending(component: shard).path, reason: "shard symlink escapes checkpoint root")
            }
            let size = (try? fm.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: url, fileSize: size) else {
                continue
            }
            for (key, info) in header.tensors where isEligibleD4S4Weight(key: key, shape: info.shape, dtype: info.dtype) {
                let base = String(key.dropLast(".weight".count))
                let layout = layout(for: base)
                let spec = UzuWeightMatrixSpec.lattice(kind: "d4", layout: layout)
                let encodedData: Data
                do {
                    encodedData = try encoder.encode(spec)
                } catch {
                    throw .modelConfigurationInvalid(path: key, reason: "Failed to encode D4S4 spec: \(error.localizedDescription)")
                }
                if let text = String(data: encodedData, encoding: .utf8) {
                    meta["\(base).spec"] = text
                }
            }
        }
        return meta
    }

    private static func isEligibleD4S4Weight(key: String, shape: [Int], dtype: String) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2 else { return false }
        let upper = dtype.uppercased()
        guard upper == "BF16" || upper == "F16" || upper == "F32" else { return false }
        let cols = shape[1]
        guard shape[0] > 0, cols > 0, cols.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte) else {
            return false
        }
        let lower = key.lowercased()
        let path = String(lower.dropLast(".weight".count))
        guard !CellGemmaQuantizationGuard.isProtectedEmbeddingOrHead(path),
              let leaf = path.split(separator: ".").last,
              !["wte", "token_embedding", "output_embedding", "embed_out"].contains(leaf) else {
            return false
        }
        return !lower.contains("norm") && !lower.contains("router")
    }

    static func layout(for base: String) -> UzuMatrixLayout {
        let lower = base.lowercased()
        let isEmbed = lower.contains("embed") || lower.contains("tok_embeddings")
        return isEmbed && !lower.contains("lm_head") && !lower.contains("output_embedding") ? .inputOutput : .outputInput
    }

    private static func encodeTensorIfEligible(
        key: String,
        tensor: MLXArray,
        specMetadata: [String: String]
    ) throws(BasaltError) -> [String: MLXArray] {
        guard key.hasSuffix(".weight") else {
            let casted = tensor.dtype.isFloatingPoint ? tensor.asType(.bfloat16) : tensor
            return [key: casted]
        }
        let base = String(key.dropLast(".weight".count))
        guard specMetadata["\(base).spec"] != nil, tensor.ndim == 2 else {
            let casted = tensor.dtype.isFloatingPoint ? tensor.asType(.bfloat16) : tensor
            return [key: casted]
        }
        let (rows, cols) = (tensor.dim(0), tensor.dim(1))
        let wf = tensor.asType(.float32)
        eval(wf)
        let quantized = try D4S4MathCore.quantizeRows(wf.asArray(Float.self), rows: rows, columns: cols)
        let ladderF16 = quantized.ladder.map(Float16.init)
        return [
            "\(base).codes": MLXArray(quantized.codes, [rows, cols / D4S4Constants.valuesPerCode]),
            "\(base).row_scales": MLXArray(quantized.rowScales, [rows]),
            "\(base).ladder_indices": MLXArray(quantized.ladderIndices, [rows, cols / D4S4Constants.columnsPerLadderIndexByte]),
            "\(base).ladder": MLXArray(ladderF16, [D4S4Constants.ladderSize]),
            "\(base).table": MLXArray(quantized.table, [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]),
        ]
    }
}
