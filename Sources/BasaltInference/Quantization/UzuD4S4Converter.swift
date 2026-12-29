import BasaltCore
import Foundation
import MLX

package enum UzuD4S4Converter {
    private static let protectedLeaves: Set<String> = [
        "wte", "token_embedding", "output_embedding", "embed_out",
        "gate", "shared_expert_gate", "router",
        "in_proj_a", "in_proj_b", "in_proj_ba", "dt_proj", "x_proj",
        "conv1d", "pos_embed", "patch_embed",
        "prediction_coefs", "correction_coefs",
    ]

    private static let protectedSegments: [String] = [
        "embed", "norm", "router", "vision", "visual", "audio",
        "conv1d", "per_layer_inputs", "altup",
    ]

    package static func convertDirectory(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        let (workingSource, stagingURL) = try await resolveDenseWorkingSource(
            sourceURL: sourceURL, onProgress: onProgress)
        defer { if let stagingURL { try? FileManager.default.removeItem(at: stagingURL) } }
        let shards = UniversalSourceReader.shardNames(in: workingSource)
        guard !shards.isEmpty else {
            throw BasaltError.modelNotFound(identifier: workingSource.path)
        }
        let specMetadata = try buildSpecMetadata(sourceURL: workingSource, shards: shards)
        guard specMetadata.keys.contains(where: { $0.hasSuffix(".spec") }) else {
            throw BasaltError.modelConfigurationInvalid(
                path: sourceURL.path, reason: "D4S4 requires an eligible projection outside the embedding and output head")
        }
        var calibrated = try await D4S4HessianEncoder.calibrateDirectory(
            workingSource: workingSource,
            specMetadata: specMetadata,
            calibrationText: request.calibrationText,
            onProgress: onProgress)
        try prepareConfigAndSidecars(sourceURL: workingSource, outputURL: outputURL)
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: specMetadata)
        var totalBytes: Int64 = 0
        for (idx, shardName) in shards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, shards.count),
                message: "D4S4 encoding shard \(idx + 1)/\(shards.count)"))
            let arrays = try loadArrays(url: workingSource.appending(component: shardName))
            for key in arrays.keys.sorted() {
                guard let tensor = arrays[key] else { continue }
                let out: [String: MLXArray]
                if key.hasSuffix(".weight"),
                   let payload = calibrated.removeValue(forKey: String(key.dropLast(".weight".count))) {
                    out = payload.serialized(base: String(key.dropLast(".weight".count)))
                } else {
                    out = try await encodeTensorIfEligible(key: key, tensor: tensor, specMetadata: specMetadata)
                }
                totalBytes += Int64(out.values.reduce(0) { $0 + $1.nbytes })
                try writer.add(out)
            }
        }
        let shardCount = try writer.finish()
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        return (shardCount, actualBytes > 0 ? actualBytes : totalBytes)
    }

    private static func resolveDenseWorkingSource(
        sourceURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (working: URL, staging: URL?) {
        let detected = try UniversalSourceReader.detect(at: sourceURL)
        guard detected.requiresCanonicalDecode || !detected.format.hasPrefix("dense:") else {
            return (sourceURL, nil)
        }
        let staged = FileManager.default.temporaryDirectory
            .appending(component: "basalt-d4s4-src-\(UUID().uuidString)")
        onProgress(.init(
            phase: "decoding",
            completed: 0,
            total: 1,
            message: "Dequantizing \(detected.format) source for D4S4 encoding"))
        do {
            _ = try await UniversalSourceReader.exportCanonicalDense(from: sourceURL, to: staged, dtype: .bfloat16)
            return (staged, staged)
        } catch {
            try? FileManager.default.removeItem(at: staged)
            throw error
        }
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
                let spec = UzuWeightMatrixSpec.d4s4(layout: layout)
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
}

extension UzuD4S4Converter {
    package static func isEligibleD4S4Weight(key: String, shape: [Int], dtype: String) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2 else { return false }
        let upper = dtype.uppercased()
        guard upper == "BF16" || upper == "F16" || upper == "F32" else { return false }
        let cols = shape[1]
        guard shape[0] > 0, cols > 0, cols.isMultiple(of: D4S4Constants.columnsPerLadderIndexByte) else {
            return false
        }
        let lower = key.lowercased()
        let path = String(lower.dropLast(".weight".count))
        let parts = path.split(separator: ".").map(String.init)
        guard !CellGemmaQuantizationGuard.isProtectedEmbeddingOrHead(path),
              let leaf = parts.last,
              !protectedLeaves.contains(leaf) else {
            return false
        }
        return !parts.contains { part in
            (part == "conv" && leaf != "in_proj" && leaf != "out_proj")
                || protectedSegments.contains { part.contains($0) }
        }
    }

    static func layout(for base: String) -> UzuMatrixLayout {
        let lower = base.lowercased()
        let isEmbed = lower.contains("embed") || lower.contains("tok_embeddings")
        return isEmbed && !lower.contains("lm_head") && !lower.contains("output_embedding") ? .inputOutput : .outputInput
    }

    private static func preservedDenseTensor(_ tensor: MLXArray, key: String) -> MLXArray {
        let lower = key.lowercased()
        if lower.hasSuffix(".a_log") {
            return tensor.dtype == .float32 ? tensor : tensor.asType(.float32)
        }
        return tensor.dtype.isFloatingPoint ? tensor.asType(.bfloat16) : tensor
    }

    private static func encodeTensorIfEligible(
        key: String,
        tensor: MLXArray,
        specMetadata: [String: String]
    ) async throws -> [String: MLXArray] {
        guard key.hasSuffix(".weight") else {
            return [key: preservedDenseTensor(tensor, key: key)]
        }
        let base = String(key.dropLast(".weight".count))
        guard specMetadata["\(base).spec"] != nil, tensor.ndim == 2 else {
            return [key: preservedDenseTensor(tensor, key: key)]
        }
        let (rows, cols) = (tensor.dim(0), tensor.dim(1))
        let signs = D4S4MathCore.hadamardSigns(columns: cols, seedKey: base)
        let factors = MLXArray(signs, [cols]).asType(.bfloat16)
        let wf = tensor.asType(.float32)
        let rotated = FusedKroneckerRHT.blockHadamardForward(
            wf, signs: factors, blockSize: D4S4Constants.hadamardBlockSize)
        eval(rotated)
        let quantized = try await D4S4MathCore.quantizeRowBlocks(rotated.asArray(Float.self), rows: rows, columns: cols)
        let ladderF16 = quantized.ladder.map(Float16.init)
        return [
            "\(base).codes": MLXArray(quantized.codes, [rows, cols / D4S4Constants.valuesPerCode]),
            "\(base).row_scales": MLXArray(quantized.rowScales, [rows]),
            "\(base).ladder_indices": MLXArray(quantized.ladderIndices, [rows, cols / D4S4Constants.columnsPerLadderIndexByte]),
            "\(base).ladder": MLXArray(ladderF16, [D4S4Constants.ladderSize]),
            "\(base).table": MLXArray(quantized.table, [D4S4Constants.codebookSize, D4S4Constants.valuesPerCode]),
            "\(base).output_hadamard_factors": factors,
        ]
    }
}
