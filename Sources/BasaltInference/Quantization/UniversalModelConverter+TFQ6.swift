import BasaltCore
import Foundation
import MLX
import MLXNN

extension UniversalModelConverter {
    static func validateTFQAndHiFloat4Targets(request: ModelConversionRequest) throws {
        if case .tfq = request.target {
            guard request.containerFormat == .safetensors else {
                throw BasaltError.invalidRequestStructure(details: "convert: tfq target requires safetensors output format")
            }
            guard !request.macaqRefine else {
                throw BasaltError.invalidRequestStructure(details: "convert: macaq refinement is not supported for tfq target")
            }
            return
        }
        if case .ggufKQuant = request.target {
            guard request.containerFormat == .safetensors else {
                throw BasaltError.invalidRequestStructure(details: "convert: gguf k-quant target writes model.gguf directly and only accepts the default container selector (not bslt/strata)")
            }
            guard !request.macaqRefine else {
                throw BasaltError.invalidRequestStructure(details: "convert: macaq refinement is not supported for gguf k-quant target")
            }
            return
        }
        guard request.target == .hiFloat4 else { return }
        guard request.containerFormat == .safetensors else {
            throw BasaltError.invalidRequestStructure(details: "convert: hifloat4 target requires safetensors output format")
        }
        guard !request.macaqRefine else {
            throw BasaltError.invalidRequestStructure(details: "convert: macaq refinement is not supported for hifloat4 target")
        }
        if request.calibrationText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false {
            throw BasaltError.invalidRequestStructure(
                details: "convert: Fisher sensitivity calibration is not yet wired for hifloat4; omit calibration_text for hifloat4:rtn")
        }
    }

    static func convertTFQ6Directory(
        request: ModelConversionRequest,
        rateX2: Int,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        _ = try TFQ6RateSpec.spec(forRateX2: rateX2)
        let shardList = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shardList.isEmpty else {
            throw BasaltError.modelNotFound(identifier: sourceURL.path)
        }
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        try UniversalSourceReader.copyNonWeightSidecars(from: sourceURL, to: outputURL)
        let equilibrate = (request.recipe ?? "rtn").lowercased() == QuantizationRecipe.sinq.rawValue
        let srcCfg = ModelCache.config(at: sourceURL)
        let srcQuant = (srcCfg?["quantization"] as? [String: Any]) ?? (srcCfg?["quantization_config"] as? [String: Any])
        var state = TFQ6ConvertState(
            rateX2: rateX2,
            equilibrate: equilibrate,
            outputURL: outputURL,
            companions: ShardCompanions(shards: shardList.map { sourceURL.appending(component: $0) }),
            residualWriter: ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        )
        for (sIdx, name) in shardList.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: sIdx + 1,
                total: max(1, shardList.count),
                message: String(format: "TFQ6 (%.1f bpw) encoding shard %d/%d", Double(rateX2) * 0.5, sIdx + 1, shardList.count)
            ))
            let shardURL = sourceURL.appending(component: name)
            try processTFQ6Shard(shardURL: shardURL, srcQuant: srcQuant, state: &state)
            state.companions.clearCache()
            Memory.clearCache()
        }
        let tfqShardCount = try finishTFQ6Shards(state: &state)
        let residualShards = try state.residualWriter.finish()
        let meanSNR = state.snrCount > 0 ? (state.snrSum / Double(state.snrCount)) : 0
        try writeTFQ6Config(.init(
            sourceURL: sourceURL, outputURL: outputURL, rateX2: rateX2,
            equilibrate: equilibrate, residualHasQuant: state.residualHasQuant,
            residualOverrides: state.residualOverrides, pleBits: state.pleBits, meanSNR: meanSNR,
            moeManifest: state.moeManifest, tensorNameMap: state.tensorNameMap
        ))
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        return (tfqShardCount + residualShards, actualBytes > 0 ? actualBytes : state.totalBytes)
    }

    private static func processTFQ6Shard(
        shardURL: URL,
        srcQuant: [String: Any]?,
        state: inout TFQ6ConvertState
    ) throws {
        let arrays = try loadArrays(url: shardURL)
        for key in arrays.keys.sorted() where !isTFQ6CompanionKey(key) {
            try Task.checkCancellation()
            guard let raw = arrays[key] else { continue }
            let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            let (dense, isQuantizedSource) = try dequantizeForTFQ6(
                .init(key: key, base: base, tensor: raw, arrays: arrays, shardURL: shardURL, srcQuant: srcQuant),
                companions: &state.companions
            )
            try emitTFQ6Tensor(key: key, base: base, raw: raw, dense: dense, isQuantizedSource: isQuantizedSource, state: &state)
        }
    }

    private static func emitTFQ6Tensor(
        key: String, base: String, raw: MLXArray, dense: MLXArray,
        isQuantizedSource: Bool, state: inout TFQ6ConvertState
    ) throws {
        if isTFQ6ResidualEmbedding(base: base, tensor: dense, key: key) {
            let shrink = state.shouldShrinkPLE && base.contains("ngram_embedding")
            let (out, bitsUsed, groupUsed) = writeResidualEmbedding(
                base: base, key: key, weight: dense, shrinkPLE: shrink, pleBits: state.pleBits
            )
            if out.count > 1 {
                state.residualHasQuant = true
                if bitsUsed != 4 || groupUsed != 64 {
                    state.residualOverrides[base] = ["bits": bitsUsed, "group_size": groupUsed]
                }
            }
            state.totalBytes += Int64(out.values.reduce(0) { $0 + $1.nbytes })
            try state.residualWriter.add(out)
            return
        }
        guard key.hasSuffix(".weight"), isTFQ6EligibleLinear(base: base, tensor: dense) else {
            let outVal = isQuantizedSource && key.hasSuffix(".weight") ? dense.asType(.bfloat16) : raw
            try state.residualWriter.add([key: outVal])
            state.totalBytes += Int64(outVal.nbytes)
            return
        }
        try encodeTFQ6Linear(key: key, base: base, dense: dense, state: &state)
    }
}
