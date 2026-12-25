import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    private struct ExtendedExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
        let inferredSmoothQuant: Bool
        var emittedKeys: Set<String> = []

        mutating func emit(key: String, tensor: MLXArray, consumed: Int) throws {
            guard emittedKeys.insert(key).inserted else {
                throw BasaltError.modelConfigurationInvalid(
                    path: key,
                    reason: "duplicate output tensor \(key) across shards or representations"
                )
            }
            eval(tensor)
            summary.tensors += consumed
            summary.outputTensors += 1
            summary.bytesAfter += tensor.nbytes
            try writer.add([key: tensor])
        }
    }

    private struct ExtendedEmitItem {
        let key: String
        let tensor: MLXArray
        let consumed: Int
    }

    private struct ExtendedWeightRequest {
        let stem: String
        let tensor: MLXArray
        let arrays: [String: MLXArray]
        let shard: URL
        let format: ExtendedExternalQuantFormat
    }

    private static let extendedCompanionSuffixes = [
        ".q_groups", ".q_scale", ".q_scale_max", ".q_invperm", ".q_perm",
        ".weight_scale", ".weight_scale_inv", ".weight_zero_point",
        ".input_scale", ".activation_scale", ".act_scales", ".scales", ".zero_points",
    ]

    package static func exportExtendedCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing config.json")
        }
        let shardNames = UniversalSourceReader.shardNames(in: source)
        let tensorDTypes = UniversalSourceReader.collectSafetensorsTensorDTypes(in: source, shardNames: shardNames)
        let (format, inferredSmoothQuant) = try resolveExtendedFormat(
            cfgURL: cfgURL, cfgData: cfgData, tensorDTypes: tensorDTypes
        )
        if case .exl3 = format {
            try rejectEXL3Export(cfgURL: cfgURL, tensorNames: Set(tensorDTypes.keys))
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        try stripNestedTextQuantConfig(at: output)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = ExtendedExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype,
            inferredSmoothQuant: inferredSmoothQuant
        )
        try ctx.companions.validateNoDuplicateKeys(path: source.path)
        for name in shardNames {
            let shard = source.appending(component: name)
            try exportExtendedShard(arrays: try loadArrays(url: shard), shard: shard, format: format, ctx: &ctx)
            ctx.companions.clearCache()
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(format.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func resolveExtendedFormat(
        cfgURL: URL,
        cfgData: Data,
        tensorDTypes: [String: String]
    ) throws(BasaltError) -> (ExtendedExternalQuantFormat, Bool) {
        if let format = try ExtendedExternalQuantDetector.detect(
            configData: cfgData, tensorNames: Array(tensorDTypes.keys), path: cfgURL.path
        ) {
            return (format, false)
        }
        if UniversalSourceReader.isInferredSmoothQuantHeader(tensorDTypes) {
            return (.smoothQuant(SmoothQuantConfig(bits: 8, perChannel: true)), true)
        }
        throw .modelConfigurationInvalid(
            path: cfgURL.path,
            reason: "no EXL2, EXL3, TorchAO, SmoothQuant, or fbgemm_fp8 format detected"
        )
    }

    private static func rejectEXL3Export(cfgURL: URL, tensorNames: Set<String>) throws(BasaltError) {
        for key in tensorNames.sorted() where key.hasSuffix(".trellis") {
            let stem = String(key.dropLast(".trellis".count))
            if !tensorNames.contains(stem + ".suh") {
                throw .modelConfigurationInvalid(path: cfgURL.path, reason: "missing EXL3 .suh companion for \(key)")
            }
            if !tensorNames.contains(stem + ".svh") {
                throw .modelConfigurationInvalid(path: cfgURL.path, reason: "missing EXL3 .svh companion for \(key)")
            }
        }
        throw .modelConfigurationInvalid(path: cfgURL.path, reason: "EXL3 trellis checkpoint export requires codebook unpacker")
    }

    private static func stripNestedTextQuantConfig(at output: URL) throws {
        let outCfg = output.appending(component: "config.json")
        guard let data = try? Data(contentsOf: outCfg),
              var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              var textCfg = json["text_config"] as? [String: Any],
              textCfg["quantization_config"] != nil || textCfg["quantization"] != nil else {
            return
        }
        textCfg["quantization_config"] = nil
        textCfg["quantization"] = nil
        json["text_config"] = textCfg
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]).write(to: outCfg)
    }
}

extension HFExternalQuantImporter {
    private static func exportExtendedShard(
        arrays: [String: MLXArray],
        shard: URL,
        format: ExtendedExternalQuantFormat,
        ctx: inout ExtendedExportContext
    ) throws {
        for key in arrays.keys.sorted() where !extendedCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let item = try decodeExtendedItem(key: key, tensor: tensor, arrays: arrays, shard: shard, format: format, ctx: &ctx)
            try ctx.emit(key: item.key, tensor: item.tensor, consumed: item.consumed)
        }
    }

    private static func decodeExtendedItem(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        format: ExtendedExternalQuantFormat,
        ctx: inout ExtendedExportContext
    ) throws -> ExtendedEmitItem {
        if case .exl2 = format, key.hasSuffix(".q_weight") {
            let stem = String(key.dropLast(".q_weight".count))
            if isIgnoredExtendedStem(stem, format: format) {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "ignored EXL2 stem \(stem) cannot contain packed .q_weight")
            }
            return try decodeEXL2Item(stem: stem, qWeight: tensor, arrays: arrays, shard: shard, ctx: &ctx)
        }
        if key.hasSuffix(".weight") {
            let req = ExtendedWeightRequest(
                stem: String(key.dropLast(".weight".count)),
                tensor: tensor,
                arrays: arrays,
                shard: shard,
                format: format
            )
            if let decoded = try decodeLinearWeight(req, ctx: &ctx) {
                return ExtendedEmitItem(key: key, tensor: decoded.tensor, consumed: decoded.consumed)
            }
        }
        return ExtendedEmitItem(key: key, tensor: tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor, consumed: 1)
    }

    private static func decodeEXL2Item(
        stem: String,
        qWeight: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        ctx: inout ExtendedExportContext
    ) throws -> ExtendedEmitItem {
        guard let qGroups = try ctx.companions.tensor(stem + ".q_groups", in: arrays, shard: shard) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing EXL2 .q_groups companion for \(stem).q_weight")
        }
        guard let qScale = try ctx.companions.tensor(stem + ".q_scale", in: arrays, shard: shard) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing EXL2 .q_scale companion for \(stem).q_weight")
        }
        guard let qScaleMax = try ctx.companions.tensor(stem + ".q_scale_max", in: arrays, shard: shard) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing EXL2 .q_scale_max companion for \(stem).q_weight")
        }
        let qPerm = try ctx.companions.tensor(stem + ".q_perm", in: arrays, shard: shard)
        let qInvPermRaw = try ctx.companions.tensor(stem + ".q_invperm", in: arrays, shard: shard)
        let resolvedInvPerm = try resolveEXL2InvPerm(qPerm: qPerm, qInvPerm: qInvPermRaw, stem: stem, path: shard.path)
        let dense = try dequantizeEXL2(
            qWeight: qWeight, qGroups: qGroups, qScale: qScale, qScaleMax: qScaleMax, qInvPerm: resolvedInvPerm, dtype: ctx.dtype
        )
        let extra = (qPerm == nil ? 0 : 1) + (qInvPermRaw == nil ? 0 : 1)
        return ExtendedEmitItem(key: stem + ".weight", tensor: dense, consumed: 4 + extra)
    }
}

extension HFExternalQuantImporter {
    private static func resolveEXL2InvPerm(
        qPerm: MLXArray?,
        qInvPerm: MLXArray?,
        stem: String,
        path: String
    ) throws(BasaltError) -> MLXArray? {
        if let qPerm, let qInvPerm {
            let pVals = try readPermArray(qPerm, name: "\(stem).q_perm", path: path)
            let invVals = try readPermArray(qInvPerm, name: "\(stem).q_invperm", path: path)
            guard pVals.count == invVals.count else {
                throw .modelConfigurationInvalid(path: path, reason: "EXL2 q_perm/q_invperm length mismatch for \(stem)")
            }
            let n = pVals.count
            for i in 0 ..< n {
                let p = Int(pVals[i])
                guard p >= 0, p < n, Int(invVals[p]) == i else {
                    throw .modelConfigurationInvalid(path: path, reason: "EXL2 q_perm and q_invperm are not inverses for \(stem)")
                }
            }
            return qInvPerm
        }
        if let qPerm {
            let pVals = try readPermArray(qPerm, name: "\(stem).q_perm", path: path)
            let n = pVals.count
            var inv = [Int32](repeating: -1, count: n)
            for i in 0 ..< n {
                let p = Int(pVals[i])
                guard p >= 0, p < n, inv[p] == -1 else {
                    throw .modelConfigurationInvalid(path: path, reason: "EXL2 q_perm is not a valid permutation for \(stem)")
                }
                inv[p] = Int32(i)
            }
            return MLXArray(inv, [n])
        }
        if let qInvPerm {
            _ = try readPermArray(qInvPerm, name: "\(stem).q_invperm", path: path)
            return qInvPerm
        }
        return nil
    }

    private static func readPermArray(_ array: MLXArray, name: String, path: String) throws(BasaltError) -> [Int32] {
        guard array.ndim == 1, array.size > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "EXL2 \(name) must be non-empty 1D array, got \(array.shape)")
        }
        guard array.dtype.isInteger, array.dtype != .bool else {
            throw .modelConfigurationInvalid(path: path, reason: "EXL2 \(name) must have integer dtype, got \(array.dtype)")
        }
        let evaluated = array.asType(.int64)
        eval(evaluated)
        let rawValues = evaluated.asArray(Int64.self)
        let n = rawValues.count
        var seen = [Bool](repeating: false, count: n)
        var values: [Int32] = []
        values.reserveCapacity(n)
        for v in rawValues {
            guard v >= 0, v < Int64(n), let idx = Int(exactly: v), !seen[idx], let narrowed = Int32(exactly: v) else {
                throw .modelConfigurationInvalid(path: path, reason: "EXL2 \(name) is not a valid bijection of 0..<\(n)")
            }
            seen[idx] = true
            values.append(narrowed)
        }
        return values
    }

    private static func isIgnoredExtendedStem(_ stem: String, format: ExtendedExternalQuantFormat) -> Bool {
        let patterns: [String] = switch format {
        case .torchAO(let cfg): cfg.ignoredModules
        case .smoothQuant(let cfg): cfg.ignoredModules
        case .fbgemmFP8(let cfg): cfg.ignoredModules
        case .exl2(let cfg): cfg.ignoredModules
        case .exl3(let cfg): cfg.ignoredModules
        }
        return HFExternalQuantMatch.matchesAny(patterns, stem: stem)
    }

    private static func findExtendedScale(
        _ req: ExtendedWeightRequest,
        companions: inout ShardCompanions
    ) throws -> MLXArray? {
        if let scale = try companions.tensor(req.stem + ".weight_scale", in: req.arrays, shard: req.shard) {
            return scale
        }
        if let scale = try companions.tensor(req.stem + ".scales", in: req.arrays, shard: req.shard) {
            return scale
        }
        if isFP8ExtendedFormat(req.format) {
            return try companions.tensor(req.stem + ".weight_scale_inv", in: req.arrays, shard: req.shard)
        }
        return nil
    }

    private static func isFP8ExtendedFormat(_ format: ExtendedExternalQuantFormat) -> Bool {
        switch format {
        case .fbgemmFP8: true
        case .torchAO(let cfg): cfg.variant == .float8WeightOnly
        default: false
        }
    }

    private static func decodeLinearWeight(
        _ req: ExtendedWeightRequest,
        ctx: inout ExtendedExportContext
    ) throws -> (tensor: MLXArray, consumed: Int)? {
        if isIgnoredExtendedStem(req.stem, format: req.format) { return nil }
        guard let scale = try findExtendedScale(req, companions: &ctx.companions) else {
            if req.tensor.dtype.isFloatingPoint { return nil }
            throw BasaltError.modelConfigurationInvalid(
                path: req.shard.path,
                reason: "missing weight_scale/scales for quantized tensor \(req.stem).weight"
            )
        }
        switch req.format {
        case .torchAO(let cfg) where cfg.variant == .int4WeightOnly:
            let zp = try (ctx.companions.tensor(req.stem + ".weight_zero_point", in: req.arrays, shard: req.shard)
                ?? ctx.companions.tensor(req.stem + ".zero_points", in: req.arrays, shard: req.shard))
            return (try dequantizeTorchAOInt4(packed: req.tensor, scales: scale, zeroPoints: zp, groupSize: cfg.groupSize, dtype: ctx.dtype), 2 + (zp == nil ? 0 : 1))
        case .torchAO(let cfg) where cfg.variant == .int8WeightOnly || cfg.variant == .int8DynamicActivationInt8Weight:
            return (try dequantizeTorchAOInt8(weight: req.tensor, scales: scale, dtype: ctx.dtype), 2)
        case .torchAO(let cfg) where cfg.variant == .float8WeightOnly:
            return (try dequantizeTorchAOFloat8(weight: req.tensor, scales: scale, dtype: ctx.dtype), 2)
        case .smoothQuant(let cfg):
            let perChannel = ctx.inferredSmoothQuant ? (scale.size != 1) : cfg.perChannel
            return (try dequantizeSmoothQuantInt8(weight: req.tensor, scales: scale, perChannel: perChannel, dtype: ctx.dtype), 2)
        case .fbgemmFP8:
            return (try dequantizeFBGEMMFP8(weight: req.tensor, weightScale: scale, dtype: ctx.dtype), 2)
        default:
            return nil
        }
    }
}
