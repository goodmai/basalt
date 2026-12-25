import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    package static func dequantizeEXL2(
        qWeight: MLXArray,
        qGroups: MLXArray,
        qScale: MLXArray,
        qScaleMax: MLXArray,
        qInvPerm: MLXArray? = nil,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let input = try buildEXL2DecodeInput(
            qWeight: qWeight, qGroups: qGroups, qScale: qScale, qScaleMax: qScaleMax, qInvPerm: qInvPerm
        )
        let dense = try EXL2DecoderCore.dequantize(input)
        return MLXArray(dense, [input.outFeatures, input.inFeatures]).asType(dtype)
    }

    private static func buildEXL2DecodeInput(
        qWeight: MLXArray,
        qGroups: MLXArray,
        qScale: MLXArray,
        qScaleMax: MLXArray,
        qInvPerm: MLXArray?
    ) throws(BasaltError) -> EXL2DecodeInput {
        guard qWeight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "exl2:q_weight", reason: "expected 2D q_weight, got \(qWeight.shape)")
        }
        let invPermValues = try qInvPerm.map { array throws(BasaltError) -> [Int32] in
            guard array.ndim == 1 else {
                throw .modelConfigurationInvalid(path: "exl2:q_invperm", reason: "expected 1D q_invperm, got \(array.shape)")
            }
            let evaluated = array.asType(.int32)
            eval(evaluated)
            return evaluated.asArray(Int32.self)
        }
        let rawGroups = qGroups.asType(.int32)
        let wordArr = qWeight.dtype == .int32 ? qWeight.view(dtype: .uint32) : qWeight.asType(.uint32)
        let scaleMaxArr = qScaleMax.asType(.float32)
        eval(rawGroups, wordArr, scaleMaxArr)
        let groupPairs = rawGroups.asArray(Int32.self)
        let (groups, inFeatures) = try EXL2DecoderCore.parseGroupSpecs(qGroups: groupPairs, packedRows: qWeight.dim(0))
        if let invPermValues, invPermValues.count != inFeatures {
            throw .modelConfigurationInvalid(path: "exl2:q_invperm", reason: "q_invperm length \(invPermValues.count) != inFeatures \(inFeatures)")
        }
        let scales = decodeEXL2ScaleTable(qScale)
        return EXL2DecodeInput(
            qWeight: wordArr.asArray(UInt32.self),
            groups: groups,
            scales: scales,
            qScaleMax: scaleMaxArr.asArray(Float.self),
            qInvPerm: invPermValues,
            shape: EXL2MatrixShape(inFeatures: inFeatures, outFeatures: qWeight.dim(1))
        )
    }

    private static func decodeEXL2ScaleTable(_ qScale: MLXArray) -> EXL2ScaleTable {
        if qScale.dtype == .uint32 || qScale.dtype == .int32 {
            let words = qScale.dtype == .int32 ? qScale.view(dtype: .uint32) : qScale.asType(.uint32)
            eval(words)
            return .quadraticNibble(words.asArray(UInt32.self))
        }
        let floats = qScale.asType(.float32)
        eval(floats)
        return .linearFloat(floats.asArray(Float.self))
    }

    package static func dequantizeEXL3Transform(
        _ rotated: MLXArray,
        suh: MLXArray,
        svh: MLXArray,
        blockSize: Int,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard rotated.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "exl3", reason: "expected 2D matrix, got \(rotated.shape)")
        }
        let (rows, cols) = (rotated.dim(0), rotated.dim(1))
        let rotF = rotated.asType(.float32)
        let suhF = suh.asType(.float32)
        let svhF = svh.asType(.float32)
        eval(rotF, suhF, svhF)
        let dense = try EXL3HadamardCore.inverse2D(
            rotF.asArray(Float.self), rows: rows, cols: cols,
            suh: suhF.asArray(Float.self), svh: svhF.asArray(Float.self), blockSize: blockSize
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }
}

extension HFExternalQuantImporter {
    package static func dequantizeTorchAOInt4(
        packed: MLXArray,
        scales: MLXArray,
        zeroPoints: MLXArray? = nil,
        groupSize: Int,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard packed.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "torchao:int4", reason: "expected 2D packed weight, got \(packed.shape)")
        }
        let (rows, cols) = (packed.dim(0), packed.dim(1) * 2)
        let byteArr = packed.dtype == .int8 ? packed.view(dtype: .uint8) : packed.asType(.uint8)
        let scaleArr = scales.asType(.float32)
        eval(byteArr, scaleArr)
        let zpValues = zeroPoints.map { array -> [Float] in
            let zpArr = array.asType(.float32)
            eval(zpArr)
            return zpArr.asArray(Float.self)
        }
        let dense = try TorchAODecoderCore.decodeInt4WeightOnly(
            packed: byteArr.asArray(UInt8.self), scales: scaleArr.asArray(Float.self),
            zeroPoints: zpValues, rows: rows, cols: cols, groupSize: groupSize
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeTorchAOInt8(weight: MLXArray, scales: MLXArray, dtype: DType = .bfloat16) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "torchao:int8", reason: "expected 2D int8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let wArr = weight.dtype == .uint8 ? weight.view(dtype: .int8) : weight.asType(.int8)
        let sArr = scales.asType(.float32)
        eval(wArr, sArr)
        let dense = try TorchAODecoderCore.decodeInt8(weights: wArr.asArray(Int8.self), scales: sArr.asArray(Float.self), rows: rows, cols: cols)
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeTorchAOFloat8(
        weight: MLXArray,
        scales: MLXArray,
        sanitizeNonFinite: Bool = false,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "torchao:fp8", reason: "expected 2D fp8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let bArr = weight.dtype == .int8 ? weight.view(dtype: .uint8) : weight.asType(.uint8)
        let sArr = scales.asType(.float32)
        eval(bArr, sArr)
        let dense = try TorchAODecoderCore.decodeFloat8WeightOnly(
            bytes: bArr.asArray(UInt8.self), scales: sArr.asArray(Float.self), rows: rows, cols: cols, sanitizeNonFinite: sanitizeNonFinite
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeSmoothQuantInt8(
        weight: MLXArray,
        scales: MLXArray,
        perChannel: Bool = true,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "smoothquant", reason: "expected 2D int8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let wArr = weight.dtype == .uint8 ? weight.view(dtype: .int8) : weight.asType(.int8)
        let sArr = scales.asType(.float32)
        eval(wArr, sArr)
        let dense = try SmoothQuantFBGEMMCore.dequantizeInt8W8A8(
            weights: wArr.asArray(Int8.self), scales: sArr.asArray(Float.self), rows: rows, cols: cols, perChannel: perChannel
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }

    package static func dequantizeFBGEMMFP8(
        weight: MLXArray,
        weightScale: MLXArray,
        sanitizeNonFinite: Bool = false,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "fbgemm_fp8", reason: "expected 2D fp8 weight, got \(weight.shape)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let bArr = weight.dtype == .int8 ? weight.view(dtype: .uint8) : weight.asType(.uint8)
        let sArr = weightScale.asType(.float32)
        eval(bArr, sArr)
        let dense = try SmoothQuantFBGEMMCore.dequantizeFBGEMMFP8(
            bytes: bArr.asArray(UInt8.self), weightScale: sArr.asArray(Float.self), rows: rows, cols: cols, sanitizeNonFinite: sanitizeNonFinite
        )
        return MLXArray(dense, [rows, cols]).asType(dtype)
    }
}

extension HFExternalQuantImporter {
    private struct ExtendedExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    private static let extendedCompanionSuffixes = [
        ".q_groups", ".q_scale", ".q_scale_max", ".q_invperm", ".q_perm",
        ".weight_scale", ".weight_scale_inv", ".weight_zero_point",
        ".input_scale", ".activation_scale", ".scales", ".zero_points",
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
        let tensorNames = collectTensorNames(from: source, shardNames: shardNames)
        guard let format = try ExtendedExternalQuantDetector.detect(configData: cfgData, tensorNames: tensorNames, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "no EXL2, EXL3, TorchAO, SmoothQuant, or fbgemm_fp8 format detected")
        }
        if case .exl3 = format {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "EXL3 trellis checkpoint export requires codebook unpacker")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = ExtendedExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            try exportExtendedShard(arrays: try loadArrays(url: shard), shard: shard, format: format, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(format.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func collectTensorNames(from source: URL, shardNames: [String]) -> [String] {
        var names: [String] = []
        for name in shardNames {
            let url = source.appending(component: name).resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: url, fileSize: size) else { continue }
            names.append(contentsOf: header.tensors.keys)
        }
        return names
    }

    private static func exportExtendedShard(
        arrays: [String: MLXArray],
        shard: URL,
        format: ExtendedExternalQuantFormat,
        ctx: inout ExtendedExportContext
    ) throws {
        for key in arrays.keys.sorted() where !extendedCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let (outKey, outTensor, consumed) = try decodeExtendedTensor(
                key: key, tensor: tensor, arrays: arrays, shard: shard, format: format, ctx: &ctx
            )
            eval(outTensor)
            ctx.summary.tensors += consumed
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([outKey: outTensor])
        }
    }

    private static func decodeExtendedTensor(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        format: ExtendedExternalQuantFormat,
        ctx: inout ExtendedExportContext
    ) throws -> (String, MLXArray, Int) {
        if case .exl2 = format, key.hasSuffix(".q_weight") {
            let stem = String(key.dropLast(".q_weight".count))
            guard let qGroups = try ctx.companions.tensor(stem + ".q_groups", in: arrays, shard: shard),
                  let qScale = try ctx.companions.tensor(stem + ".q_scale", in: arrays, shard: shard),
                  let qScaleMax = try ctx.companions.tensor(stem + ".q_scale_max", in: arrays, shard: shard) else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing EXL2 companions for \(key)")
            }
            let qInvPerm = try ctx.companions.tensor(stem + ".q_invperm", in: arrays, shard: shard)
            let dense = try dequantizeEXL2(
                qWeight: tensor, qGroups: qGroups, qScale: qScale, qScaleMax: qScaleMax, qInvPerm: qInvPerm, dtype: ctx.dtype
            )
            return (stem + ".weight", dense, 4 + (qInvPerm == nil ? 0 : 1))
        }
        if key.hasSuffix(".weight"),
           let decoded = try decodeLinearWeight(
               stem: String(key.dropLast(".weight".count)), tensor: tensor, arrays: arrays, shard: shard, format: format, ctx: &ctx
           ) {
            return (key, decoded.0, decoded.1)
        }
        return (key, tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor, 1)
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

    private static func decodeLinearWeight(
        stem: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        format: ExtendedExternalQuantFormat,
        ctx: inout ExtendedExportContext
    ) throws -> (MLXArray, Int)? {
        if isIgnoredExtendedStem(stem, format: format) { return nil }
        guard let scale = try (ctx.companions.tensor(stem + ".weight_scale", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard)) else {
            if tensor.dtype.isFloatingPoint { return nil }
            throw BasaltError.modelConfigurationInvalid(
                path: shard.path,
                reason: "missing weight_scale/scales for quantized tensor \(stem).weight"
            )
        }
        switch format {
        case .torchAO(let cfg) where cfg.variant == .int4WeightOnly:
            let zp = try (ctx.companions.tensor(stem + ".weight_zero_point", in: arrays, shard: shard)
                ?? ctx.companions.tensor(stem + ".zero_points", in: arrays, shard: shard))
            return (try dequantizeTorchAOInt4(packed: tensor, scales: scale, zeroPoints: zp, groupSize: cfg.groupSize, dtype: ctx.dtype), 2 + (zp == nil ? 0 : 1))
        case .torchAO(let cfg) where cfg.variant == .int8WeightOnly || cfg.variant == .int8DynamicActivationInt8Weight:
            return (try dequantizeTorchAOInt8(weight: tensor, scales: scale, dtype: ctx.dtype), 2)
        case .torchAO(let cfg) where cfg.variant == .float8WeightOnly:
            return (try dequantizeTorchAOFloat8(weight: tensor, scales: scale, dtype: ctx.dtype), 2)
        case .smoothQuant(let cfg):
            return (try dequantizeSmoothQuantInt8(weight: tensor, scales: scale, perChannel: cfg.perChannel, dtype: ctx.dtype), 2)
        case .fbgemmFP8:
            return (try dequantizeFBGEMMFP8(weight: tensor, weightScale: scale, dtype: ctx.dtype), 2)
        default:
            return nil
        }
    }
}
