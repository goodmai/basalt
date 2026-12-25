import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    package static func dequantizePackedMultiBit(
        qweight: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray? = nil,
        gIdx: MLXArray? = nil,
        config: HFMultiBitConfig,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        try HFMultiBitUnpackCore.validateBits(config.bits, path: config.detectedFormatLabel)
        guard qweight.ndim == 2 else {
            throw .modelConfigurationInvalid(
                path: config.detectedFormatLabel,
                reason: "packed \(config.bits)-bit weight must be 2D, got \(qweight.shape)"
            )
        }
        let words = asMultiBitUInt32Words(qweight)
        switch config.packingAxis {
        case .outputColumns:
            return try dequantizeMultiBitAWQColumns(words, scales: scales, qzeros: qzeros, config: config, dtype: dtype)
        case .inputRows:
            return try dequantizeMultiBitGPTQRows(words, scales: scales, qzeros: qzeros, gIdx: gIdx, config: config, dtype: dtype)
        case .compressedRowPacked:
            return try dequantizeMultiBitCompressedRows(words, scales: scales, qzeros: qzeros, config: config, dtype: dtype)
        }
    }

    package static func dequantizeInt8Weight(
        weight: MLXArray,
        weightScale: MLXArray,
        weightZeroPoint: MLXArray? = nil,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: "int8_weight", reason: "INT8 weight must be 2D, got \(weight.shape)")
        }
        guard weight.dtype == .int8 || weight.dtype == .uint8 else {
            throw .modelConfigurationInvalid(path: "int8_weight", reason: "expected int8 or uint8 weight dtype, got \(weight.dtype)")
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let scale = try resolveInt8ScaleTensor(weightScale, rows: rows, cols: cols)
        let floats = weight.asType(.float32)
        guard let weightZeroPoint else {
            return (floats * scale).asType(dtype)
        }
        let zp = try resolveInt8ZeroPointTensor(weightZeroPoint, rows: rows, cols: cols, scaleShape: scale.shape)
        return ((floats - zp) * scale).asType(dtype)
    }

    private static func asMultiBitUInt32Words(_ array: MLXArray) -> MLXArray {
        if array.dtype == .uint32 { return array }
        if array.dtype == .int32 { return array.view(dtype: .uint32) }
        return array.asType(.uint32)
    }

    private static func signExtendMLX(_ values: MLXArray, bits: Int) -> MLXArray {
        let signBit = Float(1 << (bits - 1))
        let modulus = Float(1 << bits)
        return MLX.where(values .>= signBit, values - modulus, values)
    }

    private static func unpackMultiBitLastAxis(
        _ packed: MLXArray,
        bits: Int,
        order: HFInt4PackOrder
    ) throws(BasaltError) -> MLXArray {
        try HFMultiBitUnpackCore.validateBits(bits)
        let words = asMultiBitUInt32Words(packed)
        if bits == 3 {
            return try unpack3BitLastAxis(words, order: order)
        }
        let count = HFMultiBitUnpackCore.blockValues(for: bits)
        let mask = HFMultiBitUnpackCore.valueMask(for: bits)
        let shifts = MLXArray((0 ..< count).map { UInt32($0 * bits) }, [1, count])
        var unpacked = (words.expandedDimensions(axis: -1) >> shifts) & mask
        if order == .awqOrder {
            let perm = try HFMultiBitUnpackCore.unpackPermutation(bits: bits, order: order)
            unpacked = unpacked.take(MLXArray(perm.map(Int32.init)), axis: -1)
        }
        let outShape = Array(words.shape.dropLast()) + [words.dim(-1) * count]
        return unpacked.reshaped(outShape).asType(.float32)
    }

    private static func unpack3BitLastAxis(_ words: MLXArray, order: HFInt4PackOrder) throws(BasaltError) -> MLXArray {
        let packedCols = words.dim(-1)
        guard packedCols > 0, packedCols.isMultiple(of: 3) else {
            throw .modelConfigurationInvalid(path: "unpack3Bit", reason: "packed 3-bit axis length \(packedCols) must be a positive multiple of 3")
        }
        let numGroups = packedCols / 3
        let lead = Array(words.shape.dropLast())
        let grouped = words.reshaped(lead + [numGroups, 3])
        let wordIdx = MLXArray((0 ..< 32).map { Int32(($0 * 3) / 32) })
        let shifts = MLXArray((0 ..< 32).map { UInt32(($0 * 3) % 32) })
        let nextWordIdx = MLXArray((0 ..< 32).map { Int32(min(2, ($0 * 3) / 32 + 1)) })
        let highShifts = MLXArray((0 ..< 32).map { slot -> UInt32 in
            let shift = (slot * 3) % 32
            return shift > 29 ? UInt32(32 - shift) : 3
        })
        let low = (grouped.take(wordIdx, axis: -1) >> shifts) & UInt32(0x07)
        let high = (grouped.take(nextWordIdx, axis: -1) << highShifts) & UInt32(0x07)
        var unpacked = low | high
        if order == .awqOrder {
            let perm = try HFMultiBitUnpackCore.unpackPermutation(bits: 3, order: order)
            unpacked = unpacked.take(MLXArray(perm.map(Int32.init)), axis: -1)
        }
        return unpacked.reshaped(lead + [numGroups * 32]).asType(.float32)
    }

    private static func unpackMultiBitRowAxis(
        _ packed: MLXArray,
        bits: Int,
        order: HFInt4PackOrder
    ) throws(BasaltError) -> MLXArray {
        let words = asMultiBitUInt32Words(packed)
        let unpackedTransposed = try unpackMultiBitLastAxis(words.transposed(1, 0), bits: bits, order: order)
        return unpackedTransposed.transposed(1, 0)
    }
}

extension HFExternalQuantImporter {
    private static func resolveMultiBitColumnZeroPoints(
        _ qzeros: MLXArray?,
        groups: Int,
        outFeatures: Int,
        config: HFMultiBitConfig
    ) throws(BasaltError) -> MLXArray {
        guard let qzeros else {
            let fill = config.zeroPointSigned ? Float(0) : Float(HFMultiBitUnpackCore.defaultUnsignedZeroPoint(for: config.bits))
            return MLXArray.ones([groups, outFeatures], dtype: .float32) * fill
        }
        let packedOut = try? HFMultiBitUnpackCore.packedLength(logicalLength: outFeatures, bits: config.bits, path: config.detectedFormatLabel)
        var zp: MLXArray
        if let packedOut, qzeros.ndim == 2, qzeros.dim(0) == groups, qzeros.dim(1) == packedOut {
            zp = try unpackMultiBitLastAxis(qzeros, bits: config.bits, order: config.packOrder)
        } else if qzeros.ndim == 2, qzeros.dim(0) == groups, qzeros.dim(1) == outFeatures {
            zp = qzeros.asType(.float32)
        } else {
            throw .modelConfigurationInvalid(
                path: config.detectedFormatLabel,
                reason: "unexpected qzeros shape \(qzeros.shape) for [\(groups), \(outFeatures)]"
            )
        }
        if config.zeroPointSigned {
            zp = signExtendMLX(zp, bits: config.bits)
        }
        return config.zeroPointOffset == 0 ? zp : zp + Float(config.zeroPointOffset)
    }

    private static func resolveLogicalSize(_ packedLen: Int, bits: Int, path: String) throws(BasaltError) -> Int {
        let bWords = HFMultiBitUnpackCore.blockWords(for: bits)
        let bVals = HFMultiBitUnpackCore.blockValues(for: bits)
        guard packedLen > 0, packedLen.isMultiple(of: bWords) else {
            throw .modelConfigurationInvalid(path: path, reason: "packed axis \(packedLen) not divisible by \(bWords) for \(bits)-bit packing")
        }
        return try HFMultiBitUnpackCore.checkedProduct(packedLen / bWords, bVals, path: path)
    }

    private static func dequantizeMultiBitAWQColumns(
        _ words: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray?,
        config: HFMultiBitConfig,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let k = words.dim(0)
        let n = try resolveLogicalSize(words.dim(1), bits: config.bits, path: config.detectedFormatLabel)
        let groups = scales.ndim == 2 ? scales.dim(0) : 0
        guard scales.ndim == 2, scales.dim(1) == n, groups > 0, k.isMultiple(of: groups) else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "AWQ scales \(scales.shape) incompatible with qweight [\(k), \(words.dim(1))]")
        }
        let w = try unpackMultiBitLastAxis(words, bits: config.bits, order: config.packOrder)
        let zp = try resolveMultiBitColumnZeroPoints(qzeros, groups: groups, outFeatures: n, config: config)
        let groupSize = k / groups
        let deq = ((w.reshaped([groups, groupSize, n]) - zp.expandedDimensions(axis: 1))
            * scales.asType(.float32).expandedDimensions(axis: 1))
            .reshaped([k, n])
        return deq.transposed(1, 0).asType(dtype)
    }

    private static func dequantizeMultiBitGPTQRows(
        _ words: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray?,
        gIdx: MLXArray?,
        config: HFMultiBitConfig,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let k = try resolveLogicalSize(words.dim(0), bits: config.bits, path: config.detectedFormatLabel)
        let n = words.dim(1)
        let groups = scales.ndim == 2 ? scales.dim(0) : 0
        guard scales.ndim == 2, scales.dim(1) == n, groups > 0 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "GPTQ scales \(scales.shape) incompatible with qweight [\(words.dim(0)), \(n)]")
        }
        let w = try unpackMultiBitRowAxis(words, bits: config.bits, order: config.packOrder)
        let zp = try resolveMultiBitColumnZeroPoints(qzeros, groups: groups, outFeatures: n, config: config)
        let deq: MLXArray
        if let gIdx {
            guard gIdx.ndim == 1, gIdx.dim(0) == k else {
                throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "GPTQ g_idx shape \(gIdx.shape) does not match inFeatures \(k)")
            }
            let idxValues = gIdx.asType(.int32).asArray(Int32.self)
            try HFMultiBitUnpackCore.validateGroupIndices(idxValues, inFeatures: k, numGroups: groups, path: config.detectedFormatLabel)
            let idx = gIdx.asType(.int32)
            deq = (w - zp.take(idx, axis: 0)) * scales.asType(.float32).take(idx, axis: 0)
        } else {
            guard k.isMultiple(of: groups) else {
                throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "GPTQ inFeatures \(k) not divisible by \(groups) groups")
            }
            let groupSize = k / groups
            deq = ((w.reshaped([groups, groupSize, n]) - zp.expandedDimensions(axis: 1))
                * scales.asType(.float32).expandedDimensions(axis: 1))
                .reshaped([k, n])
        }
        return deq.transposed(1, 0).asType(dtype)
    }
}

extension HFExternalQuantImporter {
    private static func dequantizeMultiBitCompressedRows(
        _ words: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray?,
        config: HFMultiBitConfig,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let n = words.dim(0)
        let k = try resolveLogicalSize(words.dim(1), bits: config.bits, path: config.detectedFormatLabel)
        let w = try unpackMultiBitLastAxis(words, bits: config.bits, order: config.packOrder)
        if scales.size == 1 {
            let zp = try resolveMultiBitCompressedZeroPoints(qzeros, outFeatures: n, numGroups: 1, config: config)
            return ((w - zp) * scales.asType(.float32).reshaped([])).asType(dtype)
        }
        let groups = scales.ndim == 2 ? scales.dim(1) : 0
        guard scales.ndim == 2, scales.dim(0) == n, groups > 0, k.isMultiple(of: groups) else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "compressed-tensors scale \(scales.shape) incompatible with weight_packed [\(n), \(words.dim(1))]")
        }
        let zp = try resolveMultiBitCompressedZeroPoints(qzeros, outFeatures: n, numGroups: groups, config: config)
        let groupSize = k / groups
        let deq = ((w.reshaped([n, groups, groupSize]) - zp.expandedDimensions(axis: 2))
            * scales.asType(.float32).expandedDimensions(axis: 2))
            .reshaped([n, k])
        return deq.asType(dtype)
    }

    private static func resolveMultiBitCompressedZeroPoints(
        _ qzeros: MLXArray?,
        outFeatures: Int,
        numGroups: Int,
        config: HFMultiBitConfig
    ) throws(BasaltError) -> MLXArray {
        guard let qzeros else {
            let fill = config.zeroPointSigned ? Float(0) : Float(HFMultiBitUnpackCore.defaultUnsignedZeroPoint(for: config.bits))
            return MLXArray.ones([outFeatures, numGroups], dtype: .float32) * fill
        }
        var zp = try decodeMultiBitCompressedZeroPointArray(qzeros, outFeatures: outFeatures, numGroups: numGroups, config: config)
        if config.zeroPointSigned {
            zp = signExtendMLX(zp, bits: config.bits)
        }
        return config.zeroPointOffset == 0 ? zp : zp + Float(config.zeroPointOffset)
    }

    private static func decodeMultiBitCompressedZeroPointArray(
        _ qzeros: MLXArray,
        outFeatures: Int,
        numGroups: Int,
        config: HFMultiBitConfig
    ) throws(BasaltError) -> MLXArray {
        if qzeros.size == 1 { return qzeros.asType(.float32).reshaped([1, 1]) }
        guard qzeros.ndim == 2 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "unexpected weight_zero_point shape \(qzeros.shape)")
        }
        let (rows, cols) = (qzeros.dim(0), qzeros.dim(1))
        if rows == outFeatures && (cols == numGroups || cols == 1) { return qzeros.asType(.float32) }
        if let packedOut = try? HFMultiBitUnpackCore.packedLength(logicalLength: outFeatures, bits: config.bits),
           rows == packedOut && cols == numGroups {
            return try unpackMultiBitRowAxis(qzeros, bits: config.bits, order: config.packOrder)
        }
        if let packedGroups = try? HFMultiBitUnpackCore.packedLength(logicalLength: numGroups, bits: config.bits),
           rows == outFeatures && cols == packedGroups {
            return try unpackMultiBitLastAxis(qzeros, bits: config.bits, order: config.packOrder)
        }
        throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "unexpected weight_zero_point shape \(qzeros.shape) for [\(outFeatures), \(numGroups)]")
    }
}

extension HFExternalQuantImporter {
    private static func resolveInt8ScaleTensor(
        _ weightScale: MLXArray,
        rows: Int,
        cols: Int
    ) throws(BasaltError) -> MLXArray {
        let scaleF32 = weightScale.asType(.float32)
        guard MLX.all(MLX.isFinite(scaleF32)).item(Bool.self) else {
            throw .modelConfigurationInvalid(path: "weight_scale", reason: "non-finite INT8 weight_scale tensor")
        }
        if scaleF32.size == 1 { return scaleF32.reshaped([]) }
        if scaleF32.ndim == 1 && scaleF32.dim(0) == rows { return scaleF32.reshaped([rows, 1]) }
        guard scaleF32.ndim == 2, scaleF32.dim(0) == rows else {
            throw .modelConfigurationInvalid(path: "weight_scale", reason: "INT8 weight_scale \(weightScale.shape) incompatible with weight [\(rows), \(cols)]")
        }
        let groups = scaleF32.dim(1)
        guard groups > 0, cols.isMultiple(of: groups) else {
            throw .modelConfigurationInvalid(path: "weight_scale", reason: "INT8 weight_scale groups \(groups) do not divide cols \(cols)")
        }
        if groups == 1 || groups == cols { return scaleF32 }
        let expanded = MLX.broadcast(scaleF32.expandedDimensions(axis: 2), to: [rows, groups, cols / groups])
        return expanded.reshaped([rows, cols])
    }

    private static func resolveInt8ZeroPointTensor(
        _ weightZeroPoint: MLXArray,
        rows: Int,
        cols: Int,
        scaleShape: [Int]
    ) throws(BasaltError) -> MLXArray {
        let zpF32 = weightZeroPoint.asType(.float32)
        if zpF32.size == 1 { return zpF32.reshaped([]) }
        if zpF32.ndim == 1 && zpF32.dim(0) == rows { return zpF32.reshaped([rows, 1]) }
        guard zpF32.ndim == 2, zpF32.dim(0) == rows else {
            throw .modelConfigurationInvalid(path: "weight_zero_point", reason: "INT8 weight_zero_point \(weightZeroPoint.shape) incompatible with [\(rows), \(cols)]")
        }
        let groups = zpF32.dim(1)
        guard groups == 1 || groups == cols || (groups > 0 && cols.isMultiple(of: groups)) else {
            throw .modelConfigurationInvalid(path: "weight_zero_point", reason: "INT8 zero-point groups \(groups) incompatible with scale shape \(scaleShape)")
        }
        if groups == 1 || groups == cols { return zpF32 }
        return MLX.broadcast(zpF32.expandedDimensions(axis: 2), to: [rows, groups, cols / groups]).reshaped([rows, cols])
    }
}

extension HFExternalQuantImporter {
    private struct MultiBitExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    private static let multiBitCompanionSuffixes = [
        ".weight_scale_inv", ".weight_scale", ".input_scale", ".activation_scale",
        ".qzeros", ".scales", ".g_idx", ".weight_zero_point",
    ]

    package static func exportCanonicalMultiBitDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try HFMultiBitConfigParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing HF multi-bit quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = MultiBitExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportMultiBitShard(arrays: arrays, shard: shard, config: config, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportMultiBitShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFMultiBitConfig,
        ctx: inout MultiBitExportContext
    ) throws {
        for key in arrays.keys.sorted() where !multiBitCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let (outKey, outTensor) = try convertMultiBitTensor(
                key: key, tensor: tensor, arrays: arrays, shard: shard, config: config, ctx: &ctx
            )
            eval(outTensor)
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([outKey: outTensor])
        }
    }

    private static func convertMultiBitTensor(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        config: HFMultiBitConfig,
        ctx: inout MultiBitExportContext
    ) throws -> (String, MLXArray) {
        if key.hasSuffix(".qweight") || key.hasSuffix(".weight_packed") {
            let suffix = key.hasSuffix(".qweight") ? ".qweight" : ".weight_packed"
            let stem = String(key.dropLast(suffix.count))
            let scaleName = suffix == ".qweight" ? ".scales" : ".weight_scale"
            let zpName = suffix == ".qweight" ? ".qzeros" : ".weight_zero_point"
            guard let scales = try (ctx.companions.tensor(stem + scaleName, in: arrays, shard: shard)
                ?? ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard)) else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing scales for \(key)")
            }
            let qzeros = try (ctx.companions.tensor(stem + zpName, in: arrays, shard: shard)
                ?? ctx.companions.tensor(stem + ".qzeros", in: arrays, shard: shard))
            let gIdx = try ctx.companions.tensor(stem + ".g_idx", in: arrays, shard: shard)
            ctx.summary.tensors += 2 + (qzeros == nil ? 0 : 1) + (gIdx == nil ? 0 : 1)
            let out = try dequantizePackedMultiBit(
                qweight: tensor, scales: scales, qzeros: qzeros, gIdx: gIdx, config: config, dtype: ctx.dtype
            )
            return (stem + ".weight", out)
        }
        if key.hasSuffix(".weight"), config.bits == 8, tensor.dtype == .int8 || tensor.dtype == .uint8 {
            let stem = String(key.dropLast(".weight".count))
            if !config.isIgnored(stem),
               let scale = try (ctx.companions.tensor(stem + ".weight_scale", in: arrays, shard: shard)
                   ?? ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard)) {
                let zp = try (ctx.companions.tensor(stem + ".weight_zero_point", in: arrays, shard: shard)
                    ?? ctx.companions.tensor(stem + ".qzeros", in: arrays, shard: shard))
                ctx.summary.tensors += 2 + (zp == nil ? 0 : 1)
                let out = try dequantizeInt8Weight(weight: tensor, weightScale: scale, weightZeroPoint: zp, dtype: ctx.dtype)
                return (key, out)
            }
        }
        ctx.summary.tensors += 1
        return (key, tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor)
    }
}
