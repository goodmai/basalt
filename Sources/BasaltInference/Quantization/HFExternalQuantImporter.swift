import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HFExternalQuantImporter {
    package static let e4m3FloatLUT: [Float] = (0 ..< 256).map { e4m3Value(forByte: UInt8($0)) }
    package static let e5m2FloatLUT: [Float] = (0 ..< 256).map { FP8CodecCore.decodeE5M2(UInt8($0)) }

    package static func e4m3Value(forByte byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 3) & 0x0F)
        let mant = Int(byte & 0x07)
        if exp == 15 && mant == 7 {
            return .nan
        }
        if exp == 0 {
            return sign * (Float(mant) / 512.0)
        }
        return sign * scalbn(1.0 + Float(mant) / 8.0, exp - 7)
    }

    package static func dequantizeStandaloneFP8E4M3(
        _ weight: MLXArray,
        scaleInv: MLXArray,
        blockSize: HFWeightBlockSize? = nil,
        sanitizeNonFinite: Bool = false,
        fmt: String = "e4m3",
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let values: MLXArray
        if weight.dtype == .uint8 {
            if fmt.lowercased().contains("e5m2") {
                values = MLXArray(e5m2FloatLUT).take(weight.asType(.int32).flattened(), axis: 0).reshaped(weight.shape)
            } else {
                values = MLX.fromFP8(weight, dtype: .float32)
            }
        } else {
            values = weight.asType(.float32)
        }
        let factor = decodeFP8ScaleFactor(scaleInv)
        var scaled = try applyFP8Scale(values, factor: factor, blockSize: blockSize)
        if sanitizeNonFinite {
            scaled = MLX.where(MLX.isFinite(scaled), scaled, MLXArray(Float(0)))
        }
        return scaled.asType(dtype)
    }

    package static func dequantizePackedInt4ZeroPoint(
        qweight: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray? = nil,
        gIdx: MLXArray? = nil,
        config: HFPackedInt4Config,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard config.bits == 4 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "expected 4-bit packed weights, got \(config.bits)")
        }
        guard qweight.ndim == 2 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "packed int4 weight must be 2D, got \(qweight.shape)")
        }
        let words = asUInt32Words(qweight)
        switch config.packingAxis {
        case .outputColumns:
            return try dequantizeAWQColumns(words, scales: scales, qzeros: qzeros, config: config, dtype: dtype)
        case .inputRows:
            return try dequantizeGPTQRows(words, scales: scales, qzeros: qzeros, gIdx: gIdx, config: config, dtype: dtype)
        case .compressedRowPacked:
            return try dequantizeCompressedRows(words, scales: scales, qzeros: qzeros, config: config, dtype: dtype)
        }
    }

    private static func decodeFP8ScaleFactor(_ scaleInv: MLXArray) -> MLXArray {
        if scaleInv.dtype == .uint8 {
            let rawExp = scaleInv.asType(.float32)
            return MLX.where(rawExp .== Float(255), MLXArray(Float.nan), pow(Float(2.0), rawExp - Float(127.0)))
        }
        return scaleInv.asType(.float32)
    }

    private static func applyFP8Scale(
        _ values: MLXArray,
        factor: MLXArray,
        blockSize: HFWeightBlockSize?
    ) throws(BasaltError) -> MLXArray {
        if let blockSize {
            guard values.ndim >= 2, factor.ndim >= 2 else {
                throw .modelConfigurationInvalid(path: "weight_scale_inv", reason: "FP8 block scaling requires >= 2D weight \(values.shape) and scale \(factor.shape)")
            }
            let (leadV, leadF) = (Array(values.shape.dropLast(2)), Array(factor.shape.dropLast(2)))
            guard leadV == leadF else {
                throw .modelConfigurationInvalid(path: "weight_scale_inv", reason: "FP8 leading shape mismatch: weight \(values.shape) vs scale \(factor.shape)")
            }
            return try multiplyBlocks(values, factor: factor, blockSize: (blockSize.rows, blockSize.cols), lead: leadV)
        }
        if factor.size == 1 {
            return values * factor.reshaped([])
        }
        guard values.ndim >= 2 else {
            throw .modelConfigurationInvalid(path: "weight_scale_inv", reason: "non-scalar FP8 scale requires >= 2D weight, got \(values.shape)")
        }
        if factor.ndim == 1 {
            return try apply1DFactor(values, factor: factor)
        }
        guard factor.ndim >= 2 else {
            throw .modelConfigurationInvalid(path: "weight_scale_inv", reason: "unsupported FP8 scale shape \(factor.shape)")
        }
        let (m, n) = (values.dim(-2), values.dim(-1))
        let (sm, sn) = (factor.dim(-2), factor.dim(-1))
        let leadV = Array(values.shape.dropLast(2))
        let leadF = Array(factor.shape.dropLast(2))
        guard leadV == leadF else {
            throw .modelConfigurationInvalid(path: "weight_scale_inv", reason: "FP8 leading shape mismatch: weight \(values.shape) vs scale \(factor.shape)")
        }
        if (sm == m && sn == 1) || (sm == 1 && sn == n) || (sm == m && sn == n) {
            return values * factor
        }
        let br = max(1, (m + sm - 1) / max(1, sm))
        let bc = max(1, (n + sn - 1) / max(1, sn))
        return try multiplyBlocks(values, factor: factor, blockSize: (br, bc), lead: leadV)
    }

    private static func apply1DFactor(_ values: MLXArray, factor: MLXArray) throws(BasaltError) -> MLXArray {
        let count = factor.dim(0)
        if values.ndim == 2 && count == values.dim(0) {
            return values * factor.reshaped([count, 1])
        }
        if values.ndim == 3 && count == values.dim(0) {
            return values * factor.reshaped([count, 1, 1])
        }
        if count == values.dim(-2) {
            let shape = Array(repeating: 1, count: values.ndim - 2) + [count, 1]
            return values * factor.reshaped(shape)
        }
        throw .modelConfigurationInvalid(path: "weight_scale_inv", reason: "1D FP8 scale \(factor.shape) incompatible with weight \(values.shape)")
    }

    package struct BlockGridSpec: Sendable, Equatable {
        package let m: Int
        package let n: Int
        package let sm: Int
        package let sn: Int
        package let br: Int
        package let bc: Int
        package let path: String
    }

    package static func validatedBlockGrid(
        _ spec: BlockGridSpec
    ) throws(BasaltError) -> (effBr: Int, effBc: Int, padM: Int, padN: Int) {
        let (m, n, sm, sn, br, bc) = (spec.m, spec.n, spec.sm, spec.sn, spec.br, spec.bc)
        guard m > 0, n > 0, sm > 0, sn > 0, br > 0, bc > 0 else {
            throw .modelConfigurationInvalid(path: spec.path, reason: "FP8 block dimensions and tensor shapes must be positive")
        }
        let (qM, rM) = m.quotientAndRemainder(dividingBy: br)
        let (qN, rN) = n.quotientAndRemainder(dividingBy: bc)
        let expectedSm = qM + (rM == 0 ? 0 : 1)
        let expectedSn = qN + (rN == 0 ? 0 : 1)
        guard sm == expectedSm, sn == expectedSn else {
            throw .modelConfigurationInvalid(
                path: spec.path,
                reason: "FP8 scale grid (\(sm), \(sn)) does not match ceil((\(m), \(n)) / (\(br), \(bc))) = (\(expectedSm), \(expectedSn))"
            )
        }
        let effBr = min(br, m)
        let effBc = min(bc, n)
        let (paddedM, ovM) = sm.multipliedReportingOverflow(by: effBr)
        let (paddedN, ovN) = sn.multipliedReportingOverflow(by: effBc)
        let (_, ovArea) = paddedM.multipliedReportingOverflow(by: paddedN)
        guard !ovM, !ovN, !ovArea, paddedM >= m, paddedN >= n else {
            throw .modelConfigurationInvalid(path: spec.path, reason: "FP8 padded block geometry overflows Int")
        }
        return (effBr, effBc, paddedM - m, paddedN - n)
    }

    private static func multiplyBlocks(
        _ values: MLXArray,
        factor: MLXArray,
        blockSize: (Int, Int),
        lead: [Int]
    ) throws(BasaltError) -> MLXArray {
        let (m, n) = (values.dim(-2), values.dim(-1))
        let (sm, sn) = (factor.dim(-2), factor.dim(-1))
        let grid = try validatedBlockGrid(BlockGridSpec(m: m, n: n, sm: sm, sn: sn, br: blockSize.0, bc: blockSize.1, path: "weight_scale_inv"))
        if grid.effBr == 1 && m == sm && n == sn * grid.effBc {
            return (values.reshaped(lead + [m, sn, grid.effBc]) * factor.reshaped(lead + [m, sn, 1])).reshaped(values.shape)
        }
        var paddedValues = values
        if grid.padM > 0 || grid.padN > 0 {
            let widths = Array(repeating: IntOrPair(0), count: values.ndim - 2) + [IntOrPair((0, grid.padM)), IntOrPair((0, grid.padN))]
            paddedValues = padded(values, widths: widths)
        }
        let scaled = (paddedValues.reshaped(lead + [sm, grid.effBr, sn, grid.effBc]) * factor.reshaped(lead + [sm, 1, sn, 1]))
            .reshaped(lead + [m + grid.padM, n + grid.padN])
        return (grid.padM > 0 || grid.padN > 0) ? scaled[.ellipsis, 0 ..< m, 0 ..< n] : scaled
    }
}

extension HFExternalQuantImporter {
    private static func asUInt32Words(_ array: MLXArray) -> MLXArray {
        if array.dtype == .uint32 { return array }
        if array.dtype == .int32 { return array.view(dtype: .uint32) }
        return array.asType(.uint32)
    }

    private static func unpackInt4LastAxis(_ packed: MLXArray, order: HFInt4PackOrder) -> MLXArray {
        let words = asUInt32Words(packed)
        let shifts = MLXArray([0, 4, 8, 12, 16, 20, 24, 28] as [UInt32], [1, 8])
        let expanded = words.expandedDimensions(axis: -1)
        var nibbles = (expanded >> shifts) & UInt32(0x0F)
        if order == .awqOrder {
            let perm = MLXArray(HFInt4PackOrder.awqUnpackOrder.map(Int32.init))
            nibbles = nibbles.take(perm, axis: -1)
        }
        let outShape = Array(words.shape.dropLast()) + [words.dim(-1) * 8]
        return nibbles.reshaped(outShape).asType(.float32)
    }

    private static func unpackInt4RowAxis(_ packed: MLXArray, order: HFInt4PackOrder) -> MLXArray {
        let words = asUInt32Words(packed)
        let (kPacked, n) = (words.dim(0), words.dim(1))
        let shifts = MLXArray([0, 4, 8, 12, 16, 20, 24, 28] as [UInt32], [1, 8, 1])
        var nibbles = (words.expandedDimensions(axis: 1) >> shifts) & UInt32(0x0F)
        if order == .awqOrder {
            let perm = MLXArray(HFInt4PackOrder.awqUnpackOrder.map(Int32.init))
            nibbles = nibbles.take(perm, axis: 1)
        }
        return nibbles.reshaped([kPacked * 8, n]).asType(.float32)
    }

    private static func resolveColumnPackedZeroPoints(
        _ qzeros: MLXArray?,
        groups: Int,
        outFeatures: Int,
        config: HFPackedInt4Config
    ) throws(BasaltError) -> MLXArray {
        guard let qzeros else {
            return MLXArray.ones([groups, outFeatures], dtype: .float32) * Float(8)
        }
        let zp: MLXArray
        if qzeros.ndim == 2 && qzeros.dim(0) == groups && qzeros.dim(1) == outFeatures / 8 {
            zp = unpackInt4LastAxis(qzeros, order: config.packOrder)
        } else if qzeros.ndim == 2 && qzeros.dim(0) == groups && qzeros.dim(1) == outFeatures {
            zp = qzeros.asType(.float32)
        } else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "unexpected qzeros shape \(qzeros.shape) for [\(groups), \(outFeatures)]")
        }
        return config.zeroPointOffset == 0 ? zp : zp + Float(config.zeroPointOffset)
    }

    private static func dequantizeAWQColumns(
        _ words: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray?,
        config: HFPackedInt4Config,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let (k, n) = (words.dim(0), words.dim(1) * 8)
        let groups = scales.ndim == 2 ? scales.dim(0) : 0
        guard scales.ndim == 2, scales.dim(1) == n, groups > 0, k.isMultiple(of: groups) else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "AWQ scales \(scales.shape) incompatible with qweight [\(k), \(words.dim(1))]")
        }
        let w = unpackInt4LastAxis(words, order: config.packOrder)
        let zp = try resolveColumnPackedZeroPoints(qzeros, groups: groups, outFeatures: n, config: config)
        let groupSize = k / groups
        let deq = ((w.reshaped([groups, groupSize, n]) - zp.expandedDimensions(axis: 1))
            * scales.asType(.float32).expandedDimensions(axis: 1))
            .reshaped([k, n])
        return deq.transposed(1, 0).asType(dtype)
    }
}

extension HFExternalQuantImporter {
    private static func dequantizeGPTQRows(
        _ words: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray?,
        gIdx: MLXArray?,
        config: HFPackedInt4Config,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let (k, n) = (words.dim(0) * 8, words.dim(1))
        let groups = scales.ndim == 2 ? scales.dim(0) : 0
        guard scales.ndim == 2, scales.dim(1) == n, groups > 0 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "GPTQ scales \(scales.shape) incompatible with qweight [\(words.dim(0)), \(n)]")
        }
        let w = unpackInt4RowAxis(words, order: config.packOrder)
        let zp = try resolveColumnPackedZeroPoints(qzeros, groups: groups, outFeatures: n, config: config)
        let deq: MLXArray
        if let gIdx {
            guard gIdx.ndim == 1, gIdx.dim(0) == k else {
                throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "GPTQ g_idx shape \(gIdx.shape) does not match inFeatures \(k)")
            }
            let idx = gIdx.asType(.int32)
            deq = (w - zp.take(idx, axis: 0)) * scales.asType(.float32).take(idx, axis: 0)
        } else {
            guard k.isMultiple(of: groups) else {
                throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "GPTQ inFeatures \(k) is not divisible by \(groups) groups")
            }
            let groupSize = k / groups
            deq = ((w.reshaped([groups, groupSize, n]) - zp.expandedDimensions(axis: 1))
                * scales.asType(.float32).expandedDimensions(axis: 1))
                .reshaped([k, n])
        }
        return deq.transposed(1, 0).asType(dtype)
    }

    private static func dequantizeCompressedRows(
        _ words: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray?,
        config: HFPackedInt4Config,
        dtype: DType
    ) throws(BasaltError) -> MLXArray {
        let (n, k) = (words.dim(0), words.dim(1) * 8)
        let w = unpackInt4LastAxis(words, order: config.packOrder)
        if scales.size == 1 {
            let zp = try resolveCompressedZeroPoints(qzeros, outFeatures: n, numGroups: 1, config: config)
            return ((w - zp) * scales.asType(.float32).reshaped([])).asType(dtype)
        }
        let groups = scales.ndim == 2 ? scales.dim(1) : 0
        guard scales.ndim == 2, scales.dim(0) == n, groups > 0, k.isMultiple(of: groups) else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "compressed-tensors scale \(scales.shape) incompatible with weight_packed [\(n), \(words.dim(1))]")
        }
        let zp = try resolveCompressedZeroPoints(qzeros, outFeatures: n, numGroups: groups, config: config)
        let groupSize = k / groups
        let deq = ((w.reshaped([n, groups, groupSize]) - zp.expandedDimensions(axis: 2))
            * scales.asType(.float32).expandedDimensions(axis: 2))
            .reshaped([n, k])
        return deq.asType(dtype)
    }

    private static func resolveCompressedZeroPoints(
        _ qzeros: MLXArray?,
        outFeatures: Int,
        numGroups: Int,
        config: HFPackedInt4Config
    ) throws(BasaltError) -> MLXArray {
        guard let qzeros else {
            return MLXArray.ones([outFeatures, numGroups], dtype: .float32) * Float(8)
        }
        let zp = try decodeCompressedZeroPointArray(
            qzeros, outFeatures: outFeatures, numGroups: numGroups, config: config
        )
        return config.zeroPointOffset == 0 ? zp : zp + Float(config.zeroPointOffset)
    }

    private static func decodeCompressedZeroPointArray(
        _ qzeros: MLXArray,
        outFeatures: Int,
        numGroups: Int,
        config: HFPackedInt4Config
    ) throws(BasaltError) -> MLXArray {
        if qzeros.size == 1 {
            return qzeros.asType(.float32).reshaped([1, 1])
        }
        guard qzeros.ndim == 2 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "unexpected weight_zero_point shape \(qzeros.shape)")
        }
        let (rows, cols) = (qzeros.dim(0), qzeros.dim(1))
        if rows == outFeatures && (cols == numGroups || cols == 1) {
            return qzeros.asType(.float32)
        }
        if outFeatures.isMultiple(of: 8) && rows == outFeatures / 8 && cols == numGroups {
            return unpackInt4RowAxis(qzeros, order: config.packOrder)
        }
        if numGroups.isMultiple(of: 8) && rows == outFeatures && cols == numGroups / 8 {
            return unpackInt4LastAxis(qzeros, order: config.packOrder)
        }
        throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "unexpected weight_zero_point shape \(qzeros.shape) for [\(outFeatures), \(numGroups)]")
    }
}

extension HFExternalQuantImporter {
    private struct ShardExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    package static func exportCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let format = try HFExternalQuantParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing standalone HF fp8 or int4 quantization_config")
        }
        switch format {
        case .bitsAndBytes: return try exportBitsAndBytesCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        case .multiBit: return try exportCanonicalMultiBitDense(from: source, to: output, dtype: dtype, onStep: onStep)
        case .marlin: return try exportMarlinCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        case .bitnet: return try exportBitNetCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        case .hqq: return try exportHQQCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        case .extended: return try exportExtendedCanonicalDense(from: source, to: output, dtype: dtype, onStep: onStep)
        case .standaloneFP8, .packedInt4: break
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = ShardExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            switch format {
            case .standaloneFP8(let fp8Config):
                try exportFP8Shard(arrays: arrays, shard: shard, config: fp8Config, ctx: &ctx)
            case .packedInt4(let int4Config):
                try exportInt4Shard(arrays: arrays, shard: shard, config: int4Config, ctx: &ctx)
            default:
                break
            }
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(format.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static let companionSuffixes = [
        ".weight_scale_inv", ".weight_scale", ".input_scale", ".activation_scale",
        ".qzeros", ".scales", ".g_idx", ".weight_zero_point",
    ]

    private static func exportFP8Shard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFStandaloneFP8Config,
        ctx: inout ShardExportContext
    ) throws {
        for key in arrays.keys.sorted() where !companionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outTensor: MLXArray
            let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            if key.hasSuffix(".weight"), tensor.dtype == .uint8, !config.isIgnored(stem) {
                guard let scale = try (ctx.companions.tensor(stem + ".weight_scale_inv", in: arrays, shard: shard)
                    ?? ctx.companions.tensor(stem + ".weight_scale", in: arrays, shard: shard)) else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing weight_scale/weight_scale_inv for FP8 tensor \(key)")
                }
                outTensor = try dequantizeStandaloneFP8E4M3(tensor, scaleInv: scale, blockSize: config.weightBlockSize, fmt: config.fmt, dtype: ctx.dtype)
                ctx.summary.tensors += 2
            } else {
                outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
                ctx.summary.tensors += 1
            }
            eval(outTensor)
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([key: outTensor])
        }
    }

    private static func exportInt4Shard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFPackedInt4Config,
        ctx: inout ShardExportContext
    ) throws {
        for key in arrays.keys.sorted() where !companionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outKey: String
            let outTensor: MLXArray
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
                outKey = stem + ".weight"
                outTensor = try dequantizePackedInt4ZeroPoint(
                    qweight: tensor, scales: scales, qzeros: qzeros, gIdx: gIdx, config: config, dtype: ctx.dtype
                )
                ctx.summary.tensors += 2 + (qzeros == nil ? 0 : 1) + (gIdx == nil ? 0 : 1)
            } else {
                outKey = key
                outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
                ctx.summary.tensors += 1
            }
            eval(outTensor)
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([outKey: outTensor])
        }
    }
}
