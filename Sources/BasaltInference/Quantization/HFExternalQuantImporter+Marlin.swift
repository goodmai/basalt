import BasaltCore
import Foundation
import MLX

package struct MarlinMLXIndices {
    package let gIdx: MLXArray?
    package let perm: MLXArray?

    package static var none: MarlinMLXIndices { MarlinMLXIndices(gIdx: nil, perm: nil) }

    package init(gIdx: MLXArray? = nil, perm: MLXArray? = nil) {
        self.gIdx = gIdx
        self.perm = perm
    }
}

extension HFExternalQuantImporter {
    package static func dequantizeMarlin(
        qweight: MLXArray,
        scales: MLXArray,
        qzeros: MLXArray? = nil,
        indices: MarlinMLXIndices = .none,
        config: MarlinConfig,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let path = config.detectedFormatLabel
        let geometry = try MarlinGeometry.infer(
            qweightShape: qweight.shape,
            bits: config.bits,
            groupSize: config.groupSize,
            path: path
        )
        try validateMarlinScales(scales, geometry: geometry, path: path)
        if let qzeros {
            try validateMarlinQZeros(qzeros, geometry: geometry, path: path)
        }
        let qwHost = try readUInt32Words(qweight, label: "\(path).qweight")
        let sHost = scales.asType(.float32).asArray(Float.self)
        var zpHost: [UInt32]?
        if let qzeros {
            zpHost = try readUInt32Words(qzeros, label: "\(path).qzeros")
        }
        var gIdxHost: [Int32]?
        if let gIdx = indices.gIdx {
            gIdxHost = try readInt32Vector(gIdx, label: "\(path).g_idx")
        }
        var permHost: [Int32]?
        if let perm = indices.perm {
            permHost = try readInt32Vector(perm, label: "\(path).perm")
        }
        let dense = try MarlinUnshuffleCore.dequantizeToOutputMajor(
            qweight: qwHost,
            scales: sHost,
            qzeros: zpHost,
            indices: MarlinIndexArrays(gIdx: gIdxHost, perm: permHost),
            geometry: geometry,
            path: path
        )
        return MLXArray(dense, [geometry.outFeatures, geometry.inFeatures]).asType(dtype)
    }

    private static func validateMarlinScales(_ scales: MLXArray, geometry: MarlinGeometry, path: String) throws(BasaltError) {
        guard scales.dtype == .float16 || scales.dtype == .bfloat16 || scales.dtype == .float32 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "marlin scales must be float16, bfloat16, or float32, got \(scales.dtype)"
            )
        }
        let isValid2D = scales.ndim == 2 && scales.shape == geometry.scalesShape
        let isValid1D = scales.ndim == 1 && geometry.numGroups == 1 && scales.dim(0) == geometry.outFeatures
        guard isValid2D || isValid1D else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "marlin scales shape \(scales.shape) incompatible with expected \(geometry.scalesShape)"
            )
        }
    }

    private static func validateMarlinQZeros(_ qzeros: MLXArray, geometry: MarlinGeometry, path: String) throws(BasaltError) {
        guard qzeros.ndim == 2, qzeros.shape == geometry.qzerosShape else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "marlin qzeros shape \(qzeros.shape) incompatible with expected \(geometry.qzerosShape)"
            )
        }
    }

    private static func readUInt32Words(_ array: MLXArray, label: String) throws(BasaltError) -> [UInt32] {
        let flat = contiguous(array)
        switch flat.dtype {
        case .uint32: return flat.asArray(UInt32.self)
        case .int32: return flat.view(dtype: .uint32).asArray(UInt32.self)
        default:
            throw .modelConfigurationInvalid(path: label, reason: "expected int32/uint32 packed tensor, got \(array.dtype)")
        }
    }

    private static func readInt32Vector(_ array: MLXArray, label: String) throws(BasaltError) -> [Int32] {
        guard array.ndim == 1 else {
            throw .modelConfigurationInvalid(path: label, reason: "expected 1D index tensor, got \(array.shape)")
        }
        let flat = contiguous(array)
        switch flat.dtype {
        case .int32:
            return flat.asArray(Int32.self)
        case .int64:
            let raw = flat.asArray(Int64.self)
            var out: [Int32] = []
            out.reserveCapacity(raw.count)
            for value in raw {
                guard let exact = Int32(exactly: value) else {
                    throw .modelConfigurationInvalid(path: label, reason: "int64 index \(value) overflows Int32")
                }
                out.append(exact)
            }
            return out
        case .uint32:
            let raw = flat.asArray(UInt32.self)
            var out: [Int32] = []
            out.reserveCapacity(raw.count)
            for value in raw {
                guard let exact = Int32(exactly: value) else {
                    throw .modelConfigurationInvalid(path: label, reason: "uint32 index \(value) overflows Int32")
                }
                out.append(exact)
            }
            return out
        default:
            throw .modelConfigurationInvalid(path: label, reason: "expected integer index tensor, got \(array.dtype)")
        }
    }
}

extension HFExternalQuantImporter {
    private static let marlinCompanionSuffixes = [
        ".scales", ".s", ".qzeros", ".zp", ".zeros",
        ".g_idx", ".g_idx_sort_indices", ".perm", ".workspace",
    ]

    private struct MarlinExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    package static func exportMarlinCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try MarlinConfig.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing marlin quantization_config (checkpoint_format: marlin)")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = MarlinExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportMarlinShard(arrays: arrays, shard: shard, config: config, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportMarlinShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: MarlinConfig,
        ctx: inout MarlinExportContext
    ) throws {
        for key in arrays.keys.sorted() where !marlinCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outKey: String
            let outTensor: MLXArray
            if let suffix = marlinWeightSuffix(for: key) {
                let stem = String(key.dropLast(suffix.count))
                guard !config.isIgnored(stem) else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "ignored module \(stem) has packed marlin weights")
                }
                let (decoded, consumed) = try decodeMarlinEntry(
                    tensor: tensor, stem: stem, arrays: arrays, shard: shard, config: config, ctx: &ctx
                )
                outKey = stem + ".weight"
                outTensor = decoded
                ctx.summary.tensors += consumed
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

    private static func marlinWeightSuffix(for key: String) -> String? {
        if key.hasSuffix(".qweight") { return ".qweight" }
        if key.hasSuffix(".B") { return ".B" }
        return nil
    }

    private static func decodeMarlinEntry(
        tensor: MLXArray,
        stem: String,
        arrays: [String: MLXArray],
        shard: URL,
        config: MarlinConfig,
        ctx: inout MarlinExportContext
    ) throws -> (MLXArray, Int) {
        guard let scales = try (ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".s", in: arrays, shard: shard)) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing scales for marlin tensor \(stem)")
        }
        let qzeros = try (ctx.companions.tensor(stem + ".qzeros", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".zp", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".zeros", in: arrays, shard: shard))
        let gIdx = try ctx.companions.tensor(stem + ".g_idx", in: arrays, shard: shard)
        let perm = try (ctx.companions.tensor(stem + ".g_idx_sort_indices", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".perm", in: arrays, shard: shard))
        let decoded = try dequantizeMarlin(
            qweight: tensor,
            scales: scales,
            qzeros: qzeros,
            indices: MarlinMLXIndices(gIdx: gIdx, perm: perm),
            config: config,
            dtype: ctx.dtype
        )
        let consumed = 2 + (qzeros == nil ? 0 : 1) + (gIdx == nil ? 0 : 1) + (perm == nil ? 0 : 1)
        return (decoded, consumed)
    }
}
