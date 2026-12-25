import BasaltCore
import Foundation
import MLX

package struct HFVPTQResidualTensors {
    package let indices: MLXArray
    package let centroids: MLXArray

    package init(indices: MLXArray, centroids: MLXArray) {
        self.indices = indices
        self.centroids = centroids
    }
}

package struct HFVPTQAffineTensors {
    package let scale: MLXArray?
    package let bias: MLXArray?

    package init(scale: MLXArray? = nil, bias: MLXArray? = nil) {
        self.scale = scale
        self.bias = bias
    }
}

package struct HFVPTQExtras {
    package let residual: HFVPTQResidualTensors?
    package let affine: HFVPTQAffineTensors
    package let perm: MLXArray?

    package init(residual: HFVPTQResidualTensors? = nil, affine: HFVPTQAffineTensors = .init(), perm: MLXArray? = nil) {
        self.residual = residual
        self.affine = affine
        self.perm = perm
    }
}

extension HFExternalQuantImporter {
    package static func dequantizeAQLM(
        codes: MLXArray,
        codebooks: MLXArray,
        scale: MLXArray? = nil,
        config: HFAQLMConfig,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let shapes = try HFAQLMDecoder.validateShapes(
            codesShape: codes.shape,
            codebooksShape: codebooks.shape,
            config: config,
            path: config.detectedFormatLabel
        )
        let (codeValues, wrapInt16) = try extractIntegerIndices(codes, allowInt16Wrap: true, path: config.detectedFormatLabel)
        let bookValues = contiguous(codebooks).asType(.float32).asArray(Float.self)
        let scaleValues = scale.map { contiguous($0).asType(.float32).asArray(Float.self) }
        if let scale {
            try validateAQLMScaleShape(scale.shape, shapes: shapes, path: config.detectedFormatLabel)
        }
        let decoded = try HFAQLMDecoder.decodeWeights(
            codes: codeValues,
            codebooks: bookValues,
            scale: scaleValues,
            shapes: shapes,
            wrapInt16: wrapInt16
        )
        return MLXArray(decoded, [shapes.outFeatures, shapes.inFeatures]).asType(dtype)
    }

    package static func dequantizeVPTQ(
        indices: MLXArray,
        centroids: MLXArray,
        extras: HFVPTQExtras = .init(),
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let idxShape = try squeezeLeadingGroup(indices.shape, label: "vptq indices")
        let ctrShape = try squeezeLeadingGroup(centroids.shape, label: "vptq centroids")
        let (numVectorsPerCol, inFeatures) = (idxShape[0], idxShape[1])
        let (numCentroids, vectorLen) = (ctrShape[0], ctrShape[1])
        let paddedOut = try HFAQLMDecoder.checkedMul(numVectorsPerCol, vectorLen, label: "vptq paddedOut", path: "vptq")
        let outFeatures = resolveVPTQOutFeatures(paddedOut: paddedOut, affine: extras.affine)
        let resInput = try decodeVPTQResidual(extras.residual, expectedVectorLen: vectorLen)
        let (idxValues, _) = try extractIntegerIndices(indices, allowInt16Wrap: false, path: "vptq.indices")
        let ctrValues = contiguous(centroids).asType(.float32).asArray(Float.self)
        let scaleValues = extras.affine.scale.map { contiguous($0).asType(.float32).asArray(Float.self) }
        let biasValues = extras.affine.bias.map { contiguous($0).asType(.float32).asArray(Float.self) }
        let permValues: [Int32]? = if let perm = extras.perm { try extractPermIndices(perm) } else { nil }
        let shapes = HFVPTQDecoder.TensorShapes(
            outFeatures: outFeatures, inFeatures: inFeatures, numVectorsPerCol: numVectorsPerCol,
            vectorLen: vectorLen, numCentroids: numCentroids, numResCentroids: resInput?.numCentroids ?? 0
        )
        let inputs = HFVPTQDecoder.Inputs(
            indices: idxValues, centroids: ctrValues, residual: resInput?.residual,
            affine: HFVPTQDecoder.ChannelAffine(scale: scaleValues, bias: biasValues), perm: permValues
        )
        let decoded = try HFVPTQDecoder.decodeWeights(shapes: shapes, inputs: inputs, path: "vptq")
        return MLXArray(decoded, [shapes.outFeatures, shapes.inFeatures]).asType(dtype)
    }

    private static func squeezeLeadingGroup(_ shape: [Int], label: String) throws(BasaltError) -> [Int] {
        if shape.count == 2 { return shape }
        if shape.count == 3, shape[0] == 1 { return [shape[1], shape[2]] }
        throw .modelConfigurationInvalid(path: label, reason: "expected 2D or [1, A, B] shape for \(label), got \(shape)")
    }

    private static func resolveVPTQOutFeatures(paddedOut: Int, affine: HFVPTQAffineTensors) -> Int {
        if let scale = affine.scale, scale.size > 1, scale.size <= paddedOut { return scale.size }
        if let bias = affine.bias, bias.size > 1, bias.size <= paddedOut { return bias.size }
        return paddedOut
    }

    private static func decodeVPTQResidual(
        _ residual: HFVPTQResidualTensors?,
        expectedVectorLen: Int
    ) throws(BasaltError) -> (residual: HFVPTQDecoder.Residual, numCentroids: Int)? {
        guard let residual else { return nil }
        let resCtrShape = try squeezeLeadingGroup(residual.centroids.shape, label: "vptq res_centroids")
        _ = try squeezeLeadingGroup(residual.indices.shape, label: "vptq res_indices")
        guard resCtrShape[1] == expectedVectorLen else {
            throw .modelConfigurationInvalid(
                path: "vptq.res_centroids",
                reason: "residual vector_len \(resCtrShape[1]) != main vector_len \(expectedVectorLen)"
            )
        }
        let (resIdxValues, _) = try extractIntegerIndices(residual.indices, allowInt16Wrap: false, path: "vptq.res_indices")
        let resCtrValues = contiguous(residual.centroids).asType(.float32).asArray(Float.self)
        return (HFVPTQDecoder.Residual(indices: resIdxValues, centroids: resCtrValues), resCtrShape[0])
    }

    private static func extractPermIndices(_ perm: MLXArray) throws(BasaltError) -> [Int32] {
        guard perm.ndim == 1 else {
            throw .modelConfigurationInvalid(path: "vptq.perm", reason: "vptq perm must be 1D, got \(perm.shape)")
        }
        return try extractIntegerIndices(perm, allowInt16Wrap: false, path: "vptq.perm").0
    }

    private static func validateAQLMScaleShape(_ shape: [Int], shapes: HFAQLMDecoder.TensorShapes, path: String) throws(BasaltError) {
        let count = shape.reduce(1, *)
        let allowed = count == 1 || count == shapes.outFeatures || count == shapes.numOutGroups
            || count == shapes.numOutGroups * shapes.numInGroups
        guard allowed else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported aqlm scale shape \(shape)")
        }
    }
}

extension HFExternalQuantImporter {
    private static func extractIntegerIndices(
        _ array: MLXArray,
        allowInt16Wrap: Bool,
        path: String
    ) throws(BasaltError) -> ([Int32], Bool) {
        let contig = contiguous(array)
        switch contig.dtype {
        case .int16: return (contig.asArray(Int16.self).map(Int32.init), allowInt16Wrap)
        case .uint16: return (contig.asArray(UInt16.self).map(Int32.init), false)
        case .int8: return (contig.asArray(Int8.self).map { allowInt16Wrap ? Int32(UInt8(bitPattern: $0)) : Int32($0) }, false)
        case .uint8: return (contig.asArray(UInt8.self).map(Int32.init), false)
        case .int32: return (contig.asArray(Int32.self), false)
        case .uint32: return (try narrowToInt32(contig.asArray(UInt32.self), path: path), false)
        case .int64: return (try narrowToInt32(contig.asArray(Int64.self), path: path), false)
        case .uint64: return (try narrowToInt32(contig.asArray(UInt64.self), path: path), false)
        default: throw .modelConfigurationInvalid(path: path, reason: "expected integer index tensor, got \(contig.dtype)")
        }
    }

    private static func narrowToInt32<T: FixedWidthInteger>(_ values: [T], path: String) throws(BasaltError) -> [Int32] {
        var out: [Int32] = []
        out.reserveCapacity(values.count)
        for v in values {
            guard let narrowed = Int32(exactly: v) else {
                throw .modelConfigurationInvalid(path: path, reason: "index \(v) exceeds Int32 range")
            }
            out.append(narrowed)
        }
        return out
    }
}

extension HFExternalQuantImporter {
    private struct AQLMVPTQExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    private static let aqlmCompanionSuffixes = [".codebooks", ".scales", ".scale"]
    private static let vptqCompanionSuffixes = [
        ".centroids", ".centroids.weight", ".res_centroids", ".res_centroids.weight",
        ".res_indices", ".weight_scale", ".weight_bias", ".perm", ".invert_perm",
    ]

    package static func exportAQLMVPTQCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let format = try HFAQLMVPTQParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing HF aqlm or vptq quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = AQLMVPTQExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            switch format {
            case .aqlm(let aqlmConfig):
                try exportAQLMShard(arrays: arrays, shard: shard, config: aqlmConfig, ctx: &ctx)
            case .vptq(let vptqConfig):
                try exportVPTQShard(arrays: arrays, shard: shard, config: vptqConfig, ctx: &ctx)
            }
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(format.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportAQLMShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFAQLMConfig,
        ctx: inout AQLMVPTQExportContext
    ) throws {
        for key in arrays.keys.sorted() where !aqlmCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outKey: String
            let outTensor: MLXArray
            if key.hasSuffix(".codes") {
                let stem = String(key.dropLast(".codes".count))
                guard !config.isIgnored(stem) else { continue }
                guard let codebooks = try ctx.companions.tensor(stem + ".codebooks", in: arrays, shard: shard) else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing codebooks for \(key)")
                }
                let scale = try (ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard)
                    ?? ctx.companions.tensor(stem + ".scale", in: arrays, shard: shard))
                outKey = stem + ".weight"
                outTensor = try dequantizeAQLM(codes: tensor, codebooks: codebooks, scale: scale, config: config, dtype: ctx.dtype)
                ctx.summary.tensors += 2 + (scale == nil ? 0 : 1)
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

    private static func exportVPTQShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFVPTQConfig,
        ctx: inout AQLMVPTQExportContext
    ) throws {
        for key in arrays.keys.sorted() where !vptqCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outKey: String
            let outTensor: MLXArray
            if key.hasSuffix(".indices") {
                let stem = String(key.dropLast(".indices".count))
                guard !config.isIgnored(stem) else { continue }
                outTensor = try decodeVPTQShardEntry(stem: stem, indices: tensor, arrays: arrays, shard: shard, config: config, ctx: &ctx)
                outKey = stem + ".weight"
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

    private static func decodeVPTQShardEntry(
        stem: String,
        indices: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        config: HFVPTQConfig,
        ctx: inout AQLMVPTQExportContext
    ) throws -> MLXArray {
        guard let centroids = try (ctx.companions.tensor(stem + ".centroids", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".centroids.weight", in: arrays, shard: shard)) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing centroids for \(stem).indices")
        }
        let ctrShape = try squeezeLeadingGroup(centroids.shape, label: "vptq centroids")
        guard ctrShape[1] == config.vectorLen else {
            throw BasaltError.modelConfigurationInvalid(
                path: shard.path,
                reason: "vptq vector_len mismatch for \(stem): config \(config.vectorLen) vs centroids \(ctrShape[1])"
            )
        }
        let resIndices = try ctx.companions.tensor(stem + ".res_indices", in: arrays, shard: shard)
        let resCentroids = try (ctx.companions.tensor(stem + ".res_centroids", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".res_centroids.weight", in: arrays, shard: shard))
        guard (resIndices == nil) == (resCentroids == nil) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "incomplete vptq residual tensors for \(stem)")
        }
        let residual = resIndices.flatMap { rIdx in resCentroids.map { HFVPTQResidualTensors(indices: rIdx, centroids: $0) } }
        let scale = try ctx.companions.tensor(stem + ".weight_scale", in: arrays, shard: shard)
        let bias = try ctx.companions.tensor(stem + ".weight_bias", in: arrays, shard: shard)
        let perm = try ctx.companions.tensor(stem + ".perm", in: arrays, shard: shard)
        ctx.summary.tensors += 2 + (residual == nil ? 0 : 2) + (scale == nil ? 0 : 1) + (bias == nil ? 0 : 1) + (perm == nil ? 0 : 1)
        return try dequantizeVPTQ(
            indices: indices,
            centroids: centroids,
            extras: HFVPTQExtras(residual: residual, affine: .init(scale: scale, bias: bias), perm: perm),
            dtype: ctx.dtype
        )
    }
}
