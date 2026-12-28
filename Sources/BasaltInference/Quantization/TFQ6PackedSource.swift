import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct TFQ6PackedSource {
    let packed: PackedWeight
    let preScale: MLXArray?
    private let declaredAffine: Bool

    static func residualConfig(_ metadata: [String: Any]?, at url: URL) throws(BasaltError) -> [String: Any]? {
        guard let entry = metadata?["residual_quantization"] else { return nil }
        guard let result = entry as? [String: Any] else {
            throw .modelConfigurationInvalid(path: url.path, reason: "invalid residual_quantization")
        }
        return result
    }

    init?(_ input: TFQ6DequantRequest, companions: inout ShardCompanions) throws {
        guard input.key.hasSuffix(".weight"), input.tensor.dtype == .uint32 else { return nil }
        let base = input.base
        let config = input.srcQuant ?? [:]
        guard let overrides = (config["overrides"] ?? config) as? [String: Any] else {
            throw input.invalidPackedSource
        }
        let layer = LayerPathCandidates.candidates(for: base).compactMap { overrides[$0] }.first
        guard layer == nil || layer is [String: Any],
              let scales = try companions.tensor("\(base).scales", in: input.arrays, shard: input.shardURL) else {
            throw input.invalidPackedSource
        }
        let biases = try companions.tensor("\(base).biases", in: input.arrays, shard: input.shardURL)
        let global = try companions.tensor("\(base).global_scale", in: input.arrays, shard: input.shardURL)
        preScale = try companions.tensor("\(base).pre_scale", in: input.arrays, shard: input.shardURL)
        let entry = layer as? [String: Any]
        let spec = try input.layout(override: entry, scales: scales, biases: biases)
        let method = (entry?["quant_method"] ?? config["quant_method"] ?? "mlx") as? String
        declaredAffine = (entry?["bits"] ?? config["bits"]) != nil
            && (entry?["group_size"] ?? config["group_size"]) != nil
            && (method?.lowercased() == "mlx" || method?.lowercased() == "affine")
        if let global {
            guard spec.mode == .nvfp4, global.dtype.isFloatingPoint,
                  global.size == 1 || UniversalSourceReader.isPerLeadingSliceGlobalScale(global, count: input.tensor.dim(0)) else {
                throw input.invalidPackedSource
            }
        }
        if let preScale {
            let width = scales.dim(-1) * spec.groupSize
            let expected = Array(scales.shape.dropLast(2)) + [width]
            guard width.isMultiple(of: 64), preScale.dtype.isFloatingPoint, preScale.shape == expected else {
                throw input.invalidPackedSource
            }
        }
        packed = PackedWeight(scales: scales, biases: biases, globalScale: global, quantization: spec)
    }

    func matchesResidual(bits: Int) -> Bool {
        let q = packed.quantization
        let width = packed.scales.dim(-1) * q.groupSize
        let group = width.isMultiple(of: 64) ? 64 : 32
        return declaredAffine && preScale == nil && packed.globalScale == nil
            && packed.scales.ndim == 2 && packed.scales.dtype == .bfloat16
            && q.mode == .affine && q.groupSize == group && q.bits == bits
    }

    func dense(_ weight: MLXArray) -> MLXArray {
        let value = WeightConverter.dense(weight, packed).asType(.float32)
        guard let preScale else { return value }
        if value.ndim == 2 {
            return MACaQMath.rotateBlocks(value, blockSize: 64) * preScale.asType(.float32)
        }
        return stacked((0 ..< value.dim(0)).map { i in
            MACaQMath.rotateBlocks(value[i], blockSize: 64) * preScale[i].asType(.float32)
        }, axis: 0)
    }
}

extension TFQ6DequantRequest {
    fileprivate var invalidPackedSource: BasaltError {
        .modelConfigurationInvalid(path: shardURL.path, reason: "invalid packed weight, quantization or companions for \(base)")
    }

    fileprivate func layout(
        override: [String: Any]?, scales: MLXArray, biases: MLXArray?
    ) throws(BasaltError) -> BaseConfiguration.Quantization {
        let kind = (override?["quant_method"] ?? srcQuant?["quant_method"]) as? String
        let inferred = biases == nil && scales.dtype == .uint8 ? "mxfp4" : "affine"
        let fallback = kind.flatMap { QuantizationMode(rawValue: $0.lowercased()) }?.rawValue ?? inferred
        guard let name = (override?["mode"] ?? srcQuant?["mode"] ?? fallback) as? String,
              let mode = QuantizationMode(rawValue: name.lowercased()),
              let bits = Self.integer(override?["bits"] ?? srcQuant?["bits"] ?? 4),
              let group = Self.integer(override?["group_size"] ?? srcQuant?["group_size"]
                ?? BaseConfiguration.Quantization.defaultGroupSize(for: mode)),
              Self.supports(mode: mode, bits: bits, group: group),
              (2 ... 3).contains(tensor.ndim), tensor.ndim == scales.ndim,
              tensor.shape.dropLast() == scales.shape.dropLast(),
              tensor.shape.allSatisfy({ $0 > 0 }), scales.dim(-1) > 0,
              tensor.dim(-1) <= Int(Int32.max) / 32,
              tensor.dim(-1) * 32 == scales.dim(-1) * group * bits else {
            throw invalidPackedSource
        }
        if mode == .affine {
            guard let biases, biases.shape == scales.shape, scales.dtype.isFloatingPoint,
                  biases.dtype == scales.dtype else { throw invalidPackedSource }
        } else {
            guard biases == nil, scales.dtype == .uint8 else { throw invalidPackedSource }
        }
        return BaseConfiguration.Quantization(groupSize: group, bits: bits, mode: mode)
    }

    private static func integer(_ value: Any) -> Int? {
        guard let n = value as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else { return nil }
        return value as? Int
    }

    private static func supports(mode: QuantizationMode, bits: Int, group: Int) -> Bool {
        switch mode {
        case .affine: [1, 2, 3, 4, 5, 6, 8].contains(bits) && [32, 64, 128].contains(group)
        case .mxfp4: bits == 4 && group == 32
        case .mxfp8: bits == 8 && group == 32
        case .nvfp4: bits == 4 && group == 16
        }
    }
}
