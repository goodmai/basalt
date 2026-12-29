import BasaltCore
import Foundation
import MLX

extension ModelOptImporter {
    package static func estimatedBPW(for algorithm: String) -> Double {
        switch algorithm {
        case "MXFP8": 8.25
        case "FP8", "FP8_PER_CHANNEL_PER_TOKEN": 8.0
        case "MIXED_PRECISION": 5.0
        default: 4.5
        }
    }

    package static func supportsLosslessNVFP4FastPath(algorithm: String) -> Bool {
        algorithm == "NVFP4" || algorithm == "MIXED_PRECISION"
    }

    package static func supportsLosslessNVFP4FastPath(format: String) -> Bool {
        format == "modelopt:nvfp4" || format == "modelopt:mixed_precision"
    }

    static func validateGroupSize(_ groupSize: Int, algorithm: String) throws(Refused) {
        switch algorithm {
        case "NVFP4", "MIXED_PRECISION":
            guard groupSize == 16 else {
                throw Refused(description: "ModelOpt \(algorithm) group_size \(groupSize) is not 16")
            }
        case "MXFP8":
            guard groupSize == 32 else {
                throw Refused(description: "ModelOpt MXFP8 group_size \(groupSize) is not 32")
            }
        case "FP8", "FP8_PER_CHANNEL_PER_TOKEN":
            break
        default:
            throw Refused(description: "ModelOpt quant_algo \(algorithm) is not imported; only \(Self.supported.joined(separator: ", ")) are (#677)")
        }
    }

    static func defaultGroupSize(for algorithm: String) -> Int {
        algorithm == "MXFP8" ? 32 : 16
    }

    static func scaleTensor(stem: String, in arrays: [String: MLXArray]) -> MLXArray? {
        arrays[stem + ".weight_scale"] ?? arrays[stem + ".weight_scale_inv"]
    }

    static func isPerChannelFP8Scale(_ scale: MLXArray, for weight: MLXArray) -> Bool {
        guard weight.ndim == 2, scale.dtype.isFloatingPoint else { return false }
        let rows = weight.dim(0)
        return scale.shape == [rows, 1] || scale.shape == [rows]
    }

    static func isMXFP8Scale(_ scale: MLXArray, for weight: MLXArray) -> Bool {
        guard (2 ... 3).contains(weight.ndim),
              scale.ndim == weight.ndim,
              weight.dim(-1) > 0,
              weight.dim(-1).isMultiple(of: 32),
              Array(scale.shape.dropLast()) == Array(weight.shape.dropLast()),
              scale.dim(-1) == weight.dim(-1) / 32 else {
            return false
        }
        return scale.dtype == .uint8 || scale.dtype.isFloatingPoint
    }

    static func topLevelQuantization(algorithm: String, groupSize: Int) -> (mode: String, bits: Int, groupSize: Int) {
        switch algorithm {
        case "MXFP8": ("mxfp8", 8, 32)
        case "FP8", "FP8_PER_CHANNEL_PER_TOKEN": ("affine", 8, fp8GroupSize)
        default: ("nvfp4", 4, groupSize)
        }
    }

    static func stemQuantization(
        stem: String,
        weights: [String: MLXArray]
    ) -> (mode: String, bits: Int, groupSize: Int)? {
        guard let weight = weights[stem + ".weight"], let scales = weights[stem + ".scales"] else { return nil }
        if weights[stem + ".global_scale"] != nil {
            return ("nvfp4", 4, 16)
        }
        if weights[stem + ".biases"] != nil {
            let cols = weight.dim(-1) * 4
            let scaleCols = max(1, scales.dim(-1))
            let inferredGroup = cols.isMultiple(of: scaleCols) ? (cols / scaleCols) : fp8GroupSize
            return ("affine", 8, inferredGroup)
        }
        return ("mxfp8", 8, 32)
    }
}

extension ModelOptImporter {
    static func fp8(stem: String, weight: MLXArray, scale: MLXArray) -> (arrays: [String: MLXArray], relativeRMSE: Float) {
        let dense = fromFP8(weight, dtype: .float32) * scale.asType(.float32).reshaped([])
        let (wq, scales, biases) = MLX.quantized(dense, groupSize: fp8GroupSize, bits: 8)
        let back = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: fp8GroupSize, bits: 8, dtype: .float32)
        var arrays = [stem + ".weight": wq, stem + ".scales": scales.asType(.bfloat16)]
        arrays[stem + ".biases"] = biases?.asType(.bfloat16)
        return (arrays, relativeRMSE(back, dense))
    }

    package static func dequantizeFP8PerChannel(
        weight: MLXArray,
        scale: MLXArray,
        dtype: DType = .float32
    ) -> MLXArray {
        let rows = weight.dim(0)
        let expanded = scale.asType(.float32).reshaped([rows, 1])
        return (fromFP8(weight, dtype: .float32) * expanded).asType(dtype)
    }

    package static func fp8PerChannel(
        stem: String,
        weight: MLXArray,
        scale: MLXArray,
        denseDType: DType = .bfloat16
    ) -> (arrays: [String: MLXArray], relativeRMSE: Float, keptDense: Bool) {
        let dense = dequantizeFP8PerChannel(weight: weight, scale: scale, dtype: .float32)
        let cols = weight.dim(1)
        let groupSize: Int? = if cols.isMultiple(of: fp8GroupSize) {
            fp8GroupSize
        } else if cols.isMultiple(of: 32) {
            32
        } else {
            nil
        }
        guard let groupSize else {
            let castDense = dense.asType(denseDType)
            let rmse = relativeRMSE(castDense, dense)
            return ([stem + ".weight": castDense], rmse, true)
        }
        let (wq, scales, biases) = MLX.quantized(dense, groupSize: groupSize, bits: 8)
        let back = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: 8, dtype: .float32)
        let rmse = relativeRMSE(back, dense)
        var arrays = [stem + ".weight": wq, stem + ".scales": scales.asType(.bfloat16)]
        arrays[stem + ".biases"] = biases?.asType(.bfloat16)
        return (arrays, rmse, false)
    }

    package static func dequantizeMXFP8(
        weight: MLXArray,
        scale: MLXArray,
        dtype: DType = .float32
    ) throws(Refused) -> MLXArray {
        do {
            return try UniversalSourceReader.dequantizeHFMXFP8(weight, scaleInv: scale, blockSize: (1, 32), dtype: dtype)
        } catch {
            throw Refused(description: "ModelOpt MXFP8 decode failed: \(error.localizedDescription)")
        }
    }

    package static func mxfp8(
        stem: String,
        weight: MLXArray,
        scale: MLXArray
    ) throws(Refused) -> (arrays: [String: MLXArray], relativeRMSE: Float) {
        guard isMXFP8Scale(scale, for: weight) else {
            throw Refused(description: "\(stem) has incompatible MXFP8 weight \(weight.shape) and scale \(scale.shape)")
        }
        if scale.dtype == .uint8 {
            let packed = contiguous(weight).view(dtype: .uint32)
            let scales = scale.asType(.uint8)
            return ([stem + ".weight": packed, stem + ".scales": scales], 0)
        }
        let dense = try dequantizeMXFP8(weight: weight, scale: scale, dtype: .float32)
        let (wq, scales, _) = MLX.quantized(dense, groupSize: 32, bits: 8, mode: .mxfp8)
        let back = MLX.dequantized(wq, scales: scales, biases: nil, groupSize: 32, bits: 8, mode: .mxfp8, dtype: .float32)
        return ([stem + ".weight": wq, stem + ".scales": scales], relativeRMSE(back, dense))
    }

    enum FP8MXFP8Kind {
        case fp8, fp8PerChannel, mxfp8
    }

    func convertFP8OrMXFP8(
        kind: FP8MXFP8Kind,
        stem: String,
        weight: MLXArray,
        arrays: [String: MLXArray],
        denseDType: DType,
        summary: inout Summary
    ) throws(Refused) -> [String: MLXArray] {
        guard let scale = Self.scaleTensor(stem: stem, in: arrays) else {
            throw Refused(description: "\(stem) is missing FP8/MXFP8 weight_scale")
        }
        var out: [String: MLXArray]
        switch kind {
        case .fp8:
            summary.fp8 += 1
            let (converted, rmse) = Self.fp8(stem: stem, weight: weight, scale: scale)
            summary.fp8MaxRelativeRMSE = max(summary.fp8MaxRelativeRMSE, rmse)
            out = converted
        case .fp8PerChannel:
            summary.fp8 += 1
            summary.fp8PerChannel += 1
            let (converted, rmse, keptDense) = Self.fp8PerChannel(stem: stem, weight: weight, scale: scale, denseDType: denseDType)
            summary.fp8MaxRelativeRMSE = max(summary.fp8MaxRelativeRMSE, rmse)
            if keptDense { summary.oddGroupReport.keptDenseStems.append(stem) }
            out = converted
        case .mxfp8:
            summary.mxfp8 += 1
            let (converted, rmse) = try Self.mxfp8(stem: stem, weight: weight, scale: scale)
            summary.fp8MaxRelativeRMSE = max(summary.fp8MaxRelativeRMSE, rmse)
            out = converted
        }
        out[stem + ".bias"] = arrays[stem + ".bias"]
        return out
    }

    private static func relativeRMSE(_ approx: MLXArray, _ exact: MLXArray) -> Float {
        let a = approx.asType(.float32)
        let e = exact.asType(.float32)
        let rmse = sqrt(mean(square(a - e))) / maximum(sqrt(mean(square(e))), MLXArray(Float(1e-12)))
        eval(rmse)
        return rmse.item(Float.self)
    }
}
