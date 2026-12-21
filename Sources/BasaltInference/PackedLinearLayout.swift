import BasaltCore
import MLX

extension DType {
    var isRealInferenceFloat: Bool {
        self == .float16 || self == .bfloat16 || self == .float32
    }
}

struct PackedLinearLayout {
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode

    var supported: Bool {
        switch mode {
        case .affine: KVCacheGeometry.supportedQuantizedGroupSizes.contains(groupSize) && [1, 2, 3, 4, 5, 6, 8].contains(bits)
        case .mxfp4: groupSize == 32 && bits == 4
        case .mxfp8: groupSize == 32 && bits == 8
        case .nvfp4: groupSize == 16 && bits == 4
        @unknown default: false
        }
    }

    func logicalShape(_ weight: MLXArray, scales: MLXArray, biases: MLXArray?) -> [Int]? {
        guard supported, weight.dtype == .uint32, weight.ndim >= 2,
              scales.ndim == weight.ndim, scales.shape.dropLast() == weight.shape.dropLast(),
              scales.dim(-1) > 0, scales.dim(-1) <= Int(Int32.max) / groupSize else { return nil }
        let width = scales.dim(-1) * groupSize
        guard weight.dim(-1) * 32 == width * bits else { return nil }
        switch mode {
        case .affine:
            guard let biases, scales.dtype.isRealInferenceFloat, biases.dtype == scales.dtype,
                  biases.shape == scales.shape else { return nil }
        default:
            guard scales.dtype == .uint8, biases == nil else { return nil }
        }
        var shape = scales.shape
        shape[shape.count - 1] = width
        return shape
    }
}
