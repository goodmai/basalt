import BasaltCore
import MLX
import MLXNN

final class LAMQNestedLinear: Linear {
    private static let projection = PackedLookup4(
        name: "lamq_nested4",
        table: LAMQNestedMultiRateWeights.companderLevels(bits: 4).map(Float.init))
    @TaskLocal static var registry: NativeKernelStatusRegistry = .shared

    @ParameterInfo(key: "lamq_scales") var rowScales: MLXArray
    @ParameterInfo(key: "lamq_signs") var signs: MLXArray
    let block: Int

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 8) }

    init(weight: MLXArray, scales: MLXArray, signs: MLXArray, block: Int, bias: MLXArray?) {
        self.block = block
        self._rowScales.wrappedValue = scales
        self._signs.wrappedValue = signs
        super.init(weight: weight, bias: bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let rotated = MACaQFusedKernels.blockHadamard(
            x.asType(.float32), scaleVector: signs, blockSize: block, isInverse: false)
        let result = Self.projection.project(
            rotated, codes: weight, scales: rowScales, groupSize: shape.1, training: training, registry: Self.registry)
        if let bias { return (result + bias.asType(.float32)).asType(x.dtype) }
        return result.asType(x.dtype)
    }

    static func pack(_ bitPlanes: MLXArray) -> MLXArray {
        var words = MLXArray.zeros([bitPlanes.dim(0), bitPlanes.dim(2)], dtype: .uint32)
        for plane in 0 ..< 4 {
            var bits = bitPlanes[0..., plane, 0...].asType(.uint32)
            bits = (bits | (bits << UInt32(12))) & UInt32(0x000f000f)
            bits = (bits | (bits << UInt32(6))) & UInt32(0x03030303)
            bits = (bits | (bits << UInt32(3))) & UInt32(0x11111111)
            words = words | (bits << UInt32(3 - plane))
        }
        return words
    }
}
