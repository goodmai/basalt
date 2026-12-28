import BasaltCore
import MLX
import MLXNN

enum HiFloat4Projection {
    static let groupSize = HiFloat4Config.defaultGroup2Size
    static let table = (0 ..< 16).map { FisherQuantHiFloat4Core.decodeE2M1Code(UInt8($0)) }
    private static let projection = PackedLookup4(name: "hifloat4", table: table)
    @TaskLocal static var registry: NativeKernelStatusRegistry = .shared

    static func values(_ codes: MLXArray, scales: MLXArray, dtype: DType) -> MLXArray {
        NF4Metal.lookupValues(codes, scales: scales, groupSize: groupSize, dtype: dtype, table: table)
    }

    static func project(_ x: MLXArray, codes: MLXArray, scales: MLXArray, training: Bool) -> MLXArray {
        projection.project(x, codes: codes, scales: scales, groupSize: groupSize, training: training, registry: registry)
    }
}

final class HiFloat4Linear: Linear {
    @ParameterInfo(key: "scales") var scales: MLXArray

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 8) }

    init(weight: MLXArray, scales: MLXArray, bias: MLXArray?) {
        self._scales.wrappedValue = scales
        super.init(weight: weight, bias: bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let out = HiFloat4Projection.project(x, codes: weight, scales: scales, training: training)
        guard let bias else { return out }
        return out + bias
    }
}

final class HiFloat4Embedding: Embedding {
    @ParameterInfo(key: "scales") var scales: MLXArray
    let dtype: DType

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 8) }

    init(weight: MLXArray, scales: MLXArray, dtype: DType) {
        self.dtype = dtype
        self._scales.wrappedValue = scales
        super.init(weight: weight)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        HiFloat4Projection.values(weight[x], scales: scales[x], dtype: dtype)
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        HiFloat4Projection.project(x, codes: weight, scales: scales, training: training)
    }
}
