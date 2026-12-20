import BasaltCore
import MLX
import MLXLMCommon
import MLXNN

public enum ALiBiAttentionBias {
    public static func slopesArray(numHeads: Int, dtype: DType = .float32) -> MLXArray {
        let values = ALiBiCore.slopes(numHeads: numHeads)
        guard !values.isEmpty else { return MLXArray.zeros([0], dtype: dtype) }
        let tensor = MLXArray(values)
        return dtype == .float32 ? tensor : tensor.asType(dtype)
    }

    public static func causalBias(
        numHeads: Int,
        queryLength: Int,
        keyLength: Int,
        offset: Int = 0,
        dtype: DType = .float32
    ) -> MLXArray {
        causalBias(
            slopes: slopesArray(numHeads: numHeads, dtype: .float32),
            queryLength: queryLength,
            keyLength: keyLength,
            offset: offset,
            dtype: dtype
        )
    }

    public static func causalBias(
        slopes: MLXArray,
        queryLength: Int,
        keyLength: Int,
        offset: Int = 0,
        dtype: DType = .float32
    ) -> MLXArray {
        let numHeads = slopes.size
        guard numHeads > 0, queryLength > 0, keyLength > 0 else {
            return MLXArray.zeros([1, max(0, numHeads), max(0, queryLength), max(0, keyLength)], dtype: dtype)
        }
        let start = max(0, offset)
        let qPositions = MLXArray(Int32(start) ..< Int32(start + queryLength)).reshaped(queryLength, 1)
        let kPositions = MLXArray(Int32(0) ..< Int32(keyLength)).reshaped(1, keyLength)
        let distances = (kPositions - qPositions).reshaped(1, 1, queryLength, keyLength)
        let visible = (kPositions .<= qPositions).reshaped(1, 1, queryLength, keyLength)
        let headSlopes = slopes.asType(.float32).reshaped(1, numHeads, 1, 1)
        let linearBias = headSlopes * distances.asType(.float32)
        let masked = MLX.where(visible, linearBias, MLXArray(-Float.infinity, dtype: .float32))
        return dtype == .float32 ? masked : masked.asType(dtype)
    }
}

public final class ALiBiCausalAttention: Module {
    public let hiddenSize: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let headDim: Int
    public let scale: Float
    public let slopes: [Float]

    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear

    public init(
        hiddenSize: Int,
        numHeads: Int,
        numKVHeads: Int? = nil,
        headDim: Int? = nil,
        bias: Bool = false
    ) throws(BasaltError) {
        let resolved = try Self.validateDimensions(
            hiddenSize: hiddenSize,
            numHeads: numHeads,
            numKVHeads: numKVHeads,
            headDim: headDim
        )
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.numKVHeads = resolved.kvHeads
        self.headDim = resolved.headDim
        self.scale = 1.0 / Float(resolved.headDim).squareRoot()
        self.slopes = ALiBiCore.slopes(numHeads: numHeads)
        self._qProj.wrappedValue = Linear(hiddenSize, numHeads * resolved.headDim, bias: bias)
        self._kProj.wrappedValue = Linear(hiddenSize, resolved.kvHeads * resolved.headDim, bias: bias)
        self._vProj.wrappedValue = Linear(hiddenSize, resolved.kvHeads * resolved.headDim, bias: bias)
        self._oProj.wrappedValue = Linear(numHeads * resolved.headDim, hiddenSize, bias: bias)
        super.init()
    }
}

extension ALiBiCausalAttention {
    public func callAsFunction(_ x: MLXArray, cache: KVCache? = nil) -> MLXArray {
        let batch = x.dim(0)
        let queryLength = x.dim(1)
        let prevOffset = cache?.offset ?? 0
        let queries = qProj(x).reshaped(batch, queryLength, numHeads, headDim).transposed(0, 2, 1, 3)
        var keys = kProj(x).reshaped(batch, queryLength, numKVHeads, headDim).transposed(0, 2, 1, 3)
        var values = vProj(x).reshaped(batch, queryLength, numKVHeads, headDim).transposed(0, 2, 1, 3)
        if let cache {
            (keys, values) = cache.update(keys: keys, values: values)
        }
        let bias = ALiBiAttentionBias.causalBias(
            slopes: MLXArray(slopes),
            queryLength: queryLength,
            keyLength: keys.dim(2),
            offset: prevOffset,
            dtype: queries.dtype
        )
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: keys,
            values: values,
            scale: scale,
            mask: .array(bias)
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, queryLength, numHeads * headDim))
    }

    private static func validateDimensions(
        hiddenSize: Int,
        numHeads: Int,
        numKVHeads: Int?,
        headDim: Int?
    ) throws(BasaltError) -> (kvHeads: Int, headDim: Int) {
        try ALiBiConfiguration(numHeads: numHeads).validated(path: "ALiBiCausalAttention")
        let resolvedKVHeads = numKVHeads ?? numHeads
        let resolvedHeadDim = headDim ?? (hiddenSize / numHeads)
        let exactSplit = headDim != nil || hiddenSize == numHeads * resolvedHeadDim
        guard hiddenSize > 0, resolvedKVHeads > 0, resolvedHeadDim > 0,
              numHeads.isMultiple(of: resolvedKVHeads), exactSplit
        else {
            throw BasaltError.modelConfigurationInvalid(
                path: "ALiBiCausalAttention",
                reason: "Invalid attention dimensions: hiddenSize=\(hiddenSize), numHeads=\(numHeads), numKVHeads=\(resolvedKVHeads), headDim=\(resolvedHeadDim)"
            )
        }
        return (resolvedKVHeads, resolvedHeadDim)
    }
}
