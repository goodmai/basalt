import BasaltCore
import Foundation
import MLX
import MLXNN

public struct MemoryRoPEPair {
    public let cos: MLXArray
    public let sin: MLXArray
    public let excludeTrailingKeys: Int

    public init(cos: MLXArray, sin: MLXArray, excludeTrailingKeys: Int = 0) {
        self.cos = cos
        self.sin = sin
        self.excludeTrailingKeys = excludeTrailingKeys
    }
}

private enum Frontier4DMLXValidation {
    static func isSupportedFloat(_ dtype: DType) -> Bool {
        dtype == .float32 || dtype == .float16 || dtype == .bfloat16
    }

    static func ensureFiniteFP32(_ array: MLXArray, label: String) throws(BasaltError) -> MLXArray {
        guard isSupportedFloat(array.dtype) else {
            throw .invalidRequestStructure(details: "\(label): unsupported dtype \(array.dtype)")
        }
        let f32 = array.asType(.float32)
        guard array.size > 0 else { return f32 }
        let allFinite = MLX.all(MLX.isFinite(f32))
        eval(allFinite)
        guard allFinite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "\(label): contains non-finite values")
        }
        return f32
    }

    static func castAndValidateFinite(_ array32: MLXArray, to dtype: DType, label: String) throws(BasaltError) -> MLXArray {
        let cast = array32.asType(dtype)
        guard cast.size > 0 else { return cast }
        let allFinite = MLX.all(MLX.isFinite(cast))
        eval(allFinite)
        guard allFinite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "\(label): overflowed \(dtype) after cast")
        }
        return cast
    }

    static func validate4D(_ array: MLXArray, label: String) throws(BasaltError) {
        guard array.ndim == 4, array.dim(0) > 0, array.dim(1) > 0, array.dim(2) > 0, array.dim(3) > 0 else {
            throw .invalidRequestStructure(details: "\(label): expected non-empty 4D [B, H, S, D], got \(array.shape)")
        }
        guard isSupportedFloat(array.dtype) else {
            throw .invalidRequestStructure(details: "\(label): unsupported dtype \(array.dtype)")
        }
    }
}

public enum MemoryRoPEMLX {
    public static func sinCos(
        positions: [MemoryRoPEPosition],
        config: MemoryRoPEConfig
    ) throws(BasaltError) -> (cos: MLXArray, sin: MLXArray) {
        let host = try MemoryRoPECore.computeSinCos(positions: positions, config: config)
        let cosArr = MLXArray(host.cos, [host.seqLen, host.headDim])
        let sinArr = MLXArray(host.sin, [host.seqLen, host.headDim])
        return (cosArr, sinArr)
    }

    public static func apply(
        _ tensor: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        excludeTrailing: Int = 0
    ) throws(BasaltError) -> MLXArray {
        try Frontier4DMLXValidation.validate4D(tensor, label: "memory_rope input")
        let seqLen = tensor.dim(2)
        let headDim = tensor.dim(3)
        guard headDim >= 4, headDim.isMultiple(of: 2) else {
            throw .invalidRequestStructure(details: "memory_rope headDim must be even and >= 4")
        }
        guard cos.ndim == 2, sin.ndim == 2, cos.shape == sin.shape, cos.dim(1) == headDim else {
            throw .invalidRequestStructure(details: "memory_rope cos/sin shape mismatch for headDim \(headDim)")
        }
        let activeLen = try MemoryRoPECore.excludeTrailing(seqLen: seqLen, excludeCount: excludeTrailing)
        if activeLen == 0 {
            return tensor
        }
        guard cos.dim(0) == activeLen else {
            throw .invalidRequestStructure(details: "memory_rope cos seqLen \(cos.dim(0)) != activeLen \(activeLen)")
        }
        let inputDType = tensor.dtype
        let cos32 = try Frontier4DMLXValidation.ensureFiniteFP32(cos, label: "memory_rope cos")
        let sin32 = try Frontier4DMLXValidation.ensureFiniteFP32(sin, label: "memory_rope sin")
        let activeInput = activeLen == seqLen ? tensor : tensor[0..., 0..., ..<activeLen, 0...]
        let x32 = try Frontier4DMLXValidation.ensureFiniteFP32(activeInput, label: "memory_rope active slice")
        let cosView = cos32[.newAxis, .newAxis, 0..., 0...]
        let sinView = sin32[.newAxis, .newAxis, 0..., 0...]
        let half = headDim / 2
        let rotated = MLX.concatenated([-x32[.ellipsis, half...], x32[.ellipsis, ..<half]], axis: -1)
        let rotatedOut = try Frontier4DMLXValidation.castAndValidateFinite(x32 * cosView + rotated * sinView, to: inputDType, label: "memory_rope rotated output")
        if activeLen == seqLen {
            return rotatedOut
        }
        let tail = tensor[0..., 0..., activeLen..., 0...]
        return MLX.concatenated([rotatedOut, tail], axis: 2)
    }

    public static func memoryCrossAttention(
        query: MLXArray,
        key: MLXArray,
        value: MLXArray,
        queryRope: MemoryRoPEPair,
        keyRope: MemoryRoPEPair,
        scale: Float? = nil
    ) throws(BasaltError) -> MLXArray {
        try Frontier4DMLXValidation.validate4D(query, label: "memory_rope query")
        try Frontier4DMLXValidation.validate4D(key, label: "memory_rope key")
        try Frontier4DMLXValidation.validate4D(value, label: "memory_rope value")
        guard query.dim(0) == key.dim(0), query.dim(0) == value.dim(0),
              query.dim(1) == key.dim(1), query.dim(1) == value.dim(1),
              query.dim(3) == key.dim(3), key.dim(2) == value.dim(2)
        else {
            throw .invalidRequestStructure(details: "memory_rope cross-attention shape mismatch")
        }
        let resolvedScale = scale ?? pow(Float(query.dim(3)), -0.5)
        guard resolvedScale.isFinite, resolvedScale > 0.0 else {
            throw .invalidRequestStructure(details: "memory_rope attention scale must be finite and > 0")
        }
        let qRot = try apply(query, cos: queryRope.cos, sin: queryRope.sin, excludeTrailing: queryRope.excludeTrailingKeys)
        let kRot = try apply(key, cos: keyRope.cos, sin: keyRope.sin, excludeTrailing: keyRope.excludeTrailingKeys)
        let q32 = try Frontier4DMLXValidation.ensureFiniteFP32(qRot, label: "memory_rope qRot")
        let k32 = try Frontier4DMLXValidation.ensureFiniteFP32(kRot, label: "memory_rope kRot")
        let v32 = try Frontier4DMLXValidation.ensureFiniteFP32(value, label: "memory_rope value")
        let attn32 = MLXFast.scaledDotProductAttention(queries: q32, keys: k32, values: v32, scale: resolvedScale, mask: .none)
        _ = try Frontier4DMLXValidation.ensureFiniteFP32(attn32, label: "memory_rope attention output")
        return try Frontier4DMLXValidation.castAndValidateFinite(attn32, to: query.dtype, label: "memory_rope attention output")
    }
}

public enum GaussianTransport4DMLX {
    public static func transport(
        positions: MLXArray,
        velocities: MLXArray,
        deltaTime: Float
    ) throws(BasaltError) -> MLXArray {
        guard positions.ndim == 2, positions.dim(0) > 0, positions.dim(1) == 3,
              velocities.shape == positions.shape
        else {
            throw .invalidRequestStructure(details: "pixworld4d expected matching [N, 3] positions and velocities")
        }
        guard deltaTime.isFinite else {
            throw .invalidRequestStructure(details: "pixworld4d deltaTime must be finite")
        }
        let pos32 = try Frontier4DMLXValidation.ensureFiniteFP32(positions, label: "pixworld4d positions")
        let vel32 = try Frontier4DMLXValidation.ensureFiniteFP32(velocities, label: "pixworld4d velocities")
        let moved32 = pos32 + vel32 * deltaTime
        _ = try Frontier4DMLXValidation.ensureFiniteFP32(moved32, label: "pixworld4d transported")
        return try Frontier4DMLXValidation.castAndValidateFinite(moved32, to: positions.dtype, label: "pixworld4d transported")
    }
}

public enum UnifiedContinuousDiffusionMLX {
    public static func eulerStep(
        state: MLXArray,
        velocity: MLXArray,
        dt: Float
    ) throws(BasaltError) -> MLXArray {
        guard state.size > 0, state.shape == velocity.shape else {
            throw .invalidRequestStructure(details: "ucd eulerStep requires non-empty matching shapes")
        }
        guard dt.isFinite else {
            throw .invalidRequestStructure(details: "ucd eulerStep dt must be finite")
        }
        let state32 = try Frontier4DMLXValidation.ensureFiniteFP32(state, label: "ucd state")
        let vel32 = try Frontier4DMLXValidation.ensureFiniteFP32(velocity, label: "ucd velocity")
        let next32 = state32 + vel32 * dt
        _ = try Frontier4DMLXValidation.ensureFiniteFP32(next32, label: "ucd next state")
        return try Frontier4DMLXValidation.castAndValidateFinite(next32, to: state.dtype, label: "ucd next state")
    }
}
