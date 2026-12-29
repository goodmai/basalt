import Foundation
import MLX
import MLXNN

package final class HYV4FlashIHCPre: Module {
    package let hiddenSize: Int
    package let hcMult: Int
    package let hcMagnitude: Float
    package let hcEps: Float
    package let rmsNormEps: Float

    @ParameterInfo(key: "hc_base") package var hcBase: MLXArray
    @ParameterInfo(key: "hc_fn") package var hcFn: MLXArray
    @ParameterInfo(key: "hc_scale") package var hcScale: MLXArray

    package init(
        hiddenSize: Int,
        hcMult: Int = 4,
        hcMagnitude: Float = 2.0,
        hcEps: Float = 1e-6,
        rmsNormEps: Float? = nil
    ) {
        let rate = max(hcMult, 1)
        let dim = max(hiddenSize, 1)
        self.hiddenSize = dim
        self.hcMult = rate
        self.hcMagnitude = hcMagnitude
        self.hcEps = hcEps
        self.rmsNormEps = rmsNormEps ?? hcEps
        let preInit = MLXArray.full(
            [rate],
            values: MLXArray(Self.defaultPreBase(rate: rate)),
            dtype: .float32
        )
        let postInit = MLXArray.zeros([rate], dtype: .float32)
        self._hcBase.wrappedValue = concatenated([preInit, postInit], axis: 0)
        self._hcFn.wrappedValue = MLXArray.zeros([2 * rate, rate * dim], dtype: .float32)
        self._hcScale.wrappedValue = MLXArray.zeros([2], dtype: .float32)
        super.init()
        train(false)
    }
}

extension HYV4FlashIHCPre {
    package func callAsFunction(_ streams: MLXArray) -> (hPre: MLXArray, hPost: MLXArray) {
        computeGates(streams)
    }

    package func computeGates(_ streams: MLXArray) -> (hPre: MLXArray, hPost: MLXArray) {
        let x = streams.dtype == .float32 ? streams : streams.asType(.float32)
        let leading = Array(x.shape.dropLast(2))
        let n = x.dim(-2)
        let d = x.dim(-1)
        if x.size == 0 {
            let emptyShape = leading + [n]
            return (
                MLXArray.zeros(emptyShape, dtype: .float32),
                MLXArray.zeros(emptyShape, dtype: .float32)
            )
        }
        let flatDim = n * d
        let flat = x.reshaped(leading + [flatDim])
        let invRms = rsqrt((flat * flat).mean(axis: -1, keepDims: true) + rmsNormEps)
        let mixes = Self.project(flat: flat, weight: hcFn, outDims: 2 * n, flatDim: flatDim) * invRms
        let preLogits = mixes[.ellipsis, 0 ..< n]
        let postLogits = mixes[.ellipsis, n ..< (2 * n)]
        let (preBase, postBase) = Self.splitBase(hcBase, rate: n)
        let (preScale, postScale) = Self.splitScale(hcScale)
        let hPre = sigmoid(preLogits * preScale + preBase) + hcEps
        let hPost = hcMagnitude * sigmoid(postLogits * postScale + postBase) + hcEps
        return (hPre, hPost)
    }

    static func defaultPreBase(rate: Int) -> Float {
        Float(-Foundation.log(Double(max(rate - 1, 1))))
    }

    static func project(
        flat: MLXArray,
        weight: MLXArray,
        outDims: Int,
        flatDim: Int
    ) -> MLXArray {
        let w = weight.dtype == .float32 ? weight : weight.asType(.float32)
        if w.ndim == 2 && w.dim(0) == outDims && w.dim(1) == flatDim {
            return matmul(flat, w.transposed())
        }
        return matmul(flat, w)
    }

    private static func splitBase(_ base: MLXArray, rate: Int) -> (pre: MLXArray, post: MLXArray) {
        let b = base.dtype == .float32 ? base : base.asType(.float32)
        if b.ndim == 1 {
            if b.dim(0) == 2 * rate {
                return (b[0 ..< rate], b[rate ..< (2 * rate)])
            }
            return (b, b)
        }
        if b.ndim == 2 {
            if b.dim(0) == rate && b.dim(1) == 2 {
                return (b[0..., 0], b[0..., 1])
            }
            if b.dim(0) == 2 && b.dim(1) == rate {
                return (b[0], b[1])
            }
        }
        let flat = b.reshaped(-1)
        if flat.dim(0) >= 2 * rate {
            return (flat[0 ..< rate], flat[rate ..< (2 * rate)])
        }
        return (flat, flat)
    }

    private static func splitScale(_ scale: MLXArray) -> (pre: MLXArray, post: MLXArray) {
        let s = scale.dtype == .float32 ? scale : scale.asType(.float32)
        let flat = s.reshaped(-1)
        if flat.dim(0) >= 2 {
            return (flat[0], flat[1])
        }
        if flat.dim(0) == 1 {
            let scalar = flat[0]
            return (scalar, scalar)
        }
        let zero = MLXArray(Float(0))
        return (zero, zero)
    }
}

package final class HYV4FlashIHCLayer: Module {
    @ModuleInfo(key: "hc_pre") package var hcPre: HYV4FlashIHCPre

    package init(
        hiddenSize: Int,
        hcMult: Int = 4,
        hcMagnitude: Float = 2.0,
        hcEps: Float = 1e-6,
        rmsNormEps: Float? = nil
    ) {
        self._hcPre.wrappedValue = HYV4FlashIHCPre(
            hiddenSize: hiddenSize,
            hcMult: hcMult,
            hcMagnitude: hcMagnitude,
            hcEps: hcEps,
            rmsNormEps: rmsNormEps
        )
        super.init()
        train(false)
    }
}

extension HYV4FlashIHCLayer {
    package func read(_ streams: MLXArray) -> MLXArray {
        let (hPre, _) = hcPre.computeGates(streams)
        return Self.combineRead(streams, hPre: hPre)
    }

    package func merge(_ streams: MLXArray, sublayerOutput: MLXArray) -> MLXArray {
        let (_, hPost) = hcPre.computeGates(streams)
        return Self.combineMerge(streams, sublayerOutput: sublayerOutput, hPost: hPost)
    }

    package func apply(_ streams: MLXArray, body: (MLXArray) -> MLXArray) -> MLXArray {
        let (hPre, hPost) = hcPre.computeGates(streams)
        let sublayerInput = Self.combineRead(streams, hPre: hPre)
        let sublayerOutput = body(sublayerInput)
        return Self.combineMerge(streams, sublayerOutput: sublayerOutput, hPost: hPost)
    }

    package static func expandStreams(_ x: MLXArray, hcMult: Int) -> MLXArray {
        let rate = max(hcMult, 1)
        let targetShape = Array(x.shape.dropLast()) + [rate, x.dim(-1)]
        return broadcast(x.expandedDimensions(axis: -2), to: targetShape)
    }

    static func combineRead(_ streams: MLXArray, hPre: MLXArray) -> MLXArray {
        let targetDType = streams.dtype
        let x = targetDType == .float32 ? streams : streams.asType(.float32)
        let summed = (x * hPre.expandedDimensions(axis: -1)).sum(axis: -2)
        return summed.dtype == targetDType ? summed : summed.asType(targetDType)
    }

    private static func combineMerge(
        _ streams: MLXArray,
        sublayerOutput: MLXArray,
        hPost: MLXArray
    ) -> MLXArray {
        let targetDType = streams.dtype
        let x = targetDType == .float32 ? streams : streams.asType(.float32)
        let y = sublayerOutput.dtype == .float32 ? sublayerOutput : sublayerOutput.asType(.float32)
        let writeTerm = hPost.expandedDimensions(axis: -1) * y.expandedDimensions(axis: -2)
        let merged = x + writeTerm
        return merged.dtype == targetDType ? merged : merged.asType(targetDType)
    }
}

package final class HYV4FlashIHCHead: Module {
    package let hiddenSize: Int
    package let hcMult: Int
    package let hcMagnitude: Float
    package let hcEps: Float
    package let rmsNormEps: Float

    @ParameterInfo(key: "hc_head_base") package var hcHeadBase: MLXArray
    @ParameterInfo(key: "hc_head_fn") package var hcHeadFn: MLXArray
    @ParameterInfo(key: "hc_head_scale") package var hcHeadScale: MLXArray

    package init(
        hiddenSize: Int,
        hcMult: Int = 4,
        hcMagnitude: Float = 2.0,
        hcEps: Float = 1e-6,
        rmsNormEps: Float? = nil
    ) {
        let rate = max(hcMult, 1)
        let dim = max(hiddenSize, 1)
        self.hiddenSize = dim
        self.hcMult = rate
        self.hcMagnitude = hcMagnitude
        self.hcEps = hcEps
        self.rmsNormEps = rmsNormEps ?? hcEps
        self._hcHeadBase.wrappedValue = MLXArray.full(
            [rate],
            values: MLXArray(HYV4FlashIHCPre.defaultPreBase(rate: rate)),
            dtype: .float32
        )
        self._hcHeadFn.wrappedValue = MLXArray.zeros([rate, rate * dim], dtype: .float32)
        self._hcHeadScale.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
        train(false)
    }
}

extension HYV4FlashIHCHead {
    package func computeWeights(_ streams: MLXArray) -> MLXArray {
        let x = streams.dtype == .float32 ? streams : streams.asType(.float32)
        let leading = Array(x.shape.dropLast(2))
        let n = x.dim(-2)
        let d = x.dim(-1)
        if x.size == 0 {
            return MLXArray.zeros(leading + [n], dtype: .float32)
        }
        let flatDim = n * d
        let flat = x.reshaped(leading + [flatDim])
        let invRms = rsqrt((flat * flat).mean(axis: -1, keepDims: true) + rmsNormEps)
        let mixes = HYV4FlashIHCPre.project(flat: flat, weight: hcHeadFn, outDims: n, flatDim: flatDim) * invRms
        let scale = hcHeadScale.dtype == .float32 ? hcHeadScale : hcHeadScale.asType(.float32)
        let base = hcHeadBase.dtype == .float32 ? hcHeadBase : hcHeadBase.asType(.float32)
        return sigmoid(mixes * scale + base) + hcEps
    }

    package func callAsFunction(_ streams: MLXArray) -> MLXArray {
        let weights = computeWeights(streams)
        return HYV4FlashIHCLayer.combineRead(streams, hPre: weights)
    }
}
