import BasaltCore
import Foundation
import MLX
import MLXNN

public final class S4HiPPOLayer: Module {
    public let configuration: S4Configuration
    public let modelDim: Int
    public let stateDim: Int

    @ParameterInfo(key: "log_neg_a") public var logNegA: MLXArray
    @ParameterInfo(key: "log_dt") public var logDt: MLXArray
    @ParameterInfo(key: "b_param") public var bParam: MLXArray
    @ParameterInfo(key: "c_param") public var cParam: MLXArray
    @ParameterInfo(key: "d_skip") public var dSkip: MLXArray

    public init(_ configuration: S4Configuration) throws(BasaltError) {
        let validated = try configuration.validated()
        self.configuration = validated
        self.modelDim = validated.modelDim
        self.stateDim = validated.stateDim

        let initial = Self.makeInitialParameters(for: validated)
        self._logNegA.wrappedValue = MLXArray(initial.logNegA, [validated.modelDim, validated.stateDim])
        self._logDt.wrappedValue = MLXArray(initial.logDt, [validated.modelDim])
        self._bParam.wrappedValue = MLXArray(initial.b, [validated.modelDim, validated.stateDim])
        self._cParam.wrappedValue = MLXArray(initial.c, [validated.modelDim, validated.stateDim])
        self._dSkip.wrappedValue = MLXArray.ones([validated.modelDim], dtype: .float32)
    }

    public func discretizedParameters() -> (aBar: MLXArray, bBar: MLXArray) {
        let parts = discretizedLogSpace()
        return (aBar: parts.aBar, bBar: parts.bBar)
    }

    public func causalKernel(length: Int) -> MLXArray {
        guard length > 0 else {
            return MLXArray.zeros([modelDim, 0], dtype: .float32)
        }
        let parts = discretizedLogSpace()
        let steps = MLXArray.arange(length, dtype: .float32).reshaped([1, 1, length])
        let vandermonde = MLX.exp(parts.dtA.reshaped([modelDim, stateDim, 1]) * steps)
        let cb = (cParam.asType(.float32) * parts.bBar).reshaped([modelDim, 1, stateDim])
        return MLX.matmul(cb, vandermonde).squeezed(axis: 1)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        if x.ndim == 2 {
            return convolveBatch(x.expandedDimensions(axis: 0)).squeezed(axis: 0)
        }
        return convolveBatch(x)
    }

    public func step(
        _ x: MLXArray,
        state: MLXArray? = nil
    ) -> (output: MLXArray, state: MLXArray) {
        if x.ndim == 1 {
            let batchedState = state.map { $0.ndim == 2 ? $0.expandedDimensions(axis: 0) : $0 }
            let result = stepBatch(x.expandedDimensions(axis: 0), state: batchedState)
            return (output: result.output.squeezed(axis: 0), state: result.state.squeezed(axis: 0))
        }
        if x.ndim == 3 {
            let result = stepBatch(x.squeezed(axis: 1), state: state)
            return (output: result.output.expandedDimensions(axis: 1), state: result.state)
        }
        return stepBatch(x, state: state)
    }

    private func discretizedLogSpace() -> (dtA: MLXArray, aBar: MLXArray, bBar: MLXArray) {
        let dt = MLX.exp(logDt.asType(.float32)).reshaped([modelDim, 1])
        let a = -MLX.exp(logNegA.asType(.float32))
        let dtA = dt * a
        let aBar = MLX.exp(dtA)
        let bBar = (MLX.expm1(dtA) / a) * bParam.asType(.float32)
        return (dtA: dtA, aBar: aBar, bBar: bBar)
    }

    private func convolveBatch(_ x: MLXArray) -> MLXArray {
        let seqLen = x.dim(1)
        guard seqLen > 0 else {
            return MLXArray.zeros(x.shape, dtype: x.dtype)
        }
        let xf = x.asType(.float32)
        let u = xf.transposed(0, 2, 1)
        let kernel = causalKernel(length: seqLen)
        let fftSize = Self.nextPowerOfTwo(max(2 * seqLen, 2))
        let uFreq = MLXFFT.rfft(u, n: fftSize, axis: -1)
        let kFreq = MLXFFT.rfft(kernel, n: fftSize, axis: -1).expandedDimensions(axis: 0)
        let conv = MLXFFT.irfft(uFreq * kFreq, n: fftSize, axis: -1)[0..., 0..., ..<seqLen]
            .transposed(0, 2, 1)
        let skip = dSkip.asType(.float32).reshaped([1, 1, modelDim]) * xf
        return (conv + skip).asType(x.dtype)
    }

    private func stepBatch(
        _ x: MLXArray,
        state: MLXArray?
    ) -> (output: MLXArray, state: MLXArray) {
        let xf = x.asType(.float32)
        let batch = xf.dim(0)
        let (aBar, bBar) = discretizedParameters()
        let prev = state?.asType(.float32)
            ?? MLXArray.zeros([batch, modelDim, stateDim], dtype: .float32)
        let nextState = aBar.expandedDimensions(axis: 0) * prev
            + bBar.expandedDimensions(axis: 0) * xf.expandedDimensions(axis: -1)
        let proj = MLX.sum(cParam.asType(.float32).expandedDimensions(axis: 0) * nextState, axis: -1)
        let out = proj + dSkip.asType(.float32).expandedDimensions(axis: 0) * xf
        return (output: out.asType(x.dtype), state: nextState)
    }

    private struct InitialParameters {
        let logNegA: [Float]
        let logDt: [Float]
        let b: [Float]
        let c: [Float]
    }

    private static func makeInitialParameters(for config: S4Configuration) -> InitialParameters {
        let (aDiag, bBase) = HiPPOMatrixBuilder.diagonal(
            measure: config.measure,
            stateDim: config.stateDim
        )
        let logNegABase = aDiag.map { Float(Foundation.log(max(Double(-$0), 1e-6))) }
        let total = config.modelDim * config.stateDim
        var logNegA: [Float] = []
        var bValues: [Float] = []
        var cValues: [Float] = []
        logNegA.reserveCapacity(total)
        bValues.reserveCapacity(total)
        cValues.reserveCapacity(total)
        let invSqrtN = 1.0 / Foundation.sqrt(Double(config.stateDim))
        for d in 0 ..< config.modelDim {
            logNegA.append(contentsOf: logNegABase)
            bValues.append(contentsOf: bBase)
            for n in 0 ..< config.stateDim {
                let phase = Double(d * config.stateDim + n + 1) * 0.37
                cValues.append(Float(Foundation.cos(phase) * invSqrtN))
            }
        }
        let logDtValue = Float(Foundation.log(Double(config.stepSize)))
        let logDt = Array(repeating: logDtValue, count: config.modelDim)
        return InitialParameters(logNegA: logNegA, logDt: logDt, b: bValues, c: cValues)
    }

    private static func nextPowerOfTwo(_ value: Int) -> Int {
        var size = 2
        while size < value {
            size <<= 1
        }
        return size
    }
}
