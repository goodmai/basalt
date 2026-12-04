import MLX
import MLXLMCommon
import MLXNN

package final class Raon1HelmertStreamMix: Module {
    @ParameterInfo(key: "phi_z") package var phiZ: MLXArray
    @ParameterInfo(key: "alpha_z") package var alphaZ: MLXArray
    @ParameterInfo(key: "b_z") package var bZ: MLXArray
    @ParameterInfo(key: "eta") package var eta: MLXArray

    package init(streams: Int, hiddenSize: Int) {
        let subDim = max(streams - 1, 1)
        let size = subDim * subDim
        self._phiZ.wrappedValue = MLXArray.zeros([size, streams * hiddenSize])
        self._alphaZ.wrappedValue = MLXArray(Float(1.0))
        self._bZ.wrappedValue = MLXArray.zeros([size])
        self._eta.wrappedValue = MLXArray(Float(0.0), dtype: .float32)
        super.init()
    }
}

private struct Raon1HelmertBasis {
    let helmert: MLXArray
    let eye: MLXArray
    let chart: MLXArray

    init(streams: Int) {
        let cols = max(streams - 1, 1)
        var values: [Float] = []
        values.reserveCapacity(streams * cols)
        for i in 0 ..< streams {
            for k in 1 ... cols {
                let raw: Float = i < k ? 1.0 : (i == k ? -Float(k) : 0.0)
                values.append(raw / Float(k * (k + 1)).squareRoot())
            }
        }
        let helmertMatrix = MLXArray(values, [streams, cols])
        let eyeMatrix = MLXArray.eye(streams, dtype: .float32)
        let chartMatrix = (eyeMatrix + MLXArray.ones([streams, streams], dtype: .float32) / Float(streams)) * Float(0.5)
        eval(helmertMatrix, eyeMatrix, chartMatrix)
        self.helmert = helmertMatrix
        self.eye = eyeMatrix
        self.chart = chartMatrix
    }
}

package final class Raon1HelmertMHC: Module {
    package let numStreams: Int
    package let hiddenSize: Int
    package let eps: Float
    package let postFactor: Float

    @ParameterInfo(key: "phi_pre") package var phiPre: MLXArray
    @ParameterInfo(key: "phi_post") package var phiPost: MLXArray
    @ParameterInfo(key: "alpha_pre") package var alphaPre: MLXArray
    @ParameterInfo(key: "b_pre") package var bPre: MLXArray
    @ParameterInfo(key: "alpha_post") package var alphaPost: MLXArray
    @ParameterInfo(key: "b_post") package var bPost: MLXArray
    @ModuleInfo(key: "res") package var res: Raon1HelmertStreamMix

    private let basis: Raon1HelmertBasis

    package init(_ config: Raon1Configuration) {
        let streams = config.raonMhcStreams
        let hidden = config.hiddenSize
        self.numStreams = streams
        self.hiddenSize = hidden
        self.eps = config.raonMhcSelectorEps
        self.postFactor = config.raonMhcPostFactor
        self._phiPre.wrappedValue = MLXArray.zeros([streams, streams * hidden])
        self._phiPost.wrappedValue = MLXArray.zeros([streams, streams * hidden])
        self._alphaPre.wrappedValue = MLXArray(Float(1.0))
        self._bPre.wrappedValue = MLXArray.zeros([streams])
        self._alphaPost.wrappedValue = MLXArray(Float(1.0))
        self._bPost.wrappedValue = MLXArray.zeros([streams])
        self._res.wrappedValue = Raon1HelmertStreamMix(streams: streams, hiddenSize: hidden)
        self.basis = Raon1HelmertBasis(streams: streams)
        super.init()
    }

    package func pre(_ streams: MLXArray) -> (normInput: MLXArray, hRes: MLXArray, hPost: MLXArray) {
        let leading = Array(streams.shape.dropLast(2))
        guard streams.size > 0 else {
            return (
                MLXArray.zeros(leading + [hiddenSize], dtype: streams.dtype),
                MLXArray.zeros(leading + [numStreams, numStreams], dtype: .float32),
                MLXArray.zeros(leading + [numStreams], dtype: .float32)
            )
        }
        let rows = streams.reshaped(-1, numStreams, hiddenSize)
        let flat = streams.reshaped(-1, numStreams * hiddenSize)
        let inv = rsqrt(square(flat.asType(.float32)).mean(axis: -1, keepDims: true) + eps)
        let phi = concatenated([phiPre, phiPost, res.phiZ], axis: 0).asType(flat.dtype)
        let z = matmul(flat, phi.T).asType(.float32) * inv
        let (hPre, hPostRows, hResRows) = routeTail(z)
        let normRows = (rows.asType(.float32) * hPre.expandedDimensions(axis: -1)).sum(axis: -2).asType(streams.dtype)
        return (
            normRows.reshaped(leading + [hiddenSize]),
            hResRows.reshaped(leading + [numStreams, numStreams]),
            hPostRows.reshaped(leading + [numStreams])
        )
    }

    package func combine(_ streams: MLXArray, update: MLXArray, hRes: MLXArray, hPost: MLXArray) -> MLXArray {
        guard streams.size > 0 else { return streams }
        let rows = streams.reshaped(-1, numStreams, hiddenSize).asType(.float32)
        let branch = update.reshaped(-1, 1, hiddenSize).asType(.float32)
        let resRows = hRes.reshaped(-1, numStreams, numStreams).asType(.float32)
        let postRows = hPost.reshaped(-1, numStreams, 1).asType(.float32)
        let mixed = (matmul(resRows, rows) + postRows * branch).asType(streams.dtype)
        return mixed.reshaped(streams.shape)
    }

    private func routeTail(_ z: MLXArray) -> (pre: MLXArray, post: MLXArray, res: MLXArray) {
        let subDim = numStreams - 1
        let pre = sigmoid(alphaPre.asType(.float32) * z[0..., ..<numStreams] + bPre.asType(.float32))
        let post = postFactor * sigmoid(
            alphaPost.asType(.float32) * z[0..., numStreams ..< (2 * numStreams)] + bPost.asType(.float32)
        )
        let chartLogit = res.alphaZ.asType(.float32) * z[0..., (2 * numStreams)...] + res.bZ.asType(.float32)
        let e = matmul(matmul(basis.helmert, chartLogit.reshaped(-1, subDim, subDim)), basis.helmert.T)
        let rho = maximum((-e / basis.chart).max(axes: [-2, -1], keepDims: true), Float(0.0))
        let chartPhi = basis.chart + e / (Float(1.0) + rho)
        let gamma = sigmoid(res.eta.asType(.float32))
        let hRes = (Float(1.0) - gamma) * basis.eye + gamma * chartPhi
        return (pre, post, hRes)
    }

    package static func collapseStreams(_ streams: MLXArray, dtype: DType) -> MLXArray {
        streams.asType(.float32).mean(axis: 2).asType(dtype)
    }

    package static func applyResidualProbe(
        _ probe: (any ForwardProbe)?,
        layer: Int,
        streams: MLXArray,
        dtype: DType
    ) -> MLXArray {
        guard let probe else { return streams }
        let collapsed = collapseStreams(streams, dtype: dtype)
        let edited = probe.residual(layer: layer, collapsed)
        if edited === collapsed {
            return streams
        }
        let delta = (edited.asType(.float32) - collapsed.asType(.float32)).expandedDimensions(axis: 2)
        return (streams.asType(.float32) + delta).asType(streams.dtype)
    }
}
