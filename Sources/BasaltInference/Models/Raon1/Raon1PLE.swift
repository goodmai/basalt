import MLX
import MLXNN

package final class Raon1PleNorm: Module, UnaryLayer {
    package let eps: Float
    package let eager: Bool

    @ParameterInfo(key: "weight") var weight: MLXArray

    package init(dimensions: Int, eps: Float = 1e-6, eager: Bool = false) {
        self.eps = eps
        self.eager = eager
        self._weight.wrappedValue = MLXArray.ones([dimensions], dtype: .float32)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xf = x.asType(.float32)
        let norm = xf * MLX.rsqrt((xf * xf).mean(axis: -1, keepDims: true) + eps)
        if eager {
            return weight.asType(x.dtype) * norm.asType(x.dtype)
        }
        return (norm * weight.asType(.float32)).asType(x.dtype)
    }
}

package final class Raon1PerLayerInputs: Module {
    package let numLayers: Int
    package let pleDim: Int

    @ModuleInfo(key: "table") var table: Embedding
    @ModuleInfo(key: "embedding_projection") var embeddingProjection: Linear
    @ModuleInfo(key: "projection_norm") var projectionNorm: Raon1PleNorm

    package init(
        vocabSize: Int,
        hiddenSize: Int,
        numLayers: Int,
        pleDim: Int,
        rmsNormEps: Float = 1e-6,
        eager: Bool = false
    ) {
        self.numLayers = numLayers
        self.pleDim = pleDim
        self._table.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: numLayers * pleDim)
        self._embeddingProjection.wrappedValue = Linear(hiddenSize, numLayers * pleDim, bias: false)
        self._projectionNorm.wrappedValue = Raon1PleNorm(dimensions: pleDim, eps: rmsNormEps, eager: eager)
    }

    package func callAsFunction(_ tokens: MLXArray, embeddings: MLXArray) -> MLXArray {
        let shape = tokens.shape + [numLayers, pleDim]
        let projected = projectionNorm(embeddingProjection(embeddings).reshaped(shape))
        let rows = table(tokens).reshaped(shape) * Float(pleDim).squareRoot()
        return (projected + rows) * Float(1.0 / 2.0.squareRoot())
    }
}

package final class Raon1PerLayerInputGate: Module {
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "projection") var projection: Linear
    @ModuleInfo(key: "output_norm") var outputNorm: Raon1PleNorm

    package init(hiddenSize: Int, pleDim: Int, rmsNormEps: Float = 1e-6, eager: Bool = false) {
        self._gate.wrappedValue = Linear(hiddenSize, pleDim, bias: false)
        self._projection.wrappedValue = Linear(pleDim, hiddenSize, bias: false)
        self._outputNorm.wrappedValue = Raon1PleNorm(dimensions: hiddenSize, eps: rmsNormEps, eager: eager)
    }

    package func callAsFunction(_ streams: MLXArray, perLayerToken: MLXArray) -> MLXArray {
        let hidden = streams.asType(.float32).mean(axis: 2).asType(streams.dtype)
        let gated = gate(hidden)
        let activated = geluApproximate(gated.asType(.float32)).asType(gated.dtype)
        let delta = outputNorm(projection(activated * perLayerToken))
        return streams + delta.asType(streams.dtype).expandedDimensions(axis: 2)
    }
}
