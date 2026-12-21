import BasaltCore
import Foundation
import MLX
import MLXNN

public final class FWEMFWPTransformerLayer: Module {
    @ModuleInfo(key: "q") public var qProj: Linear
    @ModuleInfo(key: "k") public var kProj: Linear
    @ModuleInfo(key: "v") public var vProj: Linear
    @ModuleInfo(key: "out") public var outProj: Linear
    @ModuleInfo(key: "gate") public var gateProj: Linear
    @ModuleInfo(key: "up") public var upProj: Linear
    @ModuleInfo(key: "down") public var downProj: Linear

    public let numHeads: Int
    public let headDim: Int
    public let scale: Float

    public init(hiddenSize: Int, numHeads: Int, ffnHiddenSize: Int) {
        self.numHeads = numHeads
        self.headDim = hiddenSize / numHeads
        self.scale = Float(1.0 / sqrt(Double(hiddenSize / numHeads)))
        self._qProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._kProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._vProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._outProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._gateProj.wrappedValue = Linear(hiddenSize, ffnHiddenSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, ffnHiddenSize, bias: false)
        self._downProj.wrappedValue = Linear(ffnHiddenSize, hiddenSize, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let hidden = x.dim(2)
        let h = FWEMMath.unitRMSNormalize(x)
        let q = qProj(h).reshaped([batch, seqLen, numHeads, headDim]).transposed(0, 2, 1, 3)
        let k = kProj(h).reshaped([batch, seqLen, numHeads, headDim]).transposed(0, 2, 1, 3)
        let v = vProj(h).reshaped([batch, seqLen, numHeads, headDim]).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        ).transposed(0, 2, 1, 3).reshaped([batch, seqLen, hidden])
        let postAttn = x + outProj(attended)
        let m = FWEMMath.unitRMSNormalize(postAttn)
        let ffn = downProj(FWEMMath.swiglu(gate: gateProj(m), up: upProj(m)))
        return postAttn + ffn
    }
}

public final class FWEMWriterModule: Module {
    @ModuleInfo(key: "emb0") public var emb0: Linear
    @ModuleInfo(key: "emb2") public var emb2: Linear
    @ModuleInfo(key: "layers") public var layers: [FWEMFWPTransformerLayer]
    @ModuleInfo(key: "head0") public var head0: Linear
    @ModuleInfo(key: "head2") public var head2: Linear

    public init(config: FWEMModelConfig, geometry: FWEMValidatedGeometry) {
        let d = geometry.hiddenSize
        self._emb0.wrappedValue = Linear(2 * d, config.embHidden, bias: true)
        self._emb2.wrappedValue = Linear(config.embHidden, d, bias: true)
        self._layers.wrappedValue = (0 ..< config.headLayers).map { _ in
            FWEMFWPTransformerLayer(hiddenSize: d, numHeads: config.layerHeads, ffnHiddenSize: config.layerHidden)
        }
        self._head0.wrappedValue = Linear(d, config.headHidden, bias: true)
        self._head2.wrappedValue = Linear(config.headHidden, 2 * d, bias: true)
        super.init()
    }

    public func embedWeights(_ neuronWeights: MLXArray, targetRMS: Float) -> MLXArray {
        let normalized = FWEMMath.unitRMSNormalize(neuronWeights)
        let hidden = MLXNN.gelu(emb0(normalized))
        let projected = emb2(hidden)
        return FWEMMath.rescaleToRMS(projected, targetRMS: targetRMS)
    }

    public func predictDelta(_ weightHiddenStates: MLXArray) -> MLXArray {
        var h = weightHiddenStates.ndim == 2 ? weightHiddenStates.expandedDimensions(axis: 0) : weightHiddenStates
        for layer in layers {
            h = layer(h)
        }
        let normalized = FWEMMath.unitRMSNormalize(h)
        return head2(MLXNN.gelu(head0(normalized)))
    }
}

public final class FWEMReaderModule: Module {
    @ModuleInfo(key: "gate") public var gate: Linear
    @ModuleInfo(key: "query") public var query: Linear
    @ModuleInfo(key: "out") public var out: Linear

    public init(hiddenSize: Int) {
        self._gate.wrappedValue = Linear(hiddenSize, 1, bias: true)
        self._query.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._out.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        super.init()
    }

    public func gateLogit(hiddenState: MLXArray) -> MLXArray {
        gate(FWEMMath.unitRMSNormalize(hiddenState))
    }

    public func readMemoryToken(
        hiddenState: MLXArray,
        memory: FWEMMemoryState,
        targetRMS: Float
    ) -> MLXArray {
        let hNorm = FWEMMath.unitRMSNormalize(hiddenState)
        let q = query(hNorm)
        let read = memory.applyResidualMLP(q)
        let projected = out(read)
        return FWEMMath.rescaleToRMS(projected, targetRMS: targetRMS)
    }
}
