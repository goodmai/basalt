import BasaltCore
import Foundation
import MLX
import MLXNN

final class SAM3DBodyAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "proj") var proj: Linear

    init(embedDim: Int, numHeads: Int, queryDim: Int, keyDim: Int, valueDim: Int) {
        self.numHeads = numHeads
        self.headDim = max(1, embedDim / max(1, numHeads))
        self.scale = pow(Float(headDim), -0.5)
        self._toQ.wrappedValue = Linear(queryDim, embedDim)
        self._toK.wrappedValue = Linear(keyDim, embedDim)
        self._toV.wrappedValue = Linear(valueDim, embedDim)
        self._proj.wrappedValue = Linear(embedDim, queryDim)
    }

    func callAsFunction(query: MLXArray, key: MLXArray, value: MLXArray) -> MLXArray {
        let b = query.dim(0)
        let q = toQ(query).reshaped(b, query.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let k = toK(key).reshaped(b, key.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let v = toV(value).reshaped(b, value.dim(1), numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return proj(out.transposed(0, 2, 1, 3).reshaped(b, query.dim(1), numHeads * headDim))
    }
}

final class SAM3DBodyFFN: Module, UnaryLayer {
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(embedDim: Int, feedforwardDim: Int, outputDim: Int, numFCs: Int) {
        var built: [Linear] = []
        let count = max(1, numFCs)
        for idx in 0 ..< count {
            let inD = idx == 0 ? embedDim : feedforwardDim
            let outD = idx == count - 1 ? outputDim : feedforwardDim
            built.append(Linear(inD, outD))
        }
        self._layers.wrappedValue = built
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for (idx, layer) in layers.enumerated() {
            h = idx < layers.count - 1 ? gelu(layer(h)) : layer(h)
        }
        return h
    }
}

final class SAM3DBodyDecoderLayer: Module {
    let repeatPE: Bool
    let skipFirstPE: Bool

    @ModuleInfo(key: "ln_pe_1") var lnPe1: LayerNorm?
    @ModuleInfo(key: "ln_pe_2") var lnPe2: LayerNorm?
    @ModuleInfo(key: "ln1") var ln1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: SAM3DBodyAttention
    @ModuleInfo(key: "ln2_1") var ln21: LayerNorm
    @ModuleInfo(key: "ln2_2") var ln22: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: SAM3DBodyAttention
    @ModuleInfo(key: "ln3") var ln3: LayerNorm
    @ModuleInfo(key: "ffn") var ffn: SAM3DBodyFFN

    init(_ config: SAM3DBodyDecoderConfig, contextDim: Int, skipFirstPE: Bool) {
        let tokenDim = config.dim
        let attnDim = config.heads * config.dimHead
        self.repeatPE = config.repeatPe
        self.skipFirstPE = skipFirstPE
        self._lnPe1.wrappedValue = config.repeatPe ? LayerNorm(dimensions: tokenDim, eps: config.layerNormEps) : nil
        self._lnPe2.wrappedValue = config.repeatPe ? LayerNorm(dimensions: contextDim, eps: config.layerNormEps) : nil
        self._ln1.wrappedValue = LayerNorm(dimensions: tokenDim, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = SAM3DBodyAttention(embedDim: attnDim, numHeads: config.heads, queryDim: tokenDim, keyDim: tokenDim, valueDim: tokenDim)
        self._ln21.wrappedValue = LayerNorm(dimensions: tokenDim, eps: config.layerNormEps)
        self._ln22.wrappedValue = LayerNorm(dimensions: contextDim, eps: config.layerNormEps)
        self._crossAttn.wrappedValue = SAM3DBodyAttention(embedDim: attnDim, numHeads: config.heads, queryDim: tokenDim, keyDim: contextDim, valueDim: contextDim)
        self._ln3.wrappedValue = LayerNorm(dimensions: tokenDim, eps: config.layerNormEps)
        self._ffn.wrappedValue = SAM3DBodyFFN(embedDim: tokenDim, feedforwardDim: config.mlpDim, outputDim: tokenDim, numFCs: 2)
    }

    func callAsFunction(
        tokens: MLXArray,
        context: MLXArray,
        tokenPE: MLXArray?,
        contextPE: MLXArray?
    ) -> MLXArray {
        let qSelf = (!skipFirstPE && repeatPE && tokenPE != nil) ? ln1(tokens) + tokenPE! : ln1(tokens)
        var h = tokens + selfAttn(query: qSelf, key: qSelf, value: ln1(tokens))
        let qCross = (repeatPE && tokenPE != nil) ? (lnPe1?(h) ?? ln21(h)) + tokenPE! : ln21(h)
        let kCross = (repeatPE && contextPE != nil) ? (lnPe2?(context) ?? ln22(context)) + contextPE! : ln22(context)
        h = h + crossAttn(query: qCross, key: kCross, value: ln22(context))
        return h + ffn(ln3(h))
    }
}

final class SAM3DBodyPromptableDecoder: Module {
    let config: SAM3DBodyDecoderConfig
    @ModuleInfo(key: "layers") var layers: [SAM3DBodyDecoderLayer]
    @ModuleInfo(key: "norm_final") var normFinal: LayerNorm

    init(_ config: SAM3DBodyDecoderConfig, contextDim: Int) {
        self.config = config
        self._layers.wrappedValue = (0 ..< config.depth).map { idx in
            SAM3DBodyDecoderLayer(config, contextDim: contextDim, skipFirstPE: idx == 0)
        }
        self._normFinal.wrappedValue = LayerNorm(dimensions: config.dim, eps: config.layerNormEps)
    }

    func callAsFunction(
        tokenEmbedding: MLXArray,
        imageEmbeddingNHWC: MLXArray,
        tokenAugment: MLXArray?,
        imageAugmentNHWC: MLXArray?,
        stepRefine: ((MLXArray, MLXArray?) -> MLXArray)? = nil
    ) -> (finalTokens: MLXArray, intermediates: [MLXArray]) {
        let (b, h, w, c) = (imageEmbeddingNHWC.dim(0), imageEmbeddingNHWC.dim(1), imageEmbeddingNHWC.dim(2), imageEmbeddingNHWC.dim(3))
        let flatContext = imageEmbeddingNHWC.reshaped(b, h * w, c)
        let flatAug = imageAugmentNHWC.map { broadcast($0, to: [b, h, w, c]).reshaped(b, h * w, c) }
        var tokens = tokenEmbedding
        var intermediates: [MLXArray] = []
        var prevEstimate: MLXArray? = nil
        for (idx, layer) in layers.enumerated() {
            tokens = layer(tokens: tokens, context: flatContext, tokenPE: tokenAugment, contextPE: flatAug)
            if config.doIntermPreds, idx < layers.count - 1, let stepRefine {
                let pred = stepRefine(normFinal(tokens), prevEstimate)
                intermediates.append(pred)
                prevEstimate = pred
            }
        }
        return (normFinal(tokens), intermediates)
    }
}

final class SAM3DBodyMHRHead: Module {
    let config: SAM3DBodyHeadConfig
    @ModuleInfo(key: "proj") var proj: SAM3DBodyFFN
    @ParameterInfo(key: "vertex_basis") var vertexBasis: MLXArray
    @ParameterInfo(key: "joint_regressor") var jointRegressor: MLXArray

    init(inputDim: Int, headConfig: SAM3DBodyHeadConfig) {
        self.config = headConfig
        let ffDim = max(1, inputDim / max(1, headConfig.mlpChannelDivFactor))
        self._proj.wrappedValue = SAM3DBodyFFN(
            embedDim: inputDim,
            feedforwardDim: ffDim,
            outputDim: headConfig.numPoseParams,
            numFCs: headConfig.mlpDepth
        )
        self._vertexBasis.wrappedValue = MLXArray.zeros([headConfig.numPoseParams, headConfig.numMeshVertices * 3])
        self._jointRegressor.wrappedValue = MLXArray.zeros([headConfig.numPoseParams, headConfig.numJoints * 3])
    }

    func callAsFunction(_ poseToken: MLXArray, initEstimate: MLXArray? = nil) -> MLXArray {
        let pred = proj(poseToken)
        return initEstimate.map { pred + $0 } ?? pred
    }

    func regressMeshAndJoints(_ poseParams: MLXArray) -> (vertices3D: MLXArray, joints3D: MLXArray) {
        let batch = poseParams.dim(0)
        let verts = matmul(poseParams.asType(vertexBasis.dtype), vertexBasis).reshaped(batch, config.numMeshVertices, 3)
        let joints = matmul(poseParams.asType(jointRegressor.dtype), jointRegressor).reshaped(batch, config.numJoints, 3)
        return (verts, joints)
    }
}

final class SAM3DBodyCameraHead: Module {
    @ModuleInfo(key: "proj") var proj: SAM3DBodyFFN

    init(inputDim: Int, headConfig: SAM3DBodyHeadConfig) {
        let ffDim = max(1, inputDim / max(1, headConfig.mlpChannelDivFactor))
        self._proj.wrappedValue = SAM3DBodyFFN(
            embedDim: inputDim,
            feedforwardDim: ffDim,
            outputDim: headConfig.numCameraParams,
            numFCs: headConfig.mlpDepth
        )
    }

    func callAsFunction(_ poseToken: MLXArray, initEstimate: MLXArray? = nil) -> MLXArray {
        let pred = proj(poseToken)
        return initEstimate.map { pred + $0 } ?? pred
    }
}
