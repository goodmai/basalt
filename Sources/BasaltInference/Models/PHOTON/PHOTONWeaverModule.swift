import BasaltCore
import Foundation
import MLX
import MLXNN

final class PHOTONWeaverAttention: Module {
    let heads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    init(modelDim: Int, numHeads: Int) {
        let safeHeads = Swift.max(1, numHeads)
        let safeHeadDim = Swift.max(2, modelDim / safeHeads)
        self.heads = safeHeads
        self.headDim = safeHeadDim
        self.scale = 1.0 / Float(safeHeadDim).squareRoot()
        let inner = safeHeads * safeHeadDim
        self._wq.wrappedValue = Linear(modelDim, inner, bias: false)
        self._wk.wrappedValue = Linear(modelDim, inner, bias: false)
        self._wv.wrappedValue = Linear(modelDim, inner, bias: false)
        self._wo.wrappedValue = Linear(inner, modelDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, seqLen) = (x.dim(0), x.dim(1))
        let q = wq(x).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let k = wk(x).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let v = wv(x).reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )
        return wo(attended.transposed(0, 2, 1, 3).reshaped(batch, seqLen, -1))
    }
}

final class PHOTONWeaverBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: PHOTONWeaverAttention
    @ModuleInfo(key: "mlp") var mlp: PHOTONMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(modelDim: Int, hiddenDim: Int, numHeads: Int, eps: Float) {
        self._selfAttn.wrappedValue = PHOTONWeaverAttention(modelDim: modelDim, numHeads: numHeads)
        self._mlp.wrappedValue = PHOTONMLP(dimensions: modelDim, hiddenDimensions: hiddenDim)
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: modelDim, eps: eps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: modelDim, eps: eps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x))
        return h + mlp(postAttentionLayerNorm(h))
    }
}

public final class PHOTONWeaverModule: Module {
    public static let weightsFileName = "photon_weaver.safetensors"
    public static let configFileName = "weaver_config.json"

    public let config: UzuWeaverConfig
    public let rmsNormEps: Float

    @ModuleInfo(key: "latent_norm") var latentNorm: RMSNorm
    @ModuleInfo(key: "latent_proj") var latentProj: Linear
    @ModuleInfo(key: "token_proj") var tokenProj: Linear
    @ModuleInfo(key: "parent_proj") var parentProj: Linear
    @ModuleInfo(key: "depth_embed") var depthEmbed: Embedding
    @ModuleInfo(key: "marginal_proj") var marginalProj: Linear
    @ModuleInfo(key: "layers") var layers: [PHOTONWeaverBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "edge_head") var edgeHead: Linear
    @ParameterInfo(key: "residual_scale") var residualScale: MLXArray

    public init(_ config: UzuWeaverConfig, rmsNormEps: Float = 1e-5) {
        self.config = config
        self.rmsNormEps = rmsNormEps
        let safeDim = Swift.max(2, config.modelDim)
        let safeHidden = Swift.max(safeDim, config.hiddenDim)
        let safeHeads = Swift.max(1, Swift.min(config.numHeads, safeDim / 2))
        let safeLayers = Swift.max(1, config.numLayers)
        let depthCount = Swift.max(2, config.maxDepth + 2)
        self._latentNorm.wrappedValue = RMSNorm(dimensions: config.targetModelDim, eps: rmsNormEps)
        self._latentProj.wrappedValue = Linear(config.targetModelDim, safeDim, bias: false)
        self._tokenProj.wrappedValue = Linear(config.targetEmbeddingDim, safeDim, bias: false)
        self._parentProj.wrappedValue = Linear(config.targetEmbeddingDim, safeDim, bias: false)
        self._depthEmbed.wrappedValue = Embedding(embeddingCount: depthCount, dimensions: safeDim)
        self._marginalProj.wrappedValue = Linear(2, safeDim, bias: true)
        self._layers.wrappedValue = (0 ..< safeLayers).map { _ in
            PHOTONWeaverBlock(modelDim: safeDim, hiddenDim: safeHidden, numHeads: safeHeads, eps: rmsNormEps)
        }
        self._norm.wrappedValue = RMSNorm(dimensions: safeDim, eps: rmsNormEps)
        self._edgeHead.wrappedValue = Linear(safeDim, 1, bias: true)
        self._residualScale.wrappedValue = MLXArray([Float(0.0)])
        super.init()
    }

    public static func defaultConfig(
        for photonConfig: PHOTONConfiguration,
        modelDim: Int? = nil,
        numLayers: Int = 2,
        numHeads: Int = 4,
        candidatePoolSize: Int = 32
    ) -> UzuWeaverConfig {
        let safeHeads = Swift.max(1, numHeads)
        let rawDim = modelDim ?? Swift.min(256, photonConfig.hiddenDim)
        let aligned = Swift.max(safeHeads * 2, (rawDim / safeHeads) * safeHeads)
        return UzuWeaverConfig(
            modelDim: aligned,
            targetModelDim: photonConfig.hiddenDim,
            targetEmbeddingDim: photonConfig.hiddenDim,
            numLayers: Swift.max(1, numLayers),
            numHeads: safeHeads,
            candidatePoolSize: Swift.max(1, candidatePoolSize)
        )
    }

    public convenience init(
        photonConfig: PHOTONConfiguration,
        modelDim: Int? = nil,
        numLayers: Int = 2,
        numHeads: Int = 4
    ) {
        self.init(
            Self.defaultConfig(for: photonConfig, modelDim: modelDim, numLayers: numLayers, numHeads: numHeads),
            rmsNormEps: photonConfig.rmsNormEps
        )
    }
}

extension PHOTONWeaverModule {
    public func forwardEdgeDeltas(
        activeLatent: MLXArray,
        tokenEmbeddings: MLXArray,
        parentEmbeddings: MLXArray,
        depths: MLXArray,
        marginalFeatures: MLXArray
    ) -> MLXArray {
        let latent = normalizeLatent(activeLatent)
        let dtype = latent.dtype
        let batch = tokenEmbeddings.dim(0)
        let slotCount = tokenEmbeddings.dim(1)
        let latentFeat = broadcast(latentProj(latentNorm(latent)), to: [batch, slotCount, config.modelDim])
        let depthLimit = Swift.max(1, config.maxDepth + 1)
        let clampedDepths = MLX.clip(depths.asType(.int32), min: 0, max: depthLimit)
        var hidden = latentFeat
            + tokenProj(tokenEmbeddings.asType(dtype))
            + parentProj(parentEmbeddings.asType(dtype))
            + depthEmbed(clampedDepths).asType(dtype)
            + marginalProj(marginalFeatures.asType(dtype))
        for layer in layers {
            hidden = layer(hidden)
        }
        let delta = edgeHead(norm(hidden)).squeezed(axis: -1)
        return delta.asType(.float32) * residualScale.asType(.float32)
    }

    public func scoreCandidateSlots(
        slots: [PHOTONWeaverCandidateSlot],
        activeLatent: MLXArray,
        model: PHOTONModel,
        edgeTemperature: Float = 1.0,
        minEdgeLogProb: Float = -12.0
    ) -> [Float] {
        guard slots.count > 1 else {
            return Array(repeating: 0.0, count: slots.count)
        }
        let tokenIDs = MLXArray(slots.map { Int32($0.tokenID) }).reshaped(1, slots.count)
        let parentIDs = MLXArray(slots.map { slot -> Int32 in
            let parent = slot.parentSlot
            return Int32(parent >= 0 && parent < slots.count ? slots[parent].tokenID : slots[0].tokenID)
        }).reshaped(1, slots.count)
        let depthIDs = MLXArray(slots.map { Int32(Swift.max(0, $0.depth)) }).reshaped(1, slots.count)
        var features: [Float] = []
        features.reserveCapacity(slots.count * 2)
        for slot in slots {
            features.append(slot.edgeLogProb)
            features.append(Foundation.log(1.0 + Float(Swift.max(0, slot.rank))))
        }
        let marginalTensor = MLXArray(features, [1, slots.count, 2])
        let tokenEmb = model.scaledEmbeddings(model.decoderEmbedTokens(tokenIDs))
        let parentEmb = model.scaledEmbeddings(model.decoderEmbedTokens(parentIDs))
        let deltas = forwardEdgeDeltas(
            activeLatent: activeLatent,
            tokenEmbeddings: tokenEmb,
            parentEmbeddings: parentEmb,
            depths: depthIDs,
            marginalFeatures: marginalTensor
        )
        eval(deltas)
        let hostDeltas = deltas.reshaped(-1).asArray(Float.self)
        guard hostDeltas.count == slots.count, hostDeltas.allSatisfy(\.isFinite) else {
            return Self.zeroShotEdgeLogProbs(
                slots: slots,
                edgeTemperature: edgeTemperature,
                minEdgeLogProb: minEdgeLogProb
            )
        }
        let combined = slots.enumerated().map { idx, slot in
            idx == 0 ? Float(0.0) : (slot.edgeLogProb + hostDeltas[idx])
        }
        return PHOTONWeaverCore.normalizeSiblingEdgeLogProbs(
            slots: slots,
            rawScores: combined,
            edgeTemperature: edgeTemperature,
            minEdgeLogProb: minEdgeLogProb
        )
    }

    public static func zeroShotEdgeLogProbs(
        slots: [PHOTONWeaverCandidateSlot],
        edgeTemperature: Float = 1.0,
        minEdgeLogProb: Float = -12.0
    ) -> [Float] {
        PHOTONWeaverCore.normalizeSiblingEdgeLogProbs(
            slots: slots,
            rawScores: slots.map(\.edgeLogProb),
            edgeTemperature: edgeTemperature,
            minEdgeLogProb: minEdgeLogProb
        )
    }

    private func normalizeLatent(_ latent: MLXArray) -> MLXArray {
        switch latent.ndim {
        case 1: latent.reshaped(1, 1, -1)
        case 2: latent.reshaped(latent.dim(0), 1, latent.dim(1))
        default: latent
        }
    }
}

extension PHOTONWeaverModule {
    public func save(to url: URL) throws(BasaltError) {
        let isFile = url.pathExtension == "safetensors"
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let weightsURL = isFile ? url : dirURL.appending(component: Self.weightsFileName)
        let configURL = dirURL.appending(component: Self.configFileName)
        do {
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            let configData = try encoder.encode(config)
            let configString = String(decoding: configData, as: UTF8.self)
            let arrays = Dictionary(uniqueKeysWithValues: parameters().flattened())
            try MLX.save(
                arrays: arrays,
                metadata: ["format": "mlx", "weaver_config": configString],
                url: weightsURL
            )
            if !isFile {
                try configData.write(to: configURL, options: .atomic)
            }
        } catch {
            throw .weightsCorrupted(
                path: weightsURL.path,
                reason: "photon weaver save failed: \(error.localizedDescription)"
            )
        }
    }

    public static func load(
        from url: URL,
        config overrideConfig: UzuWeaverConfig? = nil,
        rmsNormEps: Float = 1e-5
    ) throws(BasaltError) -> PHOTONWeaverModule {
        let isFile = url.pathExtension == "safetensors"
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let weightsURL = isFile ? url : dirURL.appending(component: Self.weightsFileName)
        let arrays: [String: MLXArray]
        let metadata: [String: String]
        do {
            (arrays, metadata) = try MLX.loadArraysAndMetadata(url: weightsURL)
        } catch {
            throw .weightsCorrupted(
                path: weightsURL.path,
                reason: "photon weaver load failed: \(error.localizedDescription)"
            )
        }
        let resolvedConfig = try resolveLoadConfig(
            overrideConfig: overrideConfig,
            metadata: metadata,
            dirURL: dirURL,
            weightsPath: weightsURL.path
        )
        try validateWeaverConfig(resolvedConfig, path: weightsURL.path)
        let module = PHOTONWeaverModule(resolvedConfig, rmsNormEps: rmsNormEps)
        do {
            try module.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            module.invalidateCompiledTraces()
            module.train(false)
            eval(module)
        } catch {
            throw .weightsCorrupted(
                path: weightsURL.path,
                reason: "photon weaver parameter mismatch: \(error.localizedDescription)"
            )
        }
        try verifyFiniteParameters(of: module, path: weightsURL.path)
        return module
    }

    private static func resolveLoadConfig(
        overrideConfig: UzuWeaverConfig?,
        metadata: [String: String],
        dirURL: URL,
        weightsPath: String
    ) throws(BasaltError) -> UzuWeaverConfig {
        if let overrideConfig {
            return overrideConfig
        }
        if let encoded = metadata["weaver_config"], let data = encoded.data(using: .utf8) {
            do {
                return try JSONDecoder().decode(UzuWeaverConfig.self, from: data)
            } catch {
                throw .modelConfigurationInvalid(
                    path: weightsPath,
                    reason: "invalid weaver_config metadata: \(error.localizedDescription)"
                )
            }
        }
        let configURL = dirURL.appending(component: Self.configFileName)
        do {
            let data = try Data(contentsOf: configURL)
            return try JSONDecoder().decode(UzuWeaverConfig.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(
                path: configURL.path,
                reason: "missing or invalid weaver_config.json: \(error.localizedDescription)"
            )
        }
    }

    private static func validateWeaverConfig(_ config: UzuWeaverConfig, path: String) throws(BasaltError) {
        guard config.modelDim >= 2,
              config.targetModelDim > 0,
              config.targetEmbeddingDim > 0,
              config.numLayers > 0,
              config.numHeads > 0,
              config.hiddenDim > 0,
              config.maxDepth >= 0,
              config.candidatePoolSize > 0
        else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid UzuWeaverConfig dimensions")
        }
    }

    private static func verifyFiniteParameters(of module: PHOTONWeaverModule, path: String) throws(BasaltError) {
        for (name, tensor) in module.parameters().flattened() {
            let f32 = tensor.asType(.float32)
            eval(f32)
            if f32.asArray(Float.self).contains(where: { !$0.isFinite }) {
                throw .weightsCorrupted(path: path, reason: "non-finite tensor '\(name)' in photon weaver")
            }
        }
    }
}
