import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

package final class Qwen4ExpHyperMTPPredictor: Module {
    @ModuleInfo(key: "pre_fc_norm_embedding") var preFCNormEmbedding: Qwen4RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFCNormHidden: Qwen4RMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var hyperConnectionMixer: Qwen4GatedResidual
    @ModuleInfo(key: "norm") var norm: Qwen4RMSNorm

    private let configuration: Qwen4ExpConfiguration
    private let rotaryEmb: Qwen4RotaryEmbedding
    let hcCount: Int

    package init(_ config: Qwen4ExpConfiguration, numLayers: Int = 1) {
        self.configuration = config
        self.hcCount = config.base.hcCount
        self.rotaryEmb = Qwen4RotaryEmbedding(config.base)
        let h = config.base.hiddenSize
        let hcHidden = hcCount * h
        self._preFCNormEmbedding.wrappedValue = Qwen4RMSNorm(dimensions: h, eps: config.base.rmsNormEps)
        self._preFCNormHidden.wrappedValue = Qwen4RMSNorm(dimensions: hcHidden, groupSize: h, eps: config.base.rmsNormEps)
        self._fcEmbedding.wrappedValue = Linear(h, h, bias: false)
        self._fcHidden.wrappedValue = Linear(h, h, bias: false)
        let fullAttnLayerIdx = (0 ..< config.base.numHiddenLayers).first { !config.base.isLinearLayer($0) } ?? 0
        self._layers.wrappedValue = (0 ..< max(1, numLayers)).map { _ in
            Qwen4ExpDecoderLayer(config, layerIdx: fullAttnLayerIdx)
        }
        self._hyperConnectionMixer.wrappedValue = Qwen4GatedResidual(config.base, useCombine: false)
        self._norm.wrappedValue = Qwen4RMSNorm(dimensions: h, eps: config.base.rmsNormEps)
        super.init()
    }

    package func newCache() -> [any KVCache] {
        layers.map { _ in Qwen4QSACache(compressRatio: configuration.base.indexerCompressRatio) }
    }

    package func forwardWithHyper(
        inputsEmbeds: MLXArray,
        hiddenStates: MLXArray,
        cache: [any KVCache]
    ) -> (normedHidden: MLXArray, hyperStates: MLXArray) {
        let b = inputsEmbeds.dim(0)
        let s = inputsEmbeds.dim(1)
        let h = configuration.base.hiddenSize
        let eNormed = normEmbedding(inputsEmbeds)
        let hNormed = normHidden(hiddenStates, batch: b, seq: s, hiddenSize: h)
        let eProj = fcEmbedding(eNormed)
        let hIn = hNormed.reshaped(b, s, hcCount, h)
        let hProj = fcHidden(hIn)
        var hyper = combineBranches(hProj: hProj, eProj: eProj, batch: b, seq: s, hiddenSize: h)
            .asType(inputsEmbeds.dtype)
        let pastOffset = cache.first?.offset ?? 0
        let pos = broadcast(
            MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s),
            to: [b, s]
        )
        let (cos, sin) = rotaryEmb.cosSin(positions: pos, dtype: hyper.dtype)
        for (layer, layerCache) in zip(layers, cache) {
            hyper = layer(hyper, cos: cos, sin: sin, tokenIds: nil, cache: layerCache)
        }
        let mixed = hyperConnectionMixer.mixOnly(hyper)
        let normed = normEmbeddingFinal(mixed)
        return (normed, hyper)
    }

    private func normEmbedding(_ x: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu,
           let gpu = Qwen4ExpMTPChainKernels.rmsNormPreloaded(
               x: x, weight: preFCNormEmbedding.weight, eps: preFCNormEmbedding.eps, addOneWeight: true
           ) {
            return gpu
        }
        return preFCNormEmbedding(x)
    }

    private func normHidden(_ x: MLXArray, batch: Int, seq: Int, hiddenSize: Int) -> MLXArray {
        let targetShape = [batch, seq, hcCount * hiddenSize]
        let prepared: MLXArray
        if x.dim(-1) == hiddenSize {
            prepared = MLX.tiled(x, repetitions: [1, 1, hcCount])
        } else {
            prepared = x.reshaped(targetShape)
        }
        if hcCount == 1, Device.defaultDevice() == .gpu,
           let gpu = Qwen4ExpMTPChainKernels.rmsNormPreloaded(
               x: prepared, weight: preFCNormHidden.weight, eps: preFCNormHidden.eps, addOneWeight: true
           ) {
            return gpu
        }
        return preFCNormHidden(prepared)
    }

    private func combineBranches(
        hProj: MLXArray,
        eProj: MLXArray,
        batch: Int,
        seq: Int,
        hiddenSize: Int
    ) -> MLXArray {
        if batch == 1, Device.defaultDevice() == .gpu,
           let combined = Qwen4ExpMTPChainKernels.combineStreams(
               hStreams: hProj[0].transposed(1, 0, 2),
               embeddingProj: eProj[0],
               hcCount: hcCount
           ) {
            return combined
        }
        return (hProj + eProj.expandedDimensions(axis: 2)).reshaped(batch, seq, hcCount * hiddenSize)
    }

    private func normEmbeddingFinal(_ x: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu,
           let gpu = Qwen4ExpMTPChainKernels.rmsNormPreloaded(
               x: x, weight: norm.weight, eps: norm.eps, addOneWeight: true
           ) {
            return gpu
        }
        return norm(x)
    }
}

package enum Qwen4ExpMTPSidecarNormalizer {
    package static func splitNextnEHProj(_ weight: MLXArray) -> (fcEmbedding: MLXArray, fcHidden: MLXArray) {
        let cols = weight.dim(1)
        let half = cols / 2
        return (weight[0..., ..<half], weight[0..., half...])
    }

    package static func splitDownInject(
        _ weight: MLXArray,
        hcLowrank: Int,
        hcCount: Int
    ) -> (down: MLXArray, inject: MLXArray) {
        let firstCols = min(hcLowrank, weight.dim(0))
        let down = weight[..<firstCols, 0...]
        let inject = weight[firstCols ..< min(firstCols + hcCount, weight.dim(0)), 0...]
        return (down, inject)
    }

    package static func isHyperStreamWeights(_ weights: [String: MLXArray]) -> Bool {
        weights.keys.contains { key in
            key.contains("fc_embedding.")
                || key.contains("nextn.eh_proj.")
                || key.contains("attn_hyper_connection.")
                || key.contains("hc_attn_")
                || key.contains("hyper_connection_mixer.")
                || key.contains("nextn.hc_head_")
        }
    }
}

package final class AsyncMTPPrefillOverlap {
    private var slotA: MLXArray?
    private var slotB: MLXArray?
    private var useA = true

    package init() {}

    package func enqueueChunk(
        tokens: MLXArray,
        targetHidden: MLXArray,
        firstBonus: MLXArray?,
        run: (MLXArray, MLXArray, MLXArray?) -> MLXArray
    ) {
        let slotVal = Stream.withNewDefaultStream(device: .gpu) {
            let out = run(tokens, targetHidden, firstBonus)
            asyncEval(out)
            return out
        }
        if useA {
            slotA = slotVal
        } else {
            slotB = slotVal
        }
        useA.toggle()
    }

    package func flush() -> [MLXArray] {
        var pending: [MLXArray] = []
        if let slotA { pending.append(slotA) }
        if let slotB { pending.append(slotB) }
        if !pending.isEmpty {
            eval(pending)
        }
        slotA = nil
        slotB = nil
        return pending
    }
}
