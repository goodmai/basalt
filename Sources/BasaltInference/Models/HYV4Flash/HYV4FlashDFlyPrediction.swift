import BasaltCore
import MLX
import MLXNN

package final class HYV4FlashDFlyLogitCorrection: Module {
    package let rank: Int
    package let numSlots: Int

    @ModuleInfo(key: "hidden_norm") package var hiddenNorm: RMSNorm
    @ModuleInfo(key: "embed_norm") package var embedNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") package var gateProj: Linear
    @ModuleInfo(key: "up_proj") package var upProj: Linear
    @ModuleInfo(key: "down_proj") package var downProj: Linear
    @ModuleInfo(key: "out_proj") package var outProj: Linear
    @ParameterInfo(key: "slot_scale") package var slotScale: MLXArray

    package init?(config: HYV4FlashConfiguration, draft: HYV4FlashDFlyConfig) {
        let rank = draft.logitCorrectionRank
        let slots = draft.logitCorrectionNumSlots
        guard draft.enableLogitCorrection, rank > 0, slots > 0 else { return nil }
        let hidden = config.hiddenSize
        let width = draft.logitCorrectionIntermediateSize ?? hidden
        self.rank = rank
        self.numSlots = slots
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: config.rmsNormEps)
        self._embedNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: config.rmsNormEps)
        self._gateProj.wrappedValue = Linear(2 * hidden, width, bias: false)
        self._upProj.wrappedValue = Linear(2 * hidden, width, bias: false)
        self._downProj.wrappedValue = Linear(width, rank, bias: false)
        self._outProj.wrappedValue = Linear(rank, config.vocabSize, bias: false)
        self._slotScale.wrappedValue = MLXArray.ones([slots], dtype: .float32)
        super.init()
    }

    package func latent(hidden: MLXArray, previous: MLXArray, slot: Int) -> MLXArray {
        let features = concatenated([hiddenNorm(hidden), embedNorm(previous.asType(hidden.dtype))], axis: -1)
        let reduced = downProj(MLXNN.silu(gateProj(features)) * upProj(features))
        let index = min(max(slot, 0), numSlots - 1)
        return reduced * slotScale[index].asType(reduced.dtype)
    }
}

package final class HYV4FlashDFlyConfidenceHead: Module {
    @ModuleInfo(key: "proj") package var proj: Linear

    package init(width: Int) {
        self._proj.wrappedValue = Linear(width, 1, bias: true)
        super.init()
    }

    package func callAsFunction(_ hidden: MLXArray, low: MLXArray?) -> MLXArray {
        let input = low.map { concatenated([hidden, $0.asType(hidden.dtype)], axis: -1) } ?? hidden
        return sigmoid(proj(input.asType(proj.weight.dtype)).asType(.float32))
    }
}

extension HYV4FlashDFly21Drafter {
    package func projectBaseLogits(_ hidden: MLXArray, fallback: (MLXArray) -> MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return fallback(hidden)
    }

    package func predict(
        baseLogits: MLXArray,
        hidden: MLXArray,
        previous: MLXArray,
        slot: Int
    ) -> (logits: MLXArray, confidence: MLXArray) {
        guard let correction = logitCorrection else {
            return (baseLogits, confidenceHead(hidden, low: nil))
        }
        let low = correction.latent(hidden: hidden, previous: previous, slot: slot)
        let logits = baseLogits + correction.outProj(low).asType(baseLogits.dtype)
        let probability = confidenceHead(hidden, low: dflyConfig.confidenceHeadWithLC ? low : nil)
        return (logits, probability)
    }
}
