import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct PHOTONAttentionSpec: Sendable {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let isSliding: Bool
    let useKEqV: Bool
    let useVNorm: Bool
    let rmsNormEps: Float
    let ropeBase: Float
    let proportionalFactor: Float?

    init(_ config: PHOTONConfiguration, layerType: String?) {
        let isSliding = (layerType ?? "full_attention") == "sliding_attention"
        self.isSliding = isSliding
        self.heads = config.numHeads
        self.rmsNormEps = config.rmsNormEps
        if config.isGemma4Donor {
            let kEqV = config.gemma4.attentionKEqV && !isSliding
            self.useKEqV = kEqV
            self.useVNorm = config.gemma4.vNorm
            self.headDim = isSliding ? config.headDim : (config.gemma4.globalHeadDim ?? config.headDim)
            self.kvHeads = isSliding
                ? config.numKVHeads
                : (kEqV ? (config.gemma4.numGlobalKeyValueHeads ?? config.numKVHeads) : config.numKVHeads)
            self.scale = 1.0
            self.ropeBase = isSliding ? config.ropeTheta : (config.gemma4.fullRopeTheta ?? config.ropeTheta)
            self.proportionalFactor = isSliding ? nil : config.gemma4.fullPartialRotaryFactor
        } else {
            self.useKEqV = false
            self.useVNorm = false
            self.headDim = config.headDim
            self.kvHeads = config.numKVHeads
            self.scale = 1.0 / Float(config.headDim).squareRoot()
            self.ropeBase = config.ropeTheta
            self.proportionalFactor = nil
        }
    }

    func makeRope() -> any RoPELayer {
        if let factor = proportionalFactor, factor < 1.0 {
            return initializeRope(
                dims: headDim,
                base: ropeBase,
                traditional: false,
                scalingConfig: [
                    "type": .string("proportional"),
                    "partial_rotary_factor": .float(factor),
                ],
                maxPositionEmbeddings: nil
            )
        }
        return RoPE(dimensions: headDim, traditional: false, base: ropeBase)
    }
}

func applyPHOTONRope(_ rope: any RoPELayer, to tensor: MLXArray, offset: RoPEOffset?) -> MLXArray {
    switch offset {
    case nil:
        return rope(tensor, offset: 0)
    case .scalar(let value):
        return rope(tensor, offset: value)
    case .batch(let values):
        return rope(tensor, offset: values)
    }
}
