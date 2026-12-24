import BasaltCore
import Foundation
import MLX
import MLXNN

extension PHOTONModel {
    static func makeEngramBridge(for config: PHOTONConfiguration) -> PHOTONQwen4BridgeAdapter? {
        guard let spec = config.engramSpec else { return nil }
        var bridgeSpec = PHOTONQwen4MoEBridgeSpec(sourceHiddenDim: config.hiddenDim)
        bridgeSpec.photonChunkFactors = config.chunkFactors
        bridgeSpec.photonCompressionFactor = config.chunkFactors.reduce(1, *)
        return PHOTONQwen4BridgeAdapter(
            engramSpec: spec,
            bridgeSpec: bridgeSpec,
            photonEncoderDim: config.resolvedEncoderEmbedDim,
            photonHiddenDim: config.hiddenDim,
            rmsNormEps: config.rmsNormEps
        )
    }

    package func engramStepCache(for levelCache: PHOTONLevelCache) -> PHOTONEngramStepCache? {
        levelCache.engramStepCache
    }

    func lookupOneXEngram(for span: MLXArray, cache0: PHOTONLevelCache) -> MLXArray? {
        guard let engramBridge else { return nil }
        guard engramBridge.engramSpec.attachToEncoder || engramBridge.engramSpec.attachToLocalDecoder else {
            return nil
        }
        let stepCache: PHOTONEngramStepCache
        if let existing = cache0.engramStepCache {
            if cache0.offset == 0 && existing.offset > 0 { existing.reset() }
            stepCache = existing
        } else {
            let maxOrder = engramBridge.engramSpec.maxOrder
            let capacity = Swift.max(maxOrder - 1, cache0.chunkFactor + maxOrder - 2)
            let created = PHOTONEngramStepCache(maxOrder: maxOrder, historyCapacity: capacity)
            cache0.engramStepCache = created
            stepCache = created
        }
        return engramBridge.lookupOneXEngram(span, cache: stepCache)
    }

    func applyEncoderEngram(_ features: MLXArray?, to hidden: MLXArray) -> MLXArray {
        guard let features, let engramBridge else { return hidden }
        if !engramBridge.engramSpec.attachToEncoder { return hidden }
        return engramBridge.projectEncoderEngram(features, encoderHidden: hidden) ?? hidden
    }

    func applyDecoderEngram(_ features: MLXArray?, to hidden: MLXArray) -> MLXArray {
        guard let features, let engramBridge else { return hidden }
        if !engramBridge.engramSpec.attachToLocalDecoder { return hidden }
        return engramBridge.projectLocalDecoderEngram(features, decoderHidden: hidden) ?? hidden
    }

    func applyDecoderEngramPrefix(_ features: MLXArray?, to hidden: MLXArray, length: Int) -> MLXArray {
        guard let features, let engramBridge, length > 0 else { return hidden }
        if !engramBridge.engramSpec.attachToLocalDecoder { return hidden }
        let slice = features[0..., ..<length, 0...]
        return engramBridge.projectLocalDecoderEngram(slice, decoderHidden: hidden) ?? hidden
    }

    func applyDecoderEngramSuffix(_ features: MLXArray?, to hidden: MLXArray) -> MLXArray {
        guard let features, let engramBridge else { return hidden }
        if !engramBridge.engramSpec.attachToLocalDecoder { return hidden }
        let lastIndex = features.dim(1) - 1
        guard lastIndex >= 0 else { return hidden }
        let slice = features[0..., lastIndex..., 0...]
        return engramBridge.projectLocalDecoderEngram(slice, decoderHidden: hidden) ?? hidden
    }
}
