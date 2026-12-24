import BasaltCore
import Foundation
import MLX
import MLXNN

package final class PHOTONEngramCacheRegistry {
    private struct Entry {
        weak var owner: PHOTONLevelCache?
        let cache: PHOTONEngramStepCache
    }

    private var entries: [ObjectIdentifier: Entry] = [:]

    package init() {}

    package func stepCache(for levelCache: PHOTONLevelCache, maxOrder: Int) -> PHOTONEngramStepCache {
        let key = ObjectIdentifier(levelCache)
        if let existing = entries[key], existing.owner === levelCache {
            if levelCache.offset == 0 && existing.cache.offset > 0 {
                existing.cache.reset()
            }
            return existing.cache
        }
        pruneReleasedEntries()
        let created = PHOTONEngramStepCache(maxOrder: maxOrder)
        entries[key] = Entry(owner: levelCache, cache: created)
        return created
    }

    package func existing(for levelCache: PHOTONLevelCache) -> PHOTONEngramStepCache? {
        let key = ObjectIdentifier(levelCache)
        guard let entry = entries[key], entry.owner === levelCache else {
            return nil
        }
        return entry.cache
    }

    package func remove(for levelCache: PHOTONLevelCache) {
        entries.removeValue(forKey: ObjectIdentifier(levelCache))
    }

    private func pruneReleasedEntries() {
        entries = entries.filter { $0.value.owner != nil }
    }
}

extension PHOTONModel {
    static func makeEngramComponents(
        for config: PHOTONConfiguration
    ) -> (bridge: PHOTONQwen4BridgeAdapter?, registry: PHOTONEngramCacheRegistry?) {
        guard let spec = config.engramSpec else {
            return (nil, nil)
        }
        let bridgeSpec = PHOTONQwen4MoEBridgeSpec(sourceHiddenDim: config.hiddenDim)
        let bridge = PHOTONQwen4BridgeAdapter(
            engramSpec: spec,
            bridgeSpec: bridgeSpec,
            photonEncoderDim: config.resolvedEncoderEmbedDim,
            photonHiddenDim: config.hiddenDim,
            rmsNormEps: config.rmsNormEps
        )
        return (bridge, PHOTONEngramCacheRegistry())
    }

    package func engramStepCache(for levelCache: PHOTONLevelCache) -> PHOTONEngramStepCache? {
        engramCacheRegistry?.existing(for: levelCache)
    }

    func lookupOneXEngram(for span: MLXArray, cache0: PHOTONLevelCache) -> MLXArray? {
        guard let engramBridge else { return nil }
        guard engramBridge.engramSpec.attachToEncoder || engramBridge.engramSpec.attachToLocalDecoder else {
            return nil
        }
        let stepCache = engramCacheRegistry?.stepCache(for: cache0, maxOrder: engramBridge.engramSpec.maxOrder)
        return engramBridge.lookupOneXEngram(span, cache: stepCache)
    }

    func applyEncoderEngram(_ features: MLXArray?, to hidden: MLXArray) -> MLXArray {
        guard let features, let engramBridge else { return hidden }
        return engramBridge.projectEncoderEngram(features, encoderHidden: hidden) ?? hidden
    }

    func applyDecoderEngram(_ features: MLXArray?, to hidden: MLXArray) -> MLXArray {
        guard let features, let engramBridge else { return hidden }
        return engramBridge.projectLocalDecoderEngram(features, decoderHidden: hidden) ?? hidden
    }

    func applyDecoderEngramPrefix(_ features: MLXArray?, to hidden: MLXArray, length: Int) -> MLXArray {
        guard let features, let engramBridge, length > 0 else { return hidden }
        let slice = features[0..., ..<length, 0...]
        return engramBridge.projectLocalDecoderEngram(slice, decoderHidden: hidden) ?? hidden
    }

    func applyDecoderEngramSuffix(_ features: MLXArray?, to hidden: MLXArray) -> MLXArray {
        guard let features, let engramBridge else { return hidden }
        let lastIndex = features.dim(1) - 1
        guard lastIndex >= 0 else { return hidden }
        let slice = features[0..., lastIndex..., 0...]
        return engramBridge.projectLocalDecoderEngram(slice, decoderHidden: hidden) ?? hidden
    }

    func releaseTransientEngramCache(for levelCache: PHOTONLevelCache) {
        engramCacheRegistry?.remove(for: levelCache)
    }
}
