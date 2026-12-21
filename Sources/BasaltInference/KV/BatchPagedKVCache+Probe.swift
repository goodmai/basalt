import MLX
import MLXLMCommon

extension BatchPagedKVCache {
    static func modelAttendsThroughCache(_ model: any LanguageModel) throws -> Bool {
        let caches = try model.newCache(parameters: nil).map {
            type(of: $0) == KVCacheSimple.self ? PagedAttentionProbeCache() : $0
        }
        let probes = caches.compactMap { $0 as? PagedAttentionProbeCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else {
            return false
        }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return probes.allSatisfy { !$0.materializedForCaller && $0.attendedThroughCache }
    }
}

private final class PagedAttentionProbeCache: KVCacheAttentionProtocol {
    private let base = KVCacheSimple()
    private(set) var materializedForCaller = false
    private(set) var attendedThroughCache = false

    var requiresAttentionThroughCache: Bool { true }
    var offset: Int { base.offset }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }

    func innerState() -> [MLXArray] { base.innerState() }

    var state: [MLXArray] {
        get { base.state }
        set { base.state = newValue }
    }

    var metaState: [String] {
        get { base.metaState }
        set { base.metaState = newValue }
    }

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        return base.update(keys: keys, values: values)
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        attendedThroughCache = true
        let (k, v) = base.update(keys: keys, values: values)
        return MLXFast.scaledDotProductAttention(queries: queries, keys: k, values: v, scale: scale, mask: mask)
    }

    @discardableResult
    func trim(_ n: Int) -> Int { base.trim(n) }

    func copy() -> any KVCache { PagedAttentionProbeCache() }
}
