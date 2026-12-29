import MLX
import MLXLMCommon

package final class HYV4FlashDSAKVCache: KVCache {
    private var base: any KVCache
    private var index: any KVCache

    package init(base: any KVCache = KVCacheSimple(), index: any KVCache = KVCacheSimple()) {
        self.base = base
        self.index = index
    }

    package var offset: Int { base.offset }
    package var ropeOffset: RoPEOffset { base.ropeOffset }
    package var maxSize: Int? { base.maxSize }
    package var isTrimmable: Bool { base.offset == index.offset }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        base.update(keys: keys, values: values)
    }

    package func appendIndex(keys: MLXArray, positions: MLXArray) -> (MLXArray, MLXArray) {
        let batch = keys.dim(0)
        let length = keys.dim(1)
        let axes = positions.ndim == 3 && positions.dim(0) > 3 ? positions[..<3] : positions
        let triplets = broadcast(axes.asType(.int32), to: [3, batch, length]).transposed(1, 2, 0)
        let (history, ids) = index.update(
            keys: keys.expandedDimensions(axis: 1),
            values: triplets.expandedDimensions(axis: 1)
        )
        return (history.squeezed(axis: 1), ids.squeezed(axis: 1).transposed(2, 0, 1))
    }

    package var state: [MLXArray] {
        get { base.state + index.state }
        set {
            if newValue.isEmpty {
                base = KVCacheSimple()
                index = KVCacheSimple()
                return
            }
            guard newValue.count == 4, newValue.allSatisfy({ $0.ndim == 4 }),
                  newValue.allSatisfy({ $0.dim(0) == newValue[0].dim(0) && $0.dim(2) == newValue[0].dim(2) }),
                  newValue[2].dim(1) == 1, newValue[3].dim(1) == 1, newValue[3].dim(3) == 3 else { return }
            base.state = Array(newValue.prefix(2))
            index.state = Array(newValue.suffix(2))
        }
    }

    package var metaState: [String] {
        get { base.metaState }
        set { base.metaState = newValue }
    }

    package func innerState() -> [MLXArray] {
        base.innerState() + index.innerState()
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        guard isTrimmable, n > 0 else { return 0 }
        let count = base.trim(n)
        _ = index.trim(count)
        return count
    }

    package func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        base.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    package func copy() -> any KVCache {
        HYV4FlashDSAKVCache(base: base.copy(), index: index.copy())
    }
}

extension KVCache {
    var isHYV4FlashCache: Bool {
        self is HYV4FlashDSAKVCache || self is HYV4FlashEngramKVCache
    }

    var isIndexedSnapshotLayer: Bool {
        self is DSALatentKVCache || isHYV4FlashCache
    }
}
