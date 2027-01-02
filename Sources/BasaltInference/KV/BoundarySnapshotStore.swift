import BasaltCore
import CryptoKit
import Foundation
import MLX
import MLXLMCommon

public struct BoundarySnapshotPolicy: Sendable, Equatable, Codable {
    public var blockSize: Int
    public var byteBudget: ByteCount
    public var enableDeltaKV: Bool
    public var storePolicy: CacheStorePolicy

    public init(
        blockSize: Int = 64,
        byteBudget: ByteCount = ByteCount(512 * 1024 * 1024),
        enableDeltaKV: Bool = true,
        storePolicy: CacheStorePolicy = .allow
    ) {
        self.blockSize = max(1, blockSize)
        self.byteBudget = max(.zero, byteBudget)
        self.enableDeltaKV = enableDeltaKV
        self.storePolicy = storePolicy
    }

    public func alignedBoundary(for tokenCount: Int) -> Int {
        guard tokenCount >= blockSize else { return 0 }
        return (tokenCount / blockSize) * blockSize
    }
}

public struct BoundarySnapshotKey: Hashable, Sendable, Codable {
    public let namespace: String
    public let adapterSHA: String
    public let boundaryOffset: Int
    public let prefixDigest: String

    public init(namespace: String, adapterSHA: String = "", tokens: [Int]) {
        self.namespace = namespace
        self.adapterSHA = adapterSHA
        self.boundaryOffset = tokens.count
        self.prefixDigest = Self.digestTokens(tokens)
    }

    public init(namespace: String, adapterSHA: String = "", boundaryOffset: Int, prefixDigest: String) {
        self.namespace = namespace
        self.adapterSHA = adapterSHA
        self.boundaryOffset = boundaryOffset
        self.prefixDigest = prefixDigest
    }

    public static func digestTokens(_ tokens: [Int]) -> String {
        var hasher = SHA256()
        hasher.update(data: Data("boundary-prefix-v1\0".utf8))
        var littleEndian = [UInt64](repeating: 0, count: tokens.count)
        for index in tokens.indices {
            littleEndian[index] = UInt64(bitPattern: Int64(tokens[index])).littleEndian
        }
        littleEndian.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

public struct BoundarySnapshotStats: Sendable, Equatable {
    public var snapshotCount: Int = 0
    public var deltaSnapshotCount: Int = 0
    public var pinnedCount: Int = 0
    public var byteCount: ByteCount = .zero
    public var byteBudget: ByteCount = .zero
    public var hits: Int = 0
    public var misses: Int = 0
    public var evictions: Int = 0
    public var skippedNoStore: Int = 0
}

struct BoundaryLayerPayload {
    enum Kind {
        case fullAttention(arrays: [MLXArray], startOffset: Int, endOffset: Int)
        case snapshotOnly(cache: any KVCache)
    }

    let kind: Kind

    var byteCount: ByteCount {
        switch kind {
        case .fullAttention(let arrays, _, _):
            ByteCount(Int64(arrays.reduce(0) { $0 + $1.nbytes }))
        case .snapshotOnly(let cache):
            ByteCount(Int64(cache.innerState().reduce(0) { $0 + $1.nbytes }))
        }
    }
}

final class BoundarySnapshotEntry {
    let id: UInt64
    let key: BoundarySnapshotKey
    let parentID: UInt64?
    let layers: [BoundaryLayerPayload]
    let modelState: LMOutput.State?
    let byteCount: ByteCount
    var lastAccess: UInt64
    var pins: Int = 0

    var isDelta: Bool { parentID != nil }

    init(
        id: UInt64,
        key: BoundarySnapshotKey,
        parentID: UInt64?,
        layers: [BoundaryLayerPayload],
        modelState: LMOutput.State?,
        lastAccess: UInt64
    ) {
        self.id = id
        self.key = key
        self.parentID = parentID
        self.layers = layers
        self.modelState = modelState
        self.byteCount = layers.reduce(ByteCount.zero) { $0 + $1.byteCount }
        self.lastAccess = lastAccess
    }
}

public final class BoundarySnapshotStore {
    public private(set) var policy: BoundarySnapshotPolicy
    private var byKey: [BoundarySnapshotKey: BoundarySnapshotEntry] = [:]
    private var byID: [UInt64: BoundarySnapshotEntry] = [:]
    private var nextID: UInt64 = 1
    private var clock: UInt64 = 0
    private var byteCount: ByteCount = .zero
    private var hits = 0
    private var misses = 0
    private var evictions = 0
    private var skippedNoStore = 0

    public init(policy: BoundarySnapshotPolicy = BoundarySnapshotPolicy()) {
        self.policy = policy
    }

    public var stats: BoundarySnapshotStats {
        BoundarySnapshotStats(
            snapshotCount: byKey.count,
            deltaSnapshotCount: byKey.values.filter(\.isDelta).count,
            pinnedCount: byKey.values.filter { $0.pins > 0 }.count,
            byteCount: byteCount,
            byteBudget: policy.byteBudget,
            hits: hits,
            misses: misses,
            evictions: evictions,
            skippedNoStore: skippedNoStore
        )
    }

    @discardableResult
    public func capture(
        namespace: String,
        adapterSHA: String = "",
        tokens: [Int],
        cache: [any KVCache],
        modelState: LMOutput.State? = nil,
        overridePolicy: CacheStorePolicy? = nil
    ) -> BoundarySnapshotKey? {
        let effectiveStore = overridePolicy ?? policy.storePolicy
        guard effectiveStore.allowStore else {
            skippedNoStore += 1
            return nil
        }
        guard !tokens.isEmpty, !cache.isEmpty, policy.byteBudget > .zero else { return nil }
        let key = BoundarySnapshotKey(namespace: namespace, adapterSHA: adapterSHA, tokens: tokens)
        if let existing = byKey[key] {
            clock += 1
            existing.lastAccess = clock
            return key
        }
        let candidateParent = policy.enableDeltaKV ? findLongestParent(namespace: namespace, adapterSHA: adapterSHA, tokens: tokens) : nil
        let parent = candidateParent.flatMap { Self.isCompatibleParent($0, for: cache) ? $0 : nil }
        let deltaStart = parent?.key.boundaryOffset ?? 0
        guard let payloads = Self.extractPayloads(cache: cache, boundaryOffset: tokens.count, deltaStart: deltaStart) else {
            return nil
        }
        let neededBytes = payloads.reduce(ByteCount.zero) { $0 + $1.byteCount }
        guard neededBytes <= policy.byteBudget else { return nil }
        makeRoom(for: neededBytes, preservingID: parent?.id)
        guard byteCount + neededBytes <= policy.byteBudget else { return nil }

        clock += 1
        let id = nextID
        nextID += 1
        let entry = BoundarySnapshotEntry(
            id: id,
            key: key,
            parentID: parent?.id,
            layers: payloads,
            modelState: modelState,
            lastAccess: clock
        )
        byKey[key] = entry
        byID[id] = entry
        byteCount += neededBytes
        return key
    }

    public func restoreLongestPrefix(
        namespace: String,
        adapterSHA: String = "",
        tokens: [Int],
        maxOffset: Int? = nil
    ) -> (layers: [any KVCache], state: LMOutput.State?, restoredTokens: Int, key: BoundarySnapshotKey)? {
        let limit = min(tokens.count, maxOffset ?? tokens.count)
        guard limit > 0 else {
            misses += 1
            return nil
        }
        guard let matched = findLongestEntry(namespace: namespace, adapterSHA: adapterSHA, tokens: tokens, limit: limit) else {
            misses += 1
            return nil
        }
        guard let chain = resolveChain(endingAt: matched) else {
            misses += 1
            return nil
        }
        clock += 1
        for entry in chain {
            entry.lastAccess = clock
        }
        hits += 1
        let restored = Self.materializeLayers(from: chain)
        return (restored, matched.modelState, matched.key.boundaryOffset, matched.key)
    }

    public func rollBack(
        namespace: String,
        adapterSHA: String = "",
        tokens: [Int],
        toOffset targetOffset: Int
    ) -> (layers: [any KVCache], state: LMOutput.State?, restoredTokens: Int, key: BoundarySnapshotKey)? {
        restoreLongestPrefix(
            namespace: namespace,
            adapterSHA: adapterSHA,
            tokens: tokens,
            maxOffset: max(0, targetOffset)
        )
    }

    @discardableResult
    public func pin(_ key: BoundarySnapshotKey) -> Bool {
        guard let entry = byKey[key] else { return false }
        entry.pins += 1
        return true
    }

    @discardableResult
    public func unpin(_ key: BoundarySnapshotKey) -> Bool {
        guard let entry = byKey[key], entry.pins > 0 else { return false }
        entry.pins -= 1
        return true
    }

    @discardableResult
    public func evictNamespace(_ namespace: String, forcePinned: Bool = false) -> ByteCount {
        var reclaimed = ByteCount.zero
        let candidates = byKey.values
            .filter { $0.key.namespace == namespace && (forcePinned || $0.pins == 0) }
            .sorted { $0.key.boundaryOffset > $1.key.boundaryOffset }
        for entry in candidates {
            if !hasActiveChildren(entry.id) || forcePinned {
                reclaimed += removeEntry(entry)
            }
        }
        return reclaimed
    }

    public func removeAll() {
        byKey.removeAll()
        byID.removeAll()
        byteCount = .zero
    }
}

extension BoundarySnapshotStore {
    private func findLongestParent(namespace: String, adapterSHA: String, tokens: [Int]) -> BoundarySnapshotEntry? {
        findLongestEntry(namespace: namespace, adapterSHA: adapterSHA, tokens: tokens, limit: tokens.count - 1)
    }

    private func findLongestEntry(
        namespace: String,
        adapterSHA: String,
        tokens: [Int],
        limit: Int
    ) -> BoundarySnapshotEntry? {
        guard limit > 0 else { return nil }
        let offsets = Set(byKey.keys.compactMap { key -> Int? in
            guard key.namespace == namespace, key.adapterSHA == adapterSHA, key.boundaryOffset <= limit else { return nil }
            return key.boundaryOffset
        }).sorted(by: >)
        for offset in offsets {
            let probe = BoundarySnapshotKey(
                namespace: namespace,
                adapterSHA: adapterSHA,
                tokens: Array(tokens.prefix(offset))
            )
            if let entry = byKey[probe] {
                return entry
            }
        }
        return nil
    }

    private func resolveChain(endingAt leaf: BoundarySnapshotEntry) -> [BoundarySnapshotEntry]? {
        var reversed: [BoundarySnapshotEntry] = [leaf]
        var cursor = leaf.parentID
        while let parentID = cursor {
            guard let parent = byID[parentID] else { return nil }
            reversed.append(parent)
            cursor = parent.parentID
        }
        return reversed.reversed()
    }

    private func hasActiveChildren(_ id: UInt64) -> Bool {
        byID.values.contains { $0.parentID == id }
    }

    private func makeRoom(for incoming: ByteCount, preservingID: UInt64?) {
        var protected: Set<UInt64> = []
        var cursor = preservingID
        while let pid = cursor {
            protected.insert(pid)
            cursor = byID[pid]?.parentID
        }
        while byteCount + incoming > policy.byteBudget {
            let victim = byID.values
                .filter { $0.pins == 0 && !protected.contains($0.id) && !hasActiveChildren($0.id) }
                .min { lhs, rhs in
                    if lhs.lastAccess != rhs.lastAccess { return lhs.lastAccess < rhs.lastAccess }
                    return lhs.id < rhs.id
                }
            guard let victim else { break }
            _ = removeEntry(victim)
            evictions += 1
        }
    }

    @discardableResult
    private func removeEntry(_ entry: BoundarySnapshotEntry) -> ByteCount {
        byKey.removeValue(forKey: entry.key)
        byID.removeValue(forKey: entry.id)
        byteCount -= entry.byteCount
        return entry.byteCount
    }
}

extension BoundarySnapshotStore {
    private static func isFullAttentionLayer(_ layer: any KVCache) -> Bool {
        !layer.isSnapshotOnly && layer.holdsWholeContext && !(layer is KEqVRowKVCache) && layer.state.count == 2
    }

    private static func isCompatibleParent(_ parent: BoundarySnapshotEntry, for cache: [any KVCache]) -> Bool {
        guard parent.layers.count == cache.count else { return false }
        for (payload, layer) in zip(parent.layers, cache) {
            let layerIsFull = isFullAttentionLayer(layer)
            switch payload.kind {
            case .fullAttention(_, _, let endOffset):
                if !layerIsFull || endOffset != parent.key.boundaryOffset { return false }
            case .snapshotOnly:
                if layerIsFull { return false }
            }
        }
        return true
    }

    private static func syncSnapshotOffset(_ copy: any KVCache, to boundaryOffset: Int) {
        (copy as? ArraysCache)?.offset = boundaryOffset
        (copy as? NemotronMambaCache)?.offset = boundaryOffset
        (copy as? GigaChat4LinearCache)?.offset = boundaryOffset
        (copy as? AliceAIKDACache)?.offset = boundaryOffset
        (copy as? Qwen4GDNCache)?.offset = boundaryOffset
        (copy as? Qwen4QSACache)?.offset = boundaryOffset
        (copy as? PHOTONLevelCache)?.offset = boundaryOffset
        if copy.isIndexedSnapshotLayer, copy.offset > boundaryOffset {
            _ = copy.trim(copy.offset - boundaryOffset)
        }
    }

    private static func extractPayloads(
        cache: [any KVCache],
        boundaryOffset: Int,
        deltaStart: Int
    ) -> [BoundaryLayerPayload]? {
        guard boundaryOffset > 0, deltaStart >= 0, deltaStart < boundaryOffset else { return nil }
        var payloads: [BoundaryLayerPayload] = []
        payloads.reserveCapacity(cache.count)
        for layer in cache {
            if !isFullAttentionLayer(layer) {
                let copy = layer.copy()
                copy.finalize()
                syncSnapshotOffset(copy, to: boundaryOffset)
                let arrays = copy.innerState()
                if !arrays.isEmpty { eval(arrays) }
                payloads.append(BoundaryLayerPayload(kind: .snapshotOnly(cache: copy)))
                continue
            }
            let state = layer.state
            guard layer.offset >= boundaryOffset,
                  state.allSatisfy({ $0.ndim >= 3 && $0.dim(2) >= boundaryOffset }) else {
                return nil
            }
            let range = deltaStart ..< boundaryOffset
            let sliced = state.map { contiguous($0[.ellipsis, range, 0...]) }
            if !sliced.isEmpty { eval(sliced) }
            payloads.append(BoundaryLayerPayload(kind: .fullAttention(arrays: sliced, startOffset: deltaStart, endOffset: boundaryOffset)))
        }
        return payloads
    }

    private static func materializeLayers(from chain: [BoundarySnapshotEntry]) -> [any KVCache] {
        guard let leaf = chain.last else { return [] }
        return leaf.layers.indices.map { layerIdx in
            switch leaf.layers[layerIdx].kind {
            case .snapshotOnly(let snapshotCache):
                return snapshotCache.copy()
            case .fullAttention:
                let partsCount = leaf.layers[layerIdx].fullAttentionArrays.count
                var joined: [MLXArray] = []
                joined.reserveCapacity(partsCount)
                for partIdx in 0 ..< partsCount {
                    let slices = chain.compactMap { entry -> MLXArray? in
                        let arrs = entry.layers[layerIdx].fullAttentionArrays
                        return partIdx < arrs.count ? arrs[partIdx] : nil
                    }
                    joined.append(slices.count == 1 ? slices[0] : concatenated(slices, axis: 2))
                }
                let restored = KVCacheSimple()
                if joined.count == 2 {
                    restored.state = joined
                }
                return restored
            }
        }
    }
}

private extension BoundaryLayerPayload {
    var fullAttentionArrays: [MLXArray] {
        switch kind {
        case .fullAttention(let arrays, _, _): arrays
        case .snapshotOnly: []
        }
    }
}
