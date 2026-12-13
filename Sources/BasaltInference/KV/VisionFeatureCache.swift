import BasaltCore
import CryptoKit
import Foundation
import MLX

public struct CacheStorePolicy: Sendable, Equatable, Codable {
    public var allowStore: Bool

    public static let allow = CacheStorePolicy(allowStore: true)
    public static let noStore = CacheStorePolicy(allowStore: false)

    public init(allowStore: Bool = true) {
        self.allowStore = allowStore
    }

    public static func fromHeader(_ headerValue: String?) -> CacheStorePolicy {
        guard let raw = headerValue?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !raw.isEmpty
        else { return .allow }
        let disabled: Set<String> = ["off", "false", "0", "no", "no-store", "none"]
        return CacheStorePolicy(allowStore: !disabled.contains(raw))
    }
}

public struct VisionFeatureCacheKey: Hashable, Sendable, Codable {
    public let contentHash: String
    public let modelFingerprint: String
    public let imageTokenBudget: Int?
    public let processorVersion: String

    public init(
        imageDigest: String,
        modelFingerprint: String,
        imageTokenBudget: Int? = nil,
        processorVersion: String = "v1"
    ) {
        self.modelFingerprint = modelFingerprint
        self.imageTokenBudget = imageTokenBudget
        self.processorVersion = processorVersion
        var hasher = SHA256()
        hasher.update(data: Data("vision-feature-v1\0".utf8))
        hasher.update(data: Data("\(imageDigest)\0\(modelFingerprint)\0\(imageTokenBudget.map(String.init) ?? "auto")\0\(processorVersion)".utf8))
        self.contentHash = hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public init(
        imageData: Data,
        modelFingerprint: String,
        imageTokenBudget: Int? = nil,
        processorVersion: String = "v1"
    ) {
        let digest = SHA256.hash(data: imageData).map { String(format: "%02x", $0) }.joined()
        self.init(
            imageDigest: digest,
            modelFingerprint: modelFingerprint,
            imageTokenBudget: imageTokenBudget,
            processorVersion: processorVersion
        )
    }
}

public struct VisionFeatureEntry: Sendable {
    public let features: MaterializedArray
    public let gridShape: [Int]
    public let byteCount: ByteCount

    public init(features: MLXArray, gridShape: [Int] = []) {
        eval(features)
        self.features = features.materialized()
        self.gridShape = gridShape
        self.byteCount = ByteCount(Int64(features.nbytes))
    }

    public init(materialized: MaterializedArray, gridShape: [Int], byteCount: ByteCount) {
        self.features = materialized
        self.gridShape = gridShape
        self.byteCount = byteCount
    }
}

public struct VisionFeatureCacheStats: Sendable, Equatable {
    public var entryCount: Int = 0
    public var byteCount: ByteCount = .zero
    public var byteBudget: ByteCount = .zero
    public var hits: Int = 0
    public var misses: Int = 0
    public var evictions: Int = 0
    public var skippedNoStore: Int = 0
}

public struct VisionFeatureCacheCore: Sendable {
    public struct Metadata: Sendable, Equatable {
        public let id: UInt64
        public let key: VisionFeatureCacheKey
        public let bytes: ByteCount
        public var lastAccess: UInt64
    }

    public private(set) var byteBudget: ByteCount
    public private(set) var byteCount: ByteCount = .zero
    public private(set) var entries: [VisionFeatureCacheKey: Metadata] = [:]
    public private(set) var hits = 0
    public private(set) var misses = 0
    public private(set) var evictions = 0
    public private(set) var skippedNoStore = 0
    private var nextID: UInt64 = 1
    private var clock: UInt64 = 0

    public init(byteBudget: ByteCount) {
        self.byteBudget = max(.zero, byteBudget)
    }

    public var stats: VisionFeatureCacheStats {
        VisionFeatureCacheStats(
            entryCount: entries.count,
            byteCount: byteCount,
            byteBudget: byteBudget,
            hits: hits,
            misses: misses,
            evictions: evictions,
            skippedNoStore: skippedNoStore
        )
    }

    public mutating func recordLookup(_ key: VisionFeatureCacheKey) -> Bool {
        guard var meta = entries[key] else {
            misses += 1
            return false
        }
        clock += 1
        meta.lastAccess = clock
        entries[key] = meta
        hits += 1
        return true
    }

    public mutating func planInsert(
        key: VisionFeatureCacheKey,
        bytes: ByteCount,
        policy: CacheStorePolicy
    ) -> (admitted: Bool, evictedKeys: [VisionFeatureCacheKey]) {
        guard policy.allowStore else {
            skippedNoStore += 1
            return (false, [])
        }
        guard byteBudget > .zero, bytes >= .zero, bytes <= byteBudget else {
            return (false, [])
        }
        if let existing = entries.removeValue(forKey: key) {
            byteCount -= existing.bytes
        }
        var evicted: [VisionFeatureCacheKey] = []
        while byteCount + bytes > byteBudget, let victim = oldestKey() {
            if let removed = entries.removeValue(forKey: victim) {
                byteCount -= removed.bytes
                evictions += 1
                evicted.append(victim)
            }
        }
        guard byteCount + bytes <= byteBudget else {
            return (false, evicted)
        }
        clock += 1
        let id = nextID
        nextID += 1
        entries[key] = Metadata(id: id, key: key, bytes: bytes, lastAccess: clock)
        byteCount += bytes
        return (true, evicted)
    }

    public mutating func remove(modelFingerprint: String) -> [VisionFeatureCacheKey] {
        let doomed = entries.keys.filter { $0.modelFingerprint == modelFingerprint }
        for key in doomed {
            if let removed = entries.removeValue(forKey: key) {
                byteCount -= removed.bytes
            }
        }
        return doomed
    }

    public mutating func removeAll() -> [VisionFeatureCacheKey] {
        let doomed = Array(entries.keys)
        entries.removeAll()
        byteCount = .zero
        return doomed
    }

    private func oldestKey() -> VisionFeatureCacheKey? {
        entries.min { lhs, rhs in
            if lhs.value.lastAccess != rhs.value.lastAccess {
                return lhs.value.lastAccess < rhs.value.lastAccess
            }
            return lhs.value.id < rhs.value.id
        }?.key
    }
}

public actor VisionFeatureCache {
    private var core: VisionFeatureCacheCore
    private var storage: [VisionFeatureCacheKey: VisionFeatureEntry] = [:]
    private var generation: UInt64 = 0

    public init(byteBudget: ByteCount = ByteCount(256 * 1024 * 1024)) {
        self.core = VisionFeatureCacheCore(byteBudget: byteBudget)
    }

    public func stats() -> VisionFeatureCacheStats {
        core.stats
    }

    public func lookup(_ key: VisionFeatureCacheKey) -> VisionFeatureEntry? {
        guard core.recordLookup(key) else { return nil }
        return storage[key]
    }

    @discardableResult
    public func store(
        _ entry: VisionFeatureEntry,
        for key: VisionFeatureCacheKey,
        policy: CacheStorePolicy = .allow
    ) -> Bool {
        let decision = core.planInsert(key: key, bytes: entry.byteCount, policy: policy)
        for evicted in decision.evictedKeys {
            storage.removeValue(forKey: evicted)
        }
        guard decision.admitted else { return false }
        storage[key] = entry
        return true
    }

    public func getOrEncode(
        key: VisionFeatureCacheKey,
        policy: CacheStorePolicy = .allow,
        encode: @Sendable () async throws -> VisionFeatureEntry
    ) async throws -> (entry: VisionFeatureEntry, hit: Bool) {
        if let existing = lookup(key) {
            return (existing, true)
        }
        let observedGeneration = generation
        let computed = try await encode()
        if generation == observedGeneration {
            _ = store(computed, for: key, policy: policy)
        }
        return (computed, false)
    }

    public func evict(modelFingerprint: String) {
        generation += 1
        for key in core.remove(modelFingerprint: modelFingerprint) {
            storage.removeValue(forKey: key)
        }
    }

    public func evictAll() {
        generation += 1
        _ = core.removeAll()
        storage.removeAll()
    }
}
