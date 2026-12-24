import CryptoKit
import Foundation

public enum TenantIsolationError: Error, Sendable, Equatable {
    case invalidTenantID(reason: String)
    case invalidConfiguration(reason: String)
    case invalidGeneration
    case staleGeneration(expected: UInt64, actual: UInt64)
    case unknownTenant(TenantID)
    case tenantAlreadyRegistered(TenantID)
    case tenantLimitExceeded(limit: Int)
    case unknownEntry(id: UInt64)
    case quotaExhausted(tenant: TenantID, requestedBytes: Int, availableBytes: Int)
    case leafLimitExceeded(tenant: TenantID, limit: Int)
    case pinLimitExceeded(tenant: TenantID, limit: Int)
    case suffixCapacityExceeded(tenant: TenantID, limit: Int)
    case sealFailure(SealKVError)
}

public struct TenantID: Hashable, Sendable, Codable, CustomStringConvertible {
    public let rawValue: String
    public var description: String { rawValue }
    private static let reservedSentinels: Set<String> = [
        "default", "global", "shared", "all", "*", "__base__", "__creator__",
    ]

    public init(validating raw: String) throws(TenantIsolationError) {
        let utf8 = raw.utf8
        guard !utf8.isEmpty, utf8.count <= 128 else {
            throw .invalidTenantID(reason: "length must be in 1...128 bytes")
        }
        guard utf8[utf8.startIndex] != 0x2E else {
            throw .invalidTenantID(reason: "leading dot is not allowed")
        }
        var previousDot = false
        for byte in utf8 {
            guard Self.isAllowedByte(byte) else {
                throw .invalidTenantID(reason: "only ASCII [A-Za-z0-9._-] bytes are allowed")
            }
            if byte == 0x2E && previousDot {
                throw .invalidTenantID(reason: "path traversal sequence '..' is not allowed")
            }
            previousDot = byte == 0x2E
        }
        guard !Self.reservedSentinels.contains(raw.lowercased()) else {
            throw .invalidTenantID(reason: "reserved sentinel tenant identifier is not allowed")
        }
        self.rawValue = raw
    }

    private static func isAllowedByte(_ byte: UInt8) -> Bool {
        let isDigit = byte >= 0x30 && byte <= 0x39
        let isUpper = byte >= 0x41 && byte <= 0x5A
        let isLower = byte >= 0x61 && byte <= 0x7A
        return isDigit || isUpper || isLower || byte == 0x2E || byte == 0x5F || byte == 0x2D
    }

    public init(from decoder: Decoder) throws {
        try self.init(validating: try decoder.singleValueContainer().decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public struct TenantPartitionQuota: Sendable, Codable, Equatable {
    public let byteBudget, leafLimit, maxPins, suffixCapacity: Int

    public init(byteBudget: Int, leafLimit: Int, maxPins: Int, suffixCapacity: Int) {
        self.byteBudget = byteBudget
        self.leafLimit = leafLimit
        self.maxPins = maxPins
        self.suffixCapacity = suffixCapacity
    }

    public func validated() throws(TenantIsolationError) -> TenantPartitionQuota {
        guard byteBudget >= 0, leafLimit >= 0, maxPins >= 0, suffixCapacity >= 0 else {
            throw .invalidConfiguration(reason: "partition quota limits must be non-negative")
        }
        return self
    }
}

public struct TenantKVAdmission: Sendable, Equatable {
    public let prefixTokens: [Int32]
    public let byteSize: Int
    public let pinned: Bool
    public let noStore: Bool
    public let persistToSSD: Bool
    public let expectedPartitionGeneration: UInt64?

    public init(
        prefixTokens: [Int32], byteSize: Int, pinned: Bool = false,
        noStore: Bool = false, persistToSSD: Bool = false, expectedPartitionGeneration: UInt64? = nil
    ) {
        self.prefixTokens = prefixTokens
        self.byteSize = byteSize
        self.pinned = pinned
        self.noStore = noStore
        self.persistToSSD = persistToSSD
        self.expectedPartitionGeneration = expectedPartitionGeneration
    }
}

public struct TenantKVEntryMeta: Sendable, Equatable {
    public let entryID, nodeGeneration, partitionGeneration: UInt64
    public let prefixTokens: [Int32]
    public let byteSize: Int
    public let pinned, persistedToSSD: Bool
    public fileprivate(set) var lastAccessTick: UInt64
}

public struct TenantSuffixRecord: Sendable, Equatable {
    public let recordID, suffixEpoch: UInt64
    public let tokens: [Int32]
    public let byteSize: Int
}

public struct TenantPartitionSnapshot: Sendable, Equatable {
    public let tenantID: TenantID
    public let partitionGeneration, suffixEpoch, clock: UInt64
    public let ramBytes, ssdBytes, suffixBytes, entryCount, pinnedCount, suffixCount: Int
}

private struct TokenTrigram: Hashable, Sendable {
    let a: Int32
    let b: Int32
    let c: Int32
}

private struct TenantTrigramPostingIndex: Sendable, Equatable {
    private var postings: [TokenTrigram: Set<UInt64>] = [:]
    var bucketCount: Int { postings.count }

    mutating func insert(recordID: UInt64, tokens: [Int32]) {
        guard tokens.count >= 3 else { return }
        for idx in 0 ... (tokens.count - 3) {
            let tri = TokenTrigram(a: tokens[idx], b: tokens[idx + 1], c: tokens[idx + 2])
            postings[tri, default: []].insert(recordID)
        }
    }

    mutating func remove(recordID: UInt64, tokens: [Int32]) {
        guard tokens.count >= 3 else { return }
        for idx in 0 ... (tokens.count - 3) {
            let tri = TokenTrigram(a: tokens[idx], b: tokens[idx + 1], c: tokens[idx + 2])
            guard var bucket = postings[tri] else { continue }
            bucket.remove(recordID)
            postings[tri] = bucket.isEmpty ? nil : bucket
        }
    }

    func candidateIDs(for prefix: [Int32]) -> Set<UInt64>? {
        guard prefix.count >= 3 else { return nil }
        let first = TokenTrigram(a: prefix[0], b: prefix[1], c: prefix[2])
        guard var candidates = postings[first], !candidates.isEmpty else { return [] }
        if prefix.count > 3 {
            for idx in 1 ... (prefix.count - 3) {
                let tri = TokenTrigram(a: prefix[idx], b: prefix[idx + 1], c: prefix[idx + 2])
                guard let bucket = postings[tri] else { return [] }
                candidates.formIntersection(bucket)
                if candidates.isEmpty { return [] }
            }
        }
        return candidates
    }
}

public struct TenantKVPartition: Sendable, Equatable {
    public let tenantID: TenantID
    public let quota: TenantPartitionQuota
    public private(set) var partitionGeneration: UInt64
    public private(set) var nextNodeGeneration: UInt64 = 1
    public private(set) var suffixEpoch: UInt64
    public private(set) var clock: UInt64 = 0
    public private(set) var ramBytes = 0, ssdBytes = 0, suffixBytes = 0
    private var entries: [TenantKVEntryMeta] = []
    private var suffixRecords: [TenantSuffixRecord] = []
    private var suffixRecordsByID: [UInt64: TenantSuffixRecord] = [:]
    private var trigramIndex = TenantTrigramPostingIndex()
    private var suffixDraftIndex: TrigramSuffixIndex
    private var nextSuffixID: UInt64 = 1
    public var trigramBucketCount: Int { trigramIndex.bucketCount }

    public init(
        tenantID: TenantID,
        quota: TenantPartitionQuota,
        initialPartitionGeneration: UInt64 = 1,
        initialSuffixEpoch: UInt64 = 1
    ) throws(TenantIsolationError) {
        guard initialPartitionGeneration > 0, initialSuffixEpoch > 0 else {
            throw .invalidGeneration
        }
        self.tenantID = tenantID
        let validated = try quota.validated()
        self.quota = validated
        self.partitionGeneration = initialPartitionGeneration
        self.suffixEpoch = initialSuffixEpoch
        let capTokens = max(16, min(validated.byteBudget / MemoryLayout<Int32>.stride, 16_384))
        self.suffixDraftIndex = TrigramSuffixIndex(capacityTokens: capTokens)
    }

    public mutating func admit(_ request: TenantKVAdmission) throws(TenantIsolationError) -> TenantKVEntryMeta? {
        try verifyExpected(request.expectedPartitionGeneration, current: partitionGeneration)
        guard request.byteSize >= 0 else {
            throw .invalidConfiguration(reason: "byteSize must be non-negative")
        }
        if request.noStore { return nil }
        guard request.byteSize <= quota.byteBudget else {
            throw .quotaExhausted(tenant: tenantID, requestedBytes: request.byteSize, availableBytes: max(0, quota.byteBudget - ramBytes))
        }
        guard quota.leafLimit > 0 else { throw .leafLimitExceeded(tenant: tenantID, limit: quota.leafLimit) }
        if request.pinned, currentPinnedCount() >= quota.maxPins {
            throw .pinLimitExceeded(tenant: tenantID, limit: quota.maxPins)
        }
        try evictForAdmission(neededBytes: request.byteSize)
        clock = try checkedIncrement(clock)
        let gen = nextNodeGeneration
        nextNodeGeneration = try checkedIncrement(nextNodeGeneration)
        let entry = TenantKVEntryMeta(
            entryID: gen, nodeGeneration: gen, partitionGeneration: partitionGeneration,
            prefixTokens: request.prefixTokens, byteSize: request.byteSize,
            pinned: request.pinned, persistedToSSD: request.persistToSSD, lastAccessTick: clock
        )
        entries.append(entry)
        ramBytes += request.byteSize
        if request.persistToSSD { ssdBytes += request.byteSize }
        return entry
    }

    public mutating func matchLongestPrefix(
        _ tokens: [Int32], expectedPartitionGeneration: UInt64? = nil
    ) throws(TenantIsolationError) -> TenantKVEntryMeta? {
        try verifyExpected(expectedPartitionGeneration, current: partitionGeneration)
        guard let hitIndex = longestPrefixIndex(for: tokens) else { return nil }
        clock = try checkedIncrement(clock)
        entries[hitIndex].lastAccessTick = clock
        return entries[hitIndex]
    }

    public func validateEntry(
        entryID: UInt64, nodeGeneration: UInt64, partitionGeneration expectedPartition: UInt64
    ) throws(TenantIsolationError) -> TenantKVEntryMeta {
        guard entryID > 0, nodeGeneration > 0 else { throw .invalidGeneration }
        try verifyExpected(expectedPartition, current: partitionGeneration)
        for entry in entries where entry.entryID == entryID {
            guard entry.nodeGeneration == nodeGeneration else {
                throw .staleGeneration(expected: entry.nodeGeneration, actual: nodeGeneration)
            }
            return entry
        }
        throw .unknownEntry(id: entryID)
    }

    public mutating func recordSuffix(
        tokens: [Int32], noStore: Bool = false, expectedSuffixEpoch: UInt64? = nil
    ) throws(TenantIsolationError) -> TenantSuffixRecord? {
        try verifyExpected(expectedSuffixEpoch, current: suffixEpoch)
        if noStore { return nil }
        guard quota.suffixCapacity > 0 else {
            throw .suffixCapacityExceeded(tenant: tenantID, limit: quota.suffixCapacity)
        }
        let (size, sizeOverflow) = tokens.count.multipliedReportingOverflow(by: MemoryLayout<Int32>.stride)
        guard !sizeOverflow, size <= quota.byteBudget else {
            throw .quotaExhausted(tenant: tenantID, requestedBytes: sizeOverflow ? Int.max : size, availableBytes: max(0, quota.byteBudget - suffixBytes))
        }
        var dropCount = 0
        var droppedBytes = 0
        while (suffixRecords.count - dropCount >= quota.suffixCapacity) || (size > quota.byteBudget - (suffixBytes - droppedBytes)) {
            guard dropCount < suffixRecords.count else {
                throw .quotaExhausted(tenant: tenantID, requestedBytes: size, availableBytes: max(0, quota.byteBudget - suffixBytes))
            }
            droppedBytes += suffixRecords[dropCount].byteSize
            dropCount += 1
        }
        let nextID = try checkedIncrement(nextSuffixID)
        var nextEpoch = suffixEpoch
        for _ in 0 ... dropCount { nextEpoch = try checkedIncrement(nextEpoch) }
        if dropCount > 0 {
            for idx in 0 ..< dropCount {
                let removed = suffixRecords[idx]
                trigramIndex.remove(recordID: removed.recordID, tokens: removed.tokens)
                suffixRecordsByID.removeValue(forKey: removed.recordID)
            }
            suffixRecords.removeFirst(dropCount)
            suffixBytes -= droppedBytes
        }
        let recID = nextSuffixID
        nextSuffixID = nextID
        suffixEpoch = nextEpoch
        let record = TenantSuffixRecord(recordID: recID, suffixEpoch: suffixEpoch, tokens: tokens, byteSize: size)
        suffixRecords.append(record)
        suffixRecordsByID[recID] = record
        trigramIndex.insert(recordID: recID, tokens: tokens)
        if dropCount > 0 {
            suffixDraftIndex.reset()
            for existing in suffixRecords { suffixDraftIndex.append(existing.tokens) }
        } else {
            suffixDraftIndex.append(tokens)
        }
        suffixBytes += size
        return record
    }

    public func proposeSuffixDraft(
        after tokens: [Int32], maxCount: Int, expectedSuffixEpoch: UInt64? = nil
    ) throws(TenantIsolationError) -> [Int32] {
        try verifyExpected(expectedSuffixEpoch, current: suffixEpoch)
        return suffixDraftIndex.proposeAfter(tokens, maxCount: maxCount).tokens
    }

    public func lookupSuffixMatches(
        prefix: [Int32], expectedSuffixEpoch: UInt64? = nil
    ) throws(TenantIsolationError) -> [TenantSuffixRecord] {
        try verifyExpected(expectedSuffixEpoch, current: suffixEpoch)
        if let candidateIDs = trigramIndex.candidateIDs(for: prefix) {
            var matches: [TenantSuffixRecord] = []
            for id in candidateIDs.sorted() {
                guard let record = suffixRecordsByID[id], record.tokens.starts(with: prefix) else { continue }
                matches.append(record)
            }
            return matches
        }
        var matches: [TenantSuffixRecord] = []
        for record in suffixRecords where record.tokens.starts(with: prefix) {
            matches.append(record)
        }
        return matches
    }

    public mutating func resetGeneration() {
        let nextPart = partitionGeneration < UInt64.max ? partitionGeneration + 1 : UInt64.max
        let nextEpoch = suffixEpoch < UInt64.max ? suffixEpoch + 1 : UInt64.max
        clearStorage(partitionGeneration: nextPart, suffixEpoch: nextEpoch)
    }

    fileprivate mutating func resetGeneration(nextPartitionGeneration: UInt64, nextSuffixEpoch: UInt64) {
        clearStorage(partitionGeneration: nextPartitionGeneration, suffixEpoch: nextSuffixEpoch)
    }

    private mutating func clearStorage(partitionGeneration nextPart: UInt64, suffixEpoch nextEpoch: UInt64) {
        entries.removeAll(keepingCapacity: false)
        suffixRecords.removeAll(keepingCapacity: false)
        suffixRecordsByID.removeAll(keepingCapacity: false)
        trigramIndex = TenantTrigramPostingIndex()
        suffixDraftIndex.reset()
        ramBytes = 0
        ssdBytes = 0
        suffixBytes = 0
        partitionGeneration = nextPart
        suffixEpoch = nextEpoch
    }

    public func snapshot() -> TenantPartitionSnapshot {
        TenantPartitionSnapshot(
            tenantID: tenantID, partitionGeneration: partitionGeneration, suffixEpoch: suffixEpoch,
            clock: clock, ramBytes: ramBytes, ssdBytes: ssdBytes, suffixBytes: suffixBytes,
            entryCount: entries.count, pinnedCount: currentPinnedCount(), suffixCount: suffixRecords.count
        )
    }
}

extension TenantKVPartition {
    private func verifyExpected(_ expected: UInt64?, current: UInt64) throws(TenantIsolationError) {
        guard let expected else { return }
        guard expected > 0 else { throw .invalidGeneration }
        guard expected == current else {
            throw .staleGeneration(expected: current, actual: expected)
        }
    }

    private func checkedIncrement(_ value: UInt64) throws(TenantIsolationError) -> UInt64 {
        let (next, overflow) = value.addingReportingOverflow(1)
        guard !overflow else { throw .invalidGeneration }
        return next
    }

    private func currentPinnedCount() -> Int {
        var count = 0
        for entry in entries where entry.pinned { count += 1 }
        return count
    }

    private func longestPrefixIndex(for tokens: [Int32]) -> Int? {
        var bestIndex: Int?
        var bestLen = -1
        for idx in entries.indices where tokens.starts(with: entries[idx].prefixTokens) && entries[idx].prefixTokens.count > bestLen {
            bestLen = entries[idx].prefixTokens.count
            bestIndex = idx
        }
        return bestIndex
    }

    private mutating func evictForAdmission(neededBytes: Int) throws(TenantIsolationError) {
        var projectedRAM = ramBytes
        var projectedCount = entries.count
        var victims = Set<Int>()
        while neededBytes > quota.byteBudget - projectedRAM || projectedCount >= quota.leafLimit {
            guard let victim = oldestEvictableIndex(excluding: victims) else {
                if projectedCount >= quota.leafLimit && neededBytes <= quota.byteBudget - projectedRAM {
                    throw .leafLimitExceeded(tenant: tenantID, limit: quota.leafLimit)
                }
                throw .quotaExhausted(tenant: tenantID, requestedBytes: neededBytes, availableBytes: max(0, quota.byteBudget - ramBytes))
            }
            victims.insert(victim)
            projectedRAM -= entries[victim].byteSize
            projectedCount -= 1
        }
        guard !victims.isEmpty else { return }
        var kept: [TenantKVEntryMeta] = []
        kept.reserveCapacity(entries.count - victims.count)
        for idx in entries.indices {
            if victims.contains(idx) {
                let removed = entries[idx]
                ramBytes -= removed.byteSize
                if removed.persistedToSSD { ssdBytes -= removed.byteSize }
            } else {
                kept.append(entries[idx])
            }
        }
        entries = kept
    }

    private func oldestEvictableIndex(excluding: Set<Int>) -> Int? {
        var bestIndex: Int?
        for idx in entries.indices where !entries[idx].pinned && !excluding.contains(idx) {
            guard let current = bestIndex else { bestIndex = idx; continue }
            let lhs = entries[idx]
            let rhs = entries[current]
            if lhs.lastAccessTick < rhs.lastAccessTick || (lhs.lastAccessTick == rhs.lastAccessTick && lhs.nodeGeneration < rhs.nodeGeneration) {
                bestIndex = idx
            }
        }
        return bestIndex
    }
}

public struct TenantKVRegistry: Sendable {
    public static let defaultMaxTenants = 4096
    private var partitions: [TenantID: TenantKVPartition] = [:]
    private var lowercasedTenants: Set<String> = []
    private var nextPartitionGeneration: UInt64 = 1
    private var nextSuffixEpoch: UInt64 = 1
    public let maxTenants: Int

    public init(maxTenants: Int = defaultMaxTenants) {
        self.maxTenants = max(1, maxTenants)
    }

    public mutating func register(_ tenantID: TenantID, quota: TenantPartitionQuota) throws(TenantIsolationError) {
        let lower = tenantID.rawValue.lowercased()
        guard partitions[tenantID] == nil, !lowercasedTenants.contains(lower) else {
            throw .tenantAlreadyRegistered(tenantID)
        }
        guard partitions.count < maxTenants else {
            throw .tenantLimitExceeded(limit: maxTenants)
        }
        let partGen = try Self.allocateCounter(&nextPartitionGeneration)
        let epoch = try Self.allocateCounter(&nextSuffixEpoch)
        partitions[tenantID] = try TenantKVPartition(
            tenantID: tenantID,
            quota: quota,
            initialPartitionGeneration: partGen,
            initialSuffixEpoch: epoch
        )
        lowercasedTenants.insert(lower)
    }

    public mutating func unregister(_ tenantID: TenantID) {
        guard let removed = partitions.removeValue(forKey: tenantID) else { return }
        Self.advanceFloor(&nextPartitionGeneration, past: removed.partitionGeneration)
        Self.advanceFloor(&nextSuffixEpoch, past: removed.suffixEpoch)
        lowercasedTenants.remove(tenantID.rawValue.lowercased())
    }

    public mutating func admit(_ request: TenantKVAdmission, for tenantID: TenantID) throws(TenantIsolationError) -> TenantKVEntryMeta? {
        guard let idx = partitions.index(forKey: tenantID) else { throw .unknownTenant(tenantID) }
        return try partitions.values[idx].admit(request)
    }

    public mutating func matchLongestPrefix(
        _ tokens: [Int32], for tenantID: TenantID, expectedPartitionGeneration: UInt64? = nil
    ) throws(TenantIsolationError) -> TenantKVEntryMeta? {
        guard let idx = partitions.index(forKey: tenantID) else { throw .unknownTenant(tenantID) }
        return try partitions.values[idx].matchLongestPrefix(tokens, expectedPartitionGeneration: expectedPartitionGeneration)
    }

    public mutating func recordSuffix(
        _ tokens: [Int32], for tenantID: TenantID, noStore: Bool = false, expectedSuffixEpoch: UInt64? = nil
    ) throws(TenantIsolationError) -> TenantSuffixRecord? {
        guard let idx = partitions.index(forKey: tenantID) else { throw .unknownTenant(tenantID) }
        let record = try partitions.values[idx].recordSuffix(tokens: tokens, noStore: noStore, expectedSuffixEpoch: expectedSuffixEpoch)
        Self.advanceFloor(&nextSuffixEpoch, past: partitions.values[idx].suffixEpoch)
        return record
    }

    public func lookupSuffixMatches(
        prefix: [Int32], for tenantID: TenantID, expectedSuffixEpoch: UInt64? = nil
    ) throws(TenantIsolationError) -> [TenantSuffixRecord] {
        guard let partition = partitions[tenantID] else { throw .unknownTenant(tenantID) }
        return try partition.lookupSuffixMatches(prefix: prefix, expectedSuffixEpoch: expectedSuffixEpoch)
    }

    public func proposeSuffixDraft(
        after tokens: [Int32], maxCount: Int, for tenantID: TenantID, expectedSuffixEpoch: UInt64? = nil
    ) throws(TenantIsolationError) -> [Int32] {
        guard let partition = partitions[tenantID] else { throw .unknownTenant(tenantID) }
        return try partition.proposeSuffixDraft(after: tokens, maxCount: maxCount, expectedSuffixEpoch: expectedSuffixEpoch)
    }

    public func validateEntry(
        entryID: UInt64, nodeGeneration: UInt64, partitionGeneration: UInt64, for tenantID: TenantID
    ) throws(TenantIsolationError) -> TenantKVEntryMeta {
        guard let partition = partitions[tenantID] else { throw .unknownTenant(tenantID) }
        return try partition.validateEntry(entryID: entryID, nodeGeneration: nodeGeneration, partitionGeneration: partitionGeneration)
    }

    public mutating func resetGeneration(for tenantID: TenantID) throws(TenantIsolationError) {
        guard let idx = partitions.index(forKey: tenantID) else { throw .unknownTenant(tenantID) }
        let partGen = try Self.allocateCounter(&nextPartitionGeneration)
        let epoch = try Self.allocateCounter(&nextSuffixEpoch)
        partitions.values[idx].resetGeneration(nextPartitionGeneration: partGen, nextSuffixEpoch: epoch)
    }

    public func trigramBucketCount(for tenantID: TenantID) -> Int? {
        partitions[tenantID]?.trigramBucketCount
    }

    public func snapshot(for tenantID: TenantID) -> TenantPartitionSnapshot? {
        partitions[tenantID]?.snapshot()
    }

    private static func allocateCounter(_ counter: inout UInt64) throws(TenantIsolationError) -> UInt64 {
        guard counter < UInt64.max else { throw .invalidGeneration }
        let allocated = counter
        counter += 1
        return allocated
    }

    private static func advanceFloor(_ counter: inout UInt64, past value: UInt64) {
        let next = value < UInt64.max ? value + 1 : UInt64.max
        if next > counter { counter = next }
    }

    public static func deriveTenantSealKey(
        masterKey: Data, tenantID: TenantID, partitionGeneration: UInt64
    ) throws(TenantIsolationError) -> Data {
        guard masterKey.count >= 16 else { throw .sealFailure(.emptyKeyMaterial) }
        guard partitionGeneration > 0 else { throw .invalidGeneration }
        var info = Data("basalt.tenant.sealkv.v1".utf8)
        let tenantUTF8 = tenantID.rawValue.utf8
        var len = UInt64(tenantUTF8.count).littleEndian
        withUnsafeBytes(of: &len) { info.append(contentsOf: $0) }
        info.append(contentsOf: tenantUTF8)
        var gen = partitionGeneration.littleEndian
        withUnsafeBytes(of: &gen) { info.append(contentsOf: $0) }
        let derived = HKDF<SHA256>.deriveKey(
            inputKeyMaterial: SymmetricKey(data: masterKey),
            salt: Data("basalt.tenant.sealkv.salt.v1".utf8),
            info: info,
            outputByteCount: 32
        )
        return derived.withUnsafeBytes { Data($0) }
    }
}
