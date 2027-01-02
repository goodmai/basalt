import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLMCommon

public enum PromptCacheDeltaChainError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidDirectory(String), symlinkRefused(String), pathTraversalRefused(String)
    case corruptEntry(String), missingParent(String), unsupportedCacheLayer(String), ioFailure(String)
    case fingerprintMismatch(expected: String, actual: String)
    public var description: String {
        switch self {
        case .invalidDirectory(let r): "invalid cache directory: \(r)"
        case .symlinkRefused(let p): "refusing symlink or non-regular path: \(p)"
        case .pathTraversalRefused(let p): "refusing unsafe path: \(p)"
        case .corruptEntry(let r): "corrupt delta-chain entry: \(r)"
        case .missingParent(let id): "missing parent entry: \(id)"
        case .fingerprintMismatch(let e, let a): "fingerprint mismatch: expected \(e), got \(a)"
        case .unsupportedCacheLayer(let n): "unsupported KV cache layer: \(n)"
        case .ioFailure(let r): "disk I/O failure: \(r)"
        }
    }
}

public struct DeltaChainSlotShape: Codable, Sendable, Equatable {
    public let kind: String
    public let isGrowing, isSnapshotOnly: Bool
    public let offset, deltaStart: Int
    public let shapes: [[Int]]
    public let dtypes, metaState: [String]
}

public struct DeltaChainDrafterMeta: Codable, Sendable, Equatable {
    public let slotShapes: [DeltaChainSlotShape]
    public let nextPosition, proposalAppended: Int
    public let extraKeys: [String]
    public let extraShapes: [[Int]]
    public let extraDTypes: [String]
}

public struct PromptCacheDeltaEntry: Codable, Sendable, Equatable {
    public static let currentFormatVersion = 1
    public let formatVersion, depth, prefixLength: Int
    public let entryId, fingerprint, namespace: String
    public let parentId: String?
    public let tokens: [Int]
    public let slotShapes: [DeltaChainSlotShape]
    public let isDelta: Bool
    public let byteSize: Int64
    public var timestamp: Double
    public let drafter: DeltaChainDrafterMeta?
    func matchesContent(_ o: Self) -> Bool { var n = o; n.timestamp = timestamp; return self == n }
}

public struct PromptCacheDeltaChainStats: Sendable, Equatable {
    public let entryCount, baseCount, deltaCount, hits, misses, evictions, rebases, orphanCleanups: Int
    public let totalBytes, byteQuota: Int64
}

public struct DeltaChainSlotSnapshot: Sendable {
    public let kind: String
    public let isGrowing, isSnapshotOnly: Bool
    public let offset: Int
    public let metaState: [String]
    public let arrays: [MaterializedArray]
}

public struct DeltaChainDrafterSnapshot: Sendable {
    public let slots: [DeltaChainSlotSnapshot]
    public let nextPosition, proposalAppended: Int
    public let extras: [String: MaterializedArray]
}

public struct PromptCacheDeltaSnapshot: Sendable {
    public let slots: [DeltaChainSlotSnapshot]
    public let drafter: DeltaChainDrafterSnapshot?
    public static func capture(cache: [any KVCache], drafter: MTPDrafterState? = nil) throws(PromptCacheDeltaChainError) -> Self {
        let slots = try captureSlots(from: cache)
        let dSnap = try drafter.map { d throws(PromptCacheDeltaChainError) -> DeltaChainDrafterSnapshot in
            var extras: [String: MaterializedArray] = [:]
            for (k, maybeA) in [("d_seed_token", d.seedToken), ("d_seed_hidden", d.seedHidden), ("d_carry_hidden", d.carryHidden)] {
                if let a = maybeA { extras[k] = materialize(contiguous(a)) }
            }
            return DeltaChainDrafterSnapshot(slots: try captureSlots(from: d.cache), nextPosition: d.nextPosition, proposalAppended: d.proposalAppended, extras: extras)
        }
        return Self(slots: slots, drafter: dSnap)
    }
    public func instantiateCache() throws(PromptCacheDeltaChainError) -> [any KVCache] { try Self.instantiateSlots(slots) }
    public func instantiateDrafter() throws(PromptCacheDeltaChainError) -> MTPDrafterState? {
        guard let d = drafter else { return nil }
        return MTPDrafterState(cache: try Self.instantiateSlots(d.slots), nextPosition: d.nextPosition, seedToken: d.extras["d_seed_token"], seedHidden: d.extras["d_seed_hidden"], proposalAppended: d.proposalAppended, carryHidden: d.extras["d_carry_hidden"])
    }
}

extension PromptCacheDeltaSnapshot {
    static func captureSlots(from layers: [any KVCache]) throws(PromptCacheDeltaChainError) -> [DeltaChainSlotSnapshot] {
        var out: [DeltaChainSlotSnapshot] = []
        for layer in FusedPrefillD512KVCache.unwrapping(layers) {
            let (kind, isGrowing, isSnap, meta) = try classify(layer)
            let raw = layer.state
            out.append(DeltaChainSlotSnapshot(kind: kind, isGrowing: isGrowing, isSnapshotOnly: isSnap, offset: layer.offset, metaState: meta, arrays: raw.isEmpty ? [] : materialize(raw.map { contiguous($0) })))
        }
        return out
    }
    private static func classify(_ layer: any KVCache) throws(PromptCacheDeltaChainError) -> (String, Bool, Bool, [String]) {
        if type(of: layer) == KVCacheSimple.self { return ("KVCacheSimple", true, false, layer.metaState) }
        if layer is PagedKVCache { return ("PagedKVCache", true, false, layer.metaState) }
        if let q = layer as? QuantizedKVCache { return ("QuantizedKVCache", true, false, q.metaState + [q.mode.rawValue]) }
        if type(of: layer) == RotatingKVCache.self { return ("RotatingKVCache", false, true, layer.metaState) }
        if layer is MambaCache { return ("MambaCache", false, true, layer.metaState) }
        if layer is ArraysCache { return ("ArraysCache", false, true, layer.metaState) }
        if layer is ChunkedKVCache { return ("ChunkedKVCache", false, false, layer.metaState) }
        throw .unsupportedCacheLayer(String(describing: type(of: layer)))
    }
    static func instantiateSlots(_ slots: [DeltaChainSlotSnapshot]) throws(PromptCacheDeltaChainError) -> [any KVCache] {
        var result: [any KVCache] = []
        for slot in slots { result.append(try instantiateSlot(slot)) }
        return result
    }
    private static func instantiateSlot(_ slot: DeltaChainSlotSnapshot) throws(PromptCacheDeltaChainError) -> any KVCache {
        switch slot.kind {
        case "KVCacheSimple", "PagedKVCache", "ChunkedKVCache":
            let c: KVCacheSimple = slot.kind == "ChunkedKVCache" ? ChunkedKVCache(chunkSize: nil) : KVCacheSimple()
            if !slot.arrays.isEmpty { guard slot.arrays.count == 2 else { throw .corruptEntry("\(slot.kind) needs 2 tensors") }; c.state = slot.arrays }
            if slot.kind == "ChunkedKVCache", slot.metaState.count == 2 { c.metaState = slot.metaState }
            c.offset = slot.offset; return c
        case "QuantizedKVCache": return try instantiateQuantizedSlot(slot)
        case "RotatingKVCache":
            guard (5 ... 7).contains(slot.metaState.count), let maxSize = Int(slot.metaState[1]), maxSize > 0 else { throw .corruptEntry("bad RotatingKVCache meta") }
            let c = RotatingKVCache(maxSize: maxSize)
            if !slot.arrays.isEmpty { guard slot.arrays.count == 2 else { throw .corruptEntry("RotatingKVCache needs 2 tensors") }; c.state = slot.arrays }
            c.metaState = slot.metaState; return c
        case "MambaCache", "ArraysCache": return try instantiateArraysSlot(slot)
        default: throw .unsupportedCacheLayer(slot.kind)
        }
    }
    private static func instantiateQuantizedSlot(_ slot: DeltaChainSlotSnapshot) throws(PromptCacheDeltaChainError) -> any KVCache {
        guard slot.metaState.count >= 4, let gs = Int(slot.metaState[2]), gs > 0, let bits = Int(slot.metaState[3]), bits > 0 else { throw .corruptEntry("bad QuantizedKVCache meta") }
        let c = QuantizedKVCache(groupSize: gs, bits: bits, mode: slot.metaState.count >= 5 ? (QuantizationMode(rawValue: slot.metaState[4]) ?? .affine) : .affine)
        if !slot.arrays.isEmpty { guard slot.arrays.count == 4 || slot.arrays.count == 6 else { throw .corruptEntry("bad QuantizedKVCache state") }; c.state = slot.arrays }
        c.metaState = Array(slot.metaState.prefix(4)); c.offset = slot.offset; return c
    }
    private static func instantiateArraysSlot(_ slot: DeltaChainSlotSnapshot) throws(PromptCacheDeltaChainError) -> any KVCache {
        let count = slot.metaState.first.flatMap(Int.init) ?? slot.arrays.count
        let slotLimit = slot.kind == "MambaCache" ? 2 : count
        guard count >= 0, count <= 1024, slot.offset >= 0 else { throw .corruptEntry("bad \(slot.kind) meta") }
        let ints = { (i: Int) -> [Int] in slot.metaState.indices.contains(i) ? slot.metaState[i].split(separator: ",").compactMap { Int($0) } : [] }
        let present = slot.metaState.count >= 2 ? ints(1) : Array(0 ..< slot.arrays.count), pad = ints(2), lengths = ints(3)
        guard present.allSatisfy({ $0 >= 0 && $0 < slotLimit }), present.count <= slot.arrays.count else { throw .corruptEntry("out-of-range \(slot.kind) slot") }
        let c = slot.kind == "MambaCache" ? MambaCache(leftPadding: pad.isEmpty ? nil : pad) : ArraysCache(size: count, leftPadding: pad.isEmpty ? nil : pad)
        for (arrIdx, slotIdx) in present.enumerated() { c[slotIdx] = slot.arrays[arrIdx] }
        if !lengths.isEmpty { c.prepare(lengths: lengths) }
        c.offset = slot.offset; return c
    }
}

public struct RestoredPromptCacheDelta: Sendable {
    public let entry: PromptCacheDeltaEntry
    public let usableTokens, chainDepth: Int
    public let chainEntryIds: [String]
    public let snapshot: PromptCacheDeltaSnapshot
    public func instantiateCache() throws(PromptCacheDeltaChainError) -> [any KVCache] { try snapshot.instantiateCache() }
    public func instantiateDrafter() throws(PromptCacheDeltaChainError) -> MTPDrafterState? { try snapshot.instantiateDrafter() }
}

public struct PromptCacheDeltaChainCore: Sendable {
    public static let defaultMaxDeltaChain = 4
    public let byteQuota: Int64
    public let maxDeltaChain: Int
    public private(set) var entries: [String: PromptCacheDeltaEntry] = [:]
    public private(set) var childCounts: [String: Int] = [:]
    public private(set) var totalBytes: Int64 = 0
    public var hits = 0, misses = 0, evictions = 0, rebases = 0, orphanCleanups = 0
    private var lastTimestamp: Double = 0
    public init(byteQuota: Int64, maxDeltaChain: Int = Self.defaultMaxDeltaChain) {
        self.byteQuota = max(0, byteQuota); self.maxDeltaChain = max(0, maxDeltaChain)
    }
    public var stats: PromptCacheDeltaChainStats {
        let bases = entries.values.reduce(0) { $0 + ($1.isDelta ? 0 : 1) }
        return PromptCacheDeltaChainStats(entryCount: entries.count, baseCount: bases, deltaCount: entries.count - bases, hits: hits, misses: misses, evictions: evictions, rebases: rebases, orphanCleanups: orphanCleanups, totalBytes: totalBytes, byteQuota: byteQuota)
    }

    public mutating func nextTimestamp(now: Date = Date()) -> Double {
        lastTimestamp = max(now.timeIntervalSince1970, lastTimestamp + 0.000_001); return lastTimestamp
    }
    public func resolveChain(entryId: String) -> [PromptCacheDeltaEntry]? {
        var rev: [PromptCacheDeltaEntry] = [], seen: Set<String> = [], cur: String? = entryId
        while let id = cur {
            guard seen.insert(id).inserted, let entry = entries[id] else { return nil }
            rev.append(entry); cur = entry.parentId
            if rev.count > maxDeltaChain + 1 { return nil }
        }
        let chain: [PromptCacheDeltaEntry] = rev.reversed()
        guard let root = chain.first, root.parentId == nil, root.depth == 0, !root.isDelta else { return nil }
        for i in 1 ..< chain.count {
            let p = chain[i - 1], c = chain[i]
            guard c.isDelta, c.parentId == p.entryId, c.depth == p.depth + 1, c.depth <= maxDeltaChain,
                  c.fingerprint == p.fingerprint, c.namespace == p.namespace, p.tokens.count < c.tokens.count, c.tokens.starts(with: p.tokens) else { return nil }
        }
        return chain
    }
}

extension PromptCacheDeltaChainCore {
    mutating func selectParent(tokens: [Int], fingerprint: String, namespace: String, snapshot: PromptCacheDeltaSnapshot) -> PromptCacheDeltaEntry? {
        guard let best = restoreCandidates(for: tokens, fingerprint: fingerprint, namespace: namespace, longerThan: 0, allowExactMatch: false).first(where: { resolveChain(entryId: $0.entryId) != nil }) else { return nil }
        guard best.depth < maxDeltaChain else { rebases += 1; return nil }
        let dOk = (best.drafter == nil) == (snapshot.drafter == nil) && (best.drafter.flatMap { d in snapshot.drafter.map { Self.slotsCompatible(d.slotShapes, $0.slots) } } ?? true)
        return Self.slotsCompatible(best.slotShapes, snapshot.slots) && dOk ? best : nil
    }
    func restoreCandidates(for promptTokens: [Int], fingerprint: String, namespace: String, longerThan minPrefix: Int, allowExactMatch: Bool) -> [PromptCacheDeltaEntry] {
        entries.values.filter {
            (allowExactMatch ? $0.tokens.count <= promptTokens.count : $0.tokens.count < promptTokens.count)
                && $0.fingerprint == fingerprint && $0.namespace == namespace && $0.tokens.count > minPrefix && promptTokens.starts(with: $0.tokens)
        }.sorted { ($0.tokens.count, -$0.depth, $0.timestamp, $1.entryId) > ($1.tokens.count, -$1.depth, $1.timestamp, $0.entryId) }
    }
    mutating func insert(_ entry: PromptCacheDeltaEntry) {
        if let old = entries[entry.entryId] { adjustAccounting(old, sign: -1) }
        entries[entry.entryId] = entry; adjustAccounting(entry, sign: 1)
    }
    mutating func touch(_ entryId: String, timestamp: Double) -> PromptCacheDeltaEntry? {
        guard var e = entries[entryId] else { return nil }
        e.timestamp = timestamp; entries[entryId] = e; return e
    }

    mutating func removeCascade(entryId: String) -> [PromptCacheDeltaEntry] {
        var doomed: Set<String> = [entryId], queue = [entryId]
        while let cur = queue.popLast() { for e in entries.values where e.parentId == cur && doomed.insert(e.entryId).inserted { queue.append(e.entryId) } }
        let removed = doomed.compactMap { entries.removeValue(forKey: $0) }
        recomputeAccounting(); return removed
    }

    mutating func purgeOrphans() -> [PromptCacheDeltaEntry] {
        let removed = entries.keys.filter { resolveChain(entryId: $0) == nil }.compactMap { entries.removeValue(forKey: $0) }
        if !removed.isEmpty { orphanCleanups += removed.count; recomputeAccounting() }
        return removed
    }
    mutating func planEvictions(for incomingBytes: Int64, protecting protectedIds: Set<String>) -> (evicted: [PromptCacheDeltaEntry], fits: Bool) {
        guard incomingBytes >= 0, incomingBytes <= byteQuota else { return ([], false) }
        var scratch = self, evicted: [PromptCacheDeltaEntry] = []
        while scratch.totalBytes + incomingBytes > scratch.byteQuota {
            guard let victim = scratch.evictNextLeaf(where: { !protectedIds.contains($0.entryId) }) else { return ([], false) }
            evicted.append(victim)
        }
        self = scratch; return (evicted, true)
    }
    mutating func evictExpired(olderThan cutoff: Date?) -> [PromptCacheDeltaEntry] {
        var evicted: [PromptCacheDeltaEntry] = [], cutoffSec = cutoff?.timeIntervalSince1970
        while true {
            let overQuota = totalBytes > byteQuota
            guard let victim = evictNextLeaf(where: { entry in cutoffSec.map { entry.timestamp < $0 } == true || overQuota }) else { break }
            evicted.append(victim)
        }
        return evicted
    }
    private mutating func evictNextLeaf(where predicate: (PromptCacheDeltaEntry) -> Bool) -> PromptCacheDeltaEntry? {
        guard let victim = entries.values.filter({ childCounts[$0.entryId, default: 0] == 0 && predicate($0) }).min(by: { ($0.timestamp, $0.entryId) < ($1.timestamp, $1.entryId) }) else { return nil }
        entries.removeValue(forKey: victim.entryId); adjustAccounting(victim, sign: -1); evictions += 1; return victim
    }
    private mutating func adjustAccounting(_ entry: PromptCacheDeltaEntry, sign: Int64) {
        totalBytes += sign * entry.byteSize
        if let pid = entry.parentId { childCounts[pid] = max(0, childCounts[pid, default: 0] + Int(sign)) }
    }
    private mutating func recomputeAccounting() {
        var counts: [String: Int] = [:], bytes: Int64 = 0
        for e in entries.values { bytes += e.byteSize; if let pid = e.parentId { counts[pid, default: 0] += 1 } }
        (childCounts, totalBytes) = (counts, bytes)
    }
    private static func slotsCompatible(_ parentSlots: [DeltaChainSlotShape], _ currentSlots: [DeltaChainSlotSnapshot]) -> Bool {
        guard parentSlots.count == currentSlots.count else { return false }
        for (p, c) in zip(parentSlots, currentSlots) where p.kind != c.kind || p.isGrowing != c.isGrowing { return false }
        for (p, c) in zip(parentSlots, currentSlots) where p.isGrowing {
            guard p.offset >= 0, p.offset <= c.offset, p.shapes.isEmpty || c.arrays.isEmpty || p.shapes.count == c.arrays.count else { return false }
            for (ps, arr) in zip(p.shapes, c.arrays) where ps.count != arr.ndim || arr.ndim < 3 || (0 ..< ps.count).contains(where: { $0 != 2 && ps[$0] != arr.dim($0) }) { return false }
        }
        return true
    }
}

enum DeltaChainDiskIO {
    static let emptySentinelKey = "__empty_sentinel__"
    static let maxMetaBytes: Int64 = 16 * 1024 * 1024, maxTensorBytes: Int64 = 512 * 1024 * 1024
    private static let dtypeTags: [DType: String] = [
        .bool: "BOOL", .uint8: "U8", .uint16: "U16", .uint32: "U32", .uint64: "U64", .int8: "I8", .int16: "I16",
        .int32: "I32", .int64: "I64", .float16: "F16", .float32: "F32", .bfloat16: "BF16", .complex64: "C64", .float64: "F64",
    ]
    static func dtypeTag(_ dtype: DType) -> String { dtypeTags[dtype] ?? "UNKNOWN" }
    static func isValidEntryID(_ id: String) -> Bool {
        !id.isEmpty && id.count <= 128 && id.unicodeScalars.allSatisfy { ($0 >= "a" && $0 <= "z") || ($0 >= "A" && $0 <= "Z") || ($0 >= "0" && $0 <= "9") || $0 == "_" || $0 == "-" }
    }
    static func verifyDirectory(_ directory: URL, createIfMissing: Bool) throws(PromptCacheDeltaChainError) {
        let path = directory.path
        guard !path.isEmpty, !path.contains("\0"), !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else { throw .pathTraversalRefused(path) }
        var st = stat()
        if Darwin.lstat(path, &st) == 0 {
            if (st.st_mode & S_IFMT) == S_IFLNK { throw .symlinkRefused(path) }
            guard (st.st_mode & S_IFMT) == S_IFDIR else { throw .invalidDirectory(path) }
            return
        }
        guard errno == ENOENT else { throw .invalidDirectory("\(path): errno \(errno)") }
        guard createIfMissing else { return }
        do { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]) } catch { throw .invalidDirectory(error.localizedDescription) }
        guard Darwin.lstat(path, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else { throw .symlinkRefused(path) }
    }
    static func containedURL(entryId: String, ext: String, in directory: URL) throws(PromptCacheDeltaChainError) -> URL {
        guard isValidEntryID(entryId) else { throw .pathTraversalRefused(entryId) }
        let fileURL = directory.appendingPathComponent("\(entryId).\(ext)")
        guard HubPathContainment.hasRealIntermediateDirectories(fileURL, under: directory) else { throw .pathTraversalRefused(fileURL.path) }
        return fileURL
    }
    static func openContainedRegularFile(_ fileURL: URL, under directory: URL, maxBytes: Int64) throws(PromptCacheDeltaChainError) -> (fd: Int32, size: Int64) {
        guard HubPathContainment.hasRealIntermediateDirectories(fileURL, under: directory),
              let rootC = HubPathContainment.canonicalPath(directory.path), let fileC = HubPathContainment.canonicalPath(fileURL.path),
              fileC.hasPrefix(rootC.hasSuffix("/") ? rootC : rootC + "/") else { throw .pathTraversalRefused(fileURL.path) }
        let fd = Darwin.open(fileURL.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw errno == ELOOP ? .symlinkRefused(fileURL.path) : .ioFailure("open \(fileURL.lastPathComponent): errno \(errno)") }
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0 else { _ = Darwin.close(fd); throw .ioFailure("fstat errno \(errno)") }
        guard (st.st_mode & S_IFMT) == S_IFREG else { _ = Darwin.close(fd); throw .symlinkRefused(fileURL.path) }
        guard st.st_size >= 0, st.st_size <= maxBytes else { _ = Darwin.close(fd); throw .corruptEntry("\(fileURL.lastPathComponent) size out of bounds") }
        return (fd, st.st_size)
    }
    static func readHandleExact(_ handle: FileHandle, count: Int) throws(PromptCacheDeltaChainError) -> Data {
        guard count > 0 else { return Data() }
        let data: Data
        do { data = try handle.read(upToCount: count) ?? Data() } catch { throw .corruptEntry(error.localizedDescription) }
        guard data.count == count else { throw .corruptEntry("unexpected EOF") }
        return data
    }
    static func readMeta(_ fileURL: URL, under directory: URL) throws(PromptCacheDeltaChainError) -> PromptCacheDeltaEntry {
        let (fd, size) = try openContainedRegularFile(fileURL, under: directory, maxBytes: maxMetaBytes)
        defer { _ = Darwin.close(fd) }
        let entry: PromptCacheDeltaEntry
        do { entry = try JSONDecoder().decode(PromptCacheDeltaEntry.self, from: try readHandleExact(FileHandle(fileDescriptor: fd, closeOnDealloc: false), count: Int(size))) }
        catch let err as PromptCacheDeltaChainError { throw err } catch { throw .corruptEntry("invalid JSON in \(fileURL.lastPathComponent)") }
        let validParent = entry.parentId.map { isValidEntryID($0) && entry.isDelta && entry.depth > 0 } ?? (!entry.isDelta && entry.depth == 0)
        guard entry.formatVersion == PromptCacheDeltaEntry.currentFormatVersion, isValidEntryID(entry.entryId), entry.prefixLength == entry.tokens.count,
              !entry.tokens.isEmpty, entry.depth >= 0, entry.byteSize >= 0, entry.timestamp.isFinite, validParent else { throw .corruptEntry("invalid fields in \(fileURL.lastPathComponent)") }
        return entry
    }
    static func readAndVerifySafetensors(_ fileURL: URL, under directory: URL, entry: PromptCacheDeltaEntry, maxBytes: Int64) throws(PromptCacheDeltaChainError) -> [String: MLXArray] {
        let (fd, size) = try openContainedRegularFile(fileURL, under: directory, maxBytes: maxBytes)
        defer { _ = Darwin.close(fd) }
        guard size >= 8, (entry.byteSize == 0 || size == entry.byteSize) else { throw .corruptEntry("size mismatch for \(entry.entryId)") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false), lenData = try readHandleExact(handle, count: 8)
        guard let headerLen = ModelInspector.safetensorsHeaderLength(lenData, fileSize: size) else { throw .corruptEntry("bad header length") }
        let headerData = try readHandleExact(handle, count: headerLen)
        guard case .success(let header) = ModelInspector.parseSafetensorsHeader(headerData, fileSize: size) else { throw .corruptEntry("bad safetensors header") }
        try validateHeader(header, entry: entry)
        var fullData = Data(capacity: Int(size)); fullData.append(lenData); fullData.append(headerData); fullData.append(try readHandleExact(handle, count: Int(size) - 8 - headerLen))
        do { return try loadArraysAndMetadata(data: fullData, stream: .cpu).0 } catch { throw .corruptEntry("MLX load failed: \(error.localizedDescription)") }
    }
    private static func validateHeader(_ header: ModelInspector.SafetensorsHeader, entry: PromptCacheDeltaEntry) throws(PromptCacheDeltaChainError) {
        func check(_ prefix: String, _ slots: [DeltaChainSlotShape]) throws(PromptCacheDeltaChainError) {
            for (i, slot) in slots.enumerated() where slot.shapes.count == slot.dtypes.count {
                let tag = slot.isGrowing ? prefix : (prefix == "kv" ? "snap" : "d_snap")
                for p in slot.shapes.indices where header.tensors["\(tag).\(i).\(p)"]?.shape != slot.shapes[p] || header.tensors["\(tag).\(i).\(p)"]?.dtype != slot.dtypes[p] { throw .corruptEntry("header mismatch at \(tag).\(i).\(p)") }
            }
        }
        try check("kv", entry.slotShapes)
        if let dm = entry.drafter {
            try check("d_kv", dm.slotShapes)
            guard dm.extraKeys.count == dm.extraShapes.count, dm.extraKeys.count == dm.extraDTypes.count else { throw .corruptEntry("bad drafter extras") }
            for i in dm.extraKeys.indices where header.tensors[dm.extraKeys[i]]?.shape != dm.extraShapes[i] || header.tensors[dm.extraKeys[i]]?.dtype != dm.extraDTypes[i] { throw .corruptEntry("header mismatch at \(dm.extraKeys[i])") }
        }
    }
    static func secureAndSync(_ url: URL) throws -> Int64 {
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        let handle = try FileHandle(forWritingTo: url); try handle.synchronize(); try handle.close()
        var st = stat(); guard Darwin.lstat(url.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw PromptCacheDeltaChainError.ioFailure("non-regular tmp") }
        return st.st_size
    }
    static func atomicWriteSafetensors(arrays: [String: MLXArray], in directory: URL) throws(PromptCacheDeltaChainError) -> (tempURL: URL, bytes: Int64) {
        let tmpURL = directory.appendingPathComponent(".tmp-\(UUID().uuidString).safetensors")
        do { try MLX.save(arrays: arrays.isEmpty ? [emptySentinelKey: MLXArray(Int32(0))] : arrays, metadata: [:], url: tmpURL, stream: .cpu); return (tmpURL, try secureAndSync(tmpURL)) }
        catch let err as PromptCacheDeltaChainError { try? FileManager.default.removeItem(at: tmpURL); throw err } catch { try? FileManager.default.removeItem(at: tmpURL); throw .ioFailure(error.localizedDescription) }
    }
    static func atomicWriteJSON(_ entry: PromptCacheDeltaEntry, to finalURL: URL, in directory: URL) throws(PromptCacheDeltaChainError) {
        let tmpURL = directory.appendingPathComponent(".tmp-\(UUID().uuidString).meta.json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]; enc.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        do { try enc.encode(entry).write(to: tmpURL, options: []); _ = try secureAndSync(tmpURL); guard Darwin.rename(tmpURL.path, finalURL.path) == 0 else { throw PromptCacheDeltaChainError.ioFailure("meta rename errno \(errno)") } }
        catch let err as PromptCacheDeltaChainError { throw err } catch { throw .ioFailure(error.localizedDescription) }
    }
    static func removeFiles(entryId: String, in directory: URL) {
        guard isValidEntryID(entryId) else { return }
        _ = Darwin.unlink(directory.appendingPathComponent("\(entryId).meta.json").path); _ = Darwin.unlink(directory.appendingPathComponent("\(entryId).safetensors").path)
    }
}

public actor PromptCacheDeltaChainDiskStore {
    public static let defaultMaxDeltaChain = PromptCacheDeltaChainCore.defaultMaxDeltaChain
    public let directory: URL
    public let byteQuota: Int64
    public let maxDeltaChain: Int
    private var core: PromptCacheDeltaChainCore
    private var loaded = false
    private let logger = BasaltLogger(module: "PromptCacheDeltaChain")
    public init(directory: URL, byteQuota: Int64, maxDeltaChain: Int = defaultMaxDeltaChain) {
        self.directory = directory; self.byteQuota = max(0, byteQuota); self.maxDeltaChain = max(0, maxDeltaChain)
        self.core = PromptCacheDeltaChainCore(byteQuota: self.byteQuota, maxDeltaChain: self.maxDeltaChain)
    }
    public func stats() throws(PromptCacheDeltaChainError) -> PromptCacheDeltaChainStats { try ensureLoaded(); return core.stats }
    public func entries() throws(PromptCacheDeltaChainError) -> [PromptCacheDeltaEntry] { try ensureLoaded(); return core.entries.values.sorted { ($0.timestamp, $1.entryId) > ($1.timestamp, $0.entryId) } }
    public func entry(id: String) throws(PromptCacheDeltaChainError) -> PromptCacheDeltaEntry? {
        guard DeltaChainDiskIO.isValidEntryID(id) else { throw .pathTraversalRefused(id) }
        try ensureLoaded(); return core.entries[id]
    }
    public func reload() throws(PromptCacheDeltaChainError) {
        try DeltaChainDiskIO.verifyDirectory(directory, createIfMissing: false)
        core = PromptCacheDeltaChainCore(byteQuota: byteQuota, maxDeltaChain: maxDeltaChain); loaded = true
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        for url in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where url.lastPathComponent.hasSuffix(".meta.json") && !url.lastPathComponent.hasPrefix(".") {
            let stem = String(url.lastPathComponent.dropLast(".meta.json".count))
            guard DeltaChainDiskIO.isValidEntryID(stem) else { continue }
            if let entry = try? DeltaChainDiskIO.readMeta(url, under: directory), entry.entryId == stem,
               let tURL = try? DeltaChainDiskIO.containedURL(entryId: stem, ext: "safetensors", in: directory),
               (try? DeltaChainDiskIO.openContainedRegularFile(tURL, under: directory, maxBytes: DeltaChainDiskIO.maxTensorBytes)).map({ fd, sz in _ = Darwin.close(fd); return sz == entry.byteSize }) == true
            { core.insert(entry) } else { DeltaChainDiskIO.removeFiles(entryId: stem, in: directory) }
        }
        for orphan in core.purgeOrphans() { DeltaChainDiskIO.removeFiles(entryId: orphan.entryId, in: directory) }
    }
    private func ensureLoaded() throws(PromptCacheDeltaChainError) {
        if !loaded { try reload() } else { try DeltaChainDiskIO.verifyDirectory(directory, createIfMissing: false) }
    }
}

extension PromptCacheDeltaChainDiskStore {
    public func save(tokens: [Int], fingerprint: String, namespace: String = "", snapshot: PromptCacheDeltaSnapshot) throws(PromptCacheDeltaChainError) -> PromptCacheDeltaEntry? {
        try ensureLoaded(); try DeltaChainDiskIO.verifyDirectory(directory, createIfMissing: true)
        guard !tokens.isEmpty, !snapshot.slots.isEmpty, byteQuota > 0 else { return nil }
        if let existing = core.restoreCandidates(for: tokens, fingerprint: fingerprint, namespace: namespace, longerThan: tokens.count - 1, allowExactMatch: true)
            .first(where: { $0.tokens.count == tokens.count && core.resolveChain(entryId: $0.entryId) != nil }) { return touchOnDisk(existing.entryId) ?? existing }
        let parent = core.selectParent(tokens: tokens, fingerprint: fingerprint, namespace: namespace, snapshot: snapshot)
        let (arrays, slotShapes, drafterMeta) = Self.buildPayload(snapshot: snapshot, parent: parent)
        let entryId = "dc_\(UInt64(Date().timeIntervalSince1970 * 1000))_\(UUID().uuidString.prefix(8))"
        let tensorURL = try DeltaChainDiskIO.containedURL(entryId: entryId, ext: "safetensors", in: directory)
        let metaURL = try DeltaChainDiskIO.containedURL(entryId: entryId, ext: "meta.json", in: directory)
        let (tmpURL, writtenBytes) = try DeltaChainDiskIO.atomicWriteSafetensors(arrays: arrays, in: directory)
        var committed = false
        defer { try? FileManager.default.removeItem(at: tmpURL); if !committed { _ = Darwin.unlink(tensorURL.path) } }
        let protected = parent.flatMap { core.resolveChain(entryId: $0.entryId) }.map { Set($0.map(\.entryId)) } ?? []
        let plan = core.planEvictions(for: writtenBytes, protecting: protected)
        guard plan.fits else { return nil }
        for victim in plan.evicted { DeltaChainDiskIO.removeFiles(entryId: victim.entryId, in: directory) }
        guard Darwin.rename(tmpURL.path, tensorURL.path) == 0 else { throw .ioFailure("rename errno \(errno)") }
        let entry = PromptCacheDeltaEntry(
            formatVersion: PromptCacheDeltaEntry.currentFormatVersion, depth: parent.map { $0.depth + 1 } ?? 0, prefixLength: tokens.count,
            entryId: entryId, fingerprint: fingerprint, namespace: namespace, parentId: parent?.entryId, tokens: tokens,
            slotShapes: slotShapes, isDelta: parent != nil, byteSize: writtenBytes, timestamp: core.nextTimestamp(), drafter: drafterMeta)
        try DeltaChainDiskIO.atomicWriteJSON(entry, to: metaURL, in: directory)
        committed = true; core.insert(entry); return entry
    }
    private func touchOnDisk(_ entryId: String) -> PromptCacheDeltaEntry? {
        guard let touched = core.touch(entryId, timestamp: core.nextTimestamp()), let metaURL = try? DeltaChainDiskIO.containedURL(entryId: entryId, ext: "meta.json", in: directory) else { return nil }
        try? DeltaChainDiskIO.atomicWriteJSON(touched, to: metaURL, in: directory); return touched
    }
    private static func buildPayload(snapshot: PromptCacheDeltaSnapshot, parent: PromptCacheDeltaEntry?) -> ([String: MLXArray], [DeltaChainSlotShape], DeltaChainDrafterMeta?) {
        var arrays: [String: MLXArray] = [:]
        let slotShapes = packSlots(snapshot.slots, parentShapes: parent?.slotShapes, prefix: ("kv", "snap"), into: &arrays)
        guard let d = snapshot.drafter else { return (arrays, slotShapes, nil) }
        let dShapes = packSlots(d.slots, parentShapes: parent?.drafter?.slotShapes, prefix: ("d_kv", "d_snap"), into: &arrays)
        var extraKeys: [String] = [], extraShapes: [[Int]] = [], extraDTypes: [String] = []
        for (k, arr) in d.extras.sorted(by: { $0.key < $1.key }) { arrays[k] = arr; extraKeys.append(k); extraShapes.append(arr.shape); extraDTypes.append(DeltaChainDiskIO.dtypeTag(arr.dtype)) }
        return (arrays, slotShapes, DeltaChainDrafterMeta(slotShapes: dShapes, nextPosition: d.nextPosition, proposalAppended: d.proposalAppended, extraKeys: extraKeys, extraShapes: extraShapes, extraDTypes: extraDTypes))
    }
    private static func packSlots(_ slots: [DeltaChainSlotSnapshot], parentShapes: [DeltaChainSlotShape]?, prefix: (growing: String, snap: String), into arrays: inout [String: MLXArray]) -> [DeltaChainSlotShape] {
        slots.enumerated().map { idx, slot in
            let prev = (slot.isGrowing && parentShapes.map { idx < $0.count } == true) ? (parentShapes?[idx].offset ?? 0) : 0
            let deltaStart = (prev >= 0 && prev <= slot.offset) ? prev : 0
            var savedShapes: [[Int]] = [], savedDTypes: [String] = []
            if !slot.isGrowing || slot.offset > deltaStart {
                for (part, arr) in slot.arrays.enumerated() {
                    let tensor = (slot.isGrowing && deltaStart > 0) ? contiguous(arr[.ellipsis, deltaStart ..< slot.offset, 0...]) : arr
                    arrays["\(slot.isGrowing ? prefix.growing : prefix.snap).\(idx).\(part)"] = tensor
                    savedShapes.append(tensor.shape); savedDTypes.append(DeltaChainDiskIO.dtypeTag(tensor.dtype))
                }
            }
            return DeltaChainSlotShape(kind: slot.kind, isGrowing: slot.isGrowing, isSnapshotOnly: slot.isSnapshotOnly, offset: slot.offset, deltaStart: deltaStart, shapes: savedShapes, dtypes: savedDTypes, metaState: slot.metaState)
        }
    }
}

extension PromptCacheDeltaChainDiskStore {
    public func restore(for promptTokens: [Int], fingerprint: String, namespace: String = "", longerThan minPrefix: Int = 0, allowExactMatch: Bool = true) throws(PromptCacheDeltaChainError) -> RestoredPromptCacheDelta? {
        try ensureLoaded()
        for candidate in core.restoreCandidates(for: promptTokens, fingerprint: fingerprint, namespace: namespace, longerThan: minPrefix, allowExactMatch: allowExactMatch) {
            guard let chain = core.resolveChain(entryId: candidate.entryId) else {
                for v in core.removeCascade(entryId: candidate.entryId) { DeltaChainDiskIO.removeFiles(entryId: v.entryId, in: directory) }
                continue
            }
            do {
                let restored = try materializeChain(chain)
                _ = touchOnDisk(candidate.entryId); core.hits += 1; return restored
            } catch { logger.warn("Discarding broken delta-chain candidate \(candidate.entryId): \(error)"); purgeBrokenChain(chain) }
        }
        core.misses += 1; return nil
    }
    public func loadEntry(entryId: String, expectedFingerprint: String? = nil, namespace: String = "") throws(PromptCacheDeltaChainError) -> RestoredPromptCacheDelta {
        guard DeltaChainDiskIO.isValidEntryID(entryId) else { throw .pathTraversalRefused(entryId) }
        try ensureLoaded()
        guard let target = core.entries[entryId] else { throw .missingParent(entryId) }
        if let expectedFingerprint, target.fingerprint != expectedFingerprint { throw .fingerprintMismatch(expected: expectedFingerprint, actual: target.fingerprint) }
        if target.namespace != namespace { throw .fingerprintMismatch(expected: namespace, actual: target.namespace) }
        guard let chain = core.resolveChain(entryId: entryId) else { throw .missingParent(target.parentId ?? entryId) }
        return try materializeChain(chain)
    }
    public func remove(entryId: String) throws(PromptCacheDeltaChainError) -> Int {
        guard DeltaChainDiskIO.isValidEntryID(entryId) else { throw .pathTraversalRefused(entryId) }
        try ensureLoaded()
        let removed = core.removeCascade(entryId: entryId)
        for victim in removed { DeltaChainDiskIO.removeFiles(entryId: victim.entryId, in: directory) }
        return removed.count
    }
    public func prune(olderThan cutoff: Date? = nil) throws(PromptCacheDeltaChainError) -> (entriesRemoved: Int, bytesFreed: Int64) {
        try ensureLoaded()
        var removed = 0, freed: Int64 = 0
        for entry in core.evictExpired(olderThan: cutoff) { DeltaChainDiskIO.removeFiles(entryId: entry.entryId, in: directory); removed += 1; freed += entry.byteSize }
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        for url in items where url.lastPathComponent.hasPrefix(".tmp-") || (url.lastPathComponent.hasSuffix(".safetensors") && core.entries[String(url.lastPathComponent.dropLast(".safetensors".count))] == nil) {
            let sz = Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            if Darwin.unlink(url.path) == 0 { freed += sz }
        }
        return (removed, freed)
    }
    private func purgeBrokenChain(_ chain: [PromptCacheDeltaEntry]) {
        for step in chain where !stepFilesIntact(step) { cascadePurge(entryId: step.entryId); return }
        if let leaf = chain.last { cascadePurge(entryId: leaf.entryId) }
    }
    private func stepFilesIntact(_ step: PromptCacheDeltaEntry) -> Bool {
        let metaOK = (try? DeltaChainDiskIO.containedURL(entryId: step.entryId, ext: "meta.json", in: directory)).flatMap({ try? DeltaChainDiskIO.readMeta($0, under: directory) })?.matchesContent(step) == true
        let dataOK = (try? DeltaChainDiskIO.containedURL(entryId: step.entryId, ext: "safetensors", in: directory)).flatMap({ try? DeltaChainDiskIO.readAndVerifySafetensors($0, under: directory, entry: step, maxBytes: DeltaChainDiskIO.maxTensorBytes) }) != nil
        return metaOK && dataOK
    }
    private func cascadePurge(entryId: String) {
        let victims = core.removeCascade(entryId: entryId); core.orphanCleanups += victims.count
        for v in victims { DeltaChainDiskIO.removeFiles(entryId: v.entryId, in: directory) }
    }
    private func materializeChain(_ chain: [PromptCacheDeltaEntry]) throws(PromptCacheDeltaChainError) -> RestoredPromptCacheDelta {
        guard let leaf = chain.last else { throw .corruptEntry("empty delta chain") }
        var stepTensors: [[String: MLXArray]] = []
        for step in chain {
            guard try DeltaChainDiskIO.readMeta(try DeltaChainDiskIO.containedURL(entryId: step.entryId, ext: "meta.json", in: directory), under: directory).matchesContent(step) else {
                throw .corruptEntry("metadata mutated for \(step.entryId)")
            }
            stepTensors.append(try DeltaChainDiskIO.readAndVerifySafetensors(try DeltaChainDiskIO.containedURL(entryId: step.entryId, ext: "safetensors", in: directory), under: directory, entry: step, maxBytes: DeltaChainDiskIO.maxTensorBytes))
        }
        let slots = try Self.reassembleSlots(chain: chain, stepTensors: stepTensors, count: leaf.slotShapes.count, extract: { $0.slotShapes }, prefix: ("kv", "snap"))
        var drafterSnap: DeltaChainDrafterSnapshot?
        if let dm = leaf.drafter, let leafTensors = stepTensors.last {
            for step in chain where step.drafter == nil { throw .corruptEntry("ancestor \(step.entryId) missing drafter") }
            let dSlots = try Self.reassembleSlots(chain: chain, stepTensors: stepTensors, count: dm.slotShapes.count, extract: { $0.drafter?.slotShapes ?? [] }, prefix: ("d_kv", "d_snap"))
            var extras: [String: MaterializedArray] = [:]
            for k in dm.extraKeys { guard let arr = leafTensors[k] else { throw .corruptEntry("missing drafter \(k)") }; extras[k] = materialize(arr) }
            drafterSnap = DeltaChainDrafterSnapshot(slots: dSlots, nextPosition: dm.nextPosition, proposalAppended: dm.proposalAppended, extras: extras)
        }
        return RestoredPromptCacheDelta(entry: leaf, usableTokens: leaf.tokens.count, chainDepth: leaf.depth, chainEntryIds: chain.map(\.entryId), snapshot: PromptCacheDeltaSnapshot(slots: slots, drafter: drafterSnap))
    }
    private static func reassembleSlots(chain: [PromptCacheDeltaEntry], stepTensors: [[String: MLXArray]], count: Int, extract: (PromptCacheDeltaEntry) -> [DeltaChainSlotShape], prefix: (growing: String, snap: String)) throws(PromptCacheDeltaChainError) -> [DeltaChainSlotSnapshot] {
        guard let leaf = chain.last, let leafTensors = stepTensors.last else { throw .corruptEntry("empty delta chain") }
        let leafShapes = extract(leaf); var out: [DeltaChainSlotSnapshot] = []
        for idx in 0 ..< count {
            let ls = leafShapes[idx]
            let arrays: [MaterializedArray]
            if ls.isGrowing {
                arrays = try reassembleGrowingSlot(idx: idx, leafSlot: ls, chain: chain, stepTensors: stepTensors, extract: extract, prefix: prefix.growing)
            } else {
                var snap: [MLXArray] = []
                for p in 0 ..< ls.shapes.count { guard let a = leafTensors["\(prefix.snap).\(idx).\(p)"] else { throw .corruptEntry("missing \(prefix.snap).\(idx).\(p)") }; snap.append(a) }
                arrays = snap.isEmpty ? [] : materialize(snap)
            }
            out.append(DeltaChainSlotSnapshot(kind: ls.kind, isGrowing: ls.isGrowing, isSnapshotOnly: ls.isSnapshotOnly, offset: ls.offset, metaState: ls.metaState, arrays: arrays))
        }
        return out
    }
    private static func reassembleGrowingSlot(idx: Int, leafSlot: DeltaChainSlotShape, chain: [PromptCacheDeltaEntry], stepTensors: [[String: MLXArray]], extract: (PromptCacheDeltaEntry) -> [DeltaChainSlotShape], prefix: String) throws(PromptCacheDeltaChainError) -> [MaterializedArray] {
        guard leafSlot.offset > 0 else { return [] }
        var running = 0, perPart: [[MLXArray]] = []
        for (stepIdx, entry) in chain.enumerated() {
            let shapes = extract(entry)
            guard idx < shapes.count, shapes[idx].isGrowing, shapes[idx].deltaStart == running else { throw .corruptEntry("discontinuous chain slot \(idx)") }
            let s = shapes[idx]
            if s.offset > s.deltaStart {
                if perPart.isEmpty { perPart = Array(repeating: [], count: s.shapes.count) }
                guard s.shapes.count == perPart.count else { throw .corruptEntry("tensor count mismatch slot \(idx)") }
                for p in 0 ..< s.shapes.count { guard let a = stepTensors[stepIdx]["\(prefix).\(idx).\(p)"] else { throw .corruptEntry("missing \(prefix).\(idx).\(p)") }; perPart[p].append(a) }
            }
            running = s.offset
        }
        guard running == leafSlot.offset else { throw .corruptEntry("offset mismatch slot \(idx)") }
        let joined = perPart.map { $0.count == 1 ? $0[0] : concatenated($0, axis: 2) }
        return joined.isEmpty ? [] : materialize(joined)
    }
}
