import BasaltCore
import Darwin
import Foundation
import MLX

public struct K2V1DiskHostChunk: Sendable, Equatable {
    public let kCodes: [Int8]
    public let kScales: [UInt16]
    public let vCodes: [Int8]
    public let vScales: [UInt16]
    public let tokenCount: Int
}

public struct K2V1DiskStats: Sendable, Equatable {
    public let diskLength: Int
    public let diskBytes: Int64
    public let ramBytes: Int64
    public let lruUsedSlots: Int
    public let prefetchHits: Int
    public let prefetchMisses: Int
    public let isClosed: Bool
}

public enum K2V1DiskRecordCodec {
    public static func packTokenRecords(chunk: K2V1DiskHostChunk, layout: K2V1TokenRecordLayout) -> [UInt8] {
        let (t, kvH, d, g) = (chunk.tokenCount, layout.kvHeads, layout.headDim, layout.groupsPerHead)
        var bytes = [UInt8](repeating: 0, count: t * layout.tokenRecordBytes)
        for tok in 0 ..< t {
            let recBase = tok * layout.tokenRecordBytes
            for h in 0 ..< kvH {
                let srcI8 = (h * t + tok) * d
                let dstK = recBase + h * d
                let dstV = recBase + (kvH + h) * d
                for i in 0 ..< d {
                    bytes[dstK + i] = UInt8(bitPattern: chunk.kCodes[srcI8 + i])
                    bytes[dstV + i] = UInt8(bitPattern: chunk.vCodes[srcI8 + i])
                }
                let srcSc = (h * t + tok) * g
                let dstKSc = recBase + layout.i8BytesPerToken + h * g * 2
                let dstVSc = recBase + layout.i8BytesPerToken + (kvH + h) * g * 2
                for j in 0 ..< g {
                    let (ks, vs) = (chunk.kScales[srcSc + j], chunk.vScales[srcSc + j])
                    bytes[dstKSc + j * 2] = UInt8(truncatingIfNeeded: ks)
                    bytes[dstKSc + j * 2 + 1] = UInt8(truncatingIfNeeded: ks >> 8)
                    bytes[dstVSc + j * 2] = UInt8(truncatingIfNeeded: vs)
                    bytes[dstVSc + j * 2 + 1] = UInt8(truncatingIfNeeded: vs >> 8)
                }
            }
        }
        return bytes
    }

    public static func unpackTokenRecords(_ bytes: [UInt8], tokenCount: Int, layout: K2V1TokenRecordLayout) -> K2V1DiskHostChunk {
        let (kvH, d, g) = (layout.kvHeads, layout.headDim, layout.groupsPerHead)
        var kCodes = [Int8](repeating: 0, count: kvH * tokenCount * d)
        var vCodes = [Int8](repeating: 0, count: kvH * tokenCount * d)
        var kScales = [UInt16](repeating: 0, count: kvH * tokenCount * g)
        var vScales = [UInt16](repeating: 0, count: kvH * tokenCount * g)
        for tok in 0 ..< tokenCount {
            let recBase = tok * layout.tokenRecordBytes
            for h in 0 ..< kvH {
                let dstI8 = (h * tokenCount + tok) * d
                let srcK = recBase + h * d
                let srcV = recBase + (kvH + h) * d
                for i in 0 ..< d {
                    kCodes[dstI8 + i] = Int8(bitPattern: bytes[srcK + i])
                    vCodes[dstI8 + i] = Int8(bitPattern: bytes[srcV + i])
                }
                let dstSc = (h * tokenCount + tok) * g
                let srcKSc = recBase + layout.i8BytesPerToken + h * g * 2
                let srcVSc = recBase + layout.i8BytesPerToken + (kvH + h) * g * 2
                for j in 0 ..< g {
                    kScales[dstSc + j] = UInt16(bytes[srcKSc + j * 2]) | (UInt16(bytes[srcKSc + j * 2 + 1]) << 8)
                    vScales[dstSc + j] = UInt16(bytes[srcVSc + j * 2]) | (UInt16(bytes[srcVSc + j * 2 + 1]) << 8)
                }
            }
        }
        return K2V1DiskHostChunk(kCodes: kCodes, kScales: kScales, vCodes: vCodes, vScales: vScales, tokenCount: tokenCount)
    }
}

struct K2V1UnlinkedTempFile: ~Copyable {
    private(set) var descriptor: Int32
    let wasUnlinked: Bool

    init(directory: URL? = nil) throws(BasaltError) {
        let baseDir = directory ?? FileManager.default.temporaryDirectory
        try? FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
        var template = Array(baseDir.appendingPathComponent("basalt-k2v1-XXXXXX").path.utf8CString)
        let fd = template.withUnsafeMutableBufferPointer { Darwin.mkstemp($0.baseAddress) }
        guard fd >= 0 else {
            throw .inferenceHardwareFailure(reason: "mkstemp failed for k2v1_disk: errno \(errno)")
        }
        let unlinked = template.withUnsafeBufferPointer { buf -> Bool in
            guard let ptr = buf.baseAddress else { return false }
            return Darwin.unlink(ptr) == 0
        }
        self.descriptor = fd
        self.wasUnlinked = unlinked
    }

    func pwriteAll(_ bytes: [UInt8], offset: Int64) throws(BasaltError) {
        guard descriptor >= 0 else { throw .inferenceHardwareFailure(reason: "k2v1_disk file already closed") }
        var written = 0
        while written < bytes.count {
            let chunk = bytes.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pwrite(descriptor, base.advanced(by: written), bytes.count - written, off_t(offset) + off_t(written))
            }
            if chunk < 0, errno == EINTR { continue }
            guard chunk > 0 else {
                throw .inferenceHardwareFailure(reason: "k2v1_disk pwrite failed at \(offset + Int64(written)): errno \(errno)")
            }
            written += chunk
        }
    }

    func preadAll(count: Int, offset: Int64) throws(BasaltError) -> [UInt8] {
        try Self.preadAll(descriptor: descriptor, count: count, offset: offset)
    }

    static func preadAll(descriptor: Int32, count: Int, offset: Int64) throws(BasaltError) -> [UInt8] {
        guard descriptor >= 0 else { throw .inferenceHardwareFailure(reason: "k2v1_disk file already closed") }
        guard count > 0 else { return [] }
        var buffer = [UInt8](repeating: 0, count: count)
        var got = 0
        while got < count {
            let read = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(descriptor, base.advanced(by: got), count - got, off_t(offset) + off_t(got))
            }
            if read < 0, errno == EINTR { continue }
            guard read > 0 else {
                throw .inferenceHardwareFailure(reason: "k2v1_disk short pread at \(offset + Int64(got)): errno \(errno)")
            }
            got += read
        }
        return buffer
    }

    static func preadPositions(descriptor: Int32, positions: [Int32], layout: K2V1TokenRecordLayout) throws(BasaltError) -> K2V1DiskHostChunk {
        let count = positions.count
        guard count > 0 else { return K2V1DiskHostChunk(kCodes: [], kScales: [], vCodes: [], vScales: [], tokenCount: 0) }
        var rawRecords = [UInt8](repeating: 0, count: count * layout.tokenRecordBytes)
        let order = positions.indices.sorted { positions[$0] < positions[$1] }
        var i = 0
        while i < count {
            let runStart = Int(positions[order[i]])
            var j = i + 1
            while j < count, Int(positions[order[j]]) == Int(positions[order[j - 1]]) + 1, (j - i) < 64 { j += 1 }
            let runLen = j - i
            let block = try preadAll(descriptor: descriptor, count: runLen * layout.tokenRecordBytes, offset: Int64(runStart) * Int64(layout.tokenRecordBytes))
            for k in 0 ..< runLen {
                let dstStart = order[i + k] * layout.tokenRecordBytes
                rawRecords.replaceSubrange(dstStart ..< (dstStart + layout.tokenRecordBytes), with: block[(k * layout.tokenRecordBytes) ..< ((k + 1) * layout.tokenRecordBytes)])
            }
            i = j
        }
        return K2V1DiskRecordCodec.unpackTokenRecords(rawRecords, tokenCount: count, layout: layout)
    }

    mutating func close() {
        if descriptor >= 0 { Darwin.close(descriptor); descriptor = -1 }
    }

    deinit {
        if descriptor >= 0 { Darwin.close(descriptor) }
    }
}

public struct K2V1LRUCacheCore: Sendable {
    public let layout: K2V1TokenRecordLayout
    public let lruSlots: Int
    public let sinkTokens: Int
    public let recentProtect: Int

    public private(set) var kCodes: [Int8]
    public private(set) var kScales: [UInt16]
    public private(set) var vCodes: [Int8]
    public private(set) var vScales: [UInt16]
    public private(set) var lruPositions: [Int32]
    public private(set) var lruTicks: [Int64]
    public private(set) var posToLRU: [Int32]
    public private(set) var usedCount = 0
    public private(set) var tick: Int64 = 1
    public private(set) var prefetchHits = 0
    public private(set) var prefetchMisses = 0
    public var isDirty = true

    public init(layout: K2V1TokenRecordLayout, config: K2V1Config) {
        self.layout = layout
        self.sinkTokens = max(0, config.sinkTokens)
        self.recentProtect = max(0, config.recentProtectTokens)
        self.lruSlots = max(config.lruSlots, self.sinkTokens + self.recentProtect + 16)
        self.kCodes = [Int8](repeating: 0, count: layout.kvHeads * self.lruSlots * layout.headDim)
        self.vCodes = [Int8](repeating: 0, count: layout.kvHeads * self.lruSlots * layout.headDim)
        self.kScales = [UInt16](repeating: 0, count: layout.kvHeads * self.lruSlots * layout.groupsPerHead)
        self.vScales = [UInt16](repeating: 0, count: layout.kvHeads * self.lruSlots * layout.groupsPerHead)
        self.lruPositions = [Int32](repeating: -1, count: self.lruSlots)
        self.lruTicks = [Int64](repeating: 0, count: self.lruSlots)
        self.posToLRU = [Int32](repeating: -1, count: 256)
    }

    public var ramBytes: Int64 {
        Int64(kCodes.count + vCodes.count + (kScales.count + vScales.count) * 2 + (lruPositions.count + posToLRU.count) * 4)
    }

    mutating func ensurePosMap(length: Int) {
        guard length > posToLRU.count else { return }
        let nextCap = ((max(length, posToLRU.count * 2) + 255) / 256) * 256
        posToLRU.append(contentsOf: repeatElement(Int32(-1), count: nextCap - posToLRU.count))
        isDirty = true
    }

    mutating func insertChunk(startPos: Int, chunk: K2V1DiskHostChunk) {
        let total = startPos + chunk.tokenCount
        ensurePosMap(length: total)
        tick += 1
        let sinkEnd = min(sinkTokens, total)
        if startPos < sinkEnd {
            for pos in startPos ..< sinkEnd {
                writeToken(chunk: chunk, srcTokenIndex: pos - startPos, toSlot: pos, position: Int32(pos))
            }
        }
        var remStart = max(startPos, sinkTokens)
        let maxKeep = lruSlots - sinkTokens
        if total - remStart > maxKeep { remStart = total - maxKeep }
        guard total > remStart else { isDirty = true; return }
        var misses: [Int] = []
        for pos in remStart ..< total {
            let existing = Int(posToLRU[pos])
            if existing >= 0 {
                writeToken(chunk: chunk, srcTokenIndex: pos - startPos, toSlot: existing, position: Int32(pos))
            } else {
                misses.append(pos)
            }
        }
        if !misses.isEmpty {
            let slots = allocateSlots(count: misses.count, currentLength: total)
            for (idx, pos) in misses.enumerated() {
                writeToken(chunk: chunk, srcTokenIndex: pos - startPos, toSlot: slots[idx], position: Int32(pos))
            }
        }
        isDirty = true
    }

    mutating func planPrefetch(candidatePositions: [Int32], currentLength: Int) -> (misses: [Int32], targetSlots: [Int]) {
        guard !candidatePositions.isEmpty, currentLength > lruSlots else { return ([], []) }
        tick += 1
        var seenMisses: Set<Int32> = []
        var misses: [Int32] = []
        for rawPos in candidatePositions {
            let p = Int(rawPos)
            guard p >= 0, p < currentLength else { continue }
            let slot = p < posToLRU.count ? Int(posToLRU[p]) : -1
            if slot >= 0 {
                lruTicks[slot] = tick
                prefetchHits += 1
            } else if seenMisses.insert(rawPos).inserted {
                misses.append(rawPos)
            }
        }
        guard !misses.isEmpty else { return ([], []) }
        let maxFetch = max(1, lruSlots - sinkTokens - recentProtect)
        if misses.count > maxFetch { misses = Array(misses.prefix(maxFetch)) }
        prefetchMisses += misses.count
        return (misses, allocateSlots(count: misses.count, currentLength: currentLength))
    }

    mutating func commitFetched(positions: [Int32], slots: [Int], chunk: K2V1DiskHostChunk) {
        let count = min(positions.count, min(slots.count, chunk.tokenCount))
        for i in 0 ..< count {
            writeToken(chunk: chunk, srcTokenIndex: i, toSlot: slots[i], position: positions[i])
        }
        isDirty = true
    }

    mutating func rollback(newLength: Int) {
        let limit = Int32(max(0, newLength))
        for slot in 0 ..< lruSlots where lruPositions[slot] >= limit {
            let old = Int(lruPositions[slot])
            if old >= 0, old < posToLRU.count { posToLRU[old] = -1 }
            lruPositions[slot] = -1
            lruTicks[slot] = 0
        }
        usedCount = (lruPositions.lastIndex { $0 >= 0 }.map { $0 + 1 }) ?? 0
        isDirty = true
    }

    private mutating func allocateSlots(count: Int, currentLength: Int) -> [Int] {
        guard count > 0 else { return [] }
        var chosen: [Int] = []
        for slot in sinkTokens ..< lruSlots where lruPositions[slot] < 0 {
            chosen.append(slot)
            if chosen.count == count { return chosen }
        }
        let chosenSet = Set(chosen)
        let recentLo = max(sinkTokens, currentLength - recentProtect)
        var candidates = (sinkTokens ..< lruSlots).filter { slot in
            !chosenSet.contains(slot) && (Int(lruPositions[slot]) < 0 || Int(lruPositions[slot]) < recentLo)
        }
        if candidates.count < count - chosen.count {
            candidates = (sinkTokens ..< lruSlots).filter { !chosenSet.contains($0) }
        }
        candidates.sort { lruTicks[$0] < lruTicks[$1] }
        for slot in candidates.prefix(count - chosen.count) {
            let old = Int(lruPositions[slot])
            if old >= 0, old < posToLRU.count { posToLRU[old] = -1 }
            lruPositions[slot] = -1
            chosen.append(slot)
        }
        return chosen
    }

    private mutating func writeToken(chunk: K2V1DiskHostChunk, srcTokenIndex: Int, toSlot slot: Int, position: Int32) {
        let (t, d, g) = (chunk.tokenCount, layout.headDim, layout.groupsPerHead)
        for h in 0 ..< layout.kvHeads {
            let srcI8 = (h * t + srcTokenIndex) * d
            let dstI8 = (h * lruSlots + slot) * d
            kCodes.replaceSubrange(dstI8 ..< (dstI8 + d), with: chunk.kCodes[srcI8 ..< (srcI8 + d)])
            vCodes.replaceSubrange(dstI8 ..< (dstI8 + d), with: chunk.vCodes[srcI8 ..< (srcI8 + d)])
            let srcSc = (h * t + srcTokenIndex) * g
            let dstSc = (h * lruSlots + slot) * g
            kScales.replaceSubrange(dstSc ..< (dstSc + g), with: chunk.kScales[srcSc ..< (srcSc + g)])
            vScales.replaceSubrange(dstSc ..< (dstSc + g), with: chunk.vScales[srcSc ..< (srcSc + g)])
        }
        lruPositions[slot] = position
        lruTicks[slot] = tick
        ensurePosMap(length: Int(position) + 1)
        posToLRU[Int(position)] = Int32(slot)
        usedCount = max(usedCount, slot + 1)
    }
}

final class K2V1DiskSlot {
    let layout: K2V1TokenRecordLayout
    let config: K2V1Config
    let tempDirectory: URL?
    private var file: K2V1UnlinkedTempFile
    private(set) var core: K2V1LRUCacheCore
    private(set) var diskLength = 0
    private var cachedLRU: K2V1LRUBuffers?

    init(layout: K2V1TokenRecordLayout, config: K2V1Config, tempDirectory: URL? = nil) throws(BasaltError) {
        self.layout = layout
        self.config = config
        self.tempDirectory = tempDirectory
        self.file = try K2V1UnlinkedTempFile(directory: tempDirectory)
        self.core = K2V1LRUCacheCore(layout: layout, config: config)
    }

    var fileDescriptor: Int32 { file.descriptor }
    var wasUnlinked: Bool { file.wasUnlinked }
    var diskBytes: Int64 { Int64(diskLength) * Int64(layout.tokenRecordBytes) }
    var ramBytes: Int64 { core.ramBytes }
    var isClosed: Bool { file.descriptor < 0 }

    static func hostChunk(q8Keys: K2V1Q8Tensor, q8Values: K2V1Q8Tensor) -> K2V1DiskHostChunk {
        let kc = q8Keys.codes.asType(.int8)
        let vc = q8Values.codes.asType(.int8)
        let ks = q8Keys.scales.asType(.float16).view(dtype: .uint16)
        let vs = q8Values.scales.asType(.float16).view(dtype: .uint16)
        eval(kc, vc, ks, vs)
        return K2V1DiskHostChunk(kCodes: kc.asArray(Int8.self), kScales: ks.asArray(UInt16.self), vCodes: vc.asArray(Int8.self), vScales: vs.asArray(UInt16.self), tokenCount: kc.dim(2))
    }

    func appendChunk(startPos: Int, chunk: K2V1DiskHostChunk, commit: Bool = true) throws(BasaltError) {
        guard chunk.tokenCount > 0 else { return }
        try file.pwriteAll(K2V1DiskRecordCodec.packTokenRecords(chunk: chunk, layout: layout), offset: Int64(startPos) * Int64(layout.tokenRecordBytes))
        if commit { diskLength = max(diskLength, startPos + chunk.tokenCount) }
        core.insertChunk(startPos: startPos, chunk: chunk)
    }

    func appendChunk(startPos: Int, q8Keys: K2V1Q8Tensor, q8Values: K2V1Q8Tensor, commit: Bool = true) throws(BasaltError) {
        try appendChunk(startPos: startPos, chunk: Self.hostChunk(q8Keys: q8Keys, q8Values: q8Values), commit: commit)
    }

    func readSlab(start: Int, length: Int) throws(BasaltError) -> (keys: K2V1Q8Tensor, values: K2V1Q8Tensor) {
        guard length > 0 else {
            let empty = K2V1Q8Tensor(codes: MLXArray.zeros([1, layout.kvHeads, 0, layout.headDim], dtype: .int8), scales: MLXArray.zeros([1, layout.kvHeads, 0, layout.groupsPerHead], dtype: .float16))
            return (empty, empty)
        }
        let raw = try file.preadAll(count: length * layout.tokenRecordBytes, offset: Int64(start) * Int64(layout.tokenRecordBytes))
        let chunk = K2V1DiskRecordCodec.unpackTokenRecords(raw, tokenCount: length, layout: layout)
        let cShape = [1, layout.kvHeads, length, layout.headDim]
        let sShape = [1, layout.kvHeads, length, layout.groupsPerHead]
        return (
            K2V1Q8Tensor(codes: MLXArray(chunk.kCodes, cShape), scales: MLXArray(chunk.kScales, sShape).view(dtype: .float16)),
            K2V1Q8Tensor(codes: MLXArray(chunk.vCodes, cShape), scales: MLXArray(chunk.vScales, sShape).view(dtype: .float16))
        )
    }

    func loadMissingSync(positions: [Int32], currentLength: Int) throws(BasaltError) {
        let plan = core.planPrefetch(candidatePositions: positions, currentLength: currentLength)
        guard !plan.misses.isEmpty else { return }
        core.commitFetched(positions: plan.misses, slots: plan.targetSlots, chunk: try K2V1UnlinkedTempFile.preadPositions(descriptor: file.descriptor, positions: plan.misses, layout: layout))
    }

    func planPrefetch(candidatePositions: [Int32], currentLength: Int) -> (misses: [Int32], targetSlots: [Int]) {
        core.planPrefetch(candidatePositions: candidatePositions, currentLength: currentLength)
    }

    func commitFetched(positions: [Int32], slots: [Int], chunk: K2V1DiskHostChunk) {
        core.commitFetched(positions: positions, slots: slots, chunk: chunk)
    }

    func rollback(newLength: Int) { diskLength = min(diskLength, max(0, newLength)); core.rollback(newLength: newLength) }

    func clone() throws(BasaltError) -> K2V1DiskSlot {
        let copySlot = try K2V1DiskSlot(layout: layout, config: config, tempDirectory: tempDirectory)
        let total = diskBytes
        var off: Int64 = 0
        while off < total {
            let n = Int(min(16 * 1024 * 1024, total - off))
            try copySlot.file.pwriteAll(try file.preadAll(count: n, offset: off), offset: off)
            off += Int64(n)
        }
        copySlot.diskLength = diskLength
        copySlot.core = core
        copySlot.core.isDirty = true
        return copySlot
    }

    func mlxLRUBuffers() -> K2V1LRUBuffers {
        if !core.isDirty, let cachedLRU { return cachedLRU }
        let shapeCodes = [1, layout.kvHeads, core.lruSlots, layout.headDim]
        let shapeScales = [1, layout.kvHeads, core.lruSlots, layout.groupsPerHead]
        let lru = K2V1LRUBuffers(
            kCodes: MLXArray(core.kCodes, shapeCodes),
            kScales: MLXArray(core.kScales, shapeScales).view(dtype: .float16),
            vCodes: MLXArray(core.vCodes, shapeCodes),
            vScales: MLXArray(core.vScales, shapeScales).view(dtype: .float16),
            positions: MLXArray(core.lruPositions, [core.lruSlots]),
            posToLRU: MLXArray(core.posToLRU, [core.posToLRU.count]),
            usedCount: core.usedCount,
            capacity: core.lruSlots
        )
        core.isDirty = false
        cachedLRU = lru
        return lru
    }

    func writeRawChunk(_ bytes: [UInt8], offset: Int64) throws(BasaltError) { try file.pwriteAll(bytes, offset: offset) }

    func restoreClonedState(core clonedCore: K2V1LRUCacheCore, diskLength length: Int) {
        diskLength = length; core = clonedCore; core.isDirty = true; cachedLRU = nil
    }

    func close() { file.close(); cachedLRU = nil }
}

public actor K2V1DiskStore {
    private struct PendingPrefetch {
        let id: UInt64
        let epoch: UInt64
        let positions: [Int32]
        let slots: [Int]
        let task: Task<K2V1DiskHostChunk, any Error>
    }

    private var slot: K2V1DiskSlot
    private var epoch: UInt64 = 0
    private var nextPrefetchID: UInt64 = 0
    private var pending: PendingPrefetch?

    public init(layout: K2V1TokenRecordLayout, config: K2V1Config = .defaultDisk, tempDirectory: URL? = nil) throws(BasaltError) {
        self.slot = try K2V1DiskSlot(layout: layout, config: config, tempDirectory: tempDirectory)
    }

    public var wasUnlinked: Bool { slot.wasUnlinked }

    public func stats() -> K2V1DiskStats {
        K2V1DiskStats(
            diskLength: slot.diskLength, diskBytes: slot.diskBytes, ramBytes: slot.ramBytes,
            lruUsedSlots: slot.core.usedCount, prefetchHits: slot.core.prefetchHits,
            prefetchMisses: slot.core.prefetchMisses, isClosed: slot.isClosed
        )
    }

    public func appendChunk(startPos: Int, chunk: K2V1DiskHostChunk, commit: Bool = true) async throws(BasaltError) {
        try await finishPrefetch()
        guard !slot.isClosed else { throw .inferenceHardwareFailure(reason: "k2v1_disk file already closed") }
        epoch &+= 1
        try slot.appendChunk(startPos: startPos, chunk: chunk, commit: commit)
    }

    public func readSlab(start: Int, length: Int) async throws(BasaltError) -> K2V1DiskHostChunk {
        try await finishPrefetch()
        guard !slot.isClosed else { throw .inferenceHardwareFailure(reason: "k2v1_disk file already closed") }
        let raw = try K2V1UnlinkedTempFile.preadAll(
            descriptor: slot.fileDescriptor, count: max(0, length) * slot.layout.tokenRecordBytes,
            offset: Int64(start) * Int64(slot.layout.tokenRecordBytes)
        )
        return K2V1DiskRecordCodec.unpackTokenRecords(raw, tokenCount: max(0, length), layout: slot.layout)
    }

    public func startPrefetch(candidatePositions: [Int32], currentLength: Int) async throws(BasaltError) {
        try await finishPrefetch()
        guard !slot.isClosed else { return }
        let plan = slot.planPrefetch(candidatePositions: candidatePositions, currentLength: currentLength)
        guard !plan.misses.isEmpty else { return }
        nextPrefetchID &+= 1
        let (fd, layout, currentEpoch, id) = (slot.fileDescriptor, slot.layout, epoch, nextPrefetchID)
        let task = Task { @concurrent in
            try K2V1UnlinkedTempFile.preadPositions(descriptor: fd, positions: plan.misses, layout: layout)
        }
        pending = PendingPrefetch(id: id, epoch: currentEpoch, positions: plan.misses, slots: plan.targetSlots, task: task)
    }

    public func finishPrefetch() async throws(BasaltError) {
        while let current = pending {
            do {
                let chunk = try await current.task.value
                if pending?.id == current.id {
                    pending = nil
                    if current.epoch == epoch, !slot.isClosed {
                        slot.commitFetched(positions: current.positions, slots: current.slots, chunk: chunk)
                    }
                }
            } catch let error as BasaltError {
                if pending?.id == current.id { pending = nil }
                if current.epoch == epoch, !slot.isClosed { throw error }
            } catch {
                if pending?.id == current.id { pending = nil }
                if current.epoch == epoch, !slot.isClosed, !(error is CancellationError) {
                    throw .inferenceHardwareFailure(reason: "k2v1_disk prefetch failed: \(error)")
                }
            }
        }
    }

    public func rollback(newLength: Int) async {
        epoch &+= 1
        let active = pending?.task
        pending = nil
        active?.cancel()
        await withTaskCancellationShield { _ = try? await active?.value }
        slot.rollback(newLength: newLength)
    }

    public func residentPositions() -> [Int32] {
        slot.core.lruPositions.filter { $0 >= 0 }
    }

    public func clone() async throws(BasaltError) -> K2V1DiskStore {
        try await finishPrefetch()
        guard !slot.isClosed else { throw .inferenceHardwareFailure(reason: "k2v1_disk file already closed") }
        let startEpoch = epoch
        let snapshotCore = slot.core
        let snapshotLength = slot.diskLength
        let copyStore = try K2V1DiskStore(layout: slot.layout, config: slot.config, tempDirectory: slot.tempDirectory)
        let total = slot.diskBytes
        var off: Int64 = 0
        while off < total {
            guard epoch == startEpoch, !slot.isClosed else {
                await withTaskCancellationShield { await copyStore.close() }
                throw .inferenceHardwareFailure(reason: "k2v1_disk mutated during clone")
            }
            let n = Int(min(16 * 1024 * 1024, total - off))
            do {
                let chunk = try K2V1UnlinkedTempFile.preadAll(descriptor: slot.fileDescriptor, count: n, offset: off)
                try await copyStore.writeRawChunk(chunk, offset: off)
            } catch {
                await withTaskCancellationShield { await copyStore.close() }
                throw error
            }
            off += Int64(n)
        }
        guard epoch == startEpoch, !slot.isClosed else {
            await withTaskCancellationShield { await copyStore.close() }
            throw .inferenceHardwareFailure(reason: "k2v1_disk mutated during clone")
        }
        await copyStore.restoreClonedState(core: snapshotCore, diskLength: snapshotLength)
        return copyStore
    }

    private func writeRawChunk(_ bytes: [UInt8], offset: Int64) throws(BasaltError) { try slot.writeRawChunk(bytes, offset: offset) }

    private func restoreClonedState(core: K2V1LRUCacheCore, diskLength: Int) {
        slot.restoreClonedState(core: core, diskLength: diskLength)
    }

    public func close() async {
        epoch &+= 1
        let active = pending?.task
        pending = nil
        active?.cancel()
        await withTaskCancellationShield { _ = try? await active?.value }
        slot.close()
    }
}
