import BasaltCore
import Darwin
import Foundation
import MLX

private struct LAMQOwnedDescriptor: ~Copyable {
    private var rawDescriptor: Int32
    let fileSize: Int64

    init(opening url: URL, under directory: URL, noCache: Bool) throws(BasaltError) {
        guard HubPathContainment.isContainedOrHubBlob(url, under: directory),
              let resolved = HubPathContainment.canonicalPath(url.path) else {
            throw .weightsCorrupted(path: url.path, reason: "split cold file escapes model directory")
        }
        let fd = Darwin.open(resolved, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw .weightsCorrupted(path: url.path, reason: String(cString: strerror(errno)))
        }
        var st = Darwin.stat()
        guard Darwin.fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else {
            _ = Darwin.close(fd)
            throw .weightsCorrupted(path: url.path, reason: "split cold file is not a regular file")
        }
        if noCache {
            _ = Darwin.fcntl(fd, F_NOCACHE, 1)
            _ = Darwin.fcntl(fd, F_RDAHEAD, 0)
        }
        rawDescriptor = fd
        fileSize = Int64(st.st_size)
    }

    var descriptor: Int32 { rawDescriptor }

    consuming func close() {
        let fd = rawDescriptor
        rawDescriptor = -1
        if fd >= 0 { _ = Darwin.close(fd) }
    }

    deinit {
        if rawDescriptor >= 0 { _ = Darwin.close(rawDescriptor) }
    }
}

private struct LAMQPageAlignedBuffer: ~Copyable {
    private let pointer: UnsafeMutableRawPointer
    let capacity: Int
    let page: Int

    init(capacity: Int, page: Int) throws(BasaltError) {
        let alignedPage = max(512, page)
        let alignedCapacity = max(alignedPage, ((capacity + alignedPage - 1) / alignedPage) * alignedPage)
        let allocated = UnsafeMutableRawPointer.allocate(byteCount: alignedCapacity, alignment: alignedPage)
        self.pointer = allocated
        self.capacity = alignedCapacity
        self.page = alignedPage
    }

    deinit {
        pointer.deallocate()
    }

    func withPreadBytes<T>(
        fd: Int32,
        offset: Int,
        length: Int,
        path: String,
        _ body: (RawSpan) throws(BasaltError) -> T
    ) throws(BasaltError) -> T {
        guard offset >= 0, length > 0, length <= capacity else {
            throw .weightsCorrupted(path: path, reason: "invalid pread range offset=\(offset) length=\(length)")
        }
        let alignedWant = min(capacity, ((length + page - 1) / page) * page)
        var done = 0
        while done < length {
            let off = off_t(offset + done)
            let count = Darwin.pread(fd, pointer + done, alignedWant - done, off)
            if count < 0 && errno == EINTR { continue }
            guard count > 0 else {
                throw .weightsCorrupted(path: path, reason: "short pread \(done) of \(length) at offset \(offset)")
            }
            done += count
        }
        let span = RawSpan(_unsafeStart: UnsafeRawPointer(pointer), byteCount: length)
        return try body(span)
    }
}

public struct LAMQColdSidePayload: Sendable, Equatable {
    public let fid: Int
    public let codes: [UInt32]
    public let scalesBytes: [UInt8]
    public let outer: Float?

    public init(fid: Int, codes: [UInt32], scalesBytes: [UInt8], outer: Float? = nil) {
        self.fid = fid
        self.codes = codes
        self.scalesBytes = scalesBytes
        self.outer = outer
    }

    public func toMLXArrays() -> (codes: MLXArray, scales: MLXArray, outer: MLXArray?) {
        let codesArray = MLXArray(codes, [codes.count])
        if fid == LAMQSplitFormatID.nvfp4.rawValue {
            let scalesArray = MLXArray(scalesBytes, [scalesBytes.count])
            let outerArray = outer.map { MLXArray([$0], [1]) }
            return (codesArray, scalesArray, outerArray)
        }
        let count = scalesBytes.count / 2
        let raw = scalesBytes.span
        let rawSpan = RawSpan(elements: raw)
        var f16 = [Float16](repeating: 0, count: count)
        for i in 0 ..< count {
            let bits = UInt16(littleEndian: rawSpan.unsafeLoadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
            f16[i] = Float16(bitPattern: bits)
        }
        return (codesArray, MLXArray(f16, [count]), nil)
    }
}

public struct LAMQColdExpertPayload: Sendable, Equatable {
    public let gu: LAMQColdSidePayload
    public let dn: LAMQColdSidePayload
    public let bytes: Int

    public init(gu: LAMQColdSidePayload, dn: LAMQColdSidePayload, bytes: Int) {
        self.gu = gu
        self.dn = dn
        self.bytes = bytes
    }
}

public enum LAMQExpertFetchResult: Sendable, Equatable {
    case resident(guLoc: Int, dnLoc: Int, guFid: Int, dnFid: Int)
    case cold(payload: LAMQColdExpertPayload, cacheHit: Bool)
}

public actor LAMQFlashSplitStore {
    public let directory: URL
    public let manifest: LAMQFlashSplitManifest
    private var lruTable: LAMQColdExpertLRUTable
    private var payloadCache: [LAMQColdExpertKey: LAMQColdExpertPayload] = [:]
    private var descriptors: UniqueArray<LAMQOwnedDescriptor>
    private let readBuffer: LAMQPageAlignedBuffer
    private var isClosed = false

    public init(
        directory: URL,
        cacheBytesOverride: Int? = nil,
        bypassOSPageCache: Bool = true
    ) throws(BasaltError) {
        let splitURL = directory.appending(component: LAMQFlashSplitManifest.manifestFileName)
        let splitData = try HubPathContainment.readContainedFile(splitURL, under: directory)
        let parsed = try LAMQFlashSplitManifest.parse(data: splitData, path: splitURL.path)
        var opened = UniqueArray<LAMQOwnedDescriptor>()
        opened.reserveCapacity(parsed.layers.count)
        var maxExpertBytes = parsed.page
        for (layerIdx, layer) in parsed.layers.enumerated() {
            let coldURL = directory.appending(component: layer.coldFile)
            let fd = try LAMQOwnedDescriptor(opening: coldURL, under: directory, noCache: bypassOSPageCache)
            let fileSize = fd.fileSize
            for (eid, expert) in layer.experts.enumerated() where !expert.kept {
                let off = expert.off ?? 0
                let len = expert.len ?? 0
                let (end, ov) = Int64(off).addingReportingOverflow(Int64(len))
                guard !ov, end <= fileSize else {
                    fd.close()
                    while !opened.isEmpty { opened.removeLast().close() }
                    throw .weightsCorrupted(
                        path: coldURL.path,
                        reason: "cold expert (\(layerIdx), \(eid)) range [\(off), +\(len)) exceeds file size \(fileSize)"
                    )
                }
                maxExpertBytes = max(maxExpertBytes, len)
            }
            opened.append(fd)
        }
        self.directory = directory
        self.manifest = parsed
        self.lruTable = LAMQColdExpertLRUTable(capacityBytes: cacheBytesOverride ?? parsed.cacheBytes)
        self.descriptors = opened
        self.readBuffer = try LAMQPageAlignedBuffer(capacity: maxExpertBytes, page: parsed.page)
    }

    public func close() {
        guard !isClosed else { return }
        isClosed = true
        payloadCache.removeAll()
        lruTable.clearCache()
        while !descriptors.isEmpty {
            descriptors.removeLast().close()
        }
    }

    public func fetchExpert(
        layer: Int,
        expertID: Int,
        admitToCache: Bool = true,
        pinnedInLayer: Set<Int> = []
    ) throws(BasaltError) -> LAMQExpertFetchResult {
        guard !isClosed else {
            throw .inferenceError("lamq flash-split store is closed")
        }
        let route = try lruTable.route(layer: layer, expertID: expertID, manifest: manifest)
        switch route {
        case .resident(let guLoc, let dnLoc, let guFid, let dnFid):
            return .resident(guLoc: guLoc, dnLoc: dnLoc, guFid: guFid, dnFid: dnFid)
        case .coldCached:
            let key = LAMQColdExpertKey(layer: layer, expertID: expertID)
            guard let payload = payloadCache[key] else {
                throw .inferenceError("lamq flash-split LRU cache entry missing for (\(layer), \(expertID))")
            }
            return .cold(payload: payload, cacheHit: true)
        case .coldDiskMiss(let offset, let length):
            let payload = try readColdPayload(layer: layer, expertID: expertID, offset: offset, length: length)
            if admitToCache || lruTable.usedBytes + payload.bytes <= lruTable.capacityBytes {
                let key = LAMQColdExpertKey(layer: layer, expertID: expertID)
                let outcome = lruTable.admit(key, bytes: payload.bytes, pinnedInLayer: pinnedInLayer)
                for evictedKey in outcome.evicted {
                    payloadCache.removeValue(forKey: evictedKey)
                }
                if outcome.admitted {
                    payloadCache[key] = payload
                }
            }
            return .cold(payload: payload, cacheHit: false)
        }
    }

    public func fetchExperts(
        layer: Int,
        expertIDs: [Int],
        admitToCache: Bool = true,
        pinnedInLayer: Set<Int> = []
    ) throws(BasaltError) -> [LAMQExpertFetchResult] {
        var results: [LAMQExpertFetchResult] = []
        results.reserveCapacity(expertIDs.count)
        let activePinned = pinnedInLayer.isEmpty ? Set(expertIDs) : pinnedInLayer
        for eid in expertIDs {
            results.append(try fetchExpert(layer: layer, expertID: eid, admitToCache: admitToCache, pinnedInLayer: activePinned))
        }
        return results
    }

    public func statsSnapshot() -> LAMQFlashSplitStats { lruTable.stats }

    public func cacheUsageSnapshot() -> (usedBytes: Int, peakBytes: Int, capacityBytes: Int, entryCount: Int) {
        (lruTable.usedBytes, lruTable.peakBytes, lruTable.capacityBytes, payloadCache.count)
    }

    public func clearCache() {
        payloadCache.removeAll()
        lruTable.clearCache()
    }

    public func resetStats() {
        lruTable.resetStats()
    }

    private func readColdPayload(
        layer: Int,
        expertID: Int,
        offset: Int,
        length: Int
    ) throws(BasaltError) -> LAMQColdExpertPayload {
        let info = manifest.layers[layer].experts[expertID]
        let path = directory.appending(component: manifest.layers[layer].coldFile).path
        let started = ContinuousClock.now
        let payload = try readBuffer.withPreadBytes(fd: descriptors[layer].descriptor, offset: offset, length: length, path: path) { raw throws(BasaltError) in
            let guBytes = (info.gu.codes ?? 0) + (info.gu.scales ?? 0)
            let gu = try decodeSide(info.gu, raw: raw, baseOffset: 0, path: path)
            let dn = try decodeSide(info.dn, raw: raw, baseOffset: guBytes, path: path)
            return LAMQColdExpertPayload(gu: gu, dn: dn, bytes: length)
        }
        let elapsed = started.duration(to: .now)
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        lruTable.recordDiskRead(bytes: length, seconds: seconds)
        return payload
    }

    private func decodeSide(
        _ side: LAMQFlashSplitSide,
        raw: RawSpan,
        baseOffset: Int,
        path: String
    ) throws(BasaltError) -> LAMQColdSidePayload {
        let codeBytes = side.codes ?? 0
        let scaleBytes = side.scales ?? 0
        guard baseOffset >= 0, baseOffset + codeBytes + scaleBytes <= raw.byteCount else {
            throw .weightsCorrupted(path: path, reason: "cold expert side bounds exceed read buffer")
        }
        let wordCount = codeBytes / 4
        var codes = [UInt32](repeating: 0, count: wordCount)
        for i in 0 ..< wordCount {
            codes[i] = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: baseOffset + i * 4, as: UInt32.self))
        }
        var scales = [UInt8](repeating: 0, count: scaleBytes)
        let scaleBase = baseOffset + codeBytes
        for i in 0 ..< scaleBytes {
            scales[i] = raw.unsafeLoadUnaligned(fromByteOffset: scaleBase + i, as: UInt8.self)
        }
        return LAMQColdSidePayload(fid: side.fid, codes: codes, scalesBytes: scales, outer: side.outer)
    }
}

public struct LAMQSplitInt8EmbedTable: Sendable {
    public let rows: Int
    public let dim: Int
    public let scalesOffset: Int
    private let mappedData: Data
    private let path: String

    public init(directory: URL, embed: LAMQFlashSplitEmbed) throws(BasaltError) {
        let url = directory.appending(component: embed.file)
        guard HubPathContainment.isContainedOrHubBlob(url, under: directory),
              let resolved = HubPathContainment.canonicalPath(url.path) else {
            throw .weightsCorrupted(path: url.path, reason: "embed_int8 file escapes model directory")
        }
        let fd = Darwin.open(resolved, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw .weightsCorrupted(path: url.path, reason: String(cString: strerror(errno)))
        }
        var st = Darwin.stat()
        let isReg = Darwin.fstat(fd, &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG
        _ = Darwin.close(fd)
        guard isReg else {
            throw .weightsCorrupted(path: url.path, reason: "embed_int8 is not a regular file")
        }
        let (tableBytes, ov1) = embed.rows.multipliedReportingOverflow(by: embed.dim)
        let (scaleBytes, ov2) = embed.rows.multipliedReportingOverflow(by: 2)
        let (minTotal, ov3) = embed.scalesOffset.addingReportingOverflow(scaleBytes)
        guard !ov1, !ov2, !ov3, embed.scalesOffset >= tableBytes else {
            throw .modelConfigurationInvalid(path: url.path, reason: "embed_int8 dimensions overflow")
        }
        let data: Data
        do {
            data = try Data(contentsOf: URL(fileURLWithPath: resolved), options: .alwaysMapped)
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
        guard data.count >= minTotal else {
            throw .weightsCorrupted(path: url.path, reason: "embed_int8 size \(data.count) < expected \(minTotal)")
        }
        self.rows = embed.rows
        self.dim = embed.dim
        self.scalesOffset = embed.scalesOffset
        self.mappedData = data
        self.path = url.path
    }

    public func decodeRows(_ tokenIDs: [Int]) throws(BasaltError) -> [Float] {
        var out = [Float](repeating: 0, count: tokenIDs.count * dim)
        let raw = mappedData.bytes
        for (rowIdx, tokenID) in tokenIDs.enumerated() {
            guard tokenID >= 0, tokenID < rows else {
                throw .invalidRequestStructure(details: "token id \(tokenID) out of bounds 0..<\(rows) in \(path)")
            }
            let scaleBits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: scalesOffset + tokenID * 2, as: UInt16.self))
            let scale = Float(Float16(bitPattern: scaleBits))
            let srcBase = tokenID * dim
            let dstBase = rowIdx * dim
            for j in 0 ..< dim {
                let q = raw.unsafeLoadUnaligned(fromByteOffset: srcBase + j, as: Int8.self)
                out[dstBase + j] = Float(q) * scale
            }
        }
        return out
    }

    public func lookup(_ tokenIDs: [Int]) throws(BasaltError) -> MLXArray {
        let values = try decodeRows(tokenIDs)
        return MLXArray(values, [tokenIDs.count, dim])
    }
}
