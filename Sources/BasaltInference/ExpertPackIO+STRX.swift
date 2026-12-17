import BasaltCore
import CryptoKit
import Darwin
import Foundation

public enum RepackLockGuard {
    public static let repackLockSuffix = ".repack.lock"
    public static let preparingLockSuffix = ".preparing.lock"

    public static func isPIDRunning(_ pid: pid_t) -> Bool {
        guard pid > 0 else { return false }
        if Darwin.kill(pid, 0) == 0 { return true }
        return errno == EPERM
    }

    public static func activeRepackPID(in directory: URL) -> pid_t? {
        let items = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        for url in items {
            let name = url.lastPathComponent
            guard name.hasSuffix(repackLockSuffix) || name.hasSuffix(preparingLockSuffix) else { continue }
            guard let text = try? String(contentsOf: url, encoding: .utf8) else { continue }
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if let raw = Int32(trimmed), isPIDRunning(raw) {
                return raw
            }
        }
        return nil
    }

    public static func lockURL(for outputURL: URL) -> URL {
        outputURL.deletingLastPathComponent().appending(component: outputURL.lastPathComponent + repackLockSuffix)
    }

    public static func acquireLock(for outputURL: URL) throws -> URL {
        let url = lockURL(for: outputURL)
        let payload = Data("\(getpid())\n".utf8)
        let fd = Darwin.open(url.path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw BasaltError.inferenceError("expert pack: cannot create repack lock \(url.lastPathComponent)")
        }
        defer { _ = Darwin.close(fd) }
        try writeAll(fd: fd, data: payload)
        return url
    }

    public static func releaseLock(_ url: URL) {
        try? FileManager.default.removeItem(at: url)
    }

    static func writeAll(fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var offset = 0
            while offset < raw.count {
                let written = Darwin.write(fd, base + offset, raw.count - offset)
                if written < 0, errno == EINTR { continue }
                guard written > 0 else {
                    throw BasaltError.inferenceError("expert pack: unbuffered write failed (\(errno))")
                }
                offset += written
            }
        }
    }
}

extension ExpertPackWriter {
    public static let syncIntervalBytes: Int64 = 1 << 30

    static func buildStrxHeader(
        groups: [LayerState],
        layouts: [ExpertLayout],
        shards: [SafetensorsShard]
    ) -> StrxPackHeader? {
        guard !groups.isEmpty else { return nil }
        let expertsPerLayer = layouts[groups[0].entry].numExperts
        guard expertsPerLayer > 0 else { return nil }
        guard let data0 = StrxPackHeader.alignedHeaderBytes(layerCount: groups.count) else { return nil }
        var cursor = UInt64(data0)
        var entries: [StrxLayerEntry] = []
        entries.reserveCapacity(groups.count)
        for group in groups {
            guard layouts[group.entry].numExperts == expertsPerLayer else { return nil }
            let sizes = layerSliceSizes(group: group, layouts: layouts)
            let totalPerExpert = sizes.gate + sizes.up + sizes.down
            guard totalPerExpert > 0 else { return nil }
            entries.append(StrxLayerEntry(
                fileOffset: cursor,
                gateBytes: sizes.gate,
                upBytes: sizes.up,
                downBytes: sizes.down
            ))
            let (layerTotal, ov1) = totalPerExpert.multipliedReportingOverflow(by: UInt64(expertsPerLayer))
            let (end, ov2) = cursor.addingReportingOverflow(layerTotal)
            guard !ov1, !ov2, let aligned = StrxPackHeader.alignUp64(end) else { return nil }
            cursor = aligned
        }
        let sourceTotal = shards.reduce(UInt64(0)) { $0 + UInt64(max(0, $1.fileSize)) }
        return StrxPackHeader(
            version: StrxPackHeader.currentVersion,
            expertsPerLayer: expertsPerLayer,
            sourceTotalBytes: sourceTotal,
            layers: entries
        )
    }

    static func layerSliceSizes(
        group: LayerState,
        layouts: [ExpertLayout]
    ) -> (gate: UInt64, up: UInt64, down: UInt64) {
        var gate: UInt64 = 0
        var up: UInt64 = 0
        var down: UInt64 = 0
        for item in fieldMapping(for: group, layouts: layouts) {
            let bytes = UInt64(max(0, item.tensor.expertBytes))
            switch item.kind {
            case .gateWeight, .gateScales, .gateBiases:
                gate += bytes
            case .upWeight, .upScales, .upBiases:
                up += bytes
            case .downWeight, .downScales, .downBiases:
                down += bytes
            }
        }
        return (gate, up, down)
    }

    static func writeStrxFromPlan(
        plan: ExpertPlan,
        groups: [LayerState],
        shards: [SafetensorsShard],
        to outputURL: URL,
        freeDiskMarginBytes: Int64,
        verifySHA256: Bool = true
    ) throws -> ExpertPackWriteOutcome {
        let layouts = plan.layouts
        guard let header = buildStrxHeader(groups: groups, layouts: layouts, shards: shards),
              let expectedBytes = header.expectedFileBytes else {
            return .skippedNoExperts
        }
        let available = availableVolumeCapacity(at: outputURL.deletingLastPathComponent())
        let (required, ov) = expectedBytes.addingReportingOverflow(freeDiskMarginBytes)
        let needed = ov ? Int64.max : required
        if available < needed {
            return .skippedInsufficientDisk(requiredBytes: needed, availableBytes: available)
        }
        var fds = UniqueArray<OwnedFileDescriptor>()
        fds.reserveCapacity(shards.count)
        for shard in shards {
            fds.append(try OwnedFileDescriptor(opening: shard.url, noCache: true))
        }
        defer {
            while !fds.isEmpty { fds.removeLast().close() }
        }
        let lockURL = try RepackLockGuard.acquireLock(for: outputURL)
        defer { RepackLockGuard.releaseLock(lockURL) }
        let partURL = outputURL.deletingLastPathComponent().appending(component: outputURL.lastPathComponent + ".part")
        try writeStrxPartFile(
            to: partURL,
            header: header,
            expectedBytes: expectedBytes,
            groups: groups,
            layouts: layouts,
            fds: &fds
        )
        if verifySHA256 {
            do {
                try verifyStrxPart(partURL: partURL, header: header, groups: groups, layouts: layouts, fds: &fds)
            } catch {
                try? FileManager.default.removeItem(at: partURL)
                throw error
            }
        }
        guard Darwin.rename(partURL.path, outputURL.path) == 0 else {
            try? FileManager.default.removeItem(at: partURL)
            throw BasaltError.inferenceError("expert pack: atomic rename failed (\(errno))")
        }
        return .written(url: outputURL, bytes: expectedBytes, layers: groups.count, expertsPerLayer: header.expertsPerLayer)
    }

    private static func availableVolumeCapacity(at url: URL) -> Int64 {
        (try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? .max
    }
}

extension ExpertPackWriter {
    private static func writeStrxPartFile(
        to partURL: URL,
        header: StrxPackHeader,
        expectedBytes: Int64,
        groups: [LayerState],
        layouts: [ExpertLayout],
        fds: inout UniqueArray<OwnedFileDescriptor>
    ) throws {
        let fd = Darwin.open(partURL.path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw BasaltError.inferenceError("expert pack: cannot open \(partURL.lastPathComponent)")
        }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        defer { _ = Darwin.close(fd) }
        try RepackLockGuard.writeAll(fd: fd, data: header.encode())
        var sinceSync: Int64 = Int64(header.headerBytes)
        for (layerIdx, group) in groups.enumerated() {
            let entry = header.layers[layerIdx]
            let expertBytes = Int(entry.expertBytes)
            let mapping = fieldMapping(for: group, layouts: layouts)
            var buffer = Data(count: expertBytes * header.expertsPerLayer)
            buffer.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                for expert in 0 ..< header.expertsPerLayer {
                    var cursor = expert * expertBytes
                    for item in mapping {
                        let count = item.tensor.expertBytes
                        let loc = item.tensor.location(expert: expert)
                        let dst = UnsafeMutableRawBufferPointer(start: base + cursor, count: count)
                        let read = ExpertReader.pread(fds[loc.file].descriptor, into: dst, at: loc.offset)
                        precondition(read == count, "expert pack: short read \(read) of \(count)")
                        cursor += count
                    }
                }
            }
            _ = Darwin.lseek(fd, off_t(entry.fileOffset), SEEK_SET)
            try RepackLockGuard.writeAll(fd: fd, data: buffer)
            sinceSync += Int64(buffer.count)
            if sinceSync >= syncIntervalBytes {
                _ = Darwin.fsync(fd)
                sinceSync = 0
            }
        }
        _ = Darwin.ftruncate(fd, off_t(expectedBytes))
        _ = Darwin.fsync(fd)
    }

    private static func verifyStrxPart(
        partURL: URL,
        header: StrxPackHeader,
        groups: [LayerState],
        layouts: [ExpertLayout],
        fds: inout UniqueArray<OwnedFileDescriptor>
    ) throws {
        let fd = Darwin.open(partURL.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw BasaltError.inferenceError("expert pack: cannot reopen \(partURL.lastPathComponent) for verification")
        }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        _ = Darwin.fcntl(fd, F_RDAHEAD, 0)
        defer { _ = Darwin.close(fd) }
        for (layerIdx, group) in groups.enumerated() {
            let entry = header.layers[layerIdx]
            let expertBytes = Int(entry.expertBytes)
            let mapping = fieldMapping(for: group, layouts: layouts)
            var srcHasher = SHA256()
            var dstHasher = SHA256()
            var packBlob = Data(count: expertBytes * header.expertsPerLayer)
            packBlob.withUnsafeMutableBytes { raw in
                let read = ExpertReader.pread(fd, into: raw, at: Int64(entry.fileOffset))
                precondition(read == raw.count, "expert pack verify: short read")
            }
            var scratch = Data(count: expertBytes)
            for expert in 0 ..< header.expertsPerLayer {
                scratch.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    var cursor = 0
                    for item in mapping {
                        let count = item.tensor.expertBytes
                        let loc = item.tensor.location(expert: expert)
                        let dst = UnsafeMutableRawBufferPointer(start: base + cursor, count: count)
                        let read = ExpertReader.pread(fds[loc.file].descriptor, into: dst, at: loc.offset)
                        precondition(read == count, "expert pack verify: short source read")
                        cursor += count
                    }
                }
                srcHasher.update(data: scratch)
                let start = expert * expertBytes
                dstHasher.update(data: packBlob[start ..< start + expertBytes])
            }
            guard srcHasher.finalize() == dstHasher.finalize() else {
                throw BasaltError.inferenceError("expert pack: SHA-256 verification failed at layer \(layerIdx)")
            }
        }
    }
}
