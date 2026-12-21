import BasaltCore
import Darwin
import Foundation
import Metal

public struct OverlappingChunkSpan: Sendable, Equatable {
    public let baseOffset: Int
    public let length: Int
}

public struct OverlappingChunkLayout: Sendable, Equatable {
    public static let pageBytes = 16_384

    public let totalBytes: Int
    public let maxTensorSpanBytes: Int
    public let chunkLimitBytes: Int
    public let strideBytes: Int
    public let chunks: [OverlappingChunkSpan]

    public init(
        totalBytes: Int,
        maxTensorSpanBytes: Int,
        chunkLimitBytes: Int,
        padTailToPage: Bool = true
    ) throws(BasaltError) {
        let pg = Self.pageBytes
        let alignedLimit = (max(0, chunkLimitBytes) / pg) * pg
        guard totalBytes > 0, alignedLimit >= pg else {
            throw .inferenceHardwareFailure(reason: "OverlappingChunkLayout requires positive bytes and page-aligned chunkLimit >= 16 KiB")
        }
        self.totalBytes = totalBytes
        self.chunkLimitBytes = alignedLimit
        if totalBytes <= alignedLimit {
            let chunkLen = padTailToPage ? ((totalBytes + pg - 1) / pg) * pg : totalBytes
            self.maxTensorSpanBytes = max(0, maxTensorSpanBytes)
            self.strideBytes = chunkLen
            self.chunks = [OverlappingChunkSpan(baseOffset: 0, length: chunkLen)]
            return
        }
        let alignedSpan = max(pg, ((max(1, maxTensorSpanBytes) + pg - 1) / pg) * pg)
        guard alignedSpan < alignedLimit / 2 else {
            throw .inferenceHardwareFailure(reason: "tensor span \(alignedSpan) does not fit overlapping chunk limit \(alignedLimit)")
        }
        self.maxTensorSpanBytes = alignedSpan
        self.strideBytes = alignedLimit - alignedSpan
        var built: [OverlappingChunkSpan] = []
        var base = 0
        while base < totalBytes {
            let remaining = totalBytes - base
            let target = padTailToPage ? ((remaining + pg - 1) / pg) * pg : remaining
            let len = min(alignedLimit, target)
            built.append(OverlappingChunkSpan(baseOffset: base, length: len))
            if base + len >= totalBytes { break }
            base += self.strideBytes
        }
        self.chunks = built
    }

    public func resolve(offset: Int, byteLength: Int = 1) -> (chunkIndex: Int, localOffset: Int)? {
        guard offset >= 0, byteLength >= 0, offset + byteLength <= totalBytes else { return nil }
        if chunks.count == 1 { return (0, offset) }
        let idx = min(offset / strideBytes, chunks.count - 1)
        let local = offset - chunks[idx].baseOffset
        guard local >= 0, local + byteLength <= chunks[idx].length else { return nil }
        return (idx, local)
    }
}

private final class MappedFileRegion: Sendable {
    let address: UInt
    let mappedLength: Int
    let fileBytes: Int
    let fd: Int32

    var pointer: UnsafeMutableRawPointer {
        UnsafeMutableRawPointer(bitPattern: address)!
    }

    init(url: URL) throws(BasaltError) {
        let path = url.path
        let fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else {
            throw .inferenceHardwareFailure(reason: "failed to open \(path) for zero-copy mmap")
        }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size > 0 else {
            close(fd)
            throw .inferenceHardwareFailure(reason: "file \(path) is not a non-empty regular file")
        }
        let fileBytes = Int(st.st_size)
        let pg = OverlappingChunkLayout.pageBytes
        let paddedBytes = ((fileBytes + pg - 1) / pg) * pg
        let ptr = mmap(nil, paddedBytes, PROT_READ, MAP_SHARED, fd, 0)
        guard ptr != MAP_FAILED, let validPtr = ptr else {
            close(fd)
            throw .inferenceHardwareFailure(reason: "mmap failed for \(path)")
        }
        self.address = UInt(bitPattern: validPtr)
        self.mappedLength = paddedBytes
        self.fileBytes = fileBytes
        self.fd = fd
    }

    deinit {
        if let raw = UnsafeMutableRawPointer(bitPattern: address) {
            munmap(raw, mappedLength)
        }
        close(fd)
    }
}

public struct OverlappingMetalBufferSet {
    public let layout: OverlappingChunkLayout
    public let buffers: [MTLBuffer]
    private let mapping: MappedFileRegion?

    public init(
        device: MTLDevice,
        basePointer: UnsafeMutableRawPointer,
        totalBytes: Int,
        maxTensorSpanBytes: Int,
        chunkLimitBytes: Int? = nil
    ) throws(BasaltError) {
        let limit = chunkLimitBytes ?? Int(clamping: device.maxBufferLength)
        let computed = try OverlappingChunkLayout(
            totalBytes: totalBytes,
            maxTensorSpanBytes: maxTensorSpanBytes,
            chunkLimitBytes: limit,
            padTailToPage: false
        )
        let builtBuffers = try Self.makeBuffers(device: device, basePointer: basePointer, layout: computed, keepAlive: nil)
        self.layout = computed
        self.buffers = builtBuffers
        self.mapping = nil
    }

    public init(
        device: MTLDevice,
        mappingFileAt url: URL,
        maxTensorSpanBytes: Int,
        chunkLimitBytes: Int? = nil
    ) throws(BasaltError) {
        let region = try MappedFileRegion(url: url)
        let limit = chunkLimitBytes ?? Int(clamping: device.maxBufferLength)
        let computed = try OverlappingChunkLayout(
            totalBytes: region.fileBytes,
            maxTensorSpanBytes: maxTensorSpanBytes,
            chunkLimitBytes: limit,
            padTailToPage: true
        )
        let builtBuffers = try Self.makeBuffers(device: device, basePointer: region.pointer, layout: computed, keepAlive: region)
        self.layout = computed
        self.buffers = builtBuffers
        self.mapping = region
    }

    private static func makeBuffers(
        device: MTLDevice,
        basePointer: UnsafeMutableRawPointer,
        layout: OverlappingChunkLayout,
        keepAlive: MappedFileRegion?
    ) throws(BasaltError) -> [MTLBuffer] {
        var wrapped: [MTLBuffer] = []
        wrapped.reserveCapacity(layout.chunks.count)
        let deallocator: (@Sendable (UnsafeMutableRawPointer, Int) -> Void)?
        if let keepAlive {
            deallocator = { _, _ in _ = keepAlive }
        } else {
            deallocator = nil
        }
        for chunk in layout.chunks {
            let ptr = basePointer.advanced(by: chunk.baseOffset)
            guard let buf = device.makeBuffer(
                bytesNoCopy: ptr,
                length: chunk.length,
                options: .storageModeShared,
                deallocator: deallocator
            ) else {
                throw .inferenceHardwareFailure(reason: "makeBuffer(bytesNoCopy:) failed at offset \(chunk.baseOffset), length \(chunk.length)")
            }
            wrapped.append(buf)
        }
        return wrapped
    }

    public func resolve(offset: Int, byteLength: Int = 1) -> (buffer: MTLBuffer, offset: Int)? {
        guard let loc = layout.resolve(offset: offset, byteLength: byteLength),
              loc.chunkIndex < buffers.count
        else { return nil }
        return (buffers[loc.chunkIndex], loc.localOffset)
    }
}
