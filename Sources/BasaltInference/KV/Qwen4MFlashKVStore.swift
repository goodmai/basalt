import BasaltCore
import Darwin
import Foundation
import MLX

struct MFlashUnlinkedFile: ~Copyable {
    private(set) var descriptor: Int32
    let wasUnlinked: Bool
    let noCacheApplied: Bool
    let readAheadDisabled: Bool

    init(directory: URL? = nil, osCache: Bool = false) throws(BasaltError) {
        let baseDir = directory ?? FileManager.default.temporaryDirectory
        try? FileManager.default.createDirectory(at: baseDir, withIntermediateDirectories: true)
        var template = Array(baseDir.appendingPathComponent("basalt-mflashkv-XXXXXX").path.utf8CString)
        let fd = template.withUnsafeMutableBufferPointer { Darwin.mkstemp($0.baseAddress) }
        guard fd >= 0 else {
            throw .inferenceHardwareFailure(reason: "mflashkv: mkstemp failed with errno \(errno)")
        }
        let unlinked = template.withUnsafeBufferPointer { buf -> Bool in
            guard let ptr = buf.baseAddress else { return false }
            return Darwin.unlink(ptr) == 0
        }
        var noCache = false
        if !osCache {
            noCache = Darwin.fcntl(fd, F_NOCACHE, 1) == 0
        }
        let rdAheadOff = Darwin.fcntl(fd, F_RDAHEAD, 0) == 0
        self.descriptor = fd
        self.wasUnlinked = unlinked
        self.noCacheApplied = noCache
        self.readAheadDisabled = rdAheadOff
    }

    func preadAll(into buffer: inout [UInt8], count: Int, offset: Int64) throws(BasaltError) {
        try Self.preadAll(descriptor: descriptor, into: &buffer, count: count, offset: offset)
    }

    func pwriteAll(_ buffer: [UInt8], count: Int, offset: Int64) throws(BasaltError) {
        try Self.pwriteAll(descriptor: descriptor, buffer: buffer, count: count, offset: offset)
    }

    static func preadAll(descriptor: Int32, into buffer: inout [UInt8], count: Int, offset: Int64) throws(BasaltError) {
        guard descriptor >= 0 else {
            throw .inferenceHardwareFailure(reason: "mflashkv: backing file closed")
        }
        guard count > 0 else { return }
        if buffer.count < count {
            buffer = [UInt8](repeating: 0, count: count)
        }
        var got = 0
        while got < count {
            let n = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(descriptor, base.advanced(by: got), count - got, off_t(offset) + off_t(got))
            }
            if n < 0 && errno == EINTR { continue }
            guard n >= 0 else {
                throw .inferenceHardwareFailure(reason: "mflashkv: pread failed at \(offset + Int64(got)): errno \(errno)")
            }
            if n == 0 {
                buffer.replaceSubrange(got ..< count, with: repeatElement(UInt8(0), count: count - got))
                return
            }
            got += n
        }
    }

    static func pwriteAll(descriptor: Int32, buffer: [UInt8], count: Int, offset: Int64) throws(BasaltError) {
        guard descriptor >= 0 else {
            throw .inferenceHardwareFailure(reason: "mflashkv: backing file closed")
        }
        guard count > 0 else { return }
        var written = 0
        while written < count {
            let n = buffer.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pwrite(descriptor, base.advanced(by: written), count - written, off_t(offset) + off_t(written))
            }
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else {
                throw .inferenceHardwareFailure(reason: "mflashkv: pwrite failed at \(offset + Int64(written)): errno \(errno)")
            }
            written += n
        }
    }

    mutating func close() {
        if descriptor >= 0 {
            Darwin.close(descriptor)
            descriptor = -1
        }
    }

    deinit {
        if descriptor >= 0 {
            Darwin.close(descriptor)
        }
    }
}

public struct MFlashResolveOptions: Sendable, Equatable {
    public let layer: Int
    public let tokenCount: Int
    public let pos0: Int
    public let budget: Int
    public var initIdentityIfSmall: Bool = false
    public var newEpoch: Bool = false

    public init(
        layer: Int,
        tokenCount: Int,
        pos0: Int,
        budget: Int,
        initIdentityIfSmall: Bool = false,
        newEpoch: Bool = false
    ) {
        self.layer = layer
        self.tokenCount = tokenCount
        self.pos0 = pos0
        self.budget = budget
        self.initIdentityIfSmall = initIdentityIfSmall
        self.newEpoch = newEpoch
    }
}

public final class MFlashHotPoolBuffers {
    public var kq: [UInt8]
    public var vq: [UInt8]
    public var ksc: [UInt8]
    public var vsc: [UInt8]

    public init(config: MFlashKVConfig) {
        let hot = config.hotBlockCount
        self.kq = [UInt8](repeating: 0, count: hot * config.lenK)
        self.vq = [UInt8](repeating: 0, count: hot * config.lenV)
        self.ksc = [UInt8](repeating: 0, count: hot * config.lenSc)
        self.vsc = [UInt8](repeating: 0, count: hot * config.lenSc)
    }

    public func zeroSlot(_ slot: Int, config: MFlashKVConfig) {
        zeroRange(&kq, start: slot * config.lenK, count: config.lenK)
        zeroRange(&vq, start: slot * config.lenV, count: config.lenV)
        zeroRange(&ksc, start: slot * config.lenSc, count: config.lenSc)
        zeroRange(&vsc, start: slot * config.lenSc, count: config.lenSc)
    }

    private func zeroRange(_ dst: inout [UInt8], start: Int, count: Int) {
        guard count > 0, start + count <= dst.count else { return }
        dst.replaceSubrange(start ..< (start + count), with: repeatElement(UInt8(0), count: count))
    }
}
