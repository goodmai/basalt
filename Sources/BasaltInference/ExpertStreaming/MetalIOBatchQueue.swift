import BasaltCore
import Darwin
import Foundation
import Metal
import Synchronization

public enum MetalIOBatchMode: UInt8, Sendable, Equatable, Codable {
    case disabled = 0
    case batched = 1
    case batchedOverlapCompute = 2
}

public struct MetalIOBatchStats: Sendable, Equatable {
    public var submissions = 0
    public var requestsSubmitted = 0
    public var fallbacks = 0
    public var bytesSubmitted: Int64 = 0
}

final class MetalIOBatchFlight {
    let commandBuffer: any MTLIOCommandBuffer
    let sharedEvent: (any MTLSharedEvent)?
    let expectedEventValue: UInt64
    let byteCount: Int64

    init(
        commandBuffer: any MTLIOCommandBuffer,
        sharedEvent: (any MTLSharedEvent)?,
        expectedEventValue: UInt64,
        byteCount: Int64
    ) {
        self.commandBuffer = commandBuffer
        self.sharedEvent = sharedEvent
        self.expectedEventValue = expectedEventValue
        self.byteCount = byteCount
    }

    func waitAndVerify() throws(BasaltError) {
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .complete else {
            let reason = commandBuffer.error?.localizedDescription ?? "status=\(commandBuffer.status.rawValue)"
            throw .inferenceError("MTLIOCommandBuffer failed: \(reason)")
        }
        if let sharedEvent {
            _ = sharedEvent.wait(untilSignaledValue: expectedEventValue, timeoutMS: 5_000)
        }
    }

    func cancel() {
        commandBuffer.tryCancel()
    }
}

final class MetalIOBatchQueue: Sendable {
    static let maxBatchCount = 128
    static let minBatchCount = 2
    static let shared = MetalIOBatchQueue()

    struct BufferCopyRequest {
        let buffer: any MTLBuffer
        let bufferOffset: Int
        let size: Int
        let sourceURL: URL
        let sourceOffset: Int
    }

    private struct MutableState {
        var handlesByFD: [Int32: any MTLIOFileHandle] = [:]
        var handlesByPath: [String: any MTLIOFileHandle] = [:]
        var eventCounter: UInt64 = 0
        var stats = MetalIOBatchStats()
    }

    private let device: (any MTLDevice)?
    private let queue: (any MTLIOCommandQueue)?
    private let sharedEvent: (any MTLSharedEvent)?
    private let state = Mutex(MutableState())

    init(device: (any MTLDevice)? = MTLCreateSystemDefaultDevice(), priority: MTLIOPriority = .normal) {
        self.device = device
        guard let device else {
            self.queue = nil
            self.sharedEvent = nil
            return
        }
        let desc = MTLIOCommandQueueDescriptor()
        desc.type = .concurrent
        desc.priority = priority
        desc.maxCommandBufferCount = 16
        desc.maxCommandsInFlight = Self.maxBatchCount
        self.queue = try? device.makeIOCommandQueue(descriptor: desc)
        self.sharedEvent = self.queue != nil ? device.makeSharedEvent() : nil
    }

    var isAvailable: Bool { queue != nil }

    func statsSnapshot() -> MetalIOBatchStats {
        state.withLock { $0.stats }
    }

    func resetStats() {
        state.withLock { $0.stats = MetalIOBatchStats() }
    }

    func recordFallback() {
        state.withLock { $0.stats.fallbacks += 1 }
    }

    func submitAsync(
        _ requests: [ExpertReader.Request],
        mode: MetalIOBatchMode
    ) -> MetalIOBatchFlight? {
        guard mode != .disabled,
              let queue,
              requests.count >= Self.minBatchCount,
              requests.count <= Self.maxBatchCount
        else { return nil }

        var resolved: [(req: ExpertReader.Request, handle: any MTLIOFileHandle)] = []
        resolved.reserveCapacity(requests.count)
        for req in requests where req.count > 0 {
            guard let handle = fileHandle(descriptor: req.descriptor, url: req.fileURL) else {
                return nil
            }
            resolved.append((req, handle))
        }
        guard resolved.count >= Self.minBatchCount else { return nil }

        let cmdBuf = queue.makeCommandBuffer()
        var totalBytes: Int64 = 0
        for item in resolved {
            cmdBuf.loadBytes(
                item.req.destination,
                size: item.req.count,
                sourceHandle: item.handle,
                sourceHandleOffset: Int(item.req.offset)
            )
            totalBytes += Int64(item.req.count)
        }
        let nextVal = state.withLock { st -> UInt64 in
            st.eventCounter &+= 1
            st.stats.submissions += 1
            st.stats.requestsSubmitted += resolved.count
            st.stats.bytesSubmitted += totalBytes
            return st.eventCounter
        }
        if let sharedEvent {
            cmdBuf.signalEvent(sharedEvent, value: nextVal)
        }
        cmdBuf.commit()
        return MetalIOBatchFlight(
            commandBuffer: cmdBuf,
            sharedEvent: sharedEvent,
            expectedEventValue: nextVal,
            byteCount: totalBytes
        )
    }

    func submitBuffersAndWait(
        _ entries: [BufferCopyRequest],
        mode: MetalIOBatchMode = .batchedOverlapCompute
    ) throws(BasaltError) -> Bool {
        guard mode != .disabled,
              let queue,
              entries.count >= Self.minBatchCount,
              entries.count <= Self.maxBatchCount
        else {
            recordFallback()
            return false
        }
        var resolved: [(entry: BufferCopyRequest, handle: any MTLIOFileHandle)] = []
        resolved.reserveCapacity(entries.count)
        for entry in entries where entry.size > 0 {
            guard let handle = fileHandle(descriptor: -1, url: entry.sourceURL) else {
                recordFallback()
                return false
            }
            resolved.append((entry, handle))
        }
        guard resolved.count >= Self.minBatchCount else {
            recordFallback()
            return false
        }
        let cmdBuf = queue.makeCommandBuffer()
        var totalBytes: Int64 = 0
        for item in resolved {
            cmdBuf.load(
                item.entry.buffer,
                offset: item.entry.bufferOffset,
                size: item.entry.size,
                sourceHandle: item.handle,
                sourceHandleOffset: item.entry.sourceOffset
            )
            totalBytes += Int64(item.entry.size)
        }
        let nextVal = state.withLock { st -> UInt64 in
            st.eventCounter &+= 1
            st.stats.submissions += 1
            st.stats.requestsSubmitted += resolved.count
            st.stats.bytesSubmitted += totalBytes
            return st.eventCounter
        }
        if let sharedEvent {
            cmdBuf.signalEvent(sharedEvent, value: nextVal)
        }
        cmdBuf.commit()
        let flight = MetalIOBatchFlight(
            commandBuffer: cmdBuf,
            sharedEvent: sharedEvent,
            expectedEventValue: nextVal,
            byteCount: totalBytes
        )
        try flight.waitAndVerify()
        return true
    }

    func submitAndWait(
        _ requests: [ExpertReader.Request],
        mode: MetalIOBatchMode
    ) throws(BasaltError) -> Bool {
        guard let flight = submitAsync(requests, mode: mode) else {
            recordFallback()
            return false
        }
        try flight.waitAndVerify()
        return true
    }

    private func fileHandle(descriptor: Int32, url: URL?) -> (any MTLIOFileHandle)? {
        guard let device else { return nil }
        if descriptor >= 0, let cached = state.withLock({ $0.handlesByFD[descriptor] }) {
            return cached
        }
        guard let resolvedURL = url ?? Self.resolveURL(forFD: descriptor) else {
            return nil
        }
        let path = resolvedURL.path
        if let cached = state.withLock({ $0.handlesByPath[path] }) {
            if descriptor >= 0 {
                state.withLock { $0.handlesByFD[descriptor] = cached }
            }
            return cached
        }
        guard let handle = try? device.makeIOFileHandle(url: resolvedURL) else {
            return nil
        }
        state.withLock { st in
            st.handlesByPath[path] = handle
            if descriptor >= 0 { st.handlesByFD[descriptor] = handle }
        }
        return handle
    }

    private static func resolveURL(forFD descriptor: Int32) -> URL? {
        guard descriptor >= 0 else { return nil }
        var buf = [CChar](repeating: 0, count: Int(PATH_MAX))
        let rc = buf.withUnsafeMutableBufferPointer { ptr in
            Darwin.fcntl(descriptor, F_GETPATH, ptr.baseAddress!)
        }
        guard rc != -1 else { return nil }
        let path = buf.withUnsafeBufferPointer { ptr -> String in
            let len = ptr.firstIndex(of: 0) ?? ptr.count
            let bytes = ptr[..<len].map { UInt8(bitPattern: $0) }
            return String(decoding: bytes, as: UTF8.self)
        }
        guard !path.isEmpty else { return nil }
        return URL(fileURLWithPath: path)
    }
}
