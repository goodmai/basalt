import BasaltCore
import Foundation
import Metal

public struct SegmentedPipelineHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
}

public struct SegmentedBufferHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
    public let length: Int
}

public struct SegmentedBufferBinding: Sendable, Equatable {
    public let buffer: SegmentedBufferHandle
    public let offset: Int
    public let index: Int

    public init(buffer: SegmentedBufferHandle, offset: Int = 0, index: Int) {
        self.buffer = buffer
        self.offset = offset
        self.index = index
    }
}

public struct SegmentedBytesBinding: Sendable, Equatable {
    public let data: Data
    public let index: Int

    public init(data: Data, index: Int) {
        self.data = data
        self.index = index
    }
}

public struct SegmentedDispatchItem: Sendable, Equatable {
    public let pipeline: SegmentedPipelineHandle
    public let buffers: [SegmentedBufferBinding]
    public let bytes: [SegmentedBytesBinding]
    public let gridX: Int
    public let gridY: Int
    public let gridZ: Int
    public let tgX: Int
    public let tgY: Int
    public let tgZ: Int
    public let barrierBefore: Bool

    public init(
        pipeline: SegmentedPipelineHandle,
        buffers: [SegmentedBufferBinding],
        bytes: [SegmentedBytesBinding] = [],
        grid: SIMD3<Int>,
        threadgroup: SIMD3<Int>,
        barrierBefore: Bool = false
    ) {
        self.pipeline = pipeline
        self.buffers = buffers
        self.bytes = bytes
        self.gridX = grid.x
        self.gridY = grid.y
        self.gridZ = grid.z
        self.tgX = threadgroup.x
        self.tgY = threadgroup.y
        self.tgZ = threadgroup.z
        self.barrierBefore = barrierBefore
    }
}

public struct SegmentedExecutionStats: Sendable, Equatable {
    public let commandBufferCount: Int
    public let dispatchCount: Int
    public let cutCount: Int
    public let fillerSubmissions: UInt64
    public let gpuDurationSeconds: Double
}

private actor DVFSFillerActor {
    static let segFillSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void basalt_seg_fill(
            device atomic_uint* sink [[buffer(0)]],
            constant uint& n [[buffer(1)]],
            uint t [[thread_position_in_grid]]
        ) {
            uint x = t * 2654435761u + 1u;
            for (uint i = 0u; i < n; ++i) {
                x = x * 1664525u + 1013904223u;
            }
            if (x == 0xdeadbeefu) {
                atomic_fetch_add_explicit(sink, 1u, memory_order_relaxed);
            }
        }
        """

    private var queue: MTLCommandQueue?
    private var pipeline: MTLComputePipelineState?
    private var sink: MTLBuffer?

    init() {
        if let dev = MTLCreateSystemDefaultDevice(),
           let q = dev.makeCommandQueue(),
           let lib = try? BasaltMetalSafety.compileSafeLibrary(device: dev, source: Self.segFillSource),
           let pso = try? BasaltMetalSafety.makeCheckedPipeline(
               device: dev, library: lib, functionName: "basalt_seg_fill", threadsPerThreadgroup: 256),
           let s = dev.makeBuffer(length: 64, options: .storageModeShared) {
            self.queue = q
            self.pipeline = pso
            self.sink = s
        }
    }

    func runUntilCancelled(iterations: UInt32) async -> UInt64 {
        var count: UInt64 = 0
        while !Task.isCancelled {
            guard submitOneSync(iterations: iterations) else { break }
            count &+= 1
            await Task.yield()
        }
        return count
    }

    private func submitOneSync(iterations: UInt32) -> Bool {
        guard let queue, let pipeline, let sink,
              let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else { return false }
        var iters = iterations
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(sink, offset: 0, index: 0)
        enc.setBytes(&iters, length: 4, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return true
    }
}

public actor BasaltSegmentedMetalExecutor {
    public static let maxCutsPerCommandBuffer = 48

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let gpuDoneEvent: MTLSharedEvent
    private let cpuReleaseEvent: MTLSharedEvent
    private let filler = DVFSFillerActor()
    private var eventCounter: UInt64 = 0
    private var nextHandleID: UInt64 = 1
    private var isExecutingSegmented = false
    private var runWaiters: [CheckedContinuation<Void, Never>] = []
    private var pipelines: [UInt64: MTLComputePipelineState] = [:]
    private var buffers: [UInt64: MTLBuffer] = [:]

    public init() throws(BasaltMetalDispatchError) {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let mainQ = dev.makeCommandQueue(),
              let evGpu = dev.makeSharedEvent(),
              let evCpu = dev.makeSharedEvent()
        else {
            throw .deviceUnavailable
        }
        self.device = dev
        self.queue = mainQ
        self.gpuDoneEvent = evGpu
        self.cpuReleaseEvent = evCpu
    }

    public func compilePipeline(
        source: String,
        functionName: String,
        threadsPerThreadgroup: Int
    ) throws -> SegmentedPipelineHandle {
        let lib = try BasaltMetalSafety.compileSafeLibrary(device: device, source: source)
        let pso = try BasaltMetalSafety.makeCheckedPipeline(
            device: device, library: lib, functionName: functionName, threadsPerThreadgroup: threadsPerThreadgroup)
        let id = nextHandleID
        nextHandleID &+= 1
        pipelines[id] = pso
        return SegmentedPipelineHandle(id: id)
    }

    public func makeBuffer(length: Int, initialData: Data? = nil) throws(BasaltMetalDispatchError) -> SegmentedBufferHandle {
        let safeLen = max(16, length)
        guard let buf = device.makeBuffer(length: safeLen, options: .storageModeShared) else {
            throw .deviceUnavailable
        }
        if let initialData, !initialData.isEmpty {
            let copyLen = min(safeLen, initialData.count)
            _ = initialData.withUnsafeBytes { raw in
                memcpy(buf.contents(), raw.baseAddress!, copyLen)
            }
        } else {
            memset(buf.contents(), 0, safeLen)
        }
        let id = nextHandleID
        nextHandleID &+= 1
        buffers[id] = buf
        return SegmentedBufferHandle(id: id, length: safeLen)
    }

    public func readBuffer(_ handle: SegmentedBufferHandle) -> Data? {
        guard let buf = buffers[handle.id] else { return nil }
        return Data(bytes: buf.contents(), count: handle.length)
    }

    public func releaseAll() {
        pipelines.removeAll()
        buffers.removeAll()
    }

    public func sharedEventCounters() -> (gpuSignaled: UInt64, cpuSignaled: UInt64, cursor: UInt64) {
        (gpuDoneEvent.signaledValue, cpuReleaseEvent.signaledValue, eventCounter)
    }

    public func runSegmented(
        dispatches: [SegmentedDispatchItem],
        cuts: [Int],
        enableDVFSFiller: Bool = false,
        fillerIterations: UInt32 = 4000,
        onCut: @Sendable (Int) async -> Void
    ) async throws -> SegmentedExecutionStats {
        try validateCuts(cuts, dispatchCount: dispatches.count)
        while isExecutingSegmented {
            try Task.checkCancellation()
            await withCheckedContinuation { continuation in
                runWaiters.append(continuation)
            }
        }
        isExecutingSegmented = true
        let base = eventCounter
        eventCounter += UInt64(cuts.count)
        defer {
            isExecutingSegmented = false
            let waiters = runWaiters
            runWaiters.removeAll(keepingCapacity: true)
            for waiter in waiters { waiter.resume() }
        }
        let (cbs, cutCbIndex) = try encodeSegmentedCommandBuffers(dispatches: dispatches, cuts: cuts, baseEvent: base)
        for cb in cbs {
            cb.commit()
        }
        var fillerCount: UInt64 = 0
        defer {
            let finalValue = base + UInt64(cuts.count)
            if cpuReleaseEvent.signaledValue < finalValue {
                cpuReleaseEvent.signaledValue = finalValue
            }
        }
        for (cutIdx, cbIdx) in cutCbIndex.enumerated() {
            let want = base + UInt64(cutIdx + 1)
            try await waitForGPUEvent(target: want, commandBuffer: cbs[cbIdx])
            let fillerTask = enableDVFSFiller ? Task { await filler.runUntilCancelled(iterations: fillerIterations) } : nil
            await onCut(cutIdx)
            if let fillerTask {
                fillerTask.cancel()
                fillerCount &+= await fillerTask.value
            }
            cpuReleaseEvent.signaledValue = want
        }
        var totalGpu = 0.0
        for cb in cbs {
            totalGpu += try BasaltMetalSafety.spinThenWait(commandBuffer: cb)
        }
        return SegmentedExecutionStats(
            commandBufferCount: cbs.count,
            dispatchCount: dispatches.count,
            cutCount: cuts.count,
            fillerSubmissions: fillerCount,
            gpuDurationSeconds: totalGpu
        )
    }
}

extension BasaltSegmentedMetalExecutor {
    private func validateCuts(_ cuts: [Int], dispatchCount: Int) throws(BasaltError) {
        var prev = 0
        for cut in cuts {
            guard cut >= prev, cut <= dispatchCount else {
                throw .inferenceHardwareFailure(reason: "invalid segmented graph cut \(cut) for \(dispatchCount) dispatches")
            }
            prev = cut
        }
    }

    private func encodeSegmentedCommandBuffers(
        dispatches: [SegmentedDispatchItem],
        cuts: [Int],
        baseEvent: UInt64
    ) throws -> ([MTLCommandBuffer], [Int]) {
        var cbs: [MTLCommandBuffer] = []
        var cutCbIndex = [Int](repeating: 0, count: cuts.count)
        guard var cb = queue.makeCommandBuffer() else {
            throw BasaltMetalDispatchError.deviceUnavailable
        }
        var cursor = 0
        var cbCuts = 0
        for s in 0 ... cuts.count {
            let end = s < cuts.count ? cuts[s] : dispatches.count
            try encodeSegment(dispatches: dispatches, start: cursor, end: end, into: cb)
            cursor = end
            if s < cuts.count {
                let sig = baseEvent + UInt64(s + 1)
                cutCbIndex[s] = cbs.count
                cb.encodeSignalEvent(gpuDoneEvent, value: sig)
                cb.encodeWaitForEvent(cpuReleaseEvent, value: sig)
                cbCuts += 1
                if cbCuts >= Self.maxCutsPerCommandBuffer, s + 1 < cuts.count {
                    cbs.append(cb)
                    guard let nextCb = queue.makeCommandBuffer() else {
                        throw BasaltMetalDispatchError.deviceUnavailable
                    }
                    cb = nextCb
                    cbCuts = 0
                }
            }
        }
        cbs.append(cb)
        return (cbs, cutCbIndex)
    }

    private func encodeSegment(
        dispatches: [SegmentedDispatchItem],
        start: Int,
        end: Int,
        into cb: MTLCommandBuffer
    ) throws {
        guard start < end else { return }
        guard let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw BasaltMetalDispatchError.deviceUnavailable
        }
        var currentPSO: MTLComputePipelineState?
        for i in start ..< end {
            try encodeOneDispatch(dispatches[i], insertBarrier: i > start, enc: enc, currentPSO: &currentPSO)
        }
        enc.endEncoding()
    }

    private func encodeOneDispatch(
        _ item: SegmentedDispatchItem,
        insertBarrier: Bool,
        enc: MTLComputeCommandEncoder,
        currentPSO: inout MTLComputePipelineState?
    ) throws {
        if insertBarrier, item.barrierBefore {
            enc.memoryBarrier(scope: .buffers)
        }
        guard let pso = pipelines[item.pipeline.id] else {
            throw BasaltMetalDispatchError.commandBufferFailed(reason: "missing pipeline handle \(item.pipeline.id)")
        }
        if currentPSO !== pso {
            enc.setComputePipelineState(pso)
            currentPSO = pso
        }
        for b in item.buffers {
            guard let buf = buffers[b.buffer.id] else {
                throw BasaltMetalDispatchError.commandBufferFailed(reason: "missing buffer handle \(b.buffer.id)")
            }
            enc.setBuffer(buf, offset: b.offset, index: b.index)
        }
        for raw in item.bytes {
            raw.data.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress {
                    enc.setBytes(base, length: raw.data.count, index: raw.index)
                }
            }
        }
        let tg = MTLSize(width: item.tgX, height: item.tgY, depth: item.tgZ)
        let grid = MTLSize(width: item.gridX, height: item.gridY, depth: item.gridZ)
        try BasaltMetalSafety.assertFits(pso: pso, threads: item.tgX * item.tgY * item.tgZ, context: "segmented")
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
    }

    private func waitForGPUEvent(target: UInt64, commandBuffer: MTLCommandBuffer) async throws {
        let spinDeadline = ContinuousClock.now + .microseconds(50)
        while gpuDoneEvent.signaledValue < target, ContinuousClock.now < spinDeadline {
        }
        while gpuDoneEvent.signaledValue < target {
            try Task.checkCancellation()
            if commandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                if commandBuffer.status != .completed {
                    throw BasaltMetalDispatchError.commandBufferFailed(
                        reason: commandBuffer.error?.localizedDescription ?? "segmented CB failed")
                }
                break
            }
            await Task.yield()
        }
    }
}
