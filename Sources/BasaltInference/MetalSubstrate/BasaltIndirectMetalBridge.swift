import BasaltCore
import Foundation
import Metal

public struct IndirectBufferHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
    public let length: Int
    public let untracked: Bool
}

public struct IndirectPipelineHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
}

public struct ICBHandle: Sendable, Equatable, Hashable {
    public let id: UInt64
    public let commandCount: Int
}

public struct IndirectBufferBinding: Sendable, Equatable {
    public let buffer: IndirectBufferHandle
    public let offset: Int
    public let index: Int

    public init(buffer: IndirectBufferHandle, offset: Int = 0, index: Int) {
        self.buffer = buffer
        self.offset = offset
        self.index = index
    }
}

public struct IndirectDispatchSpec: Sendable, Equatable {
    public let pipeline: IndirectPipelineHandle
    public let buffers: [IndirectBufferBinding]
    public let indirectBuffer: IndirectBufferHandle
    public let indirectOffset: Int
    public let tgX: Int
    public let tgY: Int
    public let tgZ: Int

    public var threadsPerThreadgroup: (Int, Int, Int) { (tgX, tgY, tgZ) }

    public init(
        pipeline: IndirectPipelineHandle,
        buffers: [IndirectBufferBinding],
        indirectBuffer: IndirectBufferHandle,
        indirectOffset: Int = 0,
        threadsPerThreadgroup: SIMD3<Int>
    ) {
        self.pipeline = pipeline
        self.buffers = buffers
        self.indirectBuffer = indirectBuffer
        self.indirectOffset = indirectOffset
        self.tgX = threadsPerThreadgroup.x
        self.tgY = threadsPerThreadgroup.y
        self.tgZ = threadsPerThreadgroup.z
    }
}

public struct ICBCommandSpec: Sendable, Equatable {
    public let pipeline: IndirectPipelineHandle
    public let buffers: [IndirectBufferBinding]
    public let gridX: Int
    public let gridY: Int
    public let gridZ: Int
    public let tgX: Int
    public let tgY: Int
    public let tgZ: Int
    public let barrierAfter: Bool

    public var threadgroupsPerGrid: (Int, Int, Int) { (gridX, gridY, gridZ) }
    public var threadsPerThreadgroup: (Int, Int, Int) { (tgX, tgY, tgZ) }

    public init(
        pipeline: IndirectPipelineHandle,
        buffers: [IndirectBufferBinding],
        threadgroupsPerGrid: SIMD3<Int>,
        threadsPerThreadgroup: SIMD3<Int>,
        barrierAfter: Bool = false
    ) {
        self.pipeline = pipeline
        self.buffers = buffers
        self.gridX = threadgroupsPerGrid.x
        self.gridY = threadgroupsPerGrid.y
        self.gridZ = threadgroupsPerGrid.z
        self.tgX = threadsPerThreadgroup.x
        self.tgY = threadsPerThreadgroup.y
        self.tgZ = threadsPerThreadgroup.z
        self.barrierAfter = barrierAfter
    }
}

public struct IndirectBridgeStatus: Sendable, Equatable {
    public let residencySetEnabled: Bool
    public let trackedAllocationCount: Int
    public let untrackedAllocationCount: Int
}

public actor BasaltIndirectMetalBridge {
    public static let moePlanArgsSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void basalt_moe_plan_to_indirect(
            device const uint* plan_desc [[buffer(0)]],
            device uint* indirect_args [[buffer(1)]],
            constant uint& blocks_x [[buffer(2)]],
            constant uint& max_units [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid != 0u) { return; }
            const uint active = min(plan_desc[0], max_units);
            indirect_args[0] = (active > 0u) ? blocks_x : 0u;
            indirect_args[1] = active;
            indirect_args[2] = (active > 0u) ? 1u : 0u;
        }
        """

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var residencySet: MTLResidencySet?
    private var residencyDirty = false
    private var nextHandleID: UInt64 = 1
    private var buffers: [UInt64: (buffer: MTLBuffer, untracked: Bool)] = [:]
    private var pipelines: [UInt64: MTLComputePipelineState] = [:]
    private var icbs: [UInt64: (icb: MTLIndirectCommandBuffer, usedBuffers: [MTLBuffer])] = [:]
    private var planToIndirectPSO: MTLComputePipelineState?

    public init() throws(BasaltMetalDispatchError) {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw .deviceUnavailable
        }
        self.device = dev
        self.queue = q
    }

    public func enableResidencySet(initialCapacity: Int = 256) throws -> Bool {
        if residencySet != nil { return true }
        let desc = MTLResidencySetDescriptor()
        desc.initialCapacity = max(initialCapacity, buffers.count + 64)
        let rs = try device.makeResidencySet(descriptor: desc)
        for item in buffers.values {
            rs.addAllocation(item.buffer)
        }
        rs.commit()
        rs.requestResidency()
        queue.addResidencySet(rs)
        residencySet = rs
        residencyDirty = false
        return true
    }

    public func disableResidencySet() {
        guard let rs = residencySet else { return }
        queue.removeResidencySet(rs)
        rs.endResidency()
        residencySet = nil
        residencyDirty = false
    }

    public func status() -> IndirectBridgeStatus {
        let untracked = buffers.values.count { $0.untracked }
        return IndirectBridgeStatus(
            residencySetEnabled: residencySet != nil,
            trackedAllocationCount: buffers.count,
            untrackedAllocationCount: untracked
        )
    }

    public func allocateBuffer(length: Int, untracked: Bool, initialData: Data? = nil) throws(BasaltMetalDispatchError) -> IndirectBufferHandle {
        let safeLen = max(16, length)
        let opts: MTLResourceOptions = untracked
            ? [.storageModeShared, .hazardTrackingModeUntracked]
            : [.storageModeShared]
        guard let buf = device.makeBuffer(length: safeLen, options: opts) else {
            throw .deviceUnavailable
        }
        memset(buf.contents(), 0, safeLen)
        if let initialData, !initialData.isEmpty {
            _ = initialData.withUnsafeBytes { memcpy(buf.contents(), $0.baseAddress!, min(safeLen, initialData.count)) }
        }
        if let rs = residencySet {
            rs.addAllocation(buf)
            residencyDirty = true
        }
        let id = nextHandleID
        nextHandleID &+= 1
        buffers[id] = (buf, untracked)
        return IndirectBufferHandle(id: id, length: safeLen, untracked: untracked)
    }

    public func readBuffer(_ handle: IndirectBufferHandle) -> Data? {
        guard let entry = buffers[handle.id] else { return nil }
        return Data(bytes: entry.buffer.contents(), count: handle.length)
    }

    public func compilePipeline(
        source: String,
        functionName: String,
        threadsPerThreadgroup: Int,
        supportICB: Bool = true
    ) throws -> IndirectPipelineHandle {
        let lib = try BasaltMetalSafety.compileSafeLibrary(device: device, source: source)
        let pso = try BasaltMetalSafety.makeCheckedPipeline(
            device: device,
            library: lib,
            functionName: functionName,
            threadsPerThreadgroup: threadsPerThreadgroup,
            supportIndirectCommandBuffers: supportICB
        )
        let id = nextHandleID
        nextHandleID &+= 1
        pipelines[id] = pso
        return IndirectPipelineHandle(id: id)
    }

    public func writeMoEIndirectArgs(
        planDescBuffer: IndirectBufferHandle,
        indirectArgsBuffer: IndirectBufferHandle,
        blocksX: Int,
        maxUnits: Int
    ) throws -> Double {
        if planToIndirectPSO == nil {
            let lib = try BasaltMetalSafety.compileSafeLibrary(device: device, source: Self.moePlanArgsSource)
            planToIndirectPSO = try BasaltMetalSafety.makeCheckedPipeline(
                device: device, library: lib, functionName: "basalt_moe_plan_to_indirect", threadsPerThreadgroup: 1)
        }
        guard let pso = planToIndirectPSO,
              let descBuf = buffers[planDescBuffer.id]?.buffer,
              let indBuf = buffers[indirectArgsBuffer.id]?.buffer,
              let cb = queue.makeCommandBufferWithUnretainedReferences(),
              let enc = cb.makeComputeCommandEncoder()
        else { throw BasaltMetalDispatchError.deviceUnavailable }
        commitResidencyIfDirty()
        var bx = UInt32(max(1, blocksX))
        var mu = UInt32(max(0, maxUnits))
        enc.setComputePipelineState(pso)
        enc.setBuffer(descBuf, offset: 0, index: 0)
        enc.setBuffer(indBuf, offset: 0, index: 1)
        enc.setBytes(&bx, length: 4, index: 2)
        enc.setBytes(&mu, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        return try BasaltMetalSafety.spinThenWait(commandBuffer: cb)
    }

    public func dispatchIndirect(_ dispatches: [IndirectDispatchSpec], barrierBetween: Bool = true) throws -> Double {
        commitResidencyIfDirty()
        guard let cb = queue.makeCommandBufferWithUnretainedReferences(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { throw BasaltMetalDispatchError.deviceUnavailable }
        var ended = false
        defer { if !ended { enc.endEncoding() } }
        var curPSO: MTLComputePipelineState?
        for (idx, d) in dispatches.enumerated() {
            if idx > 0, barrierBetween {
                enc.memoryBarrier(scope: .buffers)
            }
            try encodeIndirectDispatch(d, enc: enc, curPSO: &curPSO)
        }
        enc.endEncoding()
        ended = true
        cb.commit()
        return try BasaltMetalSafety.spinThenWait(commandBuffer: cb)
    }
}

extension BasaltIndirectMetalBridge {
    public func buildICB(commands: [ICBCommandSpec]) throws -> ICBHandle {
        var maxBinds = 1
        for cmd in commands {
            for binding in cmd.buffers {
                guard binding.index >= 0 else {
                    throw BasaltMetalDispatchError.commandBufferFailed(reason: "negative ICB buffer index \(binding.index)")
                }
                maxBinds = max(maxBinds, binding.index + 1)
            }
        }
        let desc = MTLIndirectCommandBufferDescriptor()
        desc.commandTypes = .concurrentDispatch
        desc.inheritBuffers = false
        desc.inheritPipelineState = false
        desc.maxKernelBufferBindCount = maxBinds
        guard let icb = device.makeIndirectCommandBuffer(descriptor: desc, maxCommandCount: max(1, commands.count), options: []) else {
            throw BasaltMetalDispatchError.deviceUnavailable
        }
        var used: [ObjectIdentifier: MTLBuffer] = [:]
        for (i, cmd) in commands.enumerated() {
            try populateICBCommand(icb.indirectComputeCommandAt(i), spec: cmd, used: &used)
        }
        let id = nextHandleID
        nextHandleID &+= 1
        icbs[id] = (icb, Array(used.values))
        return ICBHandle(id: id, commandCount: commands.count)
    }

    public func replayICB(_ handle: ICBHandle, repetitions: Int = 1, barrierBetweenReps: Bool = true) throws -> Double {
        commitResidencyIfDirty()
        guard let entry = icbs[handle.id],
              let cb = queue.makeCommandBufferWithUnretainedReferences(),
              let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { throw BasaltMetalDispatchError.deviceUnavailable }
        for buf in entry.usedBuffers {
            enc.useResource(buf, usage: [.read, .write])
        }
        for r in 0 ..< max(1, repetitions) {
            if r > 0, barrierBetweenReps {
                enc.memoryBarrier(scope: .buffers)
            }
            enc.executeCommandsInBuffer(entry.icb, range: 0 ..< handle.commandCount)
        }
        enc.endEncoding()
        cb.commit()
        return try BasaltMetalSafety.spinThenWait(commandBuffer: cb)
    }

    private func commitResidencyIfDirty() {
        guard residencyDirty, let rs = residencySet else { return }
        rs.commit()
        residencyDirty = false
    }

    private func encodeIndirectDispatch(
        _ spec: IndirectDispatchSpec,
        enc: MTLComputeCommandEncoder,
        curPSO: inout MTLComputePipelineState?
    ) throws {
        guard let pso = pipelines[spec.pipeline.id],
              let indBuf = buffers[spec.indirectBuffer.id]?.buffer
        else { throw BasaltMetalDispatchError.commandBufferFailed(reason: "missing indirect pipeline or buffer") }
        let tgCount = spec.threadsPerThreadgroup.0 * spec.threadsPerThreadgroup.1 * spec.threadsPerThreadgroup.2
        try BasaltMetalSafety.assertFits(pso: pso, threads: tgCount, context: "indirect_dispatch")
        if curPSO !== pso {
            enc.setComputePipelineState(pso)
            curPSO = pso
        }
        for b in spec.buffers {
            guard let buf = buffers[b.buffer.id]?.buffer else {
                throw BasaltMetalDispatchError.commandBufferFailed(reason: "missing buffer \(b.buffer.id)")
            }
            enc.setBuffer(buf, offset: b.offset, index: b.index)
        }
        let tgSize = MTLSize(width: spec.threadsPerThreadgroup.0, height: spec.threadsPerThreadgroup.1, depth: spec.threadsPerThreadgroup.2)
        enc.dispatchThreadgroups(indirectBuffer: indBuf, indirectBufferOffset: spec.indirectOffset, threadsPerThreadgroup: tgSize)
    }

    private func populateICBCommand(
        _ cmd: MTLIndirectComputeCommand,
        spec: ICBCommandSpec,
        used: inout [ObjectIdentifier: MTLBuffer]
    ) throws {
        guard let pso = pipelines[spec.pipeline.id] else {
            throw BasaltMetalDispatchError.commandBufferFailed(reason: "missing pipeline \(spec.pipeline.id)")
        }
        let tgCount = spec.threadsPerThreadgroup.0 * spec.threadsPerThreadgroup.1 * spec.threadsPerThreadgroup.2
        try BasaltMetalSafety.assertFits(pso: pso, threads: tgCount, context: "icb")
        cmd.setComputePipelineState(pso)
        for b in spec.buffers {
            guard let buf = buffers[b.buffer.id]?.buffer else {
                throw BasaltMetalDispatchError.commandBufferFailed(reason: "missing buffer \(b.buffer.id)")
            }
            cmd.setKernelBuffer(buf, offset: b.offset, at: b.index)
            used[ObjectIdentifier(buf)] = buf
        }
        cmd.concurrentDispatchThreadgroups(
            MTLSize(width: spec.threadgroupsPerGrid.0, height: spec.threadgroupsPerGrid.1, depth: spec.threadgroupsPerGrid.2),
            threadsPerThreadgroup: MTLSize(width: spec.threadsPerThreadgroup.0, height: spec.threadsPerThreadgroup.1, depth: spec.threadsPerThreadgroup.2)
        )
        if spec.barrierAfter { cmd.setBarrier() }
    }
}
