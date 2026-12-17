import BasaltCore
import Foundation
import Metal

public struct MetalKeepAliveConfig: Sendable, Equatable {
    public let pulseInterval: Duration
    public let windowDuration: Duration

    public init(
        pulseInterval: Duration = .milliseconds(250),
        windowDuration: Duration = .seconds(120)
    ) {
        self.pulseInterval = pulseInterval
        self.windowDuration = windowDuration
    }
}

public struct MetalKeepAliveTelemetry: Sendable, Equatable {
    public let isRunning: Bool
    public let pulseCount: UInt64
    public let pausedByPressureCount: UInt64
    public let trackedBufferCount: Int
    public let kernelReady: Bool
}

public actor MetalResidencyKeepAlive {
    public static let kernelSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void basalt_keepalive(device uint* b [[buffer(0)]]) {
            b[0] += 1u;
        }
        """

    private let config: MetalKeepAliveConfig
    private let pressureSource: any MemoryPressureSource
    private let now: @Sendable () -> ContinuousClock.Instant
    private let sleep: @Sendable (Duration) async throws -> Void
    private let customPulseHook: (@Sendable (Int) -> Void)?

    private var queue: MTLCommandQueue?
    private var pipeline: MTLComputePipelineState?
    private var scratchBuffer: MTLBuffer?
    private var trackedBuffers: [ObjectIdentifier: MTLBuffer] = [:]
    private var lastActivity: ContinuousClock.Instant
    private var loopTask: Task<Void, Never>?
    private var pulseCount: UInt64 = 0
    private var pausedByPressureCount: UInt64 = 0

    public init(
        config: MetalKeepAliveConfig = MetalKeepAliveConfig(),
        pressureSource: some MemoryPressureSource = SystemMemoryPressure(),
        now: @escaping @Sendable () -> ContinuousClock.Instant = { ContinuousClock.now },
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        customPulseHook: (@Sendable (Int) -> Void)? = nil
    ) {
        self.config = config
        self.pressureSource = pressureSource
        self.now = now
        self.sleep = sleep
        self.customPulseHook = customPulseHook
        self.lastActivity = now()
        if let device = MTLCreateSystemDefaultDevice(),
           let q = device.makeCommandQueue(),
           let lib = try? BasaltMetalSafety.compileSafeLibrary(device: device, source: Self.kernelSource),
           let pso = try? BasaltMetalSafety.makeCheckedPipeline(
               device: device, library: lib, functionName: "basalt_keepalive", threadsPerThreadgroup: 1),
           let buf = device.makeBuffer(length: 256, options: .storageModeShared) {
            self.queue = q
            self.pipeline = pso
            self.scratchBuffer = buf
        }
    }

    public func track(_ buffer: sending MTLBuffer) {
        trackedBuffers[ObjectIdentifier(buffer)] = buffer
    }

    public func trackNewBuffer(byteCount: Int) -> Bool {
        guard let device = pipeline?.device, byteCount > 0,
              let buf = device.makeBuffer(length: byteCount, options: .storageModeShared)
        else { return false }
        trackedBuffers[ObjectIdentifier(buf)] = buf
        return true
    }

    public func clearTracked() {
        trackedBuffers.removeAll()
    }

    public func recordActivity() {
        lastActivity = now()
    }

    public func start() {
        guard loopTask == nil, config.pulseInterval > .zero, config.windowDuration > .zero else { return }
        lastActivity = now()
        loopTask = Task { [weak self] in
            await self?.runLoop()
        }
    }

    public func stop() async {
        let task = loopTask
        loopTask = nil
        task?.cancel()
        await task?.value
    }

    public func stepOnce() -> Bool {
        let idle = lastActivity.duration(to: now())
        guard idle >= config.pulseInterval, idle <= config.windowDuration else {
            return false
        }
        let sample = pressureSource.sample()
        guard sample.pressure == .normal else {
            pausedByPressureCount &+= 1
            return false
        }
        fireKeepAlivePulse()
        return true
    }

    public func telemetry() -> MetalKeepAliveTelemetry {
        MetalKeepAliveTelemetry(
            isRunning: loopTask != nil,
            pulseCount: pulseCount,
            pausedByPressureCount: pausedByPressureCount,
            trackedBufferCount: trackedBuffers.count,
            kernelReady: pipeline != nil && scratchBuffer != nil
        )
    }

    private func runLoop() async {
        defer { loopTask = nil }
        while !Task.isCancelled {
            do {
                try await sleep(config.pulseInterval)
            } catch {
                break
            }
            if Task.isCancelled { break }
            _ = stepOnce()
        }
    }

    private func fireKeepAlivePulse() {
        pulseCount &+= 1
        customPulseHook?(trackedBuffers.count)
        guard let queue, let pipeline, let scratchBuffer else { return }
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(scratchBuffer, offset: 0, index: 0)
        for buffer in trackedBuffers.values {
            enc.useResource(buffer, usage: .read)
        }
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}
