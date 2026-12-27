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
    public let residentTouchCount: UInt64

    public init(
        isRunning: Bool,
        pulseCount: UInt64,
        pausedByPressureCount: UInt64,
        trackedBufferCount: Int,
        kernelReady: Bool,
        residentTouchCount: UInt64 = 0
    ) {
        self.isRunning = isRunning
        self.pulseCount = pulseCount
        self.pausedByPressureCount = pausedByPressureCount
        self.trackedBufferCount = trackedBufferCount
        self.kernelReady = kernelReady
        self.residentTouchCount = residentTouchCount
    }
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
    private var residentTouch: (count: Int, handler: @Sendable () async -> Int)?
    private var lastActivity: ContinuousClock.Instant
    private var loopTask: Task<Void, Never>?
    private var pulseCount: UInt64 = 0
    private var pausedByPressureCount: UInt64 = 0
    private var residentTouchCount: UInt64 = 0
    private var generation: UInt64 = 0
    private var loopGeneration: UInt64 = 0
    private var isStopped: Bool = false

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

    public func attachResidentTouch(
        trackedCount: Int,
        touch: @escaping @Sendable () async -> Int
    ) {
        generation &+= 1
        residentTouch = trackedCount > 0 ? (trackedCount, touch) : nil
    }

    public func clearResidentTouch() {
        generation &+= 1
        residentTouch = nil
    }

    public func recordActivity() {
        lastActivity = now()
    }

    public func start() {
        guard loopTask == nil, config.pulseInterval > .zero, config.windowDuration > .zero else { return }
        isStopped = false
        lastActivity = now()
        loopGeneration &+= 1
        let expectedLoop = loopGeneration
        loopTask = Task { [weak self] in
            await self?.runLoop(expectedGeneration: expectedLoop)
        }
    }

    public func stop() async {
        isStopped = true
        generation &+= 1
        loopGeneration &+= 1
        residentTouch = nil
        let task = loopTask
        loopTask = nil
        task?.cancel()
        await task?.value
    }

    public func stepOnce() async -> Bool {
        guard !isStopped else { return false }
        let idle = lastActivity.duration(to: now())
        guard idle >= config.pulseInterval, idle <= config.windowDuration else {
            return false
        }
        let sample = pressureSource.sample()
        guard sample.pressure == .normal else {
            pausedByPressureCount &+= 1
            return false
        }
        let hasDirectWork = !trackedBuffers.isEmpty
        guard hasDirectWork || residentTouch != nil else {
            return false
        }
        if let touch = residentTouch {
            let expectedGeneration = generation
            let touched = await touch.handler()
            guard generation == expectedGeneration, !Task.isCancelled else {
                return false
            }
            if touched > 0 {
                residentTouchCount &+= 1
                fireKeepAlivePulse(extraTrackedCount: touched)
                return true
            }
            if !hasDirectWork {
                return false
            }
        }
        fireKeepAlivePulse(extraTrackedCount: 0)
        return true
    }

    public func telemetry() -> MetalKeepAliveTelemetry {
        MetalKeepAliveTelemetry(
            isRunning: loopTask != nil,
            pulseCount: pulseCount,
            pausedByPressureCount: pausedByPressureCount,
            trackedBufferCount: trackedBuffers.count + (residentTouch?.count ?? 0),
            kernelReady: pipeline != nil && scratchBuffer != nil,
            residentTouchCount: residentTouchCount
        )
    }

    private func runLoop(expectedGeneration: UInt64) async {
        defer {
            if loopGeneration == expectedGeneration {
                loopTask = nil
            }
        }
        while !Task.isCancelled {
            do {
                try await sleep(config.pulseInterval)
            } catch {
                break
            }
            if Task.isCancelled { break }
            _ = await stepOnce()
        }
    }

    private func fireKeepAlivePulse(extraTrackedCount: Int) {
        pulseCount &+= 1
        customPulseHook?(trackedBuffers.count + extraTrackedCount)
        guard !trackedBuffers.isEmpty || extraTrackedCount == 0 else { return }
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
