import Darwin
import Foundation
import Metal

public struct HardwareFingerprint: Sendable, Codable, Equatable, Hashable {
    public let osVersion: String
    public let gpuName: String
    public let gpuArchitecture: String
    public let gpuCoreCount: Int
    public let physicalMemoryBytes: Int64

    public init(
        osVersion: String,
        gpuName: String,
        gpuArchitecture: String,
        gpuCoreCount: Int,
        physicalMemoryBytes: Int64
    ) {
        self.osVersion = osVersion
        self.gpuName = gpuName
        self.gpuArchitecture = gpuArchitecture
        self.gpuCoreCount = max(0, gpuCoreCount)
        self.physicalMemoryBytes = max(0, physicalMemoryBytes)
    }

    public static func current() -> HardwareFingerprint {
        let device = MTLCreateSystemDefaultDevice()
        let cores = AppleSiliconChip.gpuCoreCount() ?? 0
        return HardwareFingerprint(
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            gpuName: device?.name ?? "CPU",
            gpuArchitecture: device?.architecture.name ?? "unknown",
            gpuCoreCount: cores,
            physicalMemoryBytes: Int64(clamping: ProcessInfo.processInfo.physicalMemory)
        )
    }

    enum CodingKeys: String, CodingKey {
        case osVersion = "os_version"
        case gpuName = "gpu_name"
        case gpuArchitecture = "gpu_architecture"
        case gpuCoreCount = "gpu_core_count"
        case physicalMemoryBytes = "physical_memory_bytes"
    }
}

public struct DeviceLineCalibration: Sendable, Codable, Equatable {
    public let fingerprint: HardwareFingerprint
    public let dramStreamGBs: Double
    public let launchLatencyMicroseconds: Double
    public let matrixCeilingTFLOPS: Double
    public let weightRatesByBits: [Int: Double]
    public let calibrationDurationMs: Double
    public var isCached: Bool

    public init(
        fingerprint: HardwareFingerprint,
        dramStreamGBs: Double,
        launchLatencyMicroseconds: Double,
        matrixCeilingTFLOPS: Double,
        weightRatesByBits: [Int: Double],
        calibrationDurationMs: Double
    ) {
        self.fingerprint = fingerprint
        self.dramStreamGBs = dramStreamGBs.isFinite && dramStreamGBs > 0 ? dramStreamGBs : 100.0
        self.launchLatencyMicroseconds = launchLatencyMicroseconds.isFinite && launchLatencyMicroseconds >= 0 ? launchLatencyMicroseconds : 50.0
        self.matrixCeilingTFLOPS = matrixCeilingTFLOPS.isFinite && matrixCeilingTFLOPS > 0 ? matrixCeilingTFLOPS : 4.0
        self.weightRatesByBits = weightRatesByBits
        self.calibrationDurationMs = calibrationDurationMs.isFinite && calibrationDurationMs >= 0 ? calibrationDurationMs : 0
        self.isCached = false
    }

    public func weightRateGBs(bits: Int) -> Double {
        if let exact = weightRatesByBits[bits], exact.isFinite, exact > 0 {
            return exact
        }
        return dramStreamGBs
    }

    public func stepFloorMicroseconds(weightBytes: Int64, bits: Int) -> Double {
        let bytes = Double(max(0, weightBytes))
        let rateBytesPerUs = weightRateGBs(bits: bits) * 1_000.0
        guard rateBytesPerUs > 0 else { return launchLatencyMicroseconds }
        return launchLatencyMicroseconds + (bytes / rateBytesPerUs)
    }

    enum CodingKeys: String, CodingKey {
        case fingerprint
        case dramStreamGBs = "dram_stream_gbs"
        case launchLatencyMicroseconds = "launch_latency_us"
        case matrixCeilingTFLOPS = "matrix_ceiling_tflops"
        case weightRatesByBits = "weight_rates_by_bits"
        case calibrationDurationMs = "calibration_duration_ms"
        case isCached = "is_cached"
    }
}

public protocol DeviceLineProbing: Sendable {
    func measure(fingerprint: HardwareFingerprint, budget: Duration) -> DeviceLineCalibration
}

public enum DeviceLineCalibratorCore {
    public static func weightRates(dramStreamGBs: Double) -> [Int: Double] {
        let safe = dramStreamGBs.isFinite && dramStreamGBs > 0 ? dramStreamGBs : 100.0
        return [
            2: safe * 0.85,
            4: safe * 0.92,
            8: safe * 0.97,
            16: safe,
        ]
    }

    public static func estimateMatrixCeilingTFLOPS(fingerprint: HardwareFingerprint) -> Double {
        let cores = max(8, fingerprint.gpuCoreCount)
        if let chip = AppleSiliconChip(fingerprint.gpuName) {
            let perCoreTFLOPS = chip.generation >= 5 ? 0.58 : (chip.generation == 4 ? 0.46 : 0.35)
            return Double(cores) * perCoreTFLOPS
        }
        return Double(cores) * 0.35
    }

    public static func fallbackBandwidthGBs(fingerprint: HardwareFingerprint) -> Double {
        if let chip = AppleSiliconChip(fingerprint.gpuName),
           let bw = chip.memoryBandwidthGBs(gpuCores: fingerprint.gpuCoreCount > 0 ? fingerprint.gpuCoreCount : nil) {
            return bw
        }
        return 100.0
    }
}

public struct MetalDeviceLineProbe: DeviceLineProbing {
    public static let defaultBufferBytes = 4 * 1_048_576
    public static let defaultLaunchSamples = 8
    public static let defaultStreamSamples = 4

    public init() {}

    public func measure(fingerprint: HardwareFingerprint, budget: Duration) -> DeviceLineCalibration {
        let started = ContinuousClock.now
        let maxBudget = budget > .zero ? budget : .milliseconds(500)
        if let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() {
            let launchUs = measureMetalLaunchMicroseconds(queue: queue, budget: maxBudget)
            let streamGBs = measureMetalBlitGBs(device: device, queue: queue, started: started, budget: maxBudget)
                ?? DeviceLineCalibratorCore.fallbackBandwidthGBs(fingerprint: fingerprint)
            return buildCalibration(
                fingerprint: fingerprint,
                dramGBs: streamGBs,
                launchUs: launchUs,
                started: started
            )
        }
        let cpuGBs = measureCPUMemcpyGBs(fingerprint: fingerprint, started: started, budget: maxBudget)
        return buildCalibration(
            fingerprint: fingerprint,
            dramGBs: cpuGBs,
            launchUs: 40.0,
            started: started
        )
    }

    private func buildCalibration(
        fingerprint: HardwareFingerprint,
        dramGBs: Double,
        launchUs: Double,
        started: ContinuousClock.Instant
    ) -> DeviceLineCalibration {
        let elapsedMs = durationSeconds(ContinuousClock.now - started) * 1_000.0
        return DeviceLineCalibration(
            fingerprint: fingerprint,
            dramStreamGBs: dramGBs,
            launchLatencyMicroseconds: launchUs,
            matrixCeilingTFLOPS: DeviceLineCalibratorCore.estimateMatrixCeilingTFLOPS(fingerprint: fingerprint),
            weightRatesByBits: DeviceLineCalibratorCore.weightRates(dramStreamGBs: dramGBs),
            calibrationDurationMs: elapsedMs
        )
    }

    private func measureMetalLaunchMicroseconds(queue: MTLCommandQueue, budget: Duration) -> Double {
        let started = ContinuousClock.now
        var samples: [Double] = []
        samples.reserveCapacity(Self.defaultLaunchSamples)
        for _ in 0 ..< Self.defaultLaunchSamples {
            if ContinuousClock.now - started >= budget { break }
            let t0 = ContinuousClock.now
            guard let cmd = queue.makeCommandBuffer() else { break }
            cmd.commit()
            cmd.waitUntilCompleted()
            samples.append(durationSeconds(ContinuousClock.now - t0) * 1_000_000.0)
        }
        guard !samples.isEmpty else { return 50.0 }
        let sorted = samples.sorted()
        return sorted[sorted.count / 2]
    }

    private func measureMetalBlitGBs(
        device: MTLDevice,
        queue: MTLCommandQueue,
        started: ContinuousClock.Instant,
        budget: Duration
    ) -> Double? {
        let size = Self.defaultBufferBytes
        guard let src = device.makeBuffer(length: size, options: .storageModeShared),
              let dst = device.makeBuffer(length: size, options: .storageModeShared) else {
            return nil
        }
        var bestGBs = 0.0
        for _ in 0 ..< Self.defaultStreamSamples {
            if ContinuousClock.now - started >= budget { break }
            let t0 = ContinuousClock.now
            guard let cmd = queue.makeCommandBuffer(),
                  let blit = cmd.makeBlitCommandEncoder() else { break }
            blit.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: size)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let sec = durationSeconds(ContinuousClock.now - t0)
            if sec > 0 {
                let gbs = (Double(size * 2) / 1e9) / sec
                bestGBs = max(bestGBs, gbs)
            }
        }
        return bestGBs > 0 ? bestGBs : nil
    }

    private func measureCPUMemcpyGBs(
        fingerprint: HardwareFingerprint,
        started: ContinuousClock.Instant,
        budget: Duration
    ) -> Double {
        let size = Self.defaultBufferBytes
        let src = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 64)
        let dst = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 64)
        defer {
            src.deallocate()
            dst.deallocate()
        }
        src.initializeMemory(as: UInt8.self, repeating: 0xA5, count: size)
        var bestGBs = 0.0
        for _ in 0 ..< Self.defaultStreamSamples {
            if ContinuousClock.now - started >= budget { break }
            let t0 = ContinuousClock.now
            dst.copyMemory(from: src, byteCount: size)
            let sec = durationSeconds(ContinuousClock.now - t0)
            if sec > 0 {
                bestGBs = max(bestGBs, (Double(size * 2) / 1e9) / sec)
            }
        }
        return bestGBs > 0 ? bestGBs : DeviceLineCalibratorCore.fallbackBandwidthGBs(fingerprint: fingerprint)
    }

    private func durationSeconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }
}

public actor DeviceLineCalibrator {
    private let probe: any DeviceLineProbing
    private let cacheFileURL: URL?
    private let budget: Duration
    private var memoryCache: [HardwareFingerprint: DeviceLineCalibration] = [:]

    public init(
        probe: any DeviceLineProbing = MetalDeviceLineProbe(),
        cacheFileURL: URL? = nil,
        budget: Duration = .milliseconds(500)
    ) {
        self.probe = probe
        self.cacheFileURL = cacheFileURL
        self.budget = budget > .zero ? budget : .milliseconds(500)
    }

    public func calibrate(
        fingerprint: HardwareFingerprint = .current(),
        forceRefresh: Bool = false
    ) -> DeviceLineCalibration {
        if !forceRefresh {
            if var hit = memoryCache[fingerprint] {
                hit.isCached = true
                return hit
            }
            if var diskHit = loadFromDisk(matching: fingerprint) {
                diskHit.isCached = true
                memoryCache[fingerprint] = diskHit
                return diskHit
            }
        }
        let measured = probe.measure(fingerprint: fingerprint, budget: budget)
        memoryCache[fingerprint] = measured
        saveToDisk(measured)
        return measured
    }

    public func effectiveBandwidthGBs(
        fingerprint: HardwareFingerprint = .current(),
        forceRefresh: Bool = false
    ) -> Double {
        calibrate(fingerprint: fingerprint, forceRefresh: forceRefresh).dramStreamGBs
    }

    public func invalidate(fingerprint: HardwareFingerprint? = nil) {
        if let fingerprint {
            memoryCache.removeValue(forKey: fingerprint)
        } else {
            memoryCache.removeAll()
        }
        if let cacheFileURL {
            try? FileManager.default.removeItem(at: cacheFileURL)
        }
    }

    private func loadFromDisk(matching fingerprint: HardwareFingerprint) -> DeviceLineCalibration? {
        guard let cacheFileURL else { return nil }
        let fd = Darwin.open(cacheFileURL.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        var statBuf = stat()
        guard Darwin.fstat(fd, &statBuf) == 0,
              (statBuf.st_mode & S_IFMT) == S_IFREG,
              statBuf.st_size > 0,
              statBuf.st_size <= 1_048_576 else {
            return nil
        }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        guard let data = try? handle.readToEnd(),
              let decoded = try? JSONDecoder().decode(DeviceLineCalibration.self, from: data),
              decoded.fingerprint == fingerprint else {
            return nil
        }
        return decoded
    }

    private func saveToDisk(_ calibration: DeviceLineCalibration) {
        guard let cacheFileURL else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(calibration) else { return }
        let dir = cacheFileURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? data.write(to: cacheFileURL, options: [.atomic])
    }
}
