import BasaltCore
import Foundation
import MLX

public struct ColdL2BufferPlan: Codable, Equatable, Sendable {
    public static let minimumProductionFlushBytes = 48 * 1024 * 1024
    public static let defaultMinimumFlushBytes = 64 * 1024 * 1024
    public static let recommendedMaxFlushBytes = 96 * 1024 * 1024

    public let minimumFlushBytes: Int
    public let workingSetBytes: Int
    public let slotCount: Int
    public let totalAllocatedBytes: Int
    public let defeatsL2Cache: Bool

    public init(
        minimumFlushBytes: Int,
        workingSetBytes: Int,
        slotCount: Int,
        totalAllocatedBytes: Int,
        defeatsL2Cache: Bool
    ) {
        self.minimumFlushBytes = minimumFlushBytes
        self.workingSetBytes = workingSetBytes
        self.slotCount = slotCount
        self.totalAllocatedBytes = totalAllocatedBytes
        self.defeatsL2Cache = defeatsL2Cache
    }

    public static func plan(
        workingSetBytes: Int,
        minimumFlushBytes: Int = defaultMinimumFlushBytes,
        maxSlots: Int = 64
    ) -> ColdL2BufferPlan {
        let safeWorkingSet = max(1, workingSetBytes)
        let safeFlush = max(1, minimumFlushBytes)
        let needed = (safeFlush + safeWorkingSet - 1) / safeWorkingSet
        let clampedSlots = max(2, min(max(2, maxSlots), needed))
        let total = clampedSlots * safeWorkingSet
        return ColdL2BufferPlan(
            minimumFlushBytes: safeFlush,
            workingSetBytes: safeWorkingSet,
            slotCount: clampedSlots,
            totalAllocatedBytes: total,
            defeatsL2Cache: total >= safeFlush
        )
    }
}

public struct ColdL2MicrobenchConfig: Codable, Equatable, Sendable {
    public let minimumFlushBytes: Int
    public let iterations: Int
    public let warmup: Int
    public let maxSlots: Int

    public init(
        minimumFlushBytes: Int = ColdL2BufferPlan.defaultMinimumFlushBytes,
        iterations: Int = 9,
        warmup: Int = 3,
        maxSlots: Int = 64
    ) {
        self.minimumFlushBytes = max(1, minimumFlushBytes)
        self.iterations = max(1, iterations)
        self.warmup = max(1, warmup)
        self.maxSlots = max(2, maxSlots)
    }
}

public struct ColdL2TimingMetrics: Codable, Equatable, Sendable {
    public let medianMs: Double
    public let iqrMs: Double
    public let effectiveGBps: Double

    public init(medianMs: Double, iqrMs: Double, effectiveGBps: Double) {
        self.medianMs = medianMs
        self.iqrMs = iqrMs
        self.effectiveGBps = effectiveGBps
    }
}

public struct ColdL2MicrobenchResult: Codable, Equatable, Sendable {
    public let name: String
    public let slotCount: Int
    public let totalBufferBytes: Int
    public let bytesPerCall: Int
    public let timing: ColdL2TimingMetrics
    public let defeatedL2: Bool

    public var medianMs: Double { timing.medianMs }
    public var iqrMs: Double { timing.iqrMs }
    public var effectiveGBps: Double { timing.effectiveGBps }

    public init(
        name: String,
        slotCount: Int,
        totalBufferBytes: Int,
        bytesPerCall: Int,
        timing: ColdL2TimingMetrics,
        defeatedL2: Bool
    ) {
        self.name = name
        self.slotCount = slotCount
        self.totalBufferBytes = totalBufferBytes
        self.bytesPerCall = bytesPerCall
        self.timing = timing
        self.defeatedL2 = defeatedL2
    }
}

public struct KernelExperimentNotes: Codable, Equatable, Sendable {
    public let question: String
    public let change: String
    public let correctness: String
    public let result: String
    public let observation: String
    public let next: String

    public init(
        question: String,
        change: String,
        correctness: String,
        result: String,
        observation: String,
        next: String
    ) {
        self.question = question
        self.change = change
        self.correctness = correctness
        self.result = result
        self.observation = observation
        self.next = next
    }
}

public struct KernelExperimentRecord: Codable, Equatable, Sendable {
    public let notes: KernelExperimentNotes
    public let stamp: MetalToolchainStamp
    public let microbench: ColdL2MicrobenchResult

    public init(
        notes: KernelExperimentNotes,
        stamp: MetalToolchainStamp,
        microbench: ColdL2MicrobenchResult
    ) {
        self.notes = notes
        self.stamp = stamp
        self.microbench = microbench
    }

    public func markdownSummary() -> String {
        let mb = Double(microbench.totalBufferBytes) / 1_048_576.0
        let lines = [
            "### Kernel Experiment: \(microbench.name)",
            "- **Question:** \(notes.question)",
            "- **Change:** \(notes.change)",
            "- **Correctness:** \(notes.correctness)",
            "- **Result:** \(notes.result)",
            "- **Observation:** \(notes.observation)",
            "- **Next:** \(notes.next)",
            String(
                format: "- **Cold-L2:** slots=%d, total=%.1f MB, defeatedL2=%@, median=%.4f ms, IQR=%.4f ms, eff=%.1f GB/s",
                microbench.slotCount, mb, microbench.defeatedL2 ? "yes" : "no",
                microbench.medianMs, microbench.iqrMs, microbench.effectiveGBps
            ),
            "- **Toolchain:** \(stamp.chipModel) | \(stamp.gpuName) (\(stamp.gpuArchitecture)) | \(stamp.macOSVersion) | \(stamp.xcodeVersion) | \(stamp.metalFEVersion)",
        ]
        return lines.joined(separator: "\n")
    }
}

public enum ColdL2Microbench {
    public static func materializeRotatingCopies(_ base: MLXArray, count: Int) -> [MLXArray] {
        let n = max(1, count)
        let zero = MLXArray(0).asType(base.dtype)
        var copies: [MLXArray] = []
        copies.reserveCapacity(n)
        copies.append(base)
        for _ in 1 ..< n {
            copies.append(base + zero)
        }
        eval(copies)
        return copies
    }

    public static func measure<Slot>(
        name: String,
        slots: [Slot],
        bytesPerCall: Int,
        config: ColdL2MicrobenchConfig = ColdL2MicrobenchConfig(),
        body: (Slot) -> MLXArray
    ) -> ColdL2MicrobenchResult {
        precondition(!slots.isEmpty)
        let clock = ContinuousClock()
        var cursor = 0
        for _ in 0 ..< config.warmup {
            eval(body(slots[cursor % slots.count]))
            cursor += 1
        }
        var samples: [Double] = []
        samples.reserveCapacity(config.iterations)
        for _ in 0 ..< config.iterations {
            let slot = slots[cursor % slots.count]
            cursor += 1
            let start = clock.now
            eval(body(slot))
            let elapsed = start.duration(to: clock.now)
            let ms = Double(elapsed.components.seconds) * 1e3
                + Double(elapsed.components.attoseconds) / 1e15
            samples.append(max(ms, 1e-6))
        }
        let stats = MetalKernelBenchMath.medianAndIQR(samples)
        let totalBytes = slots.count * max(1, bytesPerCall)
        let gbps = MetalKernelBenchMath.effectiveGBps(bytes: Double(max(1, bytesPerCall)), medianMs: stats.median)
        return ColdL2MicrobenchResult(
            name: name,
            slotCount: slots.count,
            totalBufferBytes: totalBytes,
            bytesPerCall: max(1, bytesPerCall),
            timing: ColdL2TimingMetrics(medianMs: stats.median, iqrMs: stats.iqr, effectiveGBps: gbps),
            defeatedL2: totalBytes >= config.minimumFlushBytes
        )
    }
}
