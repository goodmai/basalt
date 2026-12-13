import BasaltCore
import Foundation
import Metal
import MLX
import MLXNN
import Synchronization

public struct MetalDeviceStamp: Codable, Equatable, Sendable {
    public let chipModel: String
    public let gpuName: String
    public let gpuArchitecture: String
    public let naxHardwareAvailable: Bool

    public init(
        chipModel: String,
        gpuName: String,
        gpuArchitecture: String,
        naxHardwareAvailable: Bool
    ) {
        self.chipModel = chipModel
        self.gpuName = gpuName
        self.gpuArchitecture = gpuArchitecture
        self.naxHardwareAvailable = naxHardwareAvailable
    }
}

public struct MetalCompilerStamp: Codable, Equatable, Sendable {
    public let macOSVersion: String
    public let xcodeVersion: String
    public let metalFEVersion: String

    public init(macOSVersion: String, xcodeVersion: String, metalFEVersion: String) {
        self.macOSVersion = macOSVersion
        self.xcodeVersion = xcodeVersion
        self.metalFEVersion = metalFEVersion
    }
}

public struct MetalToolchainStamp: Codable, Equatable, Sendable {
    public let device: MetalDeviceStamp
    public let compiler: MetalCompilerStamp
    public let capturedAtISO8601: String

    public var macOSVersion: String { compiler.macOSVersion }
    public var chipModel: String { device.chipModel }
    public var gpuName: String { device.gpuName }
    public var gpuArchitecture: String { device.gpuArchitecture }
    public var naxHardwareAvailable: Bool { device.naxHardwareAvailable }
    public var xcodeVersion: String { compiler.xcodeVersion }
    public var metalFEVersion: String { compiler.metalFEVersion }

    private static let cached = Mutex<MetalToolchainStamp?>(nil)

    public init(
        device: MetalDeviceStamp,
        compiler: MetalCompilerStamp,
        capturedAtISO8601: String
    ) {
        self.device = device
        self.compiler = compiler
        self.capturedAtISO8601 = capturedAtISO8601
    }

    public static func current(refresh: Bool = false) -> MetalToolchainStamp {
        if !refresh, let hit = cached.withLock({ $0 }) {
            return hit
        }
        let mtl = MTLCreateSystemDefaultDevice()
        let arch = mtl?.architecture.name ?? "unknown"
        let nax = PrefillAttentionScratch.naxAvailable(architecture: arch)
        let stamp = MetalToolchainStamp(
            device: MetalDeviceStamp(
                chipModel: SystemProfiler.detectChipModel(),
                gpuName: mtl?.name ?? "unavailable",
                gpuArchitecture: arch,
                naxHardwareAvailable: nax
            ),
            compiler: MetalCompilerStamp(
                macOSVersion: ProcessInfo.processInfo.operatingSystemVersionString,
                xcodeVersion: detectXcodeVersion(),
                metalFEVersion: detectMetalFEVersion()
            ),
            capturedAtISO8601: ISO8601DateFormatter().string(from: Date())
        )
        cached.withLock { $0 = stamp }
        return stamp
    }

    public static func parseXcodeVersion(from output: String) -> String {
        let lines = output
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard let first = lines.first else { return "unavailable" }
        if lines.count >= 2, lines[1].hasPrefix("Build version ") {
            let build = lines[1].replacingOccurrences(of: "Build version ", with: "")
            return "\(first) (\(build))"
        }
        return first
    }

    public static func parseMetalFEVersion(from output: String) -> String {
        let lines = output
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        if let metalLine = lines.first(where: { $0.localizedCaseInsensitiveContains("metal") }) {
            return metalLine
        }
        return lines.first ?? "unavailable"
    }

    private static func detectXcodeVersion() -> String {
        guard let output = runProbe("/usr/bin/xcodebuild", arguments: ["-version"]) else {
            return "unavailable"
        }
        return parseXcodeVersion(from: output)
    }

    private static func detectMetalFEVersion() -> String {
        guard let output = runProbe("/usr/bin/xcrun", arguments: ["metal", "--version"]) else {
            return "unavailable"
        }
        return parseMetalFEVersion(from: output)
    }

    private static func runProbe(_ executable: String, arguments: [String]) -> String? {
        guard FileManager.default.isExecutableFile(atPath: executable) else { return nil }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.environment = ["PATH": "/usr/bin:/bin"]
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        do {
            try process.run()
        } catch {
            return nil
        }
        let outData = (try? outPipe.fileHandleForReading.read(upToCount: 8192)) ?? Data()
        let errData = (try? errPipe.fileHandleForReading.read(upToCount: 8192)) ?? Data()
        try? outPipe.fileHandleForReading.close()
        try? errPipe.fileHandleForReading.close()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        let merged = outData.isEmpty ? errData : outData
        return String(decoding: merged, as: UTF8.self)
    }
}

public struct MetalFENAXCanaryMetrics: Codable, Equatable, Sendable {
    public let maxAbsDiff: Float
    public let e8m0MaxAbsDiff: Float
    public let tolerance: Float
    public let gpuTokenID: Int
    public let cpuTokenID: Int

    public var greedyTokenMatch: Bool { gpuTokenID == cpuTokenID }

    public init(
        maxAbsDiff: Float,
        e8m0MaxAbsDiff: Float,
        tolerance: Float,
        gpuTokenID: Int,
        cpuTokenID: Int
    ) {
        self.maxAbsDiff = maxAbsDiff
        self.e8m0MaxAbsDiff = e8m0MaxAbsDiff
        self.tolerance = tolerance
        self.gpuTokenID = gpuTokenID
        self.cpuTokenID = cpuTokenID
    }
}

public struct MetalFENAXCanaryResult: Codable, Equatable, Sendable {
    public let passed: Bool
    public let metrics: MetalFENAXCanaryMetrics
    public let stamp: MetalToolchainStamp
    public let failureReason: String?

    public var maxAbsDiff: Float { metrics.maxAbsDiff }
    public var e8m0MaxAbsDiff: Float { metrics.e8m0MaxAbsDiff }
    public var tolerance: Float { metrics.tolerance }
    public var greedyTokenMatch: Bool { metrics.greedyTokenMatch }
    public var gpuTokenID: Int { metrics.gpuTokenID }
    public var cpuTokenID: Int { metrics.cpuTokenID }

    public init(
        passed: Bool,
        metrics: MetalFENAXCanaryMetrics,
        stamp: MetalToolchainStamp,
        failureReason: String?
    ) {
        self.passed = passed
        self.metrics = metrics
        self.stamp = stamp
        self.failureReason = failureReason
    }
}

public enum MetalFENAXCanary {
    private static let e8m0Kernel = MLXFast.metalKernel(
        name: "basalt_metalfe_e8m0_canary",
        inputNames: ["values", "scales_e8m0", "dims"],
        outputNames: ["deq_out"],
        source: MetalFENAXCanaryMSL.e8m0Source,
        header: MetalFENAXCanaryMSL.header,
        ensureRowContiguous: true
    )

    public static func run(seed: UInt64 = 1334, tolerance: Float = 2e-2) -> MetalFENAXCanaryResult {
        let stamp = MetalToolchainStamp.current()
        let dim = 64
        let vocab = 256
        let x = MLXRandom.normal([1, 1, dim], key: MLXRandom.key(seed)).asType(.bfloat16)
        let wProj = (MLXRandom.normal([dim, dim], key: MLXRandom.key(seed &+ 1)) * Float(0.15)).asType(.bfloat16)
        let lmHead = (MLXRandom.normal([vocab, dim], key: MLXRandom.key(seed &+ 2)) * Float(0.2)).asType(.bfloat16)
        let normW = MLXArray.ones([dim], dtype: .bfloat16)
        eval(x, wProj, lmHead, normW)

        let gpuLogits = forwardSingleToken(x: x, wProj: wProj, lmHead: lmHead, normW: normW).asType(.float32)
        let cpuLogits = Device.withDefaultDevice(.cpu) {
            forwardSingleToken(
                x: x.asType(.float32),
                wProj: wProj.asType(.float32),
                lmHead: lmHead.asType(.float32),
                normW: normW.asType(.float32)
            )
        }
        eval(gpuLogits, cpuLogits)

        let gpuToken = argMax(gpuLogits.reshaped(vocab), axis: -1).item(Int.self)
        let cpuToken = argMax(cpuLogits.reshaped(vocab), axis: -1).item(Int.self)
        let diff = abs(gpuLogits - cpuLogits).max().item(Float.self)
        let hasNonFinite = isNaN(gpuLogits).any().item(Bool.self) || isInf(gpuLogits).any().item(Bool.self)
        let e8m0Diff = runE8M0MidpointCanary()

        let tokenMatch = gpuToken == cpuToken
        let ok = !hasNonFinite && diff.isFinite && diff <= tolerance && e8m0Diff.isFinite && e8m0Diff <= 1e-5 && tokenMatch
        let reason = canaryFailureReason(
            hasNonFinite: hasNonFinite, diff: diff, tolerance: tolerance, e8m0Diff: e8m0Diff, tokenMatch: tokenMatch
        )
        if ok {
            NativeKernelStatus.recordMetalHit(.naxCanary)
        } else {
            NativeKernelStatus.recordFallback(.naxCanary, reason: reason ?? "canary_failed")
        }
        return MetalFENAXCanaryResult(
            passed: ok,
            metrics: MetalFENAXCanaryMetrics(
                maxAbsDiff: diff,
                e8m0MaxAbsDiff: e8m0Diff,
                tolerance: tolerance,
                gpuTokenID: gpuToken,
                cpuTokenID: cpuToken
            ),
            stamp: stamp,
            failureReason: reason
        )
    }

    public static func runE8M0MidpointCanary() -> Float {
        let probes: [Float] = [
            0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
            -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0625,
        ]
        let expBytes: [UInt8] = [
            0, 127, 127, 127, 127, 127, 127, 127,
            127, 127, 127, 127, 127, 127, 127, 123,
        ]
        let expected = zip(probes, expBytes).map { v, e -> Float in
            let sc = e == 0 ? Float(bitPattern: 0x0040_0000) : Float(bitPattern: UInt32(e) << 23)
            let sv = v / sc
            return (sv < 0 ? -1.0 : 1.0) * cpuE2M1RoundHalfToEven(abs(sv)) * sc
        }
        guard Device.defaultDevice() == .gpu else { return 0.0 }
        let dims = MLXArray([Int32(probes.count), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = e8m0Kernel(
            [MLXArray(probes), MLXArray(expBytes), dims],
            grid: (probes.count, 1, 1),
            threadGroup: (min(probes.count, 32), 1, 1),
            outputShapes: [[probes.count]],
            outputDTypes: [.float32]
        )[0]
        eval(out)
        let got = out.asArray(Float.self)
        var maxDiff: Float = 0
        for (a, b) in zip(got, expected) {
            if !a.isFinite { return .infinity }
            maxDiff = max(maxDiff, abs(a - b))
        }
        return maxDiff
    }

    private static func cpuE2M1RoundHalfToEven(_ a: Float) -> Float {
        if a > 5.0 { return 6.0 }
        if a == 5.0 { return 4.0 }
        if a >= 3.5 { return 4.0 }
        if a > 2.5 { return 3.0 }
        if a == 2.5 { return 2.0 }
        if a >= 1.75 { return 2.0 }
        if a > 1.25 { return 1.5 }
        if a == 1.25 { return 1.0 }
        if a >= 0.75 { return 1.0 }
        if a > 0.25 { return 0.5 }
        return 0.0
    }

    private static func forwardSingleToken(
        x: MLXArray, wProj: MLXArray, lmHead: MLXArray, normW: MLXArray
    ) -> MLXArray {
        let h = MLXFast.rmsNorm(x, weight: normW, eps: 1e-5)
        let projected = matmul(h, wProj.T)
        let residual = x + silu(projected)
        let normed = MLXFast.rmsNorm(residual, weight: normW, eps: 1e-5)
        return matmul(normed, lmHead.T)
    }

    private static func canaryFailureReason(
        hasNonFinite: Bool,
        diff: Float,
        tolerance: Float,
        e8m0Diff: Float,
        tokenMatch: Bool
    ) -> String? {
        if hasNonFinite { return "non_finite_gpu_logits" }
        if !diff.isFinite || diff > tolerance { return "logit_diff_exceeded_\(diff)" }
        if !e8m0Diff.isFinite || e8m0Diff > 1e-5 { return "e8m0_midpoint_diff_\(e8m0Diff)" }
        if !tokenMatch { return "greedy_token_mismatch" }
        return nil
    }
}

enum MetalFENAXCanaryMSL {
    static let header = """
        #include <metal_math>

        template <typename P>
        inline float nax_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline uint8_t nax_load_u8(P ptr, ulong idx) {
            return uint8_t(ptr[idx]);
        }

        template <typename P>
        inline int nax_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        inline float nax_e8m0_scale(uint8_t exp_byte) {
            if (exp_byte == 0u) { return as_type<float>(0x00400000u); }
            return as_type<float>(uint(exp_byte) << 23u);
        }

        inline float nax_e2m1_rtne(float a) {
            if (a > 5.0f) { return 6.0f; }
            if (a == 5.0f) { return 4.0f; }
            if (a >= 3.5f) { return 4.0f; }
            if (a > 2.5f) { return 3.0f; }
            if (a == 2.5f) { return 2.0f; }
            if (a >= 1.75f) { return 2.0f; }
            if (a > 1.25f) { return 1.5f; }
            if (a == 1.25f) { return 1.0f; }
            if (a >= 0.75f) { return 1.0f; }
            if (a > 0.25f) { return 0.5f; }
            return 0.0f;
        }
        """

    static let e8m0Source = """
        const ulong idx = ulong(thread_position_in_grid.x);
        const int count = nax_load_i(dims, 0ul);
        if (idx >= ulong(count)) { return; }
        const float v = nax_load_f(values, idx);
        const uint8_t e = nax_load_u8(scales_e8m0, idx);
        const float sc = nax_e8m0_scale(e);
        const float sv = v / sc;
        const float sgn = (sv < 0.0f) ? -1.0f : 1.0f;
        deq_out[idx] = sgn * nax_e2m1_rtne(fabs(sv)) * sc;
        """
}
